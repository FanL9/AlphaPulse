"""Phase 4 Step 2: New Model Comparison (Low-Turnover Native Qlib) + Frozen Forward Shadow Ledger.

Part A — 8-Arm x 5-Offset Native Qlib Low-Turnover Model Comparison (`buf_h30_b10_d2_w025`):
  - Models: Ridge, LightGBM Regressor, LightGBM Ranker (LambdaRank/RankXENDCG), Ensemble
  - Feature sets: Base32 vs Base32 + DeepSeek Pareto (5 frozen Phase 3C Part 2 groups, zero cherry-picking)
  - Retrospective validation window: `2024-01-03 .. 2026-12-14` (strictly matched across all 5 start-date offsets)
  - Paired contrasts by same start-date offset:
      1. Fixed factor set, change model (`LGBM_Reg`, `LGBM_Ranker`, `Ensemble` vs `Ridge` & vs `Ensemble`)
      2. Fixed model, add DeepSeek Pareto factors (`Base32 + DeepSeek Pareto` − `Base32`)

Part B — Frozen Forward Shadow Simulation (`> 2026-12-14`):
  - Track 1 (`frozen_cutoff = 2026-12-14`): Base32 & Base32 + DeepSeek Pareto Ensemble versions
      - Saves pre-trade predictions & target weights from `2026-12-14` close strictly before `2026-12-15` open.
      - Scores independently on genuinely new closed trading days (`2026-12-15`, `2026-12-16` -> 2/5 days elapsed).
      - Explicitly reports accumulated realized/mark-to-market return, entry friction, and unsettled open count.
  - Track 2 (`frozen_at = current UTC`): Newly frozen Round-1 models (`Ridge`, `LGBM_Reg`, `LGBM_Ranker`, `Ensemble`)
      - Each records its own freeze timestamp & SHA-256 hash, saves pre-trade snapshot (`2026-12-16` close ->
        `2026-12-17` open), and starts scoring strictly from its own freeze date (`0` settled days, `12` pending).

Usage (run inside `.venv-qlib`):
  D:\\DataMining\\.venv-qlib\\Scripts\\python.exe -m qlib_engine.benchmarks.run_phase4_model_and_forward
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import logging
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml

from qlib.data import D
from qlib_engine import config as C
from qlib_engine.backtest.analytics import build_backtest_report
from qlib_engine.backtest.runner import (
    _load_qlib_price_matrices,
    _resolve_universe_provider,
    ensure_qlib_initialized,
    run_qlib_backtest,
)
from qlib_engine.benchmarks.run_low_turnover_study import (
    FROZEN_YAML_PATH,
    LIVE_BUNDLE_PATH,
    OFFSETS,
    UNIVERSE_ID,
    _MemoizedUniverseProvider,
    _atomic_write_json,
    _load_sid_to_code_map,
    _sha256_file,
    _stats_vec,
    _summarize_audit,
)
from qlib_engine.strategies.constraints import project_long_only_weights
from qlib_engine.workflow.schema import BacktestConfig, ExperimentConfig, SignalConfig, StrategyConfig

log = logging.getLogger("qlib_engine.benchmarks.phase4_models_forward")

ROOT = Path(__file__).resolve().parents[2]
BENCH_DIR = C.BENCHMARKS_DIR
TRAINING_MANIFEST_PATH = BENCH_DIR / "phase4_model_training_manifest.json"
CKPT_PATH = BENCH_DIR / "phase4_model_comparison_ckpt.json"
REPORT_PATH = BENCH_DIR / "phase4_model_comparison_report.json"
FORWARD_LEDGER_PATH = BENCH_DIR / "phase4_forward_shadow.json"
FORWARD_DIR = C.QLIB_DATA_ROOT / "forward_shadow"

DEV_START = "2022-01-04"
DEV_END = "2023-12-29"
RETRO_START = "2024-01-03"
RETRO_END = "2026-12-14"
FORWARD_CUTOFF = "2026-12-14"

MODEL_ORDER: list[str] = ["ridge", "lgbm_reg", "lgbm_ranker", "ensemble"]
MODEL_LABELS: dict[str, str] = {
    "ridge": "Ridge Regression",
    "lgbm_reg": "LightGBM Regression",
    "lgbm_ranker": "LightGBM Ranker (LambdaRank)",
    "ensemble": "Ensemble (Ridge + LGBM Reg)",
}
FEAT_ORDER: list[str] = ["base32", "base32_deepseek_pareto"]
FEAT_LABELS: dict[str, str] = {
    "base32": "Base32 (32f)",
    "base32_deepseek_pareto": "Base32 + DeepSeek Pareto (5-Group)",
}


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _sha256_obj(obj: Any) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True, ensure_ascii=False).encode("utf-8")).hexdigest()


def _load_frozen_strategy_cfg() -> StrategyConfig:
    if FROZEN_YAML_PATH.exists():
        raw = yaml.safe_load(FROZEN_YAML_PATH.read_text(encoding="utf-8")) or {}
        if "strategy" in raw:
            return StrategyConfig.model_validate(raw["strategy"])
    return StrategyConfig(
        name="topk_rank_buffer",
        top_k=12,
        hold_rank_buffer=30,
        buy_rank_threshold=10,
        max_drop_per_rebalance=2,
        weight_drift_band=0.025,
        base_weighting="topk_inv_vol",
        rebalance_period=5,
        rebalance_offset=0,
        max_single_weight=0.10,
        max_sector_weight=0.30,
        target_exposure=1.0,
        fill_from_next_rank=False,
        rank_tilt=True,
    )


def _load_arm_signal_panel(arm_meta: dict[str, Any], sid_to_code: dict[str, str]) -> pd.DataFrame:
    p = Path(arm_meta["signals_file"])
    cand = str(arm_meta["candidate_id"])
    df = pd.read_parquet(p)
    sub = df[df["candidate"] == cand].copy()
    if sub.empty:
        raise ValueError(f"Candidate '{cand}' missing in {p}")
    if "security_id" in sub.columns and sid_to_code:
        mapped = sub["security_id"].astype(str).map(sid_to_code).fillna(sub["ticker"].astype(str))
    else:
        mapped = sub["ticker"].astype(str)
    out = pd.DataFrame(
        {
            "date": pd.to_datetime(sub["date"]).dt.tz_localize(None).dt.normalize(),
            "ticker": mapped.astype(str).str.upper(),
            "raw_pred": sub["pred"].astype(float),
            "y": sub["actual"].astype(float) if "actual" in sub.columns else np.nan,
        }
    )
    out = out.dropna(subset=["raw_pred"]).drop_duplicates(["date", "ticker"], keep="last")
    return out.sort_values(["date", "ticker"]).reset_index(drop=True)


def _run_qlib_arm_offset(
    *,
    arm_key: str,
    arm_meta: dict[str, Any],
    offset: int,
    strat_template: StrategyConfig,
    start_time: str,
    end_time: str,
    split_tag: str,
    snapshot_id: str | None,
    sig_panel: pd.DataFrame,
    matrices: tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame],
    uni_provider: _MemoizedUniverseProvider,
    keep_nav: bool = False,
) -> dict[str, Any]:
    sc = strat_template.model_copy(deep=True)
    sc.rebalance_offset = int(offset)
    cfg = ExperimentConfig(
        experiment_name="alphapulse_phase4_model_comparison",
        run_name=f"p42_{split_tag}_{arm_key}_o{offset}",
        description=f"Phase 4.2 Low-Turnover Model Comparison ({split_tag}): {arm_key} offset={offset}",
        universe=UNIVERSE_ID,
        data_snapshot_id=snapshot_id,
        signal=SignalConfig(
            model_id=arm_meta["candidate_id"],
            predictions_file=arm_meta["signals_file"],
            signal_mode="pure_alpha",
            model_version="phase4_step2_frozen",
        ),
        strategy=sc,
        backtest=BacktestConfig(
            start_time=start_time,
            end_time=end_time,
            account=1_000_000.0,
            benchmark="SPY",
            deal_price="open",
            open_cost_bps=10.0,
            close_cost_bps=10.0,
            slippage_bps=5.0,
            signal_shift_days=1,
        ),
        tags={
            "phase": "phase4_step2_model_comparison",
            "split_tag": split_tag,
            "arm_key": arm_key,
            "model_family": arm_meta["model_family"],
            "feature_set": arm_meta["feature_set"],
            "offset": str(offset),
        },
    )
    t0 = time.time()
    out = run_qlib_backtest(
        cfg=cfg,
        signal_panel_override=sig_panel,
        preloaded_matrices=matrices,
        preloaded_uni_provider=uni_provider,
    )
    rep = build_backtest_report(out)
    m = rep["metrics"]
    rec: dict[str, Any] = {
        "run_name": cfg.run_name,
        "period": rep["period"],
        "runtime_s": round(time.time() - t0, 2),
        "metrics": {
            "trading_days": int(m.get("trading_days", 0)),
            "cagr": float(m.get("cagr", 0.0)),
            "gross_cagr": float(m.get("gross_cagr", 0.0)),
            "cost_drag_cagr": float(m.get("cost_drag_cagr", 0.0)),
            "total_return": float(m.get("total_return", 0.0)),
            "gross_total_return": float(m.get("gross_total_return", 0.0)),
            "sharpe": float(m.get("sharpe", 0.0)),
            "gross_sharpe": float(m.get("gross_sharpe", 0.0)),
            "sortino": float(m.get("sortino", 0.0)),
            "ann_vol": float(m.get("ann_vol", 0.0)),
            "max_drawdown": float(m.get("max_drawdown", 0.0)),
            "calmar": float(m.get("calmar", 0.0)),
            "ir_vs_spy": float(m.get("ir_vs_spy", 0.0)),
            "avg_rebalance_turnover": float(m.get("avg_rebalance_turnover", 0.0)),
            "annualized_turnover": float(m.get("annualized_turnover", 0.0)),
            "trade_count": int(m.get("trade_count", 0)),
            "total_commission_usd": float(m.get("total_commission_usd", 0.0)),
            "total_slippage_usd": float(m.get("total_slippage_usd", 0.0)),
            "total_friction_usd": float(m.get("total_friction_usd", 0.0)),
            "annualized_cost_pct": float(m.get("annualized_cost_pct", 0.0)),
            "avg_holdings": float(m.get("avg_holdings", 0.0)),
            "min_holdings": int(m.get("min_holdings", 0)),
            "max_holdings": int(m.get("max_holdings", 0)),
            "avg_cash_weight": float(m.get("avg_cash_weight", 0.0)),
            "max_cash_weight": float(m.get("max_cash_weight", 0.0)),
            "target_max_single_weight": float(m.get("target_max_single_weight", 0.0)),
            "target_max_sector_weight": float(m.get("target_max_sector_weight", 0.0)),
            "mean_rank_ic": float(m.get("mean_rank_ic", 0.0)),
            "annualized_icir": float(m.get("annualized_icir", 0.0)),
        },
        "audit_summary": _summarize_audit(rep["rebalance_audit"]),
    }
    if keep_nav and not rep["nav_df"].empty:
        ndf = rep["nav_df"]
        rec["nav_curve"] = {
            "dates": ndf["date"].tolist(),
            "nav_net": ndf["nav_net"].tolist(),
            "drawdown_net": ndf["drawdown_net"].tolist(),
            "spy_nav": ndf["spy_nav"].tolist(),
        }
    del out, rep
    gc.collect()
    return rec


def _summarize_5_offsets(runs: dict[str, Any], split_tag: str, arm_key: str) -> dict[str, Any]:
    metric_keys = [
        "cagr",
        "gross_cagr",
        "cost_drag_cagr",
        "total_return",
        "sharpe",
        "gross_sharpe",
        "max_drawdown",
        "avg_rebalance_turnover",
        "annualized_turnover",
        "total_friction_usd",
        "annualized_cost_pct",
        "avg_holdings",
        "avg_cash_weight",
        "mean_rank_ic",
        "annualized_icir",
    ]
    per_off: dict[str, dict[str, float]] = {}
    recs = []
    for off in OFFSETS:
        k = f"{split_tag}|{arm_key}|o{off}"
        if k in runs:
            r = runs[k]
            recs.append(r)
            per_off[str(off)] = {mk: r["metrics"].get(mk, 0.0) for mk in metric_keys}
    summary = {mk: _stats_vec([r["metrics"].get(mk, 0.0) for r in recs]) for mk in metric_keys}
    return {
        "n_offsets": len(recs),
        "offset_5_summary": summary,
        "per_offset": per_off,
        "global_min_holdings": int(min((r["metrics"]["min_holdings"] for r in recs), default=0)),
        "global_max_holdings": int(max((r["metrics"]["max_holdings"] for r in recs), default=0)),
        "global_max_cash_weight": round(float(max((r["metrics"]["max_cash_weight"] for r in recs), default=0.0)), 4),
    }


def _paired_offset_contrast(
    runs: dict[str, Any],
    *,
    split_tag: str,
    lhs_arm: str,
    rhs_arm: str,
    label: str,
) -> dict[str, Any]:
    """Paired delta `(LHS - RHS)` strictly matched on each of the 5 start-date offsets `0..4`."""
    per_off: dict[str, dict[str, float]] = {}
    rows = []
    for off in OFFSETS:
        kl = f"{split_tag}|{lhs_arm}|o{off}"
        kr = f"{split_tag}|{rhs_arm}|o{off}"
        if kl not in runs or kr not in runs:
            continue
        ml = runs[kl]["metrics"]
        mr = runs[kr]["metrics"]
        d_net = ml["cagr"] - mr["cagr"]
        d_gross = ml["gross_cagr"] - mr["gross_cagr"]
        cost_save = mr["cost_drag_cagr"] - ml["cost_drag_cagr"]
        row = {
            "offset": off,
            "delta_cagr": round(d_net, 6),
            "delta_gross_cagr": round(d_gross, 6),
            "cost_savings_cagr": round(cost_save, 6),
            "decomp_err": round(abs(d_net - (d_gross + cost_save)), 8),
            "delta_sharpe": round(ml["sharpe"] - mr["sharpe"], 4),
            "delta_max_drawdown": round(ml["max_drawdown"] - mr["max_drawdown"], 6),
            "delta_ann_turnover": round(ml["annualized_turnover"] - mr["annualized_turnover"], 4),
            "friction_savings_usd": round(mr["total_friction_usd"] - ml["total_friction_usd"], 2),
        }
        per_off[str(off)] = row
        rows.append(row)

    dkeys = [
        "delta_cagr",
        "delta_gross_cagr",
        "cost_savings_cagr",
        "delta_sharpe",
        "delta_max_drawdown",
        "delta_ann_turnover",
        "friction_savings_usd",
    ]
    return {
        "label": label,
        "lhs": lhs_arm,
        "rhs": rhs_arm,
        "n_offsets": len(rows),
        "offset_5_summary": {dk: _stats_vec([r[dk] for r in rows]) for dk in dkeys},
        "win_counts": {
            "offsets_cagr_improved": f"{sum(1 for r in rows if r['delta_cagr'] > 0)}/{len(rows)}",
            "offsets_sharpe_improved": f"{sum(1 for r in rows if r['delta_sharpe'] > 0)}/{len(rows)}",
            "offsets_mdd_improved": f"{sum(1 for r in rows if r['delta_max_drawdown'] > 0)}/{len(rows)}",
        },
        "max_decomp_err": round(float(max((r["decomp_err"] for r in rows), default=0.0)), 8),
        "per_offset": per_off,
    }


def _build_pretrade_target_weights(
    *,
    sig_panel: pd.DataFrame,
    signal_date: pd.Timestamp,
    close_wide: pd.DataFrame,
    sector_map: dict[str, str],
    active_members: set[str],
    strat_cfg: StrategyConfig,
) -> tuple[list[dict[str, Any]], dict[str, float], float]:
    """Compute strictly PIT target portfolio weights on `signal_date` close BEFORE execution day open."""
    sub = sig_panel[sig_panel["date"] == signal_date].copy()
    sub = sub[sub["ticker"].isin(active_members)]
    # Keep tickers with valid PIT close on/before signal_date
    hist_close = close_wide.loc[:signal_date]
    valid_tks = [tk for tk in sub["ticker"].tolist() if tk in hist_close.columns and hist_close[tk].dropna().size > 0]
    sub = sub[sub["ticker"].isin(valid_tks)].copy()
    sub = sub.sort_values(["raw_pred", "ticker"], ascending=[False, True], kind="mergesort")
    if sub.empty:
        return [], {}, 1.0

    # Top-K initial entry (respecting buy_rank_threshold = 10 for rank buffer? Wait: on Day 0 initial entry from 100% cash,
    # `AlphaPulseRankBufferStrategy` checks rank <= buy_rank_threshold -> up to min(top_k, buy_rank_threshold) names!)
    entry_cap = min(int(strat_cfg.top_k), int(strat_cfg.buy_rank_threshold)) if strat_cfg.name == "topk_rank_buffer" else int(strat_cfg.top_k)
    chosen = sub.head(entry_cap)
    tickers = chosen["ticker"].tolist()
    n = len(tickers)

    # Strictly PIT 60d realized vol <= signal_date
    ret_mat = hist_close[tickers].pct_change(fill_method=None)
    vol_s = ret_mat.tail(int(strat_cfg.vol_lookback)).std()
    vols = np.array([max(float(vol_s.get(tk, np.nan)), 0.008) if np.isfinite(vol_s.get(tk, np.nan)) and float(vol_s.get(tk, np.nan)) > 0 else 0.02 for tk in tickers], dtype=np.float64)
    iv = 1.0 / vols
    rk = np.linspace(1.3, 0.7, n) if (strat_cfg.rank_tilt and n > 1) else np.ones(n)
    raw_w = {tk: float(v) for tk, v in zip(tickers, iv * rk)}

    proj = project_long_only_weights(
        raw_weights=raw_w,
        sector_map=sector_map,
        max_single_weight=float(strat_cfg.max_single_weight),
        max_sector_weight=float(strat_cfg.max_sector_weight),
        target_exposure=float(strat_cfg.target_exposure),
    )

    top30 = []
    for idx, (_, r) in enumerate(sub.head(30).iterrows(), start=1):
        tk = str(r["ticker"])
        top30.append(
            {
                "rank": idx,
                "ticker": tk,
                "sector": sector_map.get(tk, "Unknown"),
                "score": round(float(r["raw_pred"]), 6),
                "target_weight": round(float(proj.weights.get(tk, 0.0)), 6),
            }
        )
    return top30, {k: round(float(v), 6) for k, v in proj.weights.items()}, round(float(proj.cash_weight), 6)


def _simulate_forward_from_pretrade(
    *,
    target_weights: dict[str, float],
    signal_date: pd.Timestamp,
    exec_date: pd.Timestamp,
    eval_dates: list[pd.Timestamp],
    close_wide: pd.DataFrame,
    open_wide: pd.DataFrame,
    factor_wide: pd.DataFrame,
    sector_map: dict[str, str],
    account: float = 1_000_000.0,
    fee_bps: float = 10.0,
    slip_bps: float = 5.0,
    rebalance_period: int = 5,
    rebalance_targets: dict[str, dict] | None = None,
    trace: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Execute pre-trade target weights at `exec_date` open and mark-to-market across `eval_dates`.

    `trace` (optional) collects, per day, the holdings and cash before and after the open and every fill.
    It only observes: results are the same with or without it.
    """
    fee_rate = fee_bps * 1e-4
    slip_rate = slip_bps * 1e-4
    cost_buf = (2 * fee_bps + slip_bps) * 1e-4 + 0.002
    sum_w = sum(target_weights.values())
    scale = min(1.0, (1.0 - cost_buf) / max(sum_w, 1e-12)) if sum_w > (1.0 - cost_buf) else 1.0
    deploy_val = account * scale

    cash = float(account)
    positions: list[dict[str, Any]] = []
    total_fee = 0.0
    total_slip = 0.0
    fills: list[dict[str, Any]] = []
    before: tuple[dict[str, float], float] = ({}, cash)

    for tk, w in sorted(target_weights.items()):
        if w <= 0 or tk not in close_wide.columns or tk not in open_wide.columns:
            continue
        ref_close_s = close_wide.loc[:signal_date, tk].dropna()
        if ref_close_s.empty:
            continue
        ref_close = float(ref_close_s.iloc[-1])
        exec_open = float(open_wide.loc[exec_date, tk]) if (exec_date in open_wide.index and pd.notna(open_wide.loc[exec_date, tk])) else np.nan
        if not np.isfinite(exec_open) or exec_open <= 0 or ref_close <= 0:
            continue
        # Whole-share sizing strictly from T-1 close (zero T open look-ahead!)
        fac_s = factor_wide.loc[:signal_date, tk].dropna() if tk in factor_wide.columns else pd.Series(dtype=float)
        fac = float(fac_s.iloc[-1]) if not fac_s.empty and float(fac_s.iloc[-1]) > 0 else 1.0
        raw_adj_shares = deploy_val * w / ref_close
        raw_shares = np.floor(raw_adj_shares * fac)
        if raw_shares < 1:
            continue
        adj_shares = float(raw_shares / fac)
        fill_price = exec_open * (1.0 + slip_rate)
        notional = adj_shares * fill_price
        fee_usd = notional * fee_rate
        slip_usd = adj_shares * (fill_price - exec_open)
        if notional + fee_usd > cash:
            # Trim shares if overnight gap exceeded cash buffer
            adj_shares = float(np.floor((cash / (fill_price * (1.0 + fee_rate))) * fac) / fac)
            if adj_shares <= 0:
                continue
            notional = adj_shares * fill_price
            fee_usd = notional * fee_rate
            slip_usd = adj_shares * (fill_price - exec_open)
        cash -= notional + fee_usd
        total_fee += fee_usd
        total_slip += slip_usd
        fills.append({"ticker": tk, "shares": adj_shares, "open": exec_open, "commission_usd": fee_usd, "slippage_usd": slip_usd})
        positions.append(
            {
                "ticker": tk,
                "sector": sector_map.get(tk, "Unknown"),
                "target_weight": round(w, 6),
                "signal_date_close": round(ref_close, 4),
                "exec_date_open_ref": round(exec_open, 4),
                "fill_price": round(fill_price, 4),
                "adj_shares": round(adj_shares, 4),
                "entry_notional_usd": round(notional, 2),
                "entry_fee_usd": round(fee_usd, 2),
                "entry_slip_usd": round(slip_usd, 2),
            }
        )

    daily_curve: list[dict[str, Any]] = []
    latest_date = eval_dates[-1] if eval_dates else exec_date
    for dt in eval_dates:
        if dt > exec_date:
            fills, before = [], ({p["ticker"]: float(p["adj_shares"]) for p in positions}, cash)
        order = (rebalance_targets or {}).get(dt.strftime("%Y-%m-%d"))
        if order is not None and dt > exec_date:
            by_ticker = {p["ticker"]: p for p in positions}
            weights = order["target_weights"]
            sticky = set(order.get("sticky_tickers", []))
            ref_date = pd.Timestamp(order["signal_date"])
            previous_closes = close_wide.loc[:ref_date].ffill().iloc[-1]
            equity = cash + sum(p["adj_shares"] * previous_closes[tk] for tk, p in by_ticker.items())
            changes = []
            for tk in sorted(set(weights) | set(by_ticker)):
                if tk in sticky or tk not in open_wide.columns:
                    continue
                ref_open = open_wide.loc[dt, tk]
                ref_close = previous_closes.get(tk, np.nan)
                if not np.isfinite(ref_open) or ref_open <= 0 or not np.isfinite(ref_close) or ref_close <= 0:
                    continue
                factors = factor_wide.loc[:ref_date, tk].dropna() if tk in factor_wide else pd.Series(dtype=float)
                fac = float(factors.iloc[-1]) if not factors.empty and factors.iloc[-1] > 0 else 1.0
                held = by_ticker.get(tk, {}).get("adj_shares", 0.0)
                shares = np.floor(equity * weights.get(tk, 0.0) / ref_close * fac) / fac - held
                changes.append((shares, tk, ref_open, fac))
            for shares, tk, ref_open, fac in sorted(changes):
                price = ref_open * (1 + np.sign(shares) * slip_rate)
                if shares > 0:
                    shares = min(shares, np.floor(max(cash, 0.0) / (price * (1 + fee_rate)) * fac) / fac)
                if abs(shares) < 1e-9:
                    continue
                commission = abs(shares) * price * fee_rate
                cash -= shares * price + commission
                total_fee += commission
                total_slip += abs(shares * (price - ref_open))
                fills.append({"ticker": tk, "shares": float(shares), "open": float(ref_open), "commission_usd": float(commission), "slippage_usd": float(abs(shares * (price - ref_open)))})
                held = by_ticker.get(tk, {}).get("adj_shares", 0.0) + shares
                if held <= 1e-9:
                    by_ticker.pop(tk, None)
                else:
                    by_ticker[tk] = {
                        "ticker": tk, "adj_shares": held, "exec_date_open_ref": ref_open,
                        "entry_notional_usd": held * price, "entry_fee_usd": commission,
                    }
            positions = list(by_ticker.values())
        stock_val = 0.0
        for p in positions:
            tk = p["ticker"]
            c_s = close_wide.loc[:dt, tk].dropna()
            px = float(c_s.iloc[-1]) if not c_s.empty else p["exec_date_open_ref"]
            stock_val += p["adj_shares"] * px
        nav_usd = cash + stock_val
        if trace is not None:
            trace.append({
                "date": dt.strftime("%Y-%m-%d"), "before": before[0], "cash_before": float(before[1]), "fills": fills,
                "after": {p["ticker"]: float(p["adj_shares"]) for p in positions}, "cash_after": float(cash),
            })
        gross_nav_usd = nav_usd + total_fee + total_slip
        daily_curve.append(
            {
                "date": dt.strftime("%Y-%m-%d"),
                "account_usd": round(nav_usd, 2),
                "cash_usd": round(cash, 2),
                "stock_value_usd": round(stock_val, 2),
                "holdings_count": len(positions),
                "cum_cost_usd": round(total_fee + total_slip, 2),
                "cash_weight": round(cash / max(nav_usd, 1e-6), 4),
                "net_return": round(nav_usd / account - 1.0, 6),
                "gross_return": round(gross_nav_usd / account - 1.0, 6),
            }
        )

    # Mark each open unsettled position at latest_date close
    for p in positions:
        tk = p["ticker"]
        c_s = close_wide.loc[:latest_date, tk].dropna()
        cur_px = float(c_s.iloc[-1]) if not c_s.empty else p["exec_date_open_ref"]
        cur_val = p["adj_shares"] * cur_px
        cost_basis = p["entry_notional_usd"] + p["entry_fee_usd"]
        p["latest_close"] = round(cur_px, 4)
        p["market_value_usd"] = round(cur_val, 2)
        p["unrealized_pnl_usd"] = round(cur_val - cost_basis, 2)
        p["unrealized_return_net"] = round(cur_val / max(cost_basis, 1e-6) - 1.0, 6)
        p["status"] = "OPEN_UNSETTLED"

    last_pt = daily_curve[-1] if daily_curve else {"net_return": 0.0, "gross_return": 0.0, "cash_weight": 1.0, "account_usd": account}
    elapsed = len(eval_dates)
    return {
        "signal_date": signal_date.strftime("%Y-%m-%d"),
        "execution_date": exec_date.strftime("%Y-%m-%d"),
        "latest_marked_date": latest_date.strftime("%Y-%m-%d"),
        "elapsed_trading_days": elapsed,
        "holding_period_target_days": rebalance_period,
        "holding_period_complete": bool(elapsed >= rebalance_period),
        "remaining_days_to_rebalance": max(0, rebalance_period - elapsed),
        "holdings_count": len(positions),
        "settled_closed_trades": 0,
        "unsettled_open_positions": len(positions),
        "account_usd": last_pt["account_usd"],
        "cash_weight": last_pt["cash_weight"],
        "accumulated_net_return": last_pt["net_return"],
        "accumulated_gross_return": last_pt["gross_return"],
        "entry_commission_usd": round(total_fee, 2),
        "entry_slippage_usd": round(total_slip, 2),
        "entry_total_friction_usd": round(total_fee + total_slip, 2),
        "daily_mark_to_market": daily_curve,
        "open_positions": positions,
    }


def build_forward_shadow_ledger(
    *,
    train_manifest: dict[str, Any],
    signal_cache: dict[str, pd.DataFrame],
    strat_cfg: StrategyConfig,
    matrices: tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame],
    uni_provider: _MemoizedUniverseProvider,
) -> dict[str, Any]:
    """Build Track 1 (Frozen 2026-12-14 Base32 & DeepSeek Pareto) & Track 2 (Newly Frozen Round-1 Models)."""
    FORWARD_DIR.mkdir(parents=True, exist_ok=True)
    close_wide, open_wide, factor_wide = matrices
    sector_map = uni_provider.sector_map()
    cal = pd.DatetimeIndex(D.calendar(freq="day"))
    latest_cal = cal[-1]
    post_cutoff_dates = [d for d in cal if d > pd.Timestamp(FORWARD_CUTOFF)]

    frozen_yaml_sha = _sha256_file(FROZEN_YAML_PATH)
    live_bundle_sha = _sha256_file(LIVE_BUNDLE_PATH)
    now_utc = _now_iso()

    # SPY forward benchmark over exact post_cutoff_dates (buy at first post-cutoff open -> latest close)
    spy_fwd: dict[str, Any] | None = None
    if post_cutoff_dates and "SPY" in open_wide.columns and "SPY" in close_wide.columns:
        ex_dt = post_cutoff_dates[0]
        last_dt = post_cutoff_dates[-1]
        o_spy = float(open_wide.loc[ex_dt, "SPY"])
        c_spy = float(close_wide.loc[last_dt, "SPY"])
        fill_spy = o_spy * 1.0005
        net_spy = (c_spy / (fill_spy * 1.001)) - 1.0
        gross_spy = (c_spy / o_spy) - 1.0
        spy_fwd = {
            "execution_date": ex_dt.strftime("%Y-%m-%d"),
            "latest_marked_date": last_dt.strftime("%Y-%m-%d"),
            "elapsed_trading_days": len(post_cutoff_dates),
            "open_ref": round(o_spy, 4),
            "latest_close": round(c_spy, 4),
            "accumulated_net_return": round(float(net_spy), 6),
            "accumulated_gross_return": round(float(gross_spy), 6),
        }

    # --- TRACK 1: Phase 4.1 Frozen Baseline Pair (Base32 vs Base32 + DeepSeek Pareto Ensemble, cutoff 2026-12-14)
    track1_versions: list[dict[str, Any]] = []
    sig_dt_14 = pd.Timestamp(FORWARD_CUTOFF)
    active_14 = set(uni_provider.members_on(sig_dt_14))

    for ver_id, arm_key, feat_key, desc in (
        (
            "frozen_base32_v1",
            "ensemble__base32",
            "base32",
            "Frozen Base32 (32 factors, 5-seed consensus Ensemble) + Phase 4.1 buf_h30_b10_d2_w025",
        ),
        (
            "frozen_base32_deepseek_pareto_v1",
            "ensemble__base32_deepseek_pareto",
            "base32_deepseek_pareto",
            "Frozen Base32 + DeepSeek Pareto (5 frozen Phase 3C Part 2 groups, zero cherry-picking) + buf_h30_b10_d2_w025",
        ),
    ):
        arm_meta = train_manifest["arms"][arm_key]
        fset_meta = train_manifest["frozen_factor_sets"][feat_key]
        top30, target_w, cash_w = _build_pretrade_target_weights(
            sig_panel=signal_cache[arm_key],
            signal_date=sig_dt_14,
            close_wide=close_wide,
            sector_map=sector_map,
            active_members=active_14,
            strat_cfg=strat_cfg,
        )
        config_record = {
            "version_id": ver_id,
            "arm_key": arm_key,
            "feature_set": feat_key,
            "factor_set_sha256": fset_meta["sha256"],
            "model_params": arm_meta["model_params"],
            "training_protocol": train_manifest["training_protocol"],
            "strategy_params": strat_cfg.model_dump(mode="json"),
            "execution_assumptions": {
                "deal_price": "open",
                "signal_shift_days": 1,
                "open_cost_bps": 10.0,
                "close_cost_bps": 10.0,
                "slippage_bps": 5.0,
                "max_single_weight": 0.10,
                "max_sector_weight": 0.30,
            },
        }
        cfg_hash = _sha256_obj(config_record)

        pretrade_path = FORWARD_DIR / f"pretrade_{FORWARD_CUTOFF}_for_2026-12-15_{ver_id}.json"
        pretrade_doc = {
            "artifact_type": "PRE_TRADE_SNAPSHOT",
            "version_id": ver_id,
            "description": desc,
            "frozen_as_of_cutoff": FORWARD_CUTOFF,
            "frozen_at_utc": now_utc,
            "config_sha256": cfg_hash,
            "factor_set_sha256": fset_meta["sha256"],
            "signal_date": FORWARD_CUTOFF,
            "target_execution_date": post_cutoff_dates[0].strftime("%Y-%m-%d") if post_cutoff_dates else "NEXT_NYSE_OPEN",
            "target_holdings_count": len(target_w),
            "target_cash_weight": cash_w,
            "target_weights": target_w,
            "top_30_predictions": top30,
        }
        _atomic_write_json(pretrade_path, pretrade_doc)

        scoring = None
        if post_cutoff_dates:
            scoring = _simulate_forward_from_pretrade(
                target_weights=target_w,
                signal_date=sig_dt_14,
                exec_date=post_cutoff_dates[0],
                eval_dates=post_cutoff_dates,
                close_wide=close_wide,
                open_wide=open_wide,
                factor_wide=factor_wide,
                sector_map=sector_map,
                account=1_000_000.0,
                fee_bps=10.0,
                slip_bps=5.0,
                rebalance_period=int(strat_cfg.rebalance_period),
            )
            if spy_fwd:
                scoring["spy_net_return"] = spy_fwd["accumulated_net_return"]
                scoring["excess_net_return_vs_spy"] = round(
                    scoring["accumulated_net_return"] - spy_fwd["accumulated_net_return"], 6
                )

        track1_versions.append(
            {
                "version_id": ver_id,
                "label": desc,
                "arm_key": arm_key,
                "feature_set": feat_key,
                "n_factors_per_seed": arm_meta["n_features_per_seed"],
                "deepseek_candidate_groups": (
                    {
                        "source": fset_meta["deepseek_source"],
                        "llm_model": fset_meta["deepseek_model"],
                        "seeds": list(train_manifest["training_protocol"]["seeds"]),
                        "n_unique_formulas": fset_meta["n_unique_deepseek_formulas"],
                    }
                    if feat_key == "base32_deepseek_pareto"
                    else None
                ),
                "frozen_as_of_cutoff": FORWARD_CUTOFF,
                "frozen_at_utc": now_utc,
                "config_sha256": cfg_hash,
                "factor_set_sha256": fset_meta["sha256"],
                "pretrade_snapshot_file": str(pretrade_path),
                "target_weights": target_w,
                "target_cash_weight": cash_w,
                "forward_scoring": scoring,
            }
        )

    # --- TRACK 2: Newly Frozen Round-1 Models (all 8 arms, frozen at current UTC, pre-trade snapshot from latest_cal -> next open)
    track2_models: list[dict[str, Any]] = []
    latest_sig_dt = latest_cal
    active_latest = set(uni_provider.members_on(latest_sig_dt))
    for mf in MODEL_ORDER:
        for fk in FEAT_ORDER:
            arm_key = f"{mf}__{fk}"
            arm_meta = train_manifest["arms"][arm_key]
            fset_meta = train_manifest["frozen_factor_sets"][fk]
            top30, target_w, cash_w = _build_pretrade_target_weights(
                sig_panel=signal_cache[arm_key],
                signal_date=latest_sig_dt,
                close_wide=close_wide,
                sector_map=sector_map,
                active_members=active_latest,
                strat_cfg=strat_cfg,
            )
            cfg_rec = {
                "arm_key": arm_key,
                "model_family": mf,
                "feature_set": fk,
                "model_params": arm_meta["model_params"],
                "factor_set_sha256": fset_meta["sha256"],
                "strategy_params": strat_cfg.model_dump(mode="json"),
            }
            cfg_hash = _sha256_obj(cfg_rec)
            pt_path = FORWARD_DIR / f"pretrade_{latest_sig_dt.strftime('%Y-%m-%d')}_next_open_{arm_key}.json"
            _atomic_write_json(
                pt_path,
                {
                    "artifact_type": "PRE_TRADE_SNAPSHOT_NEW_MODEL",
                    "arm_key": arm_key,
                    "model_label": f"{MODEL_LABELS[mf]} · {FEAT_LABELS[fk]}",
                    "frozen_at_utc": now_utc,
                    "scoring_start_after_date": latest_sig_dt.strftime("%Y-%m-%d"),
                    "config_sha256": cfg_hash,
                    "factor_set_sha256": fset_meta["sha256"],
                    "signal_date": latest_sig_dt.strftime("%Y-%m-%d"),
                    "target_execution_date": "NEXT_CLOSED_SESSION_OPEN_AFTER_2026-12-16",
                    "target_holdings_count": len(target_w),
                    "target_cash_weight": cash_w,
                    "target_weights": target_w,
                    "top_30_predictions": top30,
                },
            )
            track2_models.append(
                {
                    "arm_key": arm_key,
                    "model_family": mf,
                    "feature_set": fk,
                    "label": f"{MODEL_LABELS[mf]} · {FEAT_LABELS[fk]}",
                    "frozen_at_utc": now_utc,
                    "scoring_starts_after": latest_sig_dt.strftime("%Y-%m-%d"),
                    "config_sha256": cfg_hash,
                    "factor_set_sha256": fset_meta["sha256"],
                    "pretrade_snapshot_file": str(pt_path),
                    "status": "FROZEN_PENDING_NEXT_CLOSE",
                    "elapsed_trading_days": 0,
                    "settled_closed_trades": 0,
                    "pending_entry_orders": len(target_w),
                    "target_cash_weight": cash_w,
                    "top_5_targets": [{"ticker": tk, "weight": w} for tk, w in sorted(target_w.items(), key=lambda x: -x[1])[:5]],
                }
            )

    ledger: dict[str, Any] = {
        "checked_at": now_utc,
        "status": "FORWARD_ACTIVE_PARTIAL_CYCLE" if post_cutoff_dates else "READY_AWAITING_POST_2026_12_14_DATA",
        "forward_cutoff_date": FORWARD_CUTOFF,
        "latest_qlib_calendar_date": latest_cal.strftime("%Y-%m-%d"),
        "post_freeze_trading_days_available": len(post_cutoff_dates),
        "post_freeze_dates": [d.strftime("%Y-%m-%d") for d in post_cutoff_dates],
        "frozen_yaml_path": str(FROZEN_YAML_PATH),
        "frozen_yaml_sha256": frozen_yaml_sha,
        "training_manifest_path": str(TRAINING_MANIFEST_PATH),
        "training_manifest_sha256": train_manifest.get("manifest_sha256"),
        "live_serving_bundle_path": str(LIVE_BUNDLE_PATH),
        "live_serving_bundle_sha256": live_bundle_sha,
        "live_serving_model_modified": False,
        "spy_forward_benchmark": spy_fwd,
        "track1_frozen_baseline_versions": track1_versions,
        "track2_newly_frozen_round1_models": track2_models,
        "run_commands": {
            "sync_new_closed_bars": "D:\\DataMining\\.venv\\Scripts\\python.exe -m pit_data.sync_forward_bars",
            "train_models": "D:\\DataMining\\.venv\\Scripts\\python.exe -m factor_platform.phase4_models",
            "run_comparison_and_forward": "D:\\DataMining\\.venv-qlib\\Scripts\\python.exe -m qlib_engine.benchmarks.run_phase4_model_and_forward",
        },
    }
    _atomic_write_json(FORWARD_LEDGER_PATH, ledger)
    return ledger


def run_phase4_step2(resume: bool = True, forward_only: bool = False) -> dict[str, Any]:
    t_all = time.time()
    if not TRAINING_MANIFEST_PATH.exists():
        raise FileNotFoundError(
            f"Training manifest missing ({TRAINING_MANIFEST_PATH}). Run `python -m factor_platform.phase4_models` in `.venv` first."
        )
    train_manifest = json.loads(TRAINING_MANIFEST_PATH.read_text(encoding="utf-8"))
    strat_cfg = _load_frozen_strategy_cfg()

    uri_str = ensure_qlib_initialized()
    dummy_cfg = ExperimentConfig(universe=UNIVERSE_ID)
    uni_provider = _MemoizedUniverseProvider(_resolve_universe_provider(dummy_cfg, uri_str))
    cal = pd.DatetimeIndex(D.calendar(freq="day"))
    latest_cal_str = cal[-1].strftime("%Y-%m-%d")

    all_tickers = sorted(set(uni_provider.sector_map().keys()) | {"SPY"})
    log.info("Preloading Qlib price matrices for %d tickers (%s .. %s)...", len(all_tickers), DEV_START, latest_cal_str)
    matrices = _load_qlib_price_matrices(all_tickers, DEV_START, latest_cal_str)
    sid_to_code = _load_sid_to_code_map()

    signal_cache: dict[str, pd.DataFrame] = {}
    for arm_key, arm_meta in train_manifest["arms"].items():
        signal_cache[arm_key] = _load_arm_signal_panel(arm_meta, sid_to_code)
    log.info("Loaded %d Phase 4.2 model signal parquets.", len(signal_cache))

    # Build/refresh Forward Shadow Ledger first (fast, ~1s)
    forward_ledger = build_forward_shadow_ledger(
        train_manifest=train_manifest,
        signal_cache=signal_cache,
        strat_cfg=strat_cfg,
        matrices=matrices,
        uni_provider=uni_provider,
    )
    if forward_only:
        return {"forward_shadow": forward_ledger}

    # Load or init checkpoint for 8 arms x 5 offsets x (dev + retro) = 80 native Qlib backtests
    ckpt = (
        json.loads(CKPT_PATH.read_text(encoding="utf-8"))
        if (resume and CKPT_PATH.exists())
        else {"runs": {}, "updated_at": _now_iso()}
    )
    runs = ckpt["runs"]
    snapshot_id = train_manifest["training_protocol"].get("lakehouse_snapshot_id")

    for split_tag, s_dt, e_dt in (
        ("retro_2024_2026", RETRO_START, RETRO_END),
        ("dev_2022_2023", DEV_START, DEV_END),
    ):
        for mf in MODEL_ORDER:
            for fk in FEAT_ORDER:
                arm_key = f"{mf}__{fk}"
                arm_meta = train_manifest["arms"][arm_key]
                done_now = 0
                for off in OFFSETS:
                    key = f"{split_tag}|{arm_key}|o{off}"
                    if key in runs:
                        continue
                    runs[key] = _run_qlib_arm_offset(
                        arm_key=arm_key,
                        arm_meta=arm_meta,
                        offset=off,
                        strat_template=strat_cfg,
                        start_time=s_dt,
                        end_time=e_dt,
                        split_tag=split_tag,
                        snapshot_id=snapshot_id,
                        sig_panel=signal_cache[arm_key],
                        matrices=matrices,
                        uni_provider=uni_provider,
                        keep_nav=(split_tag == "retro_2024_2026" and off == 0),
                    )
                    done_now += 1
                if done_now > 0:
                    ckpt["updated_at"] = _now_iso()
                    _atomic_write_json(CKPT_PATH, ckpt)
                    log.info("[%s] %s all 5 offsets complete (cached=%d)", split_tag, arm_key, len(runs))

    def _build_split_report(split_tag: str) -> dict[str, Any]:
        arms_rep = {}
        for mf in MODEL_ORDER:
            for fk in FEAT_ORDER:
                arm_key = f"{mf}__{fk}"
                arms_rep[arm_key] = {
                    "arm_key": arm_key,
                    "model_family": mf,
                    "model_label": MODEL_LABELS[mf],
                    "feature_set": fk,
                    "feature_label": FEAT_LABELS[fk],
                    **_summarize_5_offsets(runs, split_tag, arm_key),
                }

        # Contrast A: Fixed factor set, change model (vs Ridge & vs Ensemble)
        model_contrasts = {}
        for fk in FEAT_ORDER:
            for lhs_m, rhs_m in (
                ("lgbm_reg", "ridge"),
                ("lgbm_ranker", "ridge"),
                ("ensemble", "ridge"),
                ("lgbm_ranker", "ensemble"),
                ("lgbm_reg", "ensemble"),
                ("lgbm_ranker", "lgbm_reg"),
            ):
                cid = f"{fk}__{lhs_m}_minus_{rhs_m}"
                model_contrasts[cid] = _paired_offset_contrast(
                    runs,
                    split_tag=split_tag,
                    lhs_arm=f"{lhs_m}__{fk}",
                    rhs_arm=f"{rhs_m}__{fk}",
                    label=f"[{FEAT_LABELS[fk]}] {MODEL_LABELS[lhs_m]} − {MODEL_LABELS[rhs_m]}",
                )

        # Contrast B: Fixed model, add DeepSeek Pareto factors (DeepSeek − Base32)
        factor_contrasts = {}
        for mf in MODEL_ORDER:
            cid = f"{mf}__deepseek_minus_base32"
            factor_contrasts[cid] = _paired_offset_contrast(
                runs,
                split_tag=split_tag,
                lhs_arm=f"{mf}__base32_deepseek_pareto",
                rhs_arm=f"{mf}__base32",
                label=f"[{MODEL_LABELS[mf]}] Base32+DeepSeek Pareto − Base32",
            )

        return {
            "arms": arms_rep,
            "paired_model_contrasts": model_contrasts,
            "paired_factor_contrasts": factor_contrasts,
        }

    # Collect offset-0 NAV curves for Research Lab visualization
    nav_curves = {}
    for mf in MODEL_ORDER:
        for fk in FEAT_ORDER:
            ak = f"{mf}__{fk}"
            rk = f"retro_2024_2026|{ak}|o0"
            if rk in runs and "nav_curve" in runs[rk]:
                nav_curves[ak] = runs[rk]["nav_curve"]

    report: dict[str, Any] = {
        "generated_at": _now_iso(),
        "total_runtime_s": round(time.time() - t_all, 2),
        "llm_budget_spent_cny": 0.0,
        "strategy_frozen": strat_cfg.model_dump(mode="json"),
        "training_protocol": train_manifest["training_protocol"],
        "dev_hyperparameter_tuning": train_manifest["dev_hyperparameter_tuning"],
        "frozen_factor_sets_summary": {
            "base32": {
                "n_factors": train_manifest["frozen_factor_sets"]["base32"]["n_factors"],
                "sha256": train_manifest["frozen_factor_sets"]["base32"]["sha256"],
            },
            "base32_deepseek_pareto": {
                "n_candidate_groups": train_manifest["frozen_factor_sets"]["base32_deepseek_pareto"]["n_candidate_groups"],
                "n_unique_deepseek_formulas": train_manifest["frozen_factor_sets"]["base32_deepseek_pareto"]["n_unique_deepseek_formulas"],
                "deepseek_model": train_manifest["frozen_factor_sets"]["base32_deepseek_pareto"]["deepseek_model"],
                "sha256": train_manifest["frozen_factor_sets"]["base32_deepseek_pareto"]["sha256"],
            },
        },
        "retrospective_2024_2026": _build_split_report("retro_2024_2026"),
        "dev_2022_2023": _build_split_report("dev_2022_2023"),
        "representative_nav_curves_o0": nav_curves,
        "forward_shadow": forward_ledger,
        "artifact_paths": {
            "training_manifest": str(TRAINING_MANIFEST_PATH),
            "model_comparison_report": str(REPORT_PATH),
            "forward_shadow_ledger": str(FORWARD_LEDGER_PATH),
            "forward_pretrade_dir": str(FORWARD_DIR),
            "frozen_strategy_yaml": str(FROZEN_YAML_PATH),
        },
    }
    _atomic_write_json(REPORT_PATH, report)
    log.info("Phase 4 Step 2 report saved to %s (%.1fs)", REPORT_PATH, report["total_runtime_s"])
    return report


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    parser = argparse.ArgumentParser(description="AlphaPulse Phase 4 Step 2: Model Comparison & Forward Shadow Ledger")
    parser.add_argument("--no-resume", action="store_true", help="Ignore checkpoint and recompute all 80 Qlib runs.")
    parser.add_argument("--forward-only", action="store_true", help="Only refresh the Forward Shadow Ledger.")
    args = parser.parse_args()

    rep = run_phase4_step2(resume=not args.no_resume, forward_only=args.forward_only)
    if args.forward_only:
        print(json.dumps(rep["forward_shadow"]["track1_frozen_baseline_versions"], indent=2, ensure_ascii=False))
        return

    print("\n=== RETROSPECTIVE 2024-2026: 8 ARMS (5-OFFSET MEDIAN & [MIN,MAX]) ===")
    for ak, a in rep["retrospective_2024_2026"]["arms"].items():
        s = a["offset_5_summary"]
        print(
            f"  {ak:36s} | NetCAGR={s['cagr']['median']*100:6.2f}% [{s['cagr']['min']*100:5.2f},{s['cagr']['max']*100:5.2f}]"
            f" | Sharpe={s['sharpe']['median']:.3f} [{s['sharpe']['min']:.3f},{s['sharpe']['max']:.3f}]"
            f" | MDD={s['max_drawdown']['median']*100:6.2f}% | TO={s['annualized_turnover']['median']*100:5.1f}%"
            f" | Cost={s['cost_drag_cagr']['median']*100:4.2f}%/yr"
        )
    print("\n=== CONTRAST B: FIXED MODEL, ADD DEEPSEEK PARETO ===")
    for cid, c in rep["retrospective_2024_2026"]["paired_factor_contrasts"].items():
        s = c["offset_5_summary"]
        print(
            f"  {c['label']:52s} | dNet={s['delta_cagr']['median']*100:+6.2f}pp [{s['delta_cagr']['min']*100:+5.2f},{s['delta_cagr']['max']*100:+5.2f}]"
            f" | dSharpe={s['delta_sharpe']['median']:+.3f} | Wins={c['win_counts']['offsets_sharpe_improved']}"
        )
    print("\n=== FORWARD SHADOW TRACK 1 (POST-2026-12-14) ===")
    for v in rep["forward_shadow"]["track1_frozen_baseline_versions"]:
        fs = v.get("forward_scoring") or {}
        print(
            f"  {v['version_id']:36s} | Days={fs.get('elapsed_trading_days')}/5 | Net={fs.get('accumulated_net_return',0)*100:+.2f}%"
            f" | Gross={fs.get('accumulated_gross_return',0)*100:+.2f}% | vsSPY={fs.get('excess_net_return_vs_spy',0)*100:+.2f}%"
            f" | Open/Unsettled={fs.get('unsettled_open_positions')} | Cash={fs.get('cash_weight',0)*100:.1f}%"
        )


if __name__ == "__main__":
    main()
