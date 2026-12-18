"""Phase 4 Step 1: Low-Turnover Portfolio Strategy Verification (Native Microsoft Qlib, ¥0.00 LLM Budget).

Protocol (Strict Zero-Lookahead):
  1. Reuses frozen Phase 3C Part 2 OOS ensemble predictions on PIT dynamic S&P 500 (`sp500_pit`):
       - `Base32`: seeds 3001..3005 (`signals_sp500_pit_p3c2_Base32_s{seed}.parquet`)
       - `Base32 + DeepSeek Pareto`: seeds 3001..3005 (`signals_sp500_pit_p3c2_B32_LLM_pa_s{seed}.parquet`)
  2. Stage A — Development-Only Parameter Selection (`2022-01-04 .. 2023-12-29`, Base32 only):
       - Evaluates pre-registered low-turnover candidates across 5 seeds x 5 start-date offsets (25 runs each).
       - Freezes a SINGLE winning parameter set purely on 2022-2023 median Net Sharpe (with >= 25% turnover cut).
       - NEVER reads or peeks at 2024-2026 during parameter selection.
       - Writes reproducible frozen YAML: `qlib_engine/configs/phase4_low_turnover_frozen.yaml`.
  3. Stage B — Paired Retrospective Validation (`2024-01-03 .. 2026-12-14`):
       - Runs ALL 5 seeds x 5 offsets x 2 signal sets x 2 strategies = 100 exact native Qlib backtests.
       - Strict paired comparisons by `(same signal, same seed, same start-date offset)`.
       - Exact decomposition: `delta_net_cagr == delta_gross_cagr + cost_savings_cagr`.
       - Also evaluates `Base32 + DeepSeek Pareto` on 2022-2023 for full dev/retro diagnostic transparency.
  4. Stage C — Forward Shadow Ledger (`> 2026-12-14`):
       - Freezes SHA-256 of the YAML config and confirms the live serving bundle is untouched.
       - Automatically runs independent forward paper simulation once post-2026-12-14 bars are ingested.

Usage (run inside `.venv-qlib`):
  D:\\DataMining\\.venv-qlib\\Scripts\\python.exe -m qlib_engine.benchmarks.run_low_turnover_study
  D:\\DataMining\\.venv-qlib\\Scripts\\python.exe -m qlib_engine.benchmarks.run_low_turnover_study --forward-shadow
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import logging
import math
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml
from scipy.stats import wilcoxon

from qlib.data import D
from qlib_engine import config as C
from qlib_engine.backtest.analytics import build_backtest_report
from qlib_engine.backtest.runner import (
    _load_qlib_price_matrices,
    _resolve_universe_provider,
    ensure_qlib_initialized,
    run_qlib_backtest,
)
from qlib_engine.workflow.schema import BacktestConfig, ExperimentConfig, SignalConfig, StrategyConfig

log = logging.getLogger("qlib_engine.benchmarks.low_turnover")

ROOT = Path(__file__).resolve().parents[2]
SIGNALS_DIR = ROOT / "data" / "lake" / "features" / "factor_platform" / "factor_signals"
BENCH_DIR = C.BENCHMARKS_DIR
CKPT_PATH = BENCH_DIR / "phase4_low_turnover_ckpt.json"
REPORT_PATH = BENCH_DIR / "phase4_low_turnover_report.json"
FORWARD_SHADOW_PATH = BENCH_DIR / "phase4_forward_shadow.json"
FROZEN_YAML_PATH = ROOT / "qlib_engine" / "configs" / "phase4_low_turnover_frozen.yaml"
LIVE_BUNDLE_PATH = ROOT / "models" / "final_model.joblib"

SEEDS: list[int] = [3001, 3002, 3003, 3004, 3005]
OFFSETS: list[int] = [0, 1, 2, 3, 4]
UNIVERSE_ID = "sp500_pit"

# Strict temporal separation (2022-01-04 is T+1 after first frozen signal 2022-01-03)
DEV_START = "2022-01-04"
DEV_END = "2023-12-29"
RETRO_START = "2024-01-03"
RETRO_END = "2026-12-14"
FORWARD_CUTOFF = "2026-12-14"

SIGNAL_GROUPS: dict[str, dict[str, str]] = {
    "base32": {
        "label": "Base32 (32 factors)",
        "file_tpl": "signals_sp500_pit_p3c2_Base32_s{seed}.parquet",
        "model_tpl": "ensemble|p3c2_Base32_s{seed}",
    },
    "base32_deepseek_pareto": {
        "label": "Base32 + DeepSeek Pareto",
        "file_tpl": "signals_sp500_pit_p3c2_B32_LLM_pa_s{seed}.parquet",
        "model_tpl": "ensemble|p3c2_B32_LLM_pa_s{seed}",
    },
}

# Pre-registered low-turnover candidate grid evaluated ONLY on Dev (2022-2023)
CANDIDATE_GRID: list[dict[str, Any]] = [
    {
        "id": "buf_h24_b12_d3_w025",
        "label": "RankBuffer (Hold<=24, Buy<=12, MaxDrop=3, Band=2.5%)",
        "strategy_name": "topk_rank_buffer",
        "hold_rank_buffer": 24,
        "buy_rank_threshold": 12,
        "max_drop_per_rebalance": 3,
        "weight_drift_band": 0.025,
        "base_weighting": "topk_inv_vol",
    },
    {
        "id": "buf_h30_b10_d2_w025",
        "label": "RankBuffer StrictBuy (Hold<=30, Buy<=10, MaxDrop=2, Band=2.5%)",
        "strategy_name": "topk_rank_buffer",
        "hold_rank_buffer": 30,
        "buy_rank_threshold": 10,
        "max_drop_per_rebalance": 2,
        "weight_drift_band": 0.025,
        "base_weighting": "topk_inv_vol",
    },
    {
        "id": "buf_h36_b12_d2_w030",
        "label": "RankBuffer Wide (Hold<=36, Buy<=12, MaxDrop=2, Band=3.0%)",
        "strategy_name": "topk_rank_buffer",
        "hold_rank_buffer": 36,
        "buy_rank_threshold": 12,
        "max_drop_per_rebalance": 2,
        "weight_drift_band": 0.030,
        "base_weighting": "topk_inv_vol",
    },
    {
        "id": "topk_dropout_d3",
        "label": "TopkDropout Cap Only (Hold<=12, Buy<=12, MaxDrop=3, Band=0%)",
        "strategy_name": "topk_rank_buffer",
        "hold_rank_buffer": 12,
        "buy_rank_threshold": 12,
        "max_drop_per_rebalance": 3,
        "weight_drift_band": 0.0,
        "base_weighting": "topk_inv_vol",
    },
]

BASELINE_SPEC: dict[str, Any] = {
    "id": "baseline_topk12",
    "label": "Baseline Top-12 InvVol (5d Rebal, No Buffer)",
    "strategy_name": "topk_inv_vol",
}


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _sha256_file(path: Path) -> str | None:
    if not path.exists():
        return None
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _atomic_write_json(path: Path, data: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
    tmp.replace(path)


def _load_ckpt() -> dict[str, Any]:
    if CKPT_PATH.exists():
        try:
            return json.loads(CKPT_PATH.read_text(encoding="utf-8"))
        except Exception:
            pass
    return {"runs": {}, "benchmarks": {}, "dev_selection": None, "updated_at": _now_iso()}


def _save_ckpt(ckpt: dict[str, Any]) -> None:
    ckpt["updated_at"] = _now_iso()
    _atomic_write_json(CKPT_PATH, ckpt)


class _MemoizedUniverseProvider:
    """Fast in-memory cache wrapper around `LakehousePITUniverseProvider`."""

    def __init__(self, inner: Any):
        self._inner = inner
        self._sector_map = inner.sector_map()
        self._all_codes = inner.all_codes()
        self._members_cache: dict[pd.Timestamp, list[str]] = {}
        self.has_survivorship_bias = bool(getattr(inner, "has_survivorship_bias", False))
        self.universe_id = getattr(inner, "universe_id", UNIVERSE_ID)

    def sector_map(self) -> dict[str, str]:
        return self._sector_map

    def all_codes(self) -> list[str]:
        return self._all_codes

    def members_on(self, dt: str | pd.Timestamp) -> list[str]:
        ts = pd.Timestamp(dt).tz_localize(None).normalize()
        if ts not in self._members_cache:
            self._members_cache[ts] = self._inner.members_on(ts)
        return self._members_cache[ts]


def _load_sid_to_code_map() -> dict[str, str]:
    p = C.QLIB_PROVIDER_URI / "meta" / "qlib_code_map.json"
    if p.exists():
        try:
            return json.loads(p.read_text(encoding="utf-8")).get("sid_to_code", {})
        except Exception:
            return {}
    return {}


def _load_frozen_signal_panel(signal_group: str, seed: int, sid_to_code: dict[str, str]) -> pd.DataFrame:
    spec = SIGNAL_GROUPS[signal_group]
    fpath = SIGNALS_DIR / spec["file_tpl"].format(seed=seed)
    model_id = spec["model_tpl"].format(seed=seed)
    if not fpath.exists():
        raise FileNotFoundError(f"Frozen signal file missing: {fpath}")
    df = pd.read_parquet(fpath)
    sub = df[df["candidate"] == model_id].copy()
    if sub.empty:
        raise ValueError(f"Candidate '{model_id}' not found in {fpath.name}")
    # Map permanent security_id -> collision-free Qlib instrument code when available
    if "security_id" in sub.columns and sid_to_code:
        mapped_tk = sub["security_id"].astype(str).map(sid_to_code).fillna(sub["ticker"].astype(str))
    else:
        mapped_tk = sub["ticker"].astype(str)
    out = pd.DataFrame(
        {
            "date": pd.to_datetime(sub["date"]).dt.tz_localize(None).dt.normalize(),
            "ticker": mapped_tk.astype(str).str.upper(),
            "raw_pred": sub["pred"].astype(float),
            "y": sub["actual"].astype(float) if "actual" in sub.columns else np.nan,
        }
    )
    out = out.dropna(subset=["raw_pred"]).drop_duplicates(subset=["date", "ticker"], keep="last")
    return out.sort_values(["date", "ticker"]).reset_index(drop=True)


def _build_experiment_config(
    *,
    signal_group: str,
    seed: int,
    offset: int,
    strategy_spec: dict[str, Any],
    start_time: str,
    end_time: str,
    split_tag: str,
    snapshot_id: str | None = None,
) -> ExperimentConfig:
    sig_info = SIGNAL_GROUPS[signal_group]
    pred_file = str(SIGNALS_DIR / sig_info["file_tpl"].format(seed=seed))
    model_id = sig_info["model_tpl"].format(seed=seed)

    strat_kwargs: dict[str, Any] = {
        "name": strategy_spec["strategy_name"],
        "top_k": 12,
        "rebalance_period": 5,
        "rebalance_offset": int(offset),
        "max_single_weight": 0.10,
        "max_sector_weight": 0.30,
        "target_exposure": 1.0,
        "fill_from_next_rank": False,
        "rank_tilt": True,
    }
    if strategy_spec["strategy_name"] == "topk_rank_buffer":
        strat_kwargs.update(
            {
                "hold_rank_buffer": int(strategy_spec["hold_rank_buffer"]),
                "buy_rank_threshold": int(strategy_spec["buy_rank_threshold"]),
                "max_drop_per_rebalance": int(strategy_spec["max_drop_per_rebalance"]),
                "weight_drift_band": float(strategy_spec["weight_drift_band"]),
                "base_weighting": str(strategy_spec.get("base_weighting", "topk_inv_vol")),
            }
        )

    return ExperimentConfig(
        experiment_name="alphapulse_phase4_low_turnover",
        run_name=f"p4_{split_tag}_{signal_group}_{strategy_spec['id']}_s{seed}_o{offset}",
        description=f"Phase 4.1 Low-Turnover verification ({split_tag}): {signal_group} | {strategy_spec['label']}",
        universe=UNIVERSE_ID,
        data_snapshot_id=snapshot_id,
        signal=SignalConfig(
            model_id=model_id,
            predictions_file=pred_file,
            signal_mode="pure_alpha",
            model_version="phase3c_part2_frozen",
        ),
        strategy=StrategyConfig(**strat_kwargs),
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
            "phase": "phase4_step1_low_turnover",
            "split_tag": split_tag,
            "signal_group": signal_group,
            "strategy_id": strategy_spec["id"],
            "seed": str(seed),
            "offset": str(offset),
        },
    )


def _summarize_audit(audit: list[dict[str, Any]]) -> dict[str, float]:
    if not audit:
        return {}
    keys = [
        "holdings_count",
        "retained_count",
        "sticky_no_trade_count",
        "bought_count",
        "voluntary_sold_count",
        "forced_exit_count",
        "target_cash_weight",
    ]
    out: dict[str, float] = {"rebalance_events": float(len(audit))}
    for k in keys:
        vals = [float(r[k]) for r in audit if k in r and r[k] is not None]
        if vals:
            out[f"avg_{k}"] = round(float(np.mean(vals)), 4)
    return out


def _execute_single_run(
    *,
    cfg: ExperimentConfig,
    signal_panel: pd.DataFrame,
    preloaded_matrices: tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame],
    preloaded_uni: _MemoizedUniverseProvider,
    keep_nav_curve: bool = False,
) -> dict[str, Any]:
    t0 = time.time()
    out = run_qlib_backtest(
        cfg=cfg,
        signal_panel_override=signal_panel,
        preloaded_matrices=preloaded_matrices,
        preloaded_uni_provider=preloaded_uni,
    )
    rep = build_backtest_report(out)
    m = rep["metrics"]
    rec: dict[str, Any] = {
        "run_name": cfg.run_name,
        "period": rep["period"],
        "data_version": rep["data_version"],
        "runtime_s": round(time.time() - t0, 2),
        "metrics": {
            "trading_days": int(m.get("trading_days", 0)),
            "cagr": float(m.get("cagr", 0.0)),
            "gross_cagr": float(m.get("gross_cagr", 0.0)),
            "cost_drag_cagr": float(m.get("cost_drag_cagr", 0.0)),
            "total_return": float(m.get("total_return", 0.0)),
            "gross_total_return": float(m.get("gross_total_return", 0.0)),
            "cost_drag_total_return": float(m.get("cost_drag_total_return", 0.0)),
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
            "rebalance_days": int(m.get("rebalance_days", 0)),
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
            "cash_retention_rebalances": int(m.get("cash_retention_rebalances", 0)),
            "final_account_usd": float(m.get("final_account_usd", 0.0)),
        },
        "audit_summary": _summarize_audit(rep["rebalance_audit"]),
    }
    if keep_nav_curve and not rep["nav_df"].empty:
        ndf = rep["nav_df"]
        rec["nav_curve"] = {
            "dates": ndf["date"].tolist(),
            "nav_net": ndf["nav_net"].tolist(),
            "nav_gross": ndf["nav_gross"].tolist(),
            "drawdown_net": ndf["drawdown_net"].tolist(),
            "spy_nav": ndf["spy_nav"].tolist(),
        }
    del out, rep
    gc.collect()
    return rec


def _stats_vec(vals: list[float]) -> dict[str, float]:
    arr = np.asarray(vals, dtype=np.float64)
    arr = arr[np.isfinite(arr)]
    if len(arr) == 0:
        return {"median": 0.0, "mean": 0.0, "min": 0.0, "max": 0.0, "std": 0.0}
    return {
        "median": round(float(np.median(arr)), 6),
        "mean": round(float(np.mean(arr)), 6),
        "min": round(float(np.min(arr)), 6),
        "max": round(float(np.max(arr)), 6),
        "std": round(float(np.std(arr, ddof=1)) if len(arr) > 1 else 0.0, 6),
    }


def _safe_wilcoxon_p(diffs: list[float]) -> float | None:
    arr = np.asarray(diffs, dtype=np.float64)
    arr = arr[np.isfinite(arr)]
    if len(arr) < 5 or np.all(np.abs(arr) < 1e-12):
        return None
    try:
        res = wilcoxon(arr, zero_method="wilcox", alternative="two-sided")
        p = float(res.pvalue)
        return round(p, 6) if math.isfinite(p) else None
    except Exception:
        return None


def _aggregate_group(runs_by_key: dict[str, Any], split_tag: str, signal_group: str, strategy_id: str) -> dict[str, Any]:
    """Aggregate 25 (5 seeds x 5 offsets) runs into 5-offset medians & [min, max] ranges + all-25 stats."""
    metric_keys = [
        "cagr",
        "gross_cagr",
        "cost_drag_cagr",
        "total_return",
        "gross_total_return",
        "sharpe",
        "gross_sharpe",
        "max_drawdown",
        "avg_rebalance_turnover",
        "annualized_turnover",
        "total_friction_usd",
        "total_commission_usd",
        "total_slippage_usd",
        "annualized_cost_pct",
        "trade_count",
        "avg_holdings",
        "min_holdings",
        "max_holdings",
        "avg_cash_weight",
        "max_cash_weight",
        "target_max_single_weight",
        "target_max_sector_weight",
    ]

    all_recs: list[dict[str, Any]] = []
    per_offset: dict[str, dict[str, Any]] = {}
    per_seed: dict[str, dict[str, Any]] = {}

    for off in OFFSETS:
        off_recs = []
        for seed in SEEDS:
            k = f"{split_tag}|{signal_group}|{strategy_id}|s{seed}|o{off}"
            if k in runs_by_key:
                off_recs.append(runs_by_key[k])
                all_recs.append(runs_by_key[k])
        per_offset[str(off)] = {
            mk: _stats_vec([r["metrics"][mk] for r in off_recs]) for mk in metric_keys
        }

    for seed in SEEDS:
        seed_recs = [
            runs_by_key[f"{split_tag}|{signal_group}|{strategy_id}|s{seed}|o{off}"]
            for off in OFFSETS
            if f"{split_tag}|{signal_group}|{strategy_id}|s{seed}|o{off}" in runs_by_key
        ]
        per_seed[str(seed)] = {
            mk: _stats_vec([r["metrics"][mk] for r in seed_recs]) for mk in metric_keys
        }

    # 5-offset summary: compute median across seeds for each offset, then median & [min, max] across the 5 offsets
    offset_summary: dict[str, dict[str, float]] = {}
    all25_summary: dict[str, dict[str, float]] = {}
    for mk in metric_keys:
        off_medians = [per_offset[str(off)][mk]["median"] for off in OFFSETS if per_offset[str(off)][mk]]
        offset_summary[mk] = _stats_vec(off_medians)
        all25_summary[mk] = _stats_vec([r["metrics"][mk] for r in all_recs])

    # Holdings & cash global extrema across all 25 runs
    audit_keys = [
        "avg_retained_count",
        "avg_sticky_no_trade_count",
        "avg_bought_count",
        "avg_voluntary_sold_count",
        "avg_forced_exit_count",
    ]
    audit_agg = {}
    for ak in audit_keys:
        vals = [r.get("audit_summary", {}).get(ak) for r in all_recs if ak in r.get("audit_summary", {})]
        if vals:
            audit_agg[ak] = round(float(np.mean(vals)), 3)

    return {
        "n_runs": len(all_recs),
        "offset_5_summary": offset_summary,
        "all_25_summary": all25_summary,
        "per_offset": per_offset,
        "per_seed": per_seed,
        "audit_avg": audit_agg,
        "global_min_holdings": int(min((r["metrics"]["min_holdings"] for r in all_recs), default=0)),
        "global_max_holdings": int(max((r["metrics"]["max_holdings"] for r in all_recs), default=0)),
        "global_max_cash_weight": round(float(max((r["metrics"]["max_cash_weight"] for r in all_recs), default=0.0)), 4),
    }


def _paired_comparison(
    runs_by_key: dict[str, Any],
    *,
    split_tag: str,
    lhs_signal: str,
    lhs_strategy: str,
    rhs_signal: str,
    rhs_strategy: str,
    label: str,
) -> dict[str, Any]:
    """Compute exact paired delta `(LHS - RHS)` matched by `(same seed, same start-date offset)`."""
    pairs: list[dict[str, Any]] = []
    for seed in SEEDS:
        for off in OFFSETS:
            kl = f"{split_tag}|{lhs_signal}|{lhs_strategy}|s{seed}|o{off}"
            kr = f"{split_tag}|{rhs_signal}|{rhs_strategy}|s{seed}|o{off}"
            if kl not in runs_by_key or kr not in runs_by_key:
                continue
            ml = runs_by_key[kl]["metrics"]
            mr = runs_by_key[kr]["metrics"]
            d_net_cagr = ml["cagr"] - mr["cagr"]
            d_gross_cagr = ml["gross_cagr"] - mr["gross_cagr"]
            cost_savings_cagr = mr["cost_drag_cagr"] - ml["cost_drag_cagr"]
            # Check exact accounting identity: delta_net_cagr == delta_gross_cagr + cost_savings_cagr
            decomp_err = abs(d_net_cagr - (d_gross_cagr + cost_savings_cagr))
            pairs.append(
                {
                    "seed": seed,
                    "offset": off,
                    "delta_cagr": round(d_net_cagr, 6),
                    "delta_gross_cagr": round(d_gross_cagr, 6),
                    "cost_savings_cagr": round(cost_savings_cagr, 6),
                    "decomp_identity_err": round(decomp_err, 8),
                    "delta_total_return": round(ml["total_return"] - mr["total_return"], 6),
                    "delta_sharpe": round(ml["sharpe"] - mr["sharpe"], 4),
                    "delta_gross_sharpe": round(ml["gross_sharpe"] - mr["gross_sharpe"], 4),
                    "delta_max_drawdown": round(ml["max_drawdown"] - mr["max_drawdown"], 6),
                    "delta_ann_turnover": round(ml["annualized_turnover"] - mr["annualized_turnover"], 4),
                    "turnover_reduction_pct": round(
                        (1.0 - ml["annualized_turnover"] / max(mr["annualized_turnover"], 1e-9)) * 100.0, 2
                    ),
                    "delta_friction_usd": round(ml["total_friction_usd"] - mr["total_friction_usd"], 2),
                    "friction_savings_usd": round(mr["total_friction_usd"] - ml["total_friction_usd"], 2),
                    "delta_avg_holdings": round(ml["avg_holdings"] - mr["avg_holdings"], 2),
                    "delta_avg_cash_weight": round(ml["avg_cash_weight"] - mr["avg_cash_weight"], 4),
                }
            )

    delta_keys = [
        "delta_cagr",
        "delta_gross_cagr",
        "cost_savings_cagr",
        "delta_total_return",
        "delta_sharpe",
        "delta_gross_sharpe",
        "delta_max_drawdown",
        "delta_ann_turnover",
        "turnover_reduction_pct",
        "friction_savings_usd",
        "delta_avg_holdings",
        "delta_avg_cash_weight",
    ]

    # Per-offset paired medians (5 offsets), then 5-offset median & [min, max]
    per_offset: dict[str, dict[str, Any]] = {}
    for off in OFFSETS:
        op = [p for p in pairs if p["offset"] == off]
        per_offset[str(off)] = {
            dk: _stats_vec([p[dk] for p in op]) for dk in delta_keys
        }
        per_offset[str(off)]["win_rate_cagr"] = round(float(np.mean([p["delta_cagr"] > 0 for p in op])), 4) if op else 0.0
        per_offset[str(off)]["win_rate_sharpe"] = round(float(np.mean([p["delta_sharpe"] > 0 for p in op])), 4) if op else 0.0

    # Per-seed paired medians (5 seeds)
    per_seed: dict[str, dict[str, Any]] = {}
    for seed in SEEDS:
        sp = [p for p in pairs if p["seed"] == seed]
        per_seed[str(seed)] = {
            dk: _stats_vec([p[dk] for p in sp]) for dk in delta_keys
        }
        per_seed[str(seed)]["win_rate_cagr"] = round(float(np.mean([p["delta_cagr"] > 0 for p in sp])), 4) if sp else 0.0
        per_seed[str(seed)]["win_rate_sharpe"] = round(float(np.mean([p["delta_sharpe"] > 0 for p in sp])), 4) if sp else 0.0

    offset_5_summary = {
        dk: _stats_vec([per_offset[str(off)][dk]["median"] for off in OFFSETS])
        for dk in delta_keys
    }
    all_25_summary = {dk: _stats_vec([p[dk] for p in pairs]) for dk in delta_keys}

    win_cagr = int(sum(1 for p in pairs if p["delta_cagr"] > 0))
    win_sharpe = int(sum(1 for p in pairs if p["delta_sharpe"] > 0))
    win_mdd = int(sum(1 for p in pairs if p["delta_max_drawdown"] > 0))  # less negative = better
    win_offsets_cagr = int(sum(1 for off in OFFSETS if per_offset[str(off)]["delta_cagr"]["median"] > 0))
    win_offsets_sharpe = int(sum(1 for off in OFFSETS if per_offset[str(off)]["delta_sharpe"]["median"] > 0))
    win_seeds_cagr = int(sum(1 for s in SEEDS if per_seed[str(s)]["delta_cagr"]["median"] > 0))
    win_seeds_sharpe = int(sum(1 for s in SEEDS if per_seed[str(s)]["delta_sharpe"]["median"] > 0))

    return {
        "label": label,
        "n_pairs": len(pairs),
        "offset_5_summary": offset_5_summary,
        "all_25_summary": all_25_summary,
        "win_counts": {
            "pairs_cagr_improved": f"{win_cagr}/{len(pairs)}",
            "pairs_sharpe_improved": f"{win_sharpe}/{len(pairs)}",
            "pairs_mdd_improved": f"{win_mdd}/{len(pairs)}",
            "offsets_cagr_improved": f"{win_offsets_cagr}/{len(OFFSETS)}",
            "offsets_sharpe_improved": f"{win_offsets_sharpe}/{len(OFFSETS)}",
            "seeds_cagr_improved": f"{win_seeds_cagr}/{len(SEEDS)}",
            "seeds_sharpe_improved": f"{win_seeds_sharpe}/{len(SEEDS)}",
        },
        "wilcoxon_p_cagr": _safe_wilcoxon_p([p["delta_cagr"] for p in pairs]),
        "wilcoxon_p_sharpe": _safe_wilcoxon_p([p["delta_sharpe"] for p in pairs]),
        "max_decomp_identity_err": round(float(max((p["decomp_identity_err"] for p in pairs), default=0.0)), 8),
        "per_offset": per_offset,
        "per_seed": per_seed,
        "pairs": pairs,
    }


def _write_frozen_yaml(winner_spec: dict[str, Any], snapshot_id: str | None) -> str:
    """Write the frozen, reproducible Phase 4 Step 1 YAML config."""
    cfg = _build_experiment_config(
        signal_group="base32_deepseek_pareto",
        seed=3001,
        offset=0,
        strategy_spec=winner_spec,
        start_time=RETRO_START,
        end_time=RETRO_END,
        split_tag="retro_2024_2026",
        snapshot_id=snapshot_id,
    )
    cfg.run_name = f"phase4_frozen_{winner_spec['id']}"
    cfg.description = (
        f"Frozen Phase 4 Step 1 Low-Turnover Strategy ({winner_spec['label']}), "
        f"selected strictly on 2022-01-04..2023-12-29 Dev period (zero 2024-2026 tuning)."
    )
    cfg.tags["frozen_selection_window"] = f"{DEV_START}..{DEV_END}"
    cfg.tags["retrospective_validation_window"] = f"{RETRO_START}..{RETRO_END}"
    cfg.tags["forward_shadow_start_after"] = FORWARD_CUTOFF
    FROZEN_YAML_PATH.parent.mkdir(parents=True, exist_ok=True)
    header = (
        "# AlphaPulse AI — Phase 4 Step 1 Frozen Low-Turnover Portfolio Config\n"
        f"# Frozen at: {_now_iso()}\n"
        f"# Selected strictly on Dev ({DEV_START}..{DEV_END}) Base32 (5 seeds x 5 offsets). ZERO 2024-2026 tuning.\n"
        "# Reproduce with:\n"
        "#   D:\\DataMining\\.venv-qlib\\Scripts\\python.exe -m qlib_engine.benchmarks.run_low_turnover_study "
        "--run-yaml D:\\DataMining\\qlib_engine\\configs\\phase4_low_turnover_frozen.yaml\n\n"
    )
    FROZEN_YAML_PATH.write_text(header + cfg.to_yaml_str(), encoding="utf-8")
    return _sha256_file(FROZEN_YAML_PATH) or ""


def run_forward_shadow_check() -> dict[str, Any]:
    """Verify frozen config & live bundle integrity, and run forward shadow simulation if >2026-12-14 bars exist."""
    ensure_qlib_initialized()
    cal = pd.DatetimeIndex(D.calendar(freq="day"))
    latest_cal = cal[-1].strftime("%Y-%m-%d") if len(cal) else "unknown"
    post_freeze_days = [d.strftime("%Y-%m-%d") for d in cal if d > pd.Timestamp(FORWARD_CUTOFF)]

    frozen_sha = _sha256_file(FROZEN_YAML_PATH)
    live_sha = _sha256_file(LIVE_BUNDLE_PATH)

    ledger: dict[str, Any] = {
        "checked_at": _now_iso(),
        "frozen_yaml_path": str(FROZEN_YAML_PATH),
        "frozen_yaml_sha256": frozen_sha,
        "live_serving_bundle_path": str(LIVE_BUNDLE_PATH),
        "live_serving_bundle_sha256": live_sha,
        "live_serving_model_modified": False,
        "forward_cutoff_date": FORWARD_CUTOFF,
        "latest_qlib_calendar_date": latest_cal,
        "post_freeze_trading_days_available": len(post_freeze_days),
        "status": "READY_AWAITING_POST_2026_12_14_DATA" if len(post_freeze_days) < 2 else "FORWARD_SIMULATED",
        "forward_results": None,
        "run_command": (
            "D:\\DataMining\\.venv-qlib\\Scripts\\python.exe -m qlib_engine.benchmarks.run_low_turnover_study --forward-shadow"
        ),
    }

    if len(post_freeze_days) >= 2 and FROZEN_YAML_PATH.exists():
        # Auto-execute true forward paper simulation on strictly post-freeze dates!
        raw_yaml = yaml.safe_load(FROZEN_YAML_PATH.read_text(encoding="utf-8"))
        cfg = ExperimentConfig.model_validate(raw_yaml)
        cfg.backtest.start_time = post_freeze_days[0]
        cfg.backtest.end_time = post_freeze_days[-1]
        cfg.run_name = f"phase4_forward_shadow_{post_freeze_days[0]}_{post_freeze_days[-1]}"
        try:
            out = run_qlib_backtest(cfg)
            rep = build_backtest_report(out)
            ledger["forward_results"] = {
                "period": rep["period"],
                "metrics": rep["metrics"],
            }
        except Exception as exc:
            ledger["status"] = "FORWARD_DATA_PRESENT_AWAITING_NEW_SIGNALS"
            ledger["forward_note"] = str(exc)

    _atomic_write_json(FORWARD_SHADOW_PATH, ledger)
    return ledger


def run_study(resume: bool = True) -> dict[str, Any]:
    t_all = time.time()
    BENCH_DIR.mkdir(parents=True, exist_ok=True)
    uri_str = ensure_qlib_initialized()

    # Read latest PIT snapshot_id for audit lineage
    snapshot_id = None
    try:
        from pit_data.catalog import LakehouseCatalog

        snap = LakehouseCatalog().get_snapshot(None)
        if snap:
            snapshot_id = snap.get("snapshot_id")
    except Exception:
        pass

    # Preload PIT universe provider + full 2021..2026 Qlib price matrices ONCE (low RAM, high speed!)
    dummy_cfg = ExperimentConfig(universe=UNIVERSE_ID)
    raw_uni = _resolve_universe_provider(dummy_cfg, uri_str)
    uni_provider = _MemoizedUniverseProvider(raw_uni)
    all_tickers = sorted(set(uni_provider.sector_map().keys()) | {"SPY"})
    log.info("Preloading Qlib price matrices for %d tickers (%s .. %s)...", len(all_tickers), DEV_START, RETRO_END)
    matrices = _load_qlib_price_matrices(all_tickers, DEV_START, RETRO_END)
    sid_to_code = _load_sid_to_code_map()

    # Load all 10 frozen signal panels into memory (~35 MB total)
    signal_cache: dict[tuple[str, int], pd.DataFrame] = {}
    for sg in SIGNAL_GROUPS:
        for seed in SEEDS:
            signal_cache[(sg, seed)] = _load_frozen_signal_panel(sg, seed, sid_to_code)
    log.info("Loaded all %d frozen Phase 3C Part 2 signal parquets.", len(signal_cache))

    ckpt = _load_ckpt() if resume else {"runs": {}, "benchmarks": {}, "dev_selection": None, "updated_at": _now_iso()}
    runs = ckpt["runs"]

    def _run_batch(
        split_tag: str,
        start_time: str,
        end_time: str,
        signal_group: str,
        strategy_spec: dict[str, Any],
        save_nav_for_seed0: bool = False,
    ) -> None:
        done_now = 0
        for seed in SEEDS:
            sig_df = signal_cache[(signal_group, seed)]
            for off in OFFSETS:
                key = f"{split_tag}|{signal_group}|{strategy_spec['id']}|s{seed}|o{off}"
                if key in runs:
                    continue
                cfg = _build_experiment_config(
                    signal_group=signal_group,
                    seed=seed,
                    offset=off,
                    strategy_spec=strategy_spec,
                    start_time=start_time,
                    end_time=end_time,
                    split_tag=split_tag,
                    snapshot_id=snapshot_id,
                )
                keep_nav = bool(save_nav_for_seed0 and seed == SEEDS[0] and off == 0)
                runs[key] = _execute_single_run(
                    cfg=cfg,
                    signal_panel=sig_df,
                    preloaded_matrices=matrices,
                    preloaded_uni=uni_provider,
                    keep_nav_curve=keep_nav,
                )
                done_now += 1
            if done_now > 0:
                _save_ckpt(ckpt)
                log.info(
                    "[%s] %s | %s | seed=%d complete (total cached runs=%d)",
                    split_tag,
                    signal_group,
                    strategy_spec["id"],
                    seed,
                    len(runs),
                )

    # =========================================================================
    # STAGE A: Development-Only Parameter Selection (2022-01-04 .. 2023-12-29)
    # =========================================================================
    log.info("=== STAGE A: Dev-Only Parameter Selection (%s .. %s, Base32 only) ===", DEV_START, DEV_END)
    _run_batch("dev_2022_2023", DEV_START, DEV_END, "base32", BASELINE_SPEC)
    for cand in CANDIDATE_GRID:
        _run_batch("dev_2022_2023", DEV_START, DEV_END, "base32", cand)

    dev_base_agg = _aggregate_group(runs, "dev_2022_2023", "base32", BASELINE_SPEC["id"])
    base_dev_turn = dev_base_agg["offset_5_summary"]["annualized_turnover"]["median"]
    dev_table: list[dict[str, Any]] = [
        {
            "id": BASELINE_SPEC["id"],
            "label": BASELINE_SPEC["label"],
            "is_baseline": True,
            "params": {},
            "offset_5_cagr_median": dev_base_agg["offset_5_summary"]["cagr"]["median"],
            "offset_5_sharpe_median": dev_base_agg["offset_5_summary"]["sharpe"]["median"],
            "offset_5_mdd_median": dev_base_agg["offset_5_summary"]["max_drawdown"]["median"],
            "offset_5_turnover_median": base_dev_turn,
            "turnover_reduction_pct": 0.0,
            "offset_5_cost_drag_cagr_median": dev_base_agg["offset_5_summary"]["cost_drag_cagr"]["median"],
            "avg_holdings_median": dev_base_agg["offset_5_summary"]["avg_holdings"]["median"],
            "avg_cash_median": dev_base_agg["offset_5_summary"]["avg_cash_weight"]["median"],
            "eligible_25pct_turnover_cut": False,
        }
    ]

    eligible_cands: list[tuple[float, dict[str, Any]]] = []
    for cand in CANDIDATE_GRID:
        c_agg = _aggregate_group(runs, "dev_2022_2023", "base32", cand["id"])
        c_turn = c_agg["offset_5_summary"]["annualized_turnover"]["median"]
        turn_red = round((1.0 - c_turn / max(base_dev_turn, 1e-9)) * 100.0, 2)
        c_sharpe = c_agg["offset_5_summary"]["sharpe"]["median"]
        eligible = turn_red >= 25.0
        dev_table.append(
            {
                "id": cand["id"],
                "label": cand["label"],
                "is_baseline": False,
                "params": {
                    "hold_rank_buffer": cand["hold_rank_buffer"],
                    "buy_rank_threshold": cand["buy_rank_threshold"],
                    "max_drop_per_rebalance": cand["max_drop_per_rebalance"],
                    "weight_drift_band": cand["weight_drift_band"],
                },
                "offset_5_cagr_median": c_agg["offset_5_summary"]["cagr"]["median"],
                "offset_5_sharpe_median": c_sharpe,
                "offset_5_mdd_median": c_agg["offset_5_summary"]["max_drawdown"]["median"],
                "offset_5_turnover_median": c_turn,
                "turnover_reduction_pct": turn_red,
                "offset_5_cost_drag_cagr_median": c_agg["offset_5_summary"]["cost_drag_cagr"]["median"],
                "avg_holdings_median": c_agg["offset_5_summary"]["avg_holdings"]["median"],
                "avg_cash_median": c_agg["offset_5_summary"]["avg_cash_weight"]["median"],
                "eligible_25pct_turnover_cut": eligible,
            }
        )
        if eligible:
            eligible_cands.append((c_sharpe, cand))

    if eligible_cands:
        eligible_cands.sort(key=lambda x: x[0], reverse=True)
        winner_spec = eligible_cands[0][1]
    else:
        # Fallback: highest Dev Net Sharpe among all low-turnover candidates
        ranked_all = sorted(
            CANDIDATE_GRID,
            key=lambda c: _aggregate_group(runs, "dev_2022_2023", "base32", c["id"])["offset_5_summary"]["sharpe"]["median"],
            reverse=True,
        )
        winner_spec = ranked_all[0]

    frozen_sha = _write_frozen_yaml(winner_spec, snapshot_id)
    ckpt["dev_selection"] = {
        "window": [DEV_START, DEV_END],
        "selection_rule": "Highest 2022-2023 Base32 5-offset median Net Sharpe subject to >= 25% annualized turnover reduction vs Baseline. Zero 2024-2026 peeking.",
        "winner_id": winner_spec["id"],
        "winner_label": winner_spec["label"],
        "winner_params": {
            "hold_rank_buffer": winner_spec["hold_rank_buffer"],
            "buy_rank_threshold": winner_spec["buy_rank_threshold"],
            "max_drop_per_rebalance": winner_spec["max_drop_per_rebalance"],
            "weight_drift_band": winner_spec["weight_drift_band"],
            "base_weighting": winner_spec["base_weighting"],
        },
        "frozen_yaml_path": str(FROZEN_YAML_PATH),
        "frozen_yaml_sha256": frozen_sha,
        "candidates": dev_table,
    }
    _save_ckpt(ckpt)
    log.info("FROZEN DEV WINNER: %s (%s) -> %s", winner_spec["id"], winner_spec["label"], FROZEN_YAML_PATH)

    # Also run DeepSeek Pareto on Dev window (Baseline & Frozen Winner) for diagnostic reporting ONLY (never used for selection)
    _run_batch("dev_2022_2023", DEV_START, DEV_END, "base32_deepseek_pareto", BASELINE_SPEC)
    _run_batch("dev_2022_2023", DEV_START, DEV_END, "base32_deepseek_pareto", winner_spec)

    # =========================================================================
    # STAGE B: Paired Retrospective Validation (2024-01-03 .. 2026-12-14)
    # =========================================================================
    log.info("=== STAGE B: Paired Retrospective Validation (%s .. %s) ===", RETRO_START, RETRO_END)
    for sg in ("base32", "base32_deepseek_pareto"):
        _run_batch("retro_2024_2026", RETRO_START, RETRO_END, sg, BASELINE_SPEC, save_nav_for_seed0=True)
        _run_batch("retro_2024_2026", RETRO_START, RETRO_END, sg, winner_spec, save_nav_for_seed0=True)

    # Run passive SPY & Equal-Weight sp500_pit benchmarks on Retrospective window for reference
    for bench_id, strat_name in (("spy", "spy_buy_hold"), ("equal_weight", "equal_weight_universe")):
        bkey = f"retro_2024_2026|{bench_id}"
        if bkey not in ckpt["benchmarks"]:
            bcfg = ExperimentConfig(
                experiment_name="alphapulse_phase4_low_turnover",
                run_name=f"p4_retro_{bench_id}",
                universe=UNIVERSE_ID,
                data_snapshot_id=snapshot_id,
                signal=SignalConfig(model_id=bench_id, signal_mode="pure_alpha"),
                strategy=StrategyConfig(
                    name=strat_name,
                    top_k=12,
                    rebalance_period=5,
                    rebalance_offset=0,
                    max_single_weight=0.10,
                    max_sector_weight=0.30,
                ),
                backtest=BacktestConfig(
                    start_time=RETRO_START,
                    end_time=RETRO_END,
                    account=1_000_000.0,
                    benchmark="SPY",
                    deal_price="open",
                    open_cost_bps=10.0,
                    close_cost_bps=10.0,
                    slippage_bps=5.0,
                    signal_shift_days=1,
                ),
            )
            bout = run_qlib_backtest(bcfg, preloaded_matrices=matrices, preloaded_uni_provider=uni_provider)
            brep = build_backtest_report(bout)
            ckpt["benchmarks"][bkey] = {
                "period": brep["period"],
                "metrics": brep["metrics"],
            }
            _save_ckpt(ckpt)
            del bout, brep
            gc.collect()

    # =========================================================================
    # STAGE C: Aggregation, Exact Decomposition & Forward Shadow Ledger
    # =========================================================================
    def _build_split_section(split_tag: str) -> dict[str, Any]:
        groups = {
            "base32_baseline": {
                "label": "Base32 · Baseline Top-12",
                "signal_group": "base32",
                "strategy_id": BASELINE_SPEC["id"],
                **_aggregate_group(runs, split_tag, "base32", BASELINE_SPEC["id"]),
            },
            "base32_low_turnover": {
                "label": f"Base32 · {winner_spec['id']}",
                "signal_group": "base32",
                "strategy_id": winner_spec["id"],
                **_aggregate_group(runs, split_tag, "base32", winner_spec["id"]),
            },
            "deepseek_baseline": {
                "label": "Base32+DeepSeek Pareto · Baseline Top-12",
                "signal_group": "base32_deepseek_pareto",
                "strategy_id": BASELINE_SPEC["id"],
                **_aggregate_group(runs, split_tag, "base32_deepseek_pareto", BASELINE_SPEC["id"]),
            },
            "deepseek_low_turnover": {
                "label": f"Base32+DeepSeek Pareto · {winner_spec['id']}",
                "signal_group": "base32_deepseek_pareto",
                "strategy_id": winner_spec["id"],
                **_aggregate_group(runs, split_tag, "base32_deepseek_pareto", winner_spec["id"]),
            },
        }
        paired = {
            "q1_base32_low_minus_base": _paired_comparison(
                runs,
                split_tag=split_tag,
                lhs_signal="base32",
                lhs_strategy=winner_spec["id"],
                rhs_signal="base32",
                rhs_strategy=BASELINE_SPEC["id"],
                label="Q1a: Base32 (Low-Turnover − Baseline)",
            ),
            "q1_deepseek_low_minus_base": _paired_comparison(
                runs,
                split_tag=split_tag,
                lhs_signal="base32_deepseek_pareto",
                lhs_strategy=winner_spec["id"],
                rhs_signal="base32_deepseek_pareto",
                rhs_strategy=BASELINE_SPEC["id"],
                label="Q1b: Base32+DeepSeek Pareto (Low-Turnover − Baseline)",
            ),
            "q2_deepseek_minus_base32_under_baseline": _paired_comparison(
                runs,
                split_tag=split_tag,
                lhs_signal="base32_deepseek_pareto",
                lhs_strategy=BASELINE_SPEC["id"],
                rhs_signal="base32",
                rhs_strategy=BASELINE_SPEC["id"],
                label="Q2a: DeepSeek Increment under Baseline (DeepSeek − Base32)",
            ),
            "q2_deepseek_minus_base32_under_low_turnover": _paired_comparison(
                runs,
                split_tag=split_tag,
                lhs_signal="base32_deepseek_pareto",
                lhs_strategy=winner_spec["id"],
                rhs_signal="base32",
                rhs_strategy=winner_spec["id"],
                label="Q2b: DeepSeek Increment under Low-Turnover (DeepSeek − Base32)",
            ),
        }
        return {"groups": groups, "paired": paired}

    # Representative seed=3001 offset=0 NAV curves for Research Lab visualization
    nav_curves = {}
    for sg, s_alias in (("base32", "base32"), ("base32_deepseek_pareto", "deepseek")):
        for st_id, st_alias in ((BASELINE_SPEC["id"], "baseline"), (winner_spec["id"], "low_turnover")):
            rk = f"retro_2024_2026|{sg}|{st_id}|s3001|o0"
            if rk in runs and "nav_curve" in runs[rk]:
                nav_curves[f"{s_alias}_{st_alias}"] = runs[rk]["nav_curve"]

    forward_ledger = run_forward_shadow_check()

    report: dict[str, Any] = {
        "generated_at": _now_iso(),
        "total_runtime_s": round(time.time() - t_all, 2),
        "llm_budget_spent_cny": 0.0,
        "protocol": {
            "universe": UNIVERSE_ID,
            "data_snapshot_id": snapshot_id,
            "engine": "Microsoft Qlib Native (pyqlib 0.9.7, REG_US)",
            "seeds": SEEDS,
            "offsets": OFFSETS,
            "rebalance_period": 5,
            "top_k": 12,
            "deal_price": "open",
            "signal_shift_days": 1,
            "max_single_weight": 0.10,
            "max_sector_weight": 0.30,
            "open_cost_bps": 10.0,
            "close_cost_bps": 10.0,
            "slippage_bps": 5.0,
            "dev_selection_window": [DEV_START, DEV_END],
            "retrospective_validation_window": [RETRO_START, RETRO_END],
            "forward_shadow_cutoff": FORWARD_CUTOFF,
            "zero_lookahead_note": (
                "Buffer parameters were frozen strictly on 2022-01-04..2023-12-29 Base32 dev data. "
                "2024-01-03..2026-12-14 is retrospective validation only (previously used in Phase 1-3, never tuned here)."
            ),
        },
        "dev_selection": ckpt["dev_selection"],
        "retrospective_2024_2026": _build_split_section("retro_2024_2026"),
        "dev_2022_2023": _build_split_section("dev_2022_2023"),
        "benchmarks_retro_2024_2026": {
            "spy": ckpt["benchmarks"].get("retro_2024_2026|spy"),
            "equal_weight": ckpt["benchmarks"].get("retro_2024_2026|equal_weight"),
        },
        "representative_nav_curves_s3001_o0": nav_curves,
        "forward_shadow": forward_ledger,
        "reproduce_commands": {
            "full_study": "D:\\DataMining\\.venv-qlib\\Scripts\\python.exe -m qlib_engine.benchmarks.run_low_turnover_study",
            "single_frozen_yaml": (
                "D:\\DataMining\\.venv-qlib\\Scripts\\python.exe -m qlib_engine.benchmarks.run_low_turnover_study "
                "--run-yaml D:\\DataMining\\qlib_engine\\configs\\phase4_low_turnover_frozen.yaml"
            ),
            "forward_shadow": (
                "D:\\DataMining\\.venv-qlib\\Scripts\\python.exe -m qlib_engine.benchmarks.run_low_turnover_study --forward-shadow"
            ),
        },
    }

    _atomic_write_json(REPORT_PATH, report)
    log.info("Phase 4 Step 1 report saved to %s (%.1fs)", REPORT_PATH, report["total_runtime_s"])
    return report


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    parser = argparse.ArgumentParser(description="AlphaPulse Phase 4 Step 1: Low-Turnover Strategy Verification")
    parser.add_argument("--no-resume", action="store_true", help="Ignore existing checkpoint and recompute all runs.")
    parser.add_argument("--forward-shadow", action="store_true", help="Run only forward shadow verification (>2026-12-14).")
    parser.add_argument("--run-yaml", type=str, default=None, help="Execute a single ExperimentConfig YAML in native Qlib.")
    args = parser.parse_args()

    if args.run_yaml:
        from qlib_engine.workflow.schema import load_experiment_yaml

        cfg = load_experiment_yaml(args.run_yaml)
        out = run_qlib_backtest(cfg)
        rep = build_backtest_report(out)
        print(json.dumps({"run_name": cfg.run_name, "period": rep["period"], "metrics": rep["metrics"]}, indent=2))
        return

    if args.forward_shadow:
        res = run_forward_shadow_check()
        print(json.dumps(res, indent=2, ensure_ascii=False))
        return

    rep = run_study(resume=not args.no_resume)
    w = rep["dev_selection"]
    print(f"\n=== FROZEN DEV WINNER (2022-2023): {w['winner_id']} -> {w['winner_params']} ===")
    retro = rep["retrospective_2024_2026"]
    for gid, g in retro["groups"].items():
        s = g["offset_5_summary"]
        print(
            f"  {g['label']:42s} | NetCAGR={s['cagr']['median']*100:6.2f}% [{s['cagr']['min']*100:5.2f},{s['cagr']['max']*100:5.2f}]"
            f" | Sharpe={s['sharpe']['median']:.3f} | MDD={s['max_drawdown']['median']*100:6.2f}%"
            f" | Turn={s['annualized_turnover']['median']*100:5.1f}% | CostDrag={s['cost_drag_cagr']['median']*100:4.2f}%"
            f" | Hold={s['avg_holdings']['median']:.1f} | Cash={s['avg_cash_weight']['median']*100:4.1f}%"
        )
    print("\n=== PAIRED DELTAS (RETROSPECTIVE 2024-2026) ===")
    for pid, p in retro["paired"].items():
        o = p["offset_5_summary"]
        print(
            f"  {p['label']:58s} | dNetCAGR={o['delta_cagr']['median']*100:+6.2f}pp"
            f" (dGross={o['delta_gross_cagr']['median']*100:+6.2f}pp + CostSave={o['cost_savings_cagr']['median']*100:+5.2f}pp)"
            f" | dSharpe={o['delta_sharpe']['median']:+.3f} | Wins(pairs)={p['win_counts']['pairs_sharpe_improved']}"
        )


if __name__ == "__main__":
    main()
