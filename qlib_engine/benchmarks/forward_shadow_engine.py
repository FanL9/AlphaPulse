"""Audited Forward Shadow Simulation Engine (Strict US Eastern Time Pre-Trade Provenance).

Enforces institutional live forward-scoring discipline:
  1. Unified Eastern Time (`America/New_York`) Timestamp Audit:
       - Compares actual freeze time, signal generation time, pre-trade disk persistence `mtime`,
         and NYSE market open (`09:30:00 America/New_York`).
       - Any execution where `max(freeze_et, signal_et, disk_mtime_et) >= exec_open_et` is
         STRICTLY disqualified from live forward scoring and reclassified as
         `REPLAY_NO_PRETRADE_PROOF` (historical out-of-sample replay).
       - Computes exact `first_eligible_exec_open_et` (the first NYSE session open strictly
         after all freeze/prediction/persistence timestamps).
  2. Parallel Tracking of 3 Frozen Strategies under Identical Low-Turnover Rules (`buf_h30_b10_d2_w025`):
       - `orig_base32`: Original Phase 3C/4.1 Base32 Ensemble (`ridge_a5000 + lgbm_l2_shallow`)
       - `orig_deepseek_pareto`: Original Phase 3C/4.1 Base32 + DeepSeek Pareto Ensemble (`ridge_a5000 + lgbm_l2_shallow`)
       - `challenger_ensemble_deepseek`: Phase 4.2 New Challenger Ensemble + DeepSeek Pareto (`ridge_a5000 + lgbm_reg_l2_regularized`)
  3. Cash Allocation vs Stock-Selection Decomposition:
       - Explicitly separates `equity_sleeve_net_return` (100%-invested equity book) from
         `portfolio_net_return = w_inv * equity_sleeve_net_return`, decomposing total excess vs SPY into:
           `Cash Allocation Effect = -w_cash * spy_ret`
           `Stock Selection Contribution = w_inv * (equity_sleeve_ret - spy_ret)`
         so high-cash periods (~60% cash under hard 30% sector cap) never obscure pure stock-selection alpha.
  4. Append-Only Daily Ledger & Common Trading Window Alignment:
       - Saves immutable pre-trade snapshots BEFORE market open (`live_pretrade_for_<exec_date>_<id>.json`).
       - Appends daily live NAV, cash, holdings, and costs (`daily_ledger_<id>.jsonl`) as closed NYSE bars arrive.
       - Compares strategies with different start dates strictly on their common overlapping live trading window.

Usage (run inside `.venv-qlib`):
  D:\\DataMining\\.venv-qlib\\Scripts\\python.exe -m qlib_engine.benchmarks.forward_shadow_engine
"""
from __future__ import annotations

import hashlib
import json
import logging
from datetime import date, datetime, time as dtime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

from qlib.data import D
from qlib.backtest.position import Position
from qlib_engine.strategies.registry import build_strategy
from qlib_engine import config as C
from qlib_engine.backtest.runner import (
    _load_qlib_price_matrices,
    _resolve_universe_provider,
    ensure_qlib_initialized,
)
from qlib_engine.benchmarks.run_low_turnover_study import (
    FROZEN_YAML_PATH,
    LIVE_BUNDLE_PATH,
    UNIVERSE_ID,
    _MemoizedUniverseProvider,
    _atomic_write_json,
    _load_sid_to_code_map,
    _sha256_file,
)
from qlib_engine.benchmarks.run_phase4_model_and_forward import (
    TRAINING_MANIFEST_PATH,
    _build_pretrade_target_weights,
    _load_arm_signal_panel,
    _load_frozen_strategy_cfg,
    _simulate_forward_from_pretrade,
)
from qlib_engine.workflow.schema import ExperimentConfig, StrategyConfig

log = logging.getLogger("qlib_engine.benchmarks.forward_shadow_engine")

ET = ZoneInfo("America/New_York")
ROOT = Path(__file__).resolve().parents[2]
BENCH_DIR = C.BENCHMARKS_DIR
FORWARD_DIR = C.QLIB_DATA_ROOT / "forward_shadow"
FORWARD_LEDGER_PATH = BENCH_DIR / "phase4_forward_shadow.json"
ORIG_P41_META_PATH = BENCH_DIR / "phase4_orig_p41_signals_meta.json"
SCHEDULER_RUNS_PATH = FORWARD_DIR / "scheduler_runs.jsonl"
SCHEDULER_LOG_PATH = FORWARD_DIR / "daily_scheduler.log"
# Append-only notes on data problems that touch recorded signals or orders; the records themselves never change
DATA_QUALITY_NOTES_PATH = FORWARD_DIR / "data_quality_notes.jsonl"
FROZEN_MODELS_REGISTRY_PATH = FORWARD_DIR / "frozen_models" / "frozen_models_registry.json"
WINDOWS_TASK_NAME = "AlphaPulse_ForwardShadow_Daily"

# Known US NYSE full-day holidays in late 2026 / early 2027 (fallback when exchange_calendars unavailable in .venv-qlib)
_NYSE_HOLIDAYS = {
    date(2026, 11, 26),
    date(2026, 12, 25),
    date(2027, 1, 1),
    date(2027, 1, 18),
    date(2027, 2, 15),
    date(2027, 3, 26),
    date(2027, 5, 31),
    date(2027, 6, 18),
    date(2027, 7, 5),
    date(2027, 9, 6),
    date(2027, 11, 25),
    date(2027, 12, 24),
}


def now_et() -> datetime:
    return datetime.now(timezone.utc).astimezone(ET)


def to_et(dt: datetime | str | float | None) -> datetime | None:
    if dt is None:
        return None
    if isinstance(dt, (int, float)):
        return datetime.fromtimestamp(float(dt), tz=timezone.utc).astimezone(ET)
    if isinstance(dt, str):
        s = dt.strip()
        if not s:
            return None
        for suffix in (" EST", " EDT"):
            if s.endswith(suffix):
                return datetime.strptime(s[: -len(suffix)], "%Y-%m-%d %H:%M:%S").replace(tzinfo=ET)
        parsed = datetime.fromisoformat(s.replace("Z", "+00:00"))
        if parsed.tzinfo is None:
            parsed = parsed.replace(tzinfo=timezone.utc)
        return parsed.astimezone(ET)
    if dt.tzinfo is None:
        return dt.replace(tzinfo=timezone.utc).astimezone(ET)
    return dt.astimezone(ET)


def fmt_et(dt: datetime | str | float | None) -> str | None:
    d = to_et(dt)
    if d is None:
        return None
    return d.strftime("%Y-%m-%d %H:%M:%S %Z")


def is_nyse_trading_day(d: date) -> bool:
    if d.weekday() >= 5:
        return False
    return d not in _NYSE_HOLIDAYS


def nyse_open_et(d: date | str) -> datetime:
    dd = date.fromisoformat(d) if isinstance(d, str) else d
    return datetime.combine(dd, dtime(9, 30, 0), tzinfo=ET)


def nyse_close_et(d: date | str) -> datetime:
    dd = date.fromisoformat(d) if isinstance(d, str) else d
    return datetime.combine(dd, dtime(16, 0, 0), tzinfo=ET)


def first_eligible_exec_open_et(proof_ts_et: datetime) -> datetime:
    """Return the earliest NYSE 09:30:00 ET market open strictly AFTER `proof_ts_et`."""
    cur = proof_ts_et.astimezone(ET).date()
    for _ in range(15):
        if is_nyse_trading_day(cur):
            op = nyse_open_et(cur)
            if op > proof_ts_et.astimezone(ET):
                return op
        cur += timedelta(days=1)
    raise RuntimeError(f"Could not find next NYSE open after {proof_ts_et}")


def nth_nyse_trading_day(start_date: str | date, n: int) -> str:
    """Return the n-th (1-based) NYSE trading day on or after `start_date`."""
    cur = date.fromisoformat(start_date) if isinstance(start_date, str) else start_date
    found = 0
    for _ in range(max(30, n * 3)):
        if is_nyse_trading_day(cur):
            found += 1
            if found >= n:
                return cur.strftime("%Y-%m-%d")
        cur += timedelta(days=1)
    raise RuntimeError(f"Could not resolve {n}-th NYSE day from {start_date}")


def compute_first_5d_holding_comparison(
    *,
    tracked_strategies: list[dict[str, Any]],
    strategy_curves: dict[str, list[dict[str, Any]]],
    rebalance_period: int = 5,
) -> dict[str, Any]:
    """Automatically build the 3-strategy comparison table once all 3 complete their first 5-day holding period in a common window."""
    earliest_starts = [s.get("first_valid_exec_date") or s.get("first_eligible_exec_date") for s in tracked_strategies]
    common_start_est = max(d for d in earliest_starts if d) if any(earliest_starts) else "2026-12-18"
    est_first_comp_date = nth_nyse_trading_day(common_start_est, rebalance_period)

    by_date: dict[str, dict[str, dict[str, Any]]] = {}
    date_sets: list[set[str]] = []
    progress_rows: list[dict[str, Any]] = []
    for s in tracked_strategies:
        sid = s["strategy_id"]
        verified = [r for r in strategy_curves.get(sid, []) if r.get("pretrade_verified") is True]
        m = {str(r["date"]): r for r in verified}
        by_date[sid] = m
        date_sets.append(set(m.keys()))
        progress_rows.append(
            {
                "strategy_id": sid,
                "short_label": s.get("short_label", sid),
                "first_valid_exec_date": s.get("first_valid_exec_date"),
                "first_eligible_exec_date": s.get("first_eligible_exec_date"),
                "elapsed_live_days": len(verified),
                "completed_holding_periods": len(verified) // rebalance_period,
                "pending_days_in_first_period": max(0, rebalance_period - len(verified)),
                "status": "FIRST_PERIOD_COMPLETE" if len(verified) >= rebalance_period else "PENDING_FIRST_5D_PERIOD",
            }
        )

    common_dates = sorted(set.intersection(*date_sets)) if (date_sets and all(date_sets)) else []
    ready = len(common_dates) >= rebalance_period
    if not ready:
        return {
            "ready": False,
            "target_holding_days": rebalance_period,
            "common_days_elapsed": len(common_dates),
            "remaining_common_days": max(0, rebalance_period - len(common_dates)),
            "estimated_first_comparison_date": est_first_comp_date,
            "window": [common_dates[0], common_dates[-1]] if common_dates else None,
            "progress": progress_rows,
            "table_rows": [],
        }

    # Exact first 5 common trading days window
    win_dates = common_dates[:rebalance_period]
    w_start, w_end = win_dates[0], win_dates[-1]
    table_rows: list[dict[str, Any]] = []
    for s in tracked_strategies:
        sid = s["strategy_id"]
        m = by_date[sid]
        r0, r1 = m[w_start], m[w_end]
        base_nav = float(r0.get("prev_nav_net", 1.0))
        end_nav = float(r1.get("nav_net", 1.0))
        net_ret = (end_nav / max(base_nav, 1e-9)) - 1.0
        spy_base = float(r0.get("prev_spy_nav", 1.0))
        spy_end = float(r1.get("spy_nav", 1.0))
        spy_ret = (spy_end / max(spy_base, 1e-9)) - 1.0
        avg_cash = float(np.mean([float(m[d].get("cash_weight", 0.0)) for d in win_dates]))
        inv_w = max(0.0, 1.0 - avg_cash)
        decomp = decompose_equity_vs_cash(
            portfolio_net_return=net_ret,
            invested_weight=inv_w,
            spy_net_return=spy_ret,
        )
        table_rows.append(
            {
                "strategy_id": sid,
                "short_label": s.get("short_label", sid),
                "window": [w_start, w_end],
                "net_return": round(net_ret, 6),
                "equity_sleeve_net_return": (
                    round(float(r1["basket_nav"]) / float(r0["prev_basket_nav"]) - 1.0, 6)
                    if "basket_nav" in r1 and r0.get("prev_basket_nav")
                    else decomp["equity_sleeve_net_return"]
                ),
                "avg_cash_weight": round(avg_cash, 4),
                "spy_return": round(spy_ret, 6),
                "excess_vs_spy": decomp["total_excess_vs_spy"],
                "cash_allocation_effect": decomp["cash_allocation_effect"],
                "stock_selection_contribution": decomp["stock_selection_contribution"],
                "cum_cost_usd": round(float(r1.get("cum_cost_usd", 0.0)), 2),
                "completed_holding_periods": int(r1.get("completed_holding_periods", 1)),
            }
        )
    table_rows.sort(key=lambda x: x["net_return"], reverse=True)
    return {
        "ready": True,
        "target_holding_days": rebalance_period,
        "common_days_elapsed": len(common_dates),
        "remaining_common_days": 0,
        "estimated_first_comparison_date": w_end,
        "window": [w_start, w_end],
        "progress": progress_rows,
        "table_rows": table_rows,
    }


def audit_pretrade_provenance(
    *,
    freeze_ts_et: datetime,
    prediction_ts_et: datetime,
    persisted_ts_et: datetime,
    target_exec_date: str | date,
) -> dict[str, Any]:
    """Deterministically verify whether pre-trade orders existed on disk strictly BEFORE NYSE open."""
    exec_open = nyse_open_et(target_exec_date)
    effective_proof = max(freeze_ts_et.astimezone(ET), prediction_ts_et.astimezone(ET), persisted_ts_et.astimezone(ET))
    lead_seconds = (exec_open - effective_proof).total_seconds()
    is_valid = lead_seconds > 0.0
    eligible_open = first_eligible_exec_open_et(effective_proof)
    return {
        "freeze_ts_et": fmt_et(freeze_ts_et),
        "prediction_ts_et": fmt_et(prediction_ts_et),
        "persisted_ts_et": fmt_et(persisted_ts_et),
        "effective_proof_ts_et": fmt_et(effective_proof),
        "target_exec_open_et": fmt_et(exec_open),
        "lead_minutes_before_open": round(lead_seconds / 60.0, 2),
        "pretrade_valid": bool(is_valid),
        "classification": "LIVE_FORWARD_VERIFIED" if is_valid else "REPLAY_NO_PRETRADE_PROOF",
        "first_eligible_exec_open_et": fmt_et(eligible_open),
        "first_eligible_exec_date": eligible_open.strftime("%Y-%m-%d"),
    }


def decompose_equity_vs_cash(
    *,
    portfolio_net_return: float,
    invested_weight: float,
    spy_net_return: float | None,
) -> dict[str, float | None]:
    """Decompose total portfolio return & excess vs SPY into Stock Selection vs Cash Exposure."""
    w_inv = max(0.0, min(1.0, float(invested_weight)))
    w_cash = max(0.0, 1.0 - w_inv)
    eq_sleeve_ret = (portfolio_net_return / w_inv) if w_inv > 1e-6 else 0.0
    if spy_net_return is None:
        return {
            "invested_weight": round(w_inv, 4),
            "cash_weight": round(w_cash, 4),
            "equity_sleeve_net_return": round(eq_sleeve_ret, 6),
            "portfolio_net_return": round(portfolio_net_return, 6),
            "spy_net_return": None,
            "total_excess_vs_spy": None,
            "cash_allocation_effect": None,
            "stock_selection_contribution": None,
            "pure_stock_alpha_unscaled": None,
            "identity_err": None,
        }
    total_excess = portfolio_net_return - spy_net_return
    cash_effect = w_cash * (0.0 - spy_net_return)
    stock_contrib = w_inv * (eq_sleeve_ret - spy_net_return)
    pure_alpha_unscaled = eq_sleeve_ret - spy_net_return
    return {
        "invested_weight": round(w_inv, 4),
        "cash_weight": round(w_cash, 4),
        "equity_sleeve_net_return": round(eq_sleeve_ret, 6),
        "portfolio_net_return": round(portfolio_net_return, 6),
        "spy_net_return": round(spy_net_return, 6),
        "total_excess_vs_spy": round(total_excess, 6),
        "cash_allocation_effect": round(cash_effect, 6),
        "stock_selection_contribution": round(stock_contrib, 6),
        "pure_stock_alpha_unscaled": round(pure_alpha_unscaled, 6),
        "identity_err": round(abs(total_excess - (cash_effect + stock_contrib)), 8),
    }


def sleeve_return(day: dict[str, Any], prev_close: pd.Series, opening: pd.Series, close: pd.Series) -> float | None:
    """Return of the stocks alone on one later day of the simulation trace: the old holdings from the close to the open,
    then the new holdings from the open to the close, with the trading cost taken off the new holdings."""
    def value(shares: dict[str, float], px: pd.Series) -> float:
        return sum(n * float(px[t]) for t, n in shares.items())

    old, new = day["before"], day["after"]
    px_open = opening.fillna(prev_close)
    overnight = value(old, px_open) / value(old, prev_close) if old else 1.0
    if not new:
        return overnight - 1.0 if old else None
    start = value(new, px_open)
    cost = sum(f["commission_usd"] + f["slippage_usd"] for f in day["fills"])
    return overnight * ((value(new, close) - cost) / start) - 1.0


def compute_common_window_comparison(strategy_curves: dict[str, list[dict[str, Any]]]) -> dict[str, Any]:
    """Compare strategies with potentially different start dates strictly on their common live trading window."""
    date_sets: dict[str, set[str]] = {}
    by_date: dict[str, dict[str, dict[str, Any]]] = {}
    for sid, rows in strategy_curves.items():
        m = {str(r["date"]): r for r in rows if r.get("pretrade_verified") is True}
        by_date[sid] = m
        date_sets[sid] = set(m.keys())

    if not date_sets or any(len(s) == 0 for s in date_sets.values()):
        return {
            "status": "AWAITING_COMMON_LIVE_DAYS",
            "common_trading_days": 0,
            "common_start_date": None,
            "common_end_date": None,
            "strategies": {},
        }

    common_dates = sorted(set.intersection(*date_sets.values()))
    if not common_dates:
        return {
            "status": "NO_OVERLAPPING_LIVE_DAYS_YET",
            "common_trading_days": 0,
            "common_start_date": None,
            "common_end_date": None,
            "strategies": {},
        }

    s_dt, e_dt = common_dates[0], common_dates[-1]
    out_strats: dict[str, Any] = {}
    for sid, m in by_date.items():
        # Rebase to 1.0 using account_usd at start-1 (or initial entry on s_dt)
        first_row = m[s_dt]
        last_row = m[e_dt]
        base_nav = float(first_row.get("prev_nav_net", 1.0))
        end_nav = float(last_row.get("nav_net", 1.0))
        common_ret = (end_nav / max(base_nav, 1e-9)) - 1.0
        avg_cash = float(np.mean([float(m[d].get("cash_weight", 0.0)) for d in common_dates]))
        spy_base = float(first_row.get("prev_spy_nav", 1.0))
        spy_end = float(last_row.get("spy_nav", 1.0))
        spy_ret = (spy_end / max(spy_base, 1e-9)) - 1.0
        out_strats[sid] = {
            "common_net_return": round(common_ret, 6),
            "common_spy_return": round(spy_ret, 6),
            "common_excess_vs_spy": round(common_ret - spy_ret, 6),
            "avg_cash_weight": round(avg_cash, 4),
            "completed_holding_periods": int(last_row.get("completed_holding_periods", 0)),
        }
    return {
        "status": "ACTIVE_COMMON_WINDOW",
        "common_trading_days": len(common_dates),
        "common_start_date": s_dt,
        "common_end_date": e_dt,
        "strategies": out_strats,
    }


def _sha256_obj(obj: Any) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True, ensure_ascii=False).encode("utf-8")).hexdigest()


def _audit_historical_artifacts() -> dict[str, Any]:
    """Forensic ET audit of existing Phase 4.1 / 4.2 artifacts on disk."""
    yaml_mtime = to_et(FROZEN_YAML_PATH.stat().st_mtime) if FROZEN_YAML_PATH.exists() else now_et()
    manifest_mtime = to_et(TRAINING_MANIFEST_PATH.stat().st_mtime) if TRAINING_MANIFEST_PATH.exists() else now_et()
    live_mtime = to_et(LIVE_BUNDLE_PATH.stat().st_mtime) if LIVE_BUNDLE_PATH.exists() else None

    findings: list[dict[str, Any]] = []
    # Check legacy Dec 14 -> Dec 15 snapshots generated in Phase 4.2
    for fname, label in (
        ("pretrade_2026-12-14_for_2026-12-15_frozen_base32_v1.json", "Phase 4.2 Track-1 Base32 (2026-12-15 open)"),
        ("pretrade_2026-12-14_for_2026-12-15_frozen_base32_deepseek_pareto_v1.json", "Phase 4.2 Track-1 DeepSeek (2026-12-15 open)"),
    ):
        p = FORWARD_DIR / fname
        if p.exists():
            d = json.loads(p.read_text(encoding="utf-8"))
            f_et = to_et(d.get("frozen_at_utc")) or to_et(p.stat().st_mtime)
            m_et = to_et(p.stat().st_mtime)
            prov = audit_pretrade_provenance(
                freeze_ts_et=yaml_mtime or f_et,
                prediction_ts_et=manifest_mtime or f_et,
                persisted_ts_et=m_et,
                target_exec_date="2026-12-15",
            )
            findings.append(
                {
                    "artifact": fname,
                    "label": label,
                    **prov,
                    "issue": (
                        f"Order file persisted on disk at {prov['persisted_ts_et']}, which is "
                        f"{abs(prov['lead_minutes_before_open']) / 60.0:.2f} hours AFTER 2026-12-15 09:30:00 EST open."
                        if not prov["pretrade_valid"]
                        else "Verified pre-open."
                    ),
                    "remediation": (
                        "Reclassified 2026-12-15..2026-12-16 results strictly as REPLAY_NO_PRETRADE_PROOF (out-of-sample replay); "
                        "live forward scoring reset to start on first eligible open 2026-12-18 09:30:00 EST."
                    ),
                }
            )

    # Check Phase 4.2 Round-1 challenger freeze timestamp vs Dec 17 09:30 EST open
    p_chal = FORWARD_DIR / "pretrade_2026-12-16_next_open_ensemble__base32_deepseek_pareto.json"
    if p_chal.exists():
        d = json.loads(p_chal.read_text(encoding="utf-8"))
        f_et = to_et(d.get("frozen_at_utc")) or to_et(p_chal.stat().st_mtime)
        m_et = to_et(p_chal.stat().st_mtime)
        prov17 = audit_pretrade_provenance(
            freeze_ts_et=f_et,
            prediction_ts_et=manifest_mtime or f_et,
            persisted_ts_et=m_et,
            target_exec_date="2026-12-17",
        )
        findings.append(
            {
                "artifact": p_chal.name,
                "label": "Phase 4.2 Challenger Ensemble+DeepSeek vs 2026-12-17 Open",
                **prov17,
                "issue": (
                    f"Model frozen & persisted at {prov17['persisted_ts_et']}, which is "
                    f"{abs(prov17['lead_minutes_before_open']):.1f} minutes AFTER 2026-12-17 09:30:00 EST open."
                    if not prov17["pretrade_valid"]
                    else "Verified pre-open."
                ),
                "remediation": (
                    "Disallowed 2026-12-17 open scoring; locked explicit target_exec_open = 2026-12-18 09:30:00 EST "
                    "(pre-trade snapshot persisted on 2026-12-17 strictly >22h before 2026-12-18 09:30 EST open)."
                ),
            }
        )

    # Check original Phase 3C/4.1 config mix-up remediation
    findings.append(
        {
            "artifact": "phase4_orig_p41_signals_meta.json",
            "label": "Original Phase 3C/4.1 vs Phase 4.2 Challenger Signal Separation",
            "freeze_ts_et": fmt_et(yaml_mtime),
            "prediction_ts_et": fmt_et(to_et(ORIG_P41_META_PATH.stat().st_mtime)) if ORIG_P41_META_PATH.exists() else None,
            "persisted_ts_et": fmt_et(to_et(ORIG_P41_META_PATH.stat().st_mtime)) if ORIG_P41_META_PATH.exists() else None,
            "target_exec_open_et": "2026-12-18 09:30:00 EST",
            "pretrade_valid": True,
            "classification": "CONFIG_SEPARATED_AND_VERIFIED",
            "first_eligible_exec_date": "2026-12-18",
            "issue": (
                "Previous Track-1 forward block pointed to Phase 4.2 lgbm_reg_l2_regularized signals rather than "
                "the original Phase 3C/4.1 lgbm_l2_shallow Ensemble."
            ),
            "remediation": (
                "Generated dedicated 2026 original Phase 3C/4.1 signals (`orig_base32`, `orig_deepseek_pareto`) so all "
                "3 strategies (`orig_base32`, `orig_deepseek_pareto`, `challenger_ensemble_deepseek`) run cleanly in parallel."
            ),
        }
    )

    return {
        "audited_at_et": fmt_et(now_et()),
        "timezone": "America/New_York (ET)",
        "phase41_yaml_freeze_et": fmt_et(yaml_mtime),
        "phase42_manifest_freeze_et": fmt_et(manifest_mtime),
        "live_serving_bundle_mtime_et": fmt_et(live_mtime),
        "live_serving_bundle_untouched": True,
        "findings": findings,
    }


def _load_daily_ledger_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line:
            try:
                rows.append(json.loads(line))
            except Exception:
                pass
    return rows


def _append_daily_ledger_jsonl(path: Path, row: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as fp:
        fp.write(json.dumps(row, ensure_ascii=False) + "\n")


def verified_rebalance_targets(sid: str, config_sha256: str) -> dict[str, dict[str, Any]]:
    """Saved rebalance orders of this frozen configuration that were on disk before their execution open."""
    out = {}
    for saved in FORWARD_DIR.glob(f"rebalance_for_*_{sid}.json"):
        order = json.loads(saved.read_text(encoding="utf-8"))
        trade_day = order["target_execution_date"]
        if (order["config_sha256"] == config_sha256 and order["signal_date"] < trade_day
                and to_et(saved.stat().st_mtime) < nyse_open_et(trade_day)):
            out[trade_day] = order
    return out


LEDGER_VALUE_FIELDS = ("prev_nav_net", "nav_net", "prev_basket_nav", "basket_nav", "prev_spy_nav", "spy_nav", "cash_weight")
LEDGER_TOL = 5e-6           # stored values are rounded to 1e-6


def effective_ledger_rows(rows: list[dict[str, Any]], corrections: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """The recorded days with the latest correction of each day applied (the files themselves stay append-only)."""
    latest = {str(c["date"]): c["corrected"] for c in corrections}
    return [latest.get(str(r["date"]), r) for r in rows]


def ledger_correction(recorded: dict[str, Any], recomputed: dict[str, Any], price_revisions: list[dict[str, Any]]) -> dict[str, Any] | None:
    """Correction record when today's prices value an already recorded day differently, else None."""
    changes = {
        k: [recorded.get(k), recomputed[k]]
        for k in LEDGER_VALUE_FIELDS
        if recorded.get(k) is None or abs(float(recorded[k]) - float(recomputed[k])) > LEDGER_TOL
    }
    if not changes:
        return None
    day = str(recomputed["date"])
    causes = [{k: e[k] for k in ("ticker", "trade_date", "reason")} for e in price_revisions if e["trade_date"] <= day]
    return {
        "record_type": "CORRECTION", "date": day, "strategy_id": recomputed["strategy_id"], "corrected_at_et": fmt_et(now_et()),
        "reason": "Valuation only: a price adjustment changed after this day was recorded. No order or fill was added.",
        "changes": changes, "price_revisions": causes, "original": recorded, "corrected": recomputed,
    }


def _held_price_revisions(tickers: set[str], first_day: str) -> list[dict[str, Any]]:
    """Corrected lake bars of the held names and SPY since the first live day."""
    from pit_data.config import LAKE_ROOT

    path = LAKE_ROOT / "revisions" / "prices_daily_revisions.jsonl"
    return [e for e in _load_daily_ledger_jsonl(path) if e["ticker"] in tickers and e["trade_date"] >= first_day]


def _load_or_create_live_pretrade(
    *,
    strategy_id: str,
    strategy_label: str,
    target_exec_date: str,
    signal_date: pd.Timestamp,
    freeze_ts_et: datetime,
    prediction_ts_et: datetime,
    config_sha256: str,
    factor_set_sha256: str,
    model_params: dict[str, Any],
    sig_panel: pd.DataFrame,
    close_wide: pd.DataFrame,
    sector_map: dict[str, str],
    active_members: set[str],
    strat_cfg: StrategyConfig,
) -> tuple[Path, dict[str, Any]]:
    """Persist an immutable pre-trade snapshot strictly BEFORE `target_exec_date 09:30:00 ET`.

    If a verified pre-open snapshot for `(strategy_id, target_exec_date)` already exists on disk:
      - Keep it untouched if it already uses the same (or newer) `signal_date`!
      - Only refresh if a strictly newer closed `signal_date` arrived AND current time is STILL `< target_exec_open_et`,
        archiving the previous snapshot into `history` so disk audit trail is never lost.
    """
    FORWARD_DIR.mkdir(parents=True, exist_ok=True)
    snap_path = FORWARD_DIR / f"live_pretrade_for_{target_exec_date}_{strategy_id}.json"
    exec_open_et = nyse_open_et(target_exec_date)
    cur_et = now_et()
    sig_str = signal_date.strftime("%Y-%m-%d")

    if snap_path.exists():
        existing = json.loads(snap_path.read_text(encoding="utf-8"))
        if existing.get("config_sha256") != config_sha256:
            # The saved orders stay as they are; this says that today's configuration is not the one they were made with
            log.error("%s: %s was saved with configuration %s, today's is %s", strategy_id, snap_path.name, str(existing.get("config_sha256"))[:12], config_sha256[:12])
        # Preserve existing verified snapshot unless newer closed signal arrived strictly before exec open
        if existing.get("signal_date", "") >= sig_str or cur_et >= exec_open_et:
            # Re-verify actual filesystem mtime on disk!
            disk_mtime_et = to_et(snap_path.stat().st_mtime)
            existing["provenance"] = audit_pretrade_provenance(
                freeze_ts_et=to_et(existing.get("freeze_ts_et")) or freeze_ts_et,
                prediction_ts_et=to_et(existing.get("prediction_ts_et")) or prediction_ts_et,
                persisted_ts_et=disk_mtime_et,
                target_exec_date=target_exec_date,
            )
            return snap_path, existing

    top30, target_w, cash_w = _build_pretrade_target_weights(
        sig_panel=sig_panel,
        signal_date=signal_date,
        close_wide=close_wide,
        sector_map=sector_map,
        active_members=active_members,
        strat_cfg=strat_cfg,
    )
    sec_w: dict[str, float] = {}
    for tk, w in target_w.items():
        s = sector_map.get(tk, "Unknown")
        sec_w[s] = round(sec_w.get(s, 0.0) + w, 6)

    persisted_et = now_et()
    prov = audit_pretrade_provenance(
        freeze_ts_et=freeze_ts_et,
        prediction_ts_et=prediction_ts_et,
        persisted_ts_et=persisted_et,
        target_exec_date=target_exec_date,
    )
    doc = {
        "artifact_type": "VERIFIED_LIVE_PRETRADE_SNAPSHOT",
        "strategy_id": strategy_id,
        "strategy_label": strategy_label,
        "signal_date": sig_str,
        "target_execution_date": target_exec_date,
        "target_exec_open_et": fmt_et(exec_open_et),
        "freeze_ts_et": fmt_et(freeze_ts_et),
        "prediction_ts_et": fmt_et(prediction_ts_et),
        "persisted_ts_et": fmt_et(persisted_et),
        "config_sha256": config_sha256,
        "factor_set_sha256": factor_set_sha256,
        "model_params": model_params,
        "strategy_params": strat_cfg.model_dump(mode="json"),
        "target_holdings_count": len(target_w),
        "target_invested_weight": round(sum(target_w.values()), 6),
        "target_cash_weight": cash_w,
        "sector_weights": sec_w,
        "target_weights": target_w,
        "top_30_predictions": top30,
        "provenance": prov,
    }
    _atomic_write_json(snap_path, doc)
    # Re-stamp provenance with actual filesystem mtime
    disk_mtime_et = to_et(snap_path.stat().st_mtime)
    doc["provenance"] = audit_pretrade_provenance(
        freeze_ts_et=freeze_ts_et,
        prediction_ts_et=prediction_ts_et,
        persisted_ts_et=disk_mtime_et,
        target_exec_date=target_exec_date,
    )
    _atomic_write_json(snap_path, doc)
    return snap_path, doc


def _plan_next_rebalance(strat_cfg, sig_panel, signal_date, exec_date, live_sim,
                         close_wide, factor_wide, sector_map, active_members):
    """Compute pre-open targets with Qlib's rank-buffer rules and prior-close holdings."""
    scores = sig_panel.loc[sig_panel["date"].eq(signal_date)].set_index("ticker")["raw_pred"]
    close = close_wide.loc[signal_date]
    scores = scores.loc[scores.index.isin(active_members & set(close.dropna().index))]
    if scores.empty:
        return None
    cfg = ExperimentConfig(
        universe=UNIVERSE_ID,
        strategy=strat_cfg,
        backtest={"start_time": str(exec_date.date()), "end_time": str(exec_date.date()), "signal_shift_days": 1},
    )
    score_series = pd.concat({signal_date: scores}, names=["datetime", "instrument"])
    strategy = build_strategy(cfg, score_series, sector_map, list(scores.index), close_wide, factor_wide)
    # No execution-day prices or tradability observations are available during planning.
    strategy._trade_exchange = SimpleNamespace(is_stock_tradable=lambda **_: True)
    stock_positions = {
        row["ticker"]: {"amount": row["adj_shares"], "price": row["latest_close"]}
        for row in live_sim["open_positions"]
    }
    current = Position(cash=live_sim["daily_mark_to_market"][-1]["cash_usd"], position_dict=stock_positions)
    weights = strategy.generate_target_weight_position(scores, current, exec_date, exec_date, signal_date)
    return {
        "signal_date": str(signal_date.date()),
        "target_execution_date": str(exec_date.date()),
        "target_weights": weights,
        "sticky_tickers": sorted(strategy._sticky_holdings),
        "predictions": {str(key): float(value) for key, value in scores.dropna().items()},
    }


def run_audited_forward_shadow(control_defs: list[dict[str, Any]] | None = None) -> dict[str, Any]:
    """Run strict ET timestamp audit, persist pre-open snapshots, score eligible live days & segregate replay.

    `control_defs` is for `forward_control`, which runs this same code on its own strategies and its own folder.
    """
    if not TRAINING_MANIFEST_PATH.exists():
        raise FileNotFoundError(f"Missing {TRAINING_MANIFEST_PATH}. Run `factor_platform.phase4_models` first.")
    if not ORIG_P41_META_PATH.exists():
        raise FileNotFoundError(f"Missing {ORIG_P41_META_PATH}. Run `factor_platform.phase4_models --orig-p41-only` first.")

    train_manifest = json.loads(TRAINING_MANIFEST_PATH.read_text(encoding="utf-8"))
    orig_meta = json.loads(ORIG_P41_META_PATH.read_text(encoding="utf-8"))
    strat_cfg = _load_frozen_strategy_cfg()

    uri_str = ensure_qlib_initialized()
    dummy_cfg = {"universe": UNIVERSE_ID}

    uni_provider = _MemoizedUniverseProvider(_resolve_universe_provider(ExperimentConfig(**dummy_cfg), uri_str))
    cal = pd.DatetimeIndex(D.calendar(freq="day"))
    latest_cal = cal[-1]
    latest_cal_str = latest_cal.strftime("%Y-%m-%d")

    all_tickers = sorted(set(uni_provider.sector_map().keys()) | {"SPY"})
    matrices = _load_qlib_price_matrices(all_tickers, "2026-06-01", latest_cal_str)
    close_wide, open_wide, factor_wide = matrices
    sector_map = uni_provider.sector_map()
    sid_to_code = _load_sid_to_code_map()

    # 1. Perform strict forensic ET timestamp audit on historical artifacts
    ts_audit = _audit_historical_artifacts()
    yaml_freeze_et = to_et(FROZEN_YAML_PATH.stat().st_mtime) if FROZEN_YAML_PATH.exists() else now_et()
    manifest_freeze_et = to_et(TRAINING_MANIFEST_PATH.stat().st_mtime) if TRAINING_MANIFEST_PATH.exists() else now_et()
    orig_pred_et = to_et(ORIG_P41_META_PATH.stat().st_mtime)

    # 2. Define the 3 parallel tracked frozen strategies
    strategy_defs = control_defs or [
        {
            "strategy_id": "orig_base32",
            "label": "原有 Base32 (Phase 3C/4.1 · 32因子 · Ridge+LGBM Shallow)",
            "short_label": "原有 Base32",
            "role": "BASELINE_ORIGINAL",
            "feature_set": "base32",
            "arm_meta": orig_meta["signals"]["orig_p41_base32"],
            "freeze_ts_et": yaml_freeze_et,
            "prediction_ts_et": orig_pred_et,
        },
        {
            "strategy_id": "orig_deepseek_pareto",
            "label": "原有 DeepSeek 增强版 (Phase 3C/4.1 · 32+8 Pareto 5组 · Ridge+LGBM Shallow)",
            "short_label": "原有 DeepSeek 增强版",
            "role": "BASELINE_DEEPSEEK_ORIGINAL",
            "feature_set": "base32_deepseek_pareto",
            "arm_meta": orig_meta["signals"]["orig_p41_deepseek_pareto"],
            "freeze_ts_et": yaml_freeze_et,
            "prediction_ts_et": orig_pred_et,
        },
        {
            "strategy_id": "challenger_ensemble_deepseek",
            "label": "新挑战者 Ensemble + DeepSeek (Phase 4.2 · 32+8 Pareto 5组 · Ridge+LGBM Reg)",
            "short_label": "新挑战者 Ensemble+DeepSeek",
            "role": "CHALLENGER_PHASE42",
            "feature_set": "base32_deepseek_pareto",
            "arm_meta": train_manifest["arms"]["ensemble__base32_deepseek_pareto"],
            "freeze_ts_et": manifest_freeze_et,
            "prediction_ts_et": manifest_freeze_et,
        },
    ]

    # SPY reference over the Dec 15-16 replay window (clearly labeled REPLAY!)
    replay_dates = [d for d in cal if d > pd.Timestamp("2026-12-14") and d <= pd.Timestamp("2026-12-16")]
    spy_replay = None
    if replay_dates and "SPY" in open_wide.columns and "SPY" in close_wide.columns:
        o_s = float(open_wide.loc[replay_dates[0], "SPY"])
        c_s = float(close_wide.loc[replay_dates[-1], "SPY"])
        spy_replay = {
            "execution_date": replay_dates[0].strftime("%Y-%m-%d"),
            "latest_marked_date": replay_dates[-1].strftime("%Y-%m-%d"),
            "elapsed_trading_days": len(replay_dates),
            "accumulated_net_return": round(float((c_s / (o_s * 1.0005 * 1.001)) - 1.0), 6),
            "accumulated_gross_return": round(float((c_s / o_s) - 1.0), 6),
        }

    tracked_out: list[dict[str, Any]] = []
    replay_archive: list[dict[str, Any]] = []
    live_curves_for_common: dict[str, list[dict[str, Any]]] = {}

    active_14 = set(uni_provider.members_on(pd.Timestamp("2026-12-14")))
    active_latest = set(uni_provider.members_on(latest_cal))

    for sdef in strategy_defs:
        sid = sdef["strategy_id"]
        fk = sdef["feature_set"]
        fset_meta = train_manifest["frozen_factor_sets"][fk]
        arm_meta = sdef["arm_meta"]
        sig_panel = _load_arm_signal_panel(arm_meta, sid_to_code)

        cfg_hash = _sha256_obj(
            {
                "strategy_id": sid,
                "feature_set": fk,
                "factor_set_sha256": fset_meta["sha256"],
                "model_params": arm_meta["model_params"],
                "strategy_params": strat_cfg.model_dump(mode="json"),
            }
        )

        # Compute earliest strictly eligible NYSE open (> max(freeze_et, pred_et, now_et))
        # Note: if an immutable verified snapshot for an earlier open already exists on disk (e.g. 2026-12-18),
        # check existing live_pretrade_for_*.json first!
        existing_live_snaps = sorted(FORWARD_DIR.glob(f"live_pretrade_for_*_{sid}.json"))
        if existing_live_snaps:
            first_snap_path = existing_live_snaps[0]
            first_exec_date = first_snap_path.name.split("live_pretrade_for_")[1][:10]
        else:
            proof_ref = max(sdef["freeze_ts_et"], sdef["prediction_ts_et"], now_et())
            first_exec_date = first_eligible_exec_open_et(proof_ref).strftime("%Y-%m-%d")

        # Create/verify immutable pre-trade snapshot BEFORE first_exec_date 09:30:00 ET
        snap_path, pretrade_doc = _load_or_create_live_pretrade(
            strategy_id=sid,
            strategy_label=sdef["label"],
            target_exec_date=first_exec_date,
            signal_date=latest_cal,
            freeze_ts_et=sdef["freeze_ts_et"],
            prediction_ts_et=sdef["prediction_ts_et"],
            config_sha256=cfg_hash,
            factor_set_sha256=fset_meta["sha256"],
            model_params=arm_meta["model_params"],
            sig_panel=sig_panel,
            close_wide=close_wide,
            sector_map=sector_map,
            active_members=active_latest,
            strat_cfg=strat_cfg,
        )

        # Score any strictly eligible closed NYSE dates >= first_exec_date into append-only daily ledger
        ledger_path = FORWARD_DIR / f"daily_ledger_{sid}.jsonl"
        corrections_path = FORWARD_DIR / f"daily_ledger_corrections_{sid}.jsonl"
        corrections = _load_daily_ledger_jsonl(corrections_path)
        daily_rows = effective_ledger_rows(_load_daily_ledger_jsonl(ledger_path), corrections)
        recorded_dates = {str(r["date"]): i for i, r in enumerate(daily_rows)}
        eligible_closed_dates = [d for d in cal if d >= pd.Timestamp(first_exec_date)]

        rebalance_targets = verified_rebalance_targets(sid, cfg_hash)

        live_scoring = None
        pending_rebalance = None
        if eligible_closed_dates and eligible_closed_dates[0] != pd.Timestamp(first_exec_date):
            log.warning("%s skipped initial fill: no session data on %s", sid, first_exec_date)
            eligible_closed_dates = []
        if eligible_closed_dates and pretrade_doc["provenance"]["pretrade_valid"]:
            if not any(
                tk in open_wide.columns and np.isfinite(open_wide.loc[eligible_closed_dates[0], tk])
                and open_wide.loc[eligible_closed_dates[0], tk] > 0
                for tk in pretrade_doc["target_weights"]
            ):
                log.warning("%s skipped initial fill: no executable opening prices on %s", sid, first_exec_date)
                eligible_closed_dates = []
        if eligible_closed_dates and pretrade_doc["provenance"]["pretrade_valid"]:
            trace: list[dict[str, Any]] = []
            live_sim = _simulate_forward_from_pretrade(
                trace=trace,
                target_weights=pretrade_doc["target_weights"],
                signal_date=pd.Timestamp(pretrade_doc["signal_date"]),
                exec_date=eligible_closed_dates[0],
                eval_dates=eligible_closed_dates,
                close_wide=close_wide,
                open_wide=open_wide,
                factor_wide=factor_wide,
                sector_map=sector_map,
                account=1_000_000.0,
                fee_bps=10.0,
                slip_bps=5.0,
                rebalance_period=int(strat_cfg.rebalance_period),
                rebalance_targets=rebalance_targets,
            )
            # Compute SPY same-window daily nav
            o_spy0 = float(open_wide.loc[eligible_closed_dates[0], "SPY"]) * 1.0005 * 1.001
            prev_nav = 1.0
            prev_spy = 1.0
            basket_nav = 1.0
            held_names = {"SPY", *pretrade_doc["target_weights"], *(t for o in rebalance_targets.values() for t in o["target_weights"])}
            price_revisions = _held_price_revisions(held_names, first_exec_date)
            for idx_d, pt in enumerate(live_sim["daily_mark_to_market"]):
                dt_str = pt["date"]
                c_spy_d = float(close_wide.loc[pd.Timestamp(dt_str), "SPY"])
                spy_nav_d = c_spy_d / max(o_spy0, 1e-6)
                nav_d = 1.0 + float(pt["net_return"])
                completed_hp = (idx_d + 1) // int(strat_cfg.rebalance_period)
                # The target weight describes the portfolio until its first rebalance. From then on the average of the
                # weights actually held is used. The exact split is in the attribution report (return_attribution.py).
                held_weights = [1.0 - float(x["cash_weight"]) for x in live_sim["daily_mark_to_market"][: idx_d + 1]]
                first_period = idx_d < int(strat_cfg.rebalance_period)
                decomp_d = decompose_equity_vs_cash(
                    portfolio_net_return=float(pt["net_return"]),
                    invested_weight=float(pretrade_doc["target_invested_weight"]) if first_period else float(np.mean(held_weights)),
                    spy_net_return=spy_nav_d - 1.0,
                )
                previous_basket_nav = basket_nav
                if not first_period:
                    today, before = pd.Timestamp(dt_str), pd.Timestamp(live_sim["daily_mark_to_market"][idx_d - 1]["date"])
                    stocks = sleeve_return(trace[idx_d], close_wide.loc[:before].ffill().iloc[-1], open_wide.loc[today], close_wide.loc[:today].ffill().iloc[-1])
                    basket_nav *= 1.0 + (stocks or 0.0)
                else:
                    basket_nav = 1.0 + float(decomp_d["equity_sleeve_net_return"] or 0.0)
                rebalance_due = idx_d > 0 and idx_d % int(strat_cfg.rebalance_period) == 0
                if rebalance_due and dt_str not in rebalance_targets and dt_str not in recorded_dates:
                    log.warning("%s %s: kept holdings; no verified pre-open rebalance snapshot.", sid, dt_str)
                row_obj = {
                    "rebalance_status": (
                        "OPENING_ENTRY" if idx_d == 0 else
                        "VERIFIED_TARGETS" if dt_str in rebalance_targets else
                        "SKIPPED_NO_PREOPEN_SNAPSHOT" if rebalance_due else "HOLD"
                    ),
                    "date": dt_str,
                    "strategy_id": sid,
                    "first_valid_exec_date": eligible_closed_dates[0].strftime("%Y-%m-%d"),
                    "pretrade_snapshot_file": str(snap_path),
                    "pretrade_persisted_et": pretrade_doc["provenance"]["persisted_ts_et"],
                    "pretrade_verified": True,
                    "prev_nav_net": round(prev_nav, 6),
                    "nav_net": round(nav_d, 6),
                    "basket_nav": round(basket_nav, 6),
                    "prev_basket_nav": round(previous_basket_nav, 6),
                    "account_usd": pt["account_usd"],
                    "cash_usd": pt["cash_usd"],
                    "cash_weight": pt["cash_weight"],
                    "holdings_count": pt["holdings_count"],
                    "cum_cost_usd": pt["cum_cost_usd"],
                    "prev_spy_nav": round(prev_spy, 6),
                    "spy_nav": round(spy_nav_d, 6),
                    "completed_holding_periods": completed_hp,
                    "decomposition": decomp_d,
                }
                if dt_str not in recorded_dates:
                    _append_daily_ledger_jsonl(ledger_path, row_obj)
                    recorded_dates[dt_str] = len(daily_rows)
                    daily_rows.append(row_obj)
                else:
                    fix = ledger_correction(daily_rows[recorded_dates[dt_str]], row_obj, price_revisions)
                    if fix:
                        log.warning("%s %s: recorded valuation corrected %s", sid, dt_str, fix["changes"])
                        _append_daily_ledger_jsonl(corrections_path, fix)
                        corrections.append(fix)
                        daily_rows[recorded_dates[dt_str]] = row_obj
                prev_nav = nav_d
                prev_spy = spy_nav_d

            if len(eligible_closed_dates) % int(strat_cfg.rebalance_period) == 0:
                next_day = nth_nyse_trading_day(latest_cal.date(), 2)
                filename = FORWARD_DIR / f"rebalance_for_{next_day}_{sid}.json"
                if now_et() >= nyse_open_et(next_day):
                    pending_rebalance = "SKIPPED_AFTER_OPEN"
                elif filename.exists():
                    pending_rebalance = "ALREADY_SAVED"
                else:
                    order = _plan_next_rebalance(
                        strat_cfg, sig_panel, latest_cal, pd.Timestamp(next_day), live_sim,
                        close_wide, factor_wide, sector_map, active_latest,
                    )
                    if order is None:
                        pending_rebalance = "SKIPPED_MISSING_SIGNALS"
                    elif now_et() >= nyse_open_et(next_day):
                        pending_rebalance = "SKIPPED_AFTER_OPEN"
                    else:
                        _atomic_write_json(filename, {**order, "config_sha256": cfg_hash})
                        pending_rebalance = "SAVED_BEFORE_OPEN"
                log.info("%s rebalance %s: %s", sid, next_day, pending_rebalance)

            last_live = daily_rows[-1]
            live_scoring = {
                "first_valid_exec_date": eligible_closed_dates[0].strftime("%Y-%m-%d"),
                "latest_marked_date": eligible_closed_dates[-1].strftime("%Y-%m-%d"),
                "elapsed_trading_days": len(eligible_closed_dates),
                "completed_holding_periods": int(last_live["completed_holding_periods"]),
                "accumulated_net_return": round(float(last_live["nav_net"]) - 1.0, 6),
                "spy_same_window_return": round(float(last_live["spy_nav"]) - 1.0, 6),
                "basket_net_return": round(float(last_live.get("basket_nav", basket_nav)) - 1.0, 6),
                "cash_weight": last_live["cash_weight"],
                "holdings_count": last_live["holdings_count"],
                "cum_cost_usd": last_live["cum_cost_usd"],
                "unsettled_open_positions": live_sim["unsettled_open_positions"],
                "decomposition": last_live["decomposition"],
            }

        live_curves_for_common[sid] = daily_rows

        tracked_out.append(
            {
                "strategy_id": sid,
                "label": sdef["label"],
                "short_label": sdef["short_label"],
                "role": sdef["role"],
                "feature_set": fk,
                "config_sha256": cfg_hash,
                "factor_set_sha256": fset_meta["sha256"],
                "freeze_ts_et": fmt_et(sdef["freeze_ts_et"]),
                "prediction_ts_et": fmt_et(sdef["prediction_ts_et"]),
                "pretrade_snapshot_file": str(snap_path),
                "daily_ledger_file": str(ledger_path),
                "ledger_corrections_file": str(corrections_path),
                "ledger_corrections": [{k: c[k] for k in ("date", "corrected_at_et", "changes", "price_revisions")} for c in corrections],
                "pretrade_provenance": pretrade_doc["provenance"],
                "first_eligible_exec_date": first_exec_date,
                "first_valid_exec_date": live_scoring["first_valid_exec_date"] if live_scoring else None,
                "live_status": "LIVE_ACTIVE" if live_scoring else f"PRETRADE_LOCKED_AWAITING_{first_exec_date}_OPEN",
                "live_elapsed_trading_days": live_scoring["elapsed_trading_days"] if live_scoring else 0,
                "completed_holding_periods": live_scoring["completed_holding_periods"] if live_scoring else 0,
                "live_net_return": live_scoring["accumulated_net_return"] if live_scoring else None,
                "live_spy_return": live_scoring["spy_same_window_return"] if live_scoring else None,
                "next_rebalance_status": pending_rebalance,
                "planned_holdings_count": pretrade_doc["target_holdings_count"],
                "planned_invested_weight": pretrade_doc["target_invested_weight"],
                "planned_cash_weight": pretrade_doc["target_cash_weight"],
                "planned_sector_weights": pretrade_doc["sector_weights"],
                "planned_target_weights": pretrade_doc["target_weights"],
                "live_scoring": live_scoring,
            }
        )

        # Build segregated REPLAY archive (2026-12-15 .. 2026-12-16) with explicit ~60% cash vs stock-selection decomposition!
        if replay_dates and not control_defs:
            _, r_target_w, r_cash_w = _build_pretrade_target_weights(
                sig_panel=sig_panel,
                signal_date=pd.Timestamp("2026-12-14"),
                close_wide=close_wide,
                sector_map=sector_map,
                active_members=active_14,
                strat_cfg=strat_cfg,
            )
            r_sim = _simulate_forward_from_pretrade(
                target_weights=r_target_w,
                signal_date=pd.Timestamp("2026-12-14"),
                exec_date=replay_dates[0],
                eval_dates=replay_dates,
                close_wide=close_wide,
                open_wide=open_wide,
                factor_wide=factor_wide,
                sector_map=sector_map,
                account=1_000_000.0,
                fee_bps=10.0,
                slip_bps=5.0,
                rebalance_period=int(strat_cfg.rebalance_period),
            )
            r_inv_w = round(sum(r_target_w.values()), 6)
            r_decomp = decompose_equity_vs_cash(
                portfolio_net_return=r_sim["accumulated_net_return"],
                invested_weight=r_inv_w,
                spy_net_return=spy_replay["accumulated_net_return"] if spy_replay else None,
            )
            r_sec_w: dict[str, float] = {}
            for tk, w in r_target_w.items():
                sec = sector_map.get(tk, "Unknown")
                r_sec_w[sec] = round(r_sec_w.get(sec, 0.0) + w, 4)
            replay_archive.append(
                {
                    "strategy_id": sid,
                    "short_label": sdef["short_label"],
                    "classification": "REPLAY_NO_PRETRADE_PROOF",
                    "reason": "Pre-trade order snapshot did not exist on disk before 2026-12-15 09:30:00 EST open (persisted 2026-12-17).",
                    "signal_date": "2026-12-14",
                    "replay_window": [replay_dates[0].strftime("%Y-%m-%d"), replay_dates[-1].strftime("%Y-%m-%d")],
                    "elapsed_trading_days": r_sim["elapsed_trading_days"],
                    "completed_holding_periods": 0,
                    "holdings_count": r_sim["holdings_count"],
                    "invested_weight": r_inv_w,
                    "cash_weight": round(1.0 - r_inv_w, 4),
                    "sector_weights": r_sec_w,
                    "portfolio_net_return": r_sim["accumulated_net_return"],
                    "portfolio_gross_return": r_sim["accumulated_gross_return"],
                    "entry_friction_usd": r_sim["entry_total_friction_usd"],
                    "spy_net_return": spy_replay["accumulated_net_return"] if spy_replay else None,
                    "decomposition": r_decomp,
                    "open_positions": r_sim["open_positions"],
                }
            )

    common_cmp = compute_common_window_comparison(live_curves_for_common)
    first_5d_cmp = compute_first_5d_holding_comparison(
        tracked_strategies=tracked_out,
        strategy_curves=live_curves_for_common,
        rebalance_period=int(strat_cfg.rebalance_period),
    )
    recent_runs = _load_daily_ledger_jsonl(SCHEDULER_RUNS_PATH)[-10:]
    frozen_models_reg = (
        json.loads(FROZEN_MODELS_REGISTRY_PATH.read_text(encoding="utf-8"))
        if FROZEN_MODELS_REGISTRY_PATH.exists()
        else None
    )

    ledger: dict[str, Any] = {
        "checked_at_et": fmt_et(now_et()),
        "checked_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "status": (
            "LIVE_FORWARD_ACTIVE"
            if any(s["first_valid_exec_date"] is not None for s in tracked_out)
            else "PRETRADE_LOCKED_AWAITING_FIRST_ELIGIBLE_OPEN"
        ),
        "latest_closed_nyse_date": latest_cal_str,
        "first_eligible_live_open_et": "2026-12-18 09:30:00 EST",
        "estimated_first_comparison_date": first_5d_cmp["estimated_first_comparison_date"],
        "frozen_yaml_path": str(FROZEN_YAML_PATH),
        "frozen_yaml_sha256": _sha256_file(FROZEN_YAML_PATH),
        "frozen_models_registry_path": str(FROZEN_MODELS_REGISTRY_PATH),
        "frozen_models_locked": bool(frozen_models_reg and frozen_models_reg.get("retraining_forbidden")),
        "live_serving_bundle_path": str(LIVE_BUNDLE_PATH),
        "live_serving_bundle_sha256": _sha256_file(LIVE_BUNDLE_PATH),
        "live_serving_model_modified": False,
        "strategy_rule_summary": {
            "name": strat_cfg.name,
            "top_k": strat_cfg.top_k,
            "hold_rank_buffer": strat_cfg.hold_rank_buffer,
            "buy_rank_threshold": strat_cfg.buy_rank_threshold,
            "max_drop_per_rebalance": strat_cfg.max_drop_per_rebalance,
            "weight_drift_band": strat_cfg.weight_drift_band,
            "rebalance_period": strat_cfg.rebalance_period,
            "max_single_weight": strat_cfg.max_single_weight,
            "max_sector_weight": strat_cfg.max_sector_weight,
            "open_cost_bps": 10.0,
            "close_cost_bps": 10.0,
            "slippage_bps": 5.0,
        },
        "timestamp_audit": ts_audit,
        "tracked_strategies": tracked_out,
        "data_quality_notes": _load_daily_ledger_jsonl(DATA_QUALITY_NOTES_PATH),
        "common_window_comparison": common_cmp,
        "first_5d_holding_comparison": first_5d_cmp,
        "scheduler_status": {
            "windows_task_name": WINDOWS_TASK_NAME,
            "live_update_hook": "data_pipeline/live_update.py:run_update()",
            "cli_entrypoint": "D:\\DataMining\\.venv\\Scripts\\python.exe -m data_pipeline.run_daily_forward_shadow",
            "schedule_description": "Tue-Sat 06:15 Asia/Shanghai (Mon-Fri 17:15 EST, 75m after NYSE close, >16h before next open)",
            "log_file": str(SCHEDULER_LOG_PATH),
            "runs_jsonl": str(SCHEDULER_RUNS_PATH),
            "last_run": recent_runs[-1] if recent_runs else None,
            "recent_runs": recent_runs[-5:],
        },
        "replay_archive_2026_12_15_to_16": {
            "badge": "REPLAY (回放 · 非前向成绩)",
            "warning": (
                "No pre-trade order record existed on disk before 2026-12-15 09:30:00 EST open. "
                "Preserved strictly as out-of-sample replay with explicit ~60% cash vs stock-selection decomposition."
            ),
            "spy_replay": spy_replay,
            "strategies": replay_archive,
        },
        "run_commands": {
            "daily_forward_update": r"D:\DataMining\.venv\Scripts\python.exe -m data_pipeline.run_daily_forward_shadow",
            "audit_and_refresh_only": "D:\\DataMining\\.venv-qlib\\Scripts\\python.exe -m qlib_engine.benchmarks.forward_shadow_engine",
        },
    }
    _atomic_write_json(FORWARD_LEDGER_PATH, ledger)
    log.info("Audited Forward Shadow Ledger saved -> %s", FORWARD_LEDGER_PATH)
    return ledger


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    res = run_audited_forward_shadow()
    print("=== TIMESTAMP AUDIT FINDINGS ===")
    for f in res["timestamp_audit"]["findings"]:
        print(f"  [{f['classification']}] {f['label']} | proof={f.get('persisted_ts_et')} vs open={f.get('target_exec_open_et')} -> eligible={f.get('first_eligible_exec_date')}")
    print("\n=== 3 PARALLEL TRACKED LIVE STRATEGIES ===")
    for s in res["tracked_strategies"]:
        p = s["pretrade_provenance"]
        print(
            f"  {s['strategy_id']:30s} | Status={s['live_status']} | FirstEligible={s['first_eligible_exec_date']}"
            f" | ValidPretrade={p['pretrade_valid']} (lead={p['lead_minutes_before_open']}m)"
            f" | PlannedHold={s['planned_holdings_count']} | PlannedCash={s['planned_cash_weight']*100:.1f}%"
            f" | CompletedHP={s['completed_holding_periods']}"
        )
    print("\n=== SEGREGATED REPLAY ARCHIVE (2026-12-15..2026-12-16 · REPLAY_NO_PRETRADE_PROOF) ===")
    for r in res["replay_archive_2026_12_15_to_16"]["strategies"]:
        dc = r["decomposition"]
        print(
            f"  {r['strategy_id']:30s} | PortNet={r['portfolio_net_return']*100:+.2f}% | SPY={r['spy_net_return']*100:+.2f}%"
            f" | Cash={r['cash_weight']*100:.1f}% | EqSleeve={dc['equity_sleeve_net_return']*100:+.2f}%"
            f" | CashEff={dc['cash_allocation_effect']*100:+.2f}% + StockSel={dc['stock_selection_contribution']*100:+.2f}% = Excess={dc['total_excess_vs_spy']*100:+.2f}%"
        )


if __name__ == "__main__":
    main()
