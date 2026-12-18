r"""Stage 5 Acceptance Experiment: Fixed-99 vs Dynamic Sector Top-9 PIT vs Dynamic S&P 500 PIT.

Strict anti-shortcut guarantee:
- NEVER reuses legacy fixed_99 predictions for dynamic universes.
- Runs identical PIT feature computation (`pit_data.features.build_universe_feature_dataset`) and
  expanding-window walk-forward training (`Ridge`, `LightGBM`, `Ensemble` for 24-factor Benchmark
  and 32-factor Enhanced) INDEPENDENTLY for each of:
    1. `fixed_99`        (static 99 leaders — survivorship-biased control)
    2. `sector_top9_pit` (quarterly PIT market-cap top-9 per active PIT sector)
    3. `sp500_pit`       (full 2010-2026 dynamic S&P 500 constituents)
- Syncs the PIT Lakehouse into Qlib REG_US binaries (`sync_lakehouse_to_qlib`) and runs all
  strategies through the NATIVE Microsoft Qlib backtest engine + MLflow Recorder under identical
  institutional cost assumptions (T-1 close -> T open, 10 bps fee + 5 bps slippage per side,
  10% single-stock / 30% sector hard caps retaining cash).

Usage:
    # Step 1 (main .venv): build features & retrain models for all 3 universes
    D:\DataMining\.venv\Scripts\python.exe -m qlib_engine.benchmarks.run_universe_comparison --phase train
    # Step 2 (.venv-qlib): sync Qlib binaries & run all native Qlib backtests + save comparison report
    D:\DataMining\.venv-qlib\Scripts\python.exe -m qlib_engine.benchmarks.run_universe_comparison --phase backtest
"""
from __future__ import annotations

import argparse
import json
import logging
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd

from pit_data.catalog import LakehouseCatalog
from pit_data.store import PITDataStore

log = logging.getLogger("qlib_engine.benchmarks.universe_comparison")

UNIVERSES: tuple[str, ...] = ("fixed_99", "sector_top9_pit", "sp500_pit")
COMPARE_MODELS: tuple[tuple[str, str, str], ...] = (
    ("ridge|enhanced", "topk_inv_vol", "Ridge Enhanced (32 PIT factors)"),
    ("lgb|enhanced", "topk_inv_vol", "LightGBM Enhanced (32 PIT factors)"),
    ("ensemble|enhanced", "topk_inv_vol", "Ensemble Enhanced (32 PIT factors)"),
    ("equal_weight", "equal_weight_universe", "Equal Weight Universe (Pure Bias Baseline)"),
)


def run_train_phase(universes: tuple[str, ...] = UNIVERSES) -> dict[str, Any]:
    """Build PIT features and train independent walk-forward models for every universe."""
    from pit_data.features import build_universe_feature_dataset, train_walk_forward_models
    from qlib_engine.data.pit_bridge import assign_qlib_codes

    store = PITDataStore()
    cat = store.catalog
    snap = cat.get_snapshot("latest")
    snap_id = snap["snapshot_id"] if snap else "unsnapshotted"
    sm = cat.read_table("security_master")
    sid_to_code = assign_qlib_codes(sm)

    train_summary: dict[str, Any] = {
        "snapshot_id": snap_id,
        "trained_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "universes": {},
    }

    for uid in universes:
        log.info("=== Training Phase: %s (snapshot=%s) ===", uid, snap_id)
        dataset, ds_path = build_universe_feature_dataset(uid, store=store, snapshot_id=snap_id)
        preds_df, model_metrics, pred_path = train_walk_forward_models(
            dataset=dataset,
            universe_id=uid,
            snapshot_id=snap_id,
            sid_to_qlib_code=sid_to_code,
            oos_years=(2024, 2025, 2026),
            purge_days=7,
            catalog=cat,
        )
        train_summary["universes"][uid] = {
            "dataset_path": str(ds_path),
            "predictions_path": str(pred_path),
            "dataset_rows": int(len(dataset)),
            "unique_securities": int(dataset["security_id"].nunique()),
            "oos_prediction_rows": int(len(preds_df)),
            "model_metrics": model_metrics,
        }

    cat.reports_root.mkdir(parents=True, exist_ok=True)
    out_p = cat.reports_root / "universe_training_summary.json"
    out_p.write_text(json.dumps(train_summary, indent=2), encoding="utf-8")
    log.info("Saved training summary -> %s", out_p)
    return train_summary


def run_backtest_phase(
    universes: tuple[str, ...] = UNIVERSES,
    start_time: str = "2024-01-03",
    end_time: str = "2026-11-18",
    top_k: int = 12,
    open_cost_bps: float = 10.0,
    close_cost_bps: float = 10.0,
    slippage_bps: float = 5.0,
) -> dict[str, Any]:
    """Sync PIT Lakehouse to Qlib and execute matched-assumption backtests across all 3 universes."""
    from qlib_engine.backtest.runner import ensure_qlib_initialized
    from qlib_engine.data.pit_bridge import sync_lakehouse_to_qlib
    from qlib_engine.workflow.experiment import run_recorded_experiment
    from qlib_engine.workflow.schema import BacktestConfig, ExperimentConfig, SignalConfig, StrategyConfig

    cat = LakehouseCatalog()
    snap = cat.get_snapshot("latest")
    snap_id = snap["snapshot_id"] if snap else "unsnapshotted"
    dq_status = snap.get("dq_status", "UNKNOWN") if snap else "UNKNOWN"

    log.info("=== Syncing PIT Lakehouse snapshot %s -> Qlib REG_US ===", snap_id)
    bridge_state = sync_lakehouse_to_qlib(snapshot_id=snap_id, force=True)
    ensure_qlib_initialized(force_reinit=True)

    train_sum_path = cat.reports_root / "universe_training_summary.json"
    train_sum = json.loads(train_sum_path.read_text(encoding="utf-8")) if train_sum_path.exists() else {}
    cov_path = cat.reports_root / "coverage_audit.json"
    cov_audit = json.loads(cov_path.read_text(encoding="utf-8")) if cov_path.exists() else {}

    summary_rows: list[dict[str, Any]] = []
    by_universe: dict[str, Any] = {}

    for uid in universes:
        u_train = (train_sum.get("universes") or {}).get(uid) or {}
        pred_file = u_train.get("predictions_path") or str(cat.features_root / uid / snap_id / "oos_predictions.parquet")
        model_metrics = u_train.get("model_metrics") or {}
        by_universe[uid] = {
            "unique_securities_trained": u_train.get("unique_securities"),
            "predictions_file": pred_file,
            "runs": {},
        }

        for model_id, strategy_name, label in COMPARE_MODELS:
            is_ew = model_id == "equal_weight"
            cfg = ExperimentConfig(
                experiment_name="alphapulse_pit_universe_comparison",
                run_name=f"{uid}__{model_id.replace('|', '_')}__{strategy_name}",
                description=f"Phase 2 PIT comparison: {uid} | {label}",
                universe=uid,
                data_snapshot_id=snap_id,
                dq_status=dq_status,
                signal=SignalConfig(
                    model_id=model_id,
                    predictions_file=pred_file,
                    signal_mode="pure_alpha",
                    model_version=f"pit_{uid}_{snap_id[:16]}",
                ),
                strategy=StrategyConfig(
                    name=strategy_name,
                    top_k=top_k,
                    rebalance_period=5,
                    rebalance_offset=0,
                    max_single_weight=0.10,
                    max_sector_weight=0.30,
                ),
                backtest=BacktestConfig(
                    start_time=start_time,
                    end_time=end_time,
                    deal_price="open",
                    open_cost_bps=open_cost_bps,
                    close_cost_bps=close_cost_bps,
                    slippage_bps=slippage_bps,
                    signal_shift_days=1,
                ),
                tags={"suite": "phase2_pit_universe_comparison", "universe_id": uid},
            )
            log.info("Running Qlib backtest: universe=%s model=%s strategy=%s", uid, model_id, strategy_name)
            res = run_recorded_experiment(cfg)
            m = res["metrics"]
            mm = model_metrics.get(model_id) or {}
            row = {
                "universe_id": uid,
                "model_id": model_id,
                "label": label,
                "strategy": strategy_name,
                "run_id": res["run_id"],
                "snapshot_id": snap_id,
                "dq_status": dq_status,
                "mean_rank_ic": mm.get("mean_rank_ic") if not is_ew else None,
                "icir": mm.get("icir") if not is_ew else None,
                "total_return": m.get("total_return"),
                "cagr": m.get("cagr"),
                "ann_vol": m.get("ann_vol"),
                "sharpe": m.get("sharpe"),
                "sortino": m.get("sortino"),
                "max_drawdown": m.get("max_drawdown"),
                "excess_return_vs_spy": m.get("excess_return_vs_spy"),
                "avg_rebalance_turnover": m.get("avg_rebalance_turnover"),
                "avg_cash_weight": m.get("avg_cash_weight"),
                "total_friction_usd": m.get("total_friction_usd"),
            }
            summary_rows.append(row)
            by_universe[uid]["runs"][model_id] = row

    # Compute explicit fixed_99 minus dynamic PIT delta diagnostics
    def _get(u: str, m: str, k: str) -> float | None:
        return (by_universe.get(u, {}).get("runs", {}).get(m) or {}).get(k)

    deltas = {}
    for m_id, _, _ in COMPARE_MODELS:
        f_cagr = _get("fixed_99", m_id, "cagr")
        t9_cagr = _get("sector_top9_pit", m_id, "cagr")
        sp_cagr = _get("sp500_pit", m_id, "cagr")
        f_sh = _get("fixed_99", m_id, "sharpe")
        t9_sh = _get("sector_top9_pit", m_id, "sharpe")
        sp_sh = _get("sp500_pit", m_id, "sharpe")
        deltas[m_id] = {
            "fixed99_minus_sector_top9_pit_cagr_pct": round((f_cagr - t9_cagr) * 100.0, 2)
            if (f_cagr is not None and t9_cagr is not None)
            else None,
            "fixed99_minus_sp500_pit_cagr_pct": round((f_cagr - sp_cagr) * 100.0, 2)
            if (f_cagr is not None and sp_cagr is not None)
            else None,
            "fixed99_minus_sector_top9_pit_sharpe": round(f_sh - t9_sh, 3)
            if (f_sh is not None and t9_sh is not None)
            else None,
            "fixed99_minus_sp500_pit_sharpe": round(f_sh - sp_sh, 3)
            if (f_sh is not None and sp_sh is not None)
            else None,
        }

    report = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "snapshot_id": snap_id,
        "dq_status": dq_status,
        "qlib_bridge": bridge_state,
        "backtest_assumptions": {
            "period": f"{start_time} to {end_time}",
            "deal_price": "open (T-1 close signal -> T open execution)",
            "open_cost_bps": open_cost_bps,
            "close_cost_bps": close_cost_bps,
            "slippage_bps": slippage_bps,
            "top_k": top_k,
            "rebalance_period": 5,
            "caps": "10% max single stock / 30% max sector (retain cash on bind)",
        },
        "summary_note": (
            "Each universe (`fixed_99`, `sector_top9_pit`, `sp500_pit`) independently rebuilt all 32 PIT features, "
            "retrained expanding-window Ridge/LightGBM/Ensemble models with 7-day purge gaps, and executed inside "
            "Qlib REG_US under identical 10 bps fee + 5 bps slippage assumptions. Comparing fixed_99 vs dynamic PIT "
            "universes directly isolates survivorship bias and breadth expansion effects."
        ),
        "summary_rows": summary_rows,
        "by_universe": by_universe,
        "survivorship_deltas": deltas,
        "coverage_and_bias_audit": cov_audit.get("survivorship_bias_analysis", {}),
    }
    out_p = cat.reports_root / "universe_comparison_report.json"
    out_p.write_text(json.dumps(report, indent=2, default=str), encoding="utf-8")
    # Also copy into Qlib benchmarks dir for Research Lab access
    q_bench = Path("D:/DataMining/data/qlib/benchmarks/universe_comparison_report.json")
    q_bench.parent.mkdir(parents=True, exist_ok=True)
    q_bench.write_text(json.dumps(report, indent=2, default=str), encoding="utf-8")
    log.info("Saved 3-universe comparison report -> %s", out_p)
    return report


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", choices=["train", "backtest"], required=True)
    args = ap.parse_args()
    if args.phase == "train":
        run_train_phase()
    else:
        run_backtest_phase()


if __name__ == "__main__":
    main()
