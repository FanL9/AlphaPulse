"""Batch runner for AlphaPulse × Qlib acceptance validation suites.

Executes and persists (via Qlib Workflow & MLflow Recorder, ZERO fabricated numbers):
  1. 8-Group Acceptance Benchmarks (Ridge/LGBM/Ensemble × Benchmark/Enhanced + Equal Weight + SPY)
  2. Transaction Cost Sensitivity (0, 5, 10, 25, 50 bps commission/side with independent slippage control)
  3. 5 Start-Date Offset Robustness (rebalance_offset = 0, 1, 2, 3, 4)
  4. Portfolio Strategy Comparison (TopK-Equal, TopK-InvVol, TopK-HRP, TopK-MVO, Native TopkDropout)
  5. Dynamic CAPM Independent Variable Audit (raw_pred vs pure_alpha vs dynamic_capm, signal + backtest)
  6. Legacy `portfolio/backtest.py` Cross-Validation (matched close-to-close + institutional T+1 open)
"""
from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from qlib_engine import config as C
from qlib_engine.backtest.cross_validate import run_legacy_cross_validation
from qlib_engine.signals.alignment import audit_dynamic_capm_impact
from qlib_engine.signals.loader import load_signal_panel
from qlib_engine.workflow.experiment import run_recorded_experiment
from qlib_engine.workflow.schema import BacktestConfig, ExperimentConfig, SignalConfig, StrategyConfig, load_experiment_yaml


def run_acceptance_8groups(provider_uri: Path | str = C.QLIB_PROVIDER_URI) -> list[dict[str, Any]]:
    exp_dir = C.CONFIGS_DIR / "experiments"
    yamls = sorted(exp_dir.glob("*.yaml"))
    results = []
    for yp in yamls:
        cfg = load_experiment_yaml(yp)
        res = run_recorded_experiment(cfg, provider_uri=provider_uri)
        results.append(
            {
                "run_id": res["run_id"],
                "run_name": res["run_name"],
                "model_id": res["model_id"],
                "model_label": res["model_label"],
                "feature_set": res["feature_set"],
                "n_factors": len(res.get("factors", [])),
                "strategy": res["strategy"],
                "metrics": res["metrics"],
            }
        )
    return results


def run_cost_sensitivity(
    model_id: str = "ridge|enhanced",
    fee_grid_bps: tuple[float, ...] = (0.0, 5.0, 10.0, 25.0, 50.0),
    slippage_levels_bps: tuple[float, ...] = (0.0, 5.0),
    provider_uri: Path | str = C.QLIB_PROVIDER_URI,
) -> list[dict[str, Any]]:
    rows = []
    for slip in slippage_levels_bps:
        for fee in fee_grid_bps:
            cfg = ExperimentConfig(
                experiment_name="alphapulse_cost_sensitivity",
                run_name=f"cost_fee{int(fee)}_slip{int(slip)}_{model_id.replace('|', '_')}",
                description=f"Cost sensitivity: {fee} bps commission/side + {slip} bps independent slippage/side.",
                signal=SignalConfig(model_id=model_id, signal_mode="pure_alpha"),
                strategy=StrategyConfig(
                    name="topk_inv_vol",
                    top_k=C.DEFAULT_TOP_K,
                    rebalance_period=C.DEFAULT_REBALANCE_PERIOD,
                    rebalance_offset=0,
                    max_single_weight=C.DEFAULT_MAX_SINGLE_WEIGHT,
                    max_sector_weight=C.DEFAULT_MAX_SECTOR_WEIGHT,
                ),
                backtest=BacktestConfig(
                    start_time="2024-01-03",
                    end_time="2026-11-18",
                    account=C.DEFAULT_ACCOUNT,
                    deal_price="open",
                    open_cost_bps=fee,
                    close_cost_bps=fee,
                    slippage_bps=slip,
                    signal_shift_days=1,
                ),
                tags={"suite": "cost_sensitivity", "fee_bps": str(int(fee)), "slippage_bps": str(int(slip))},
            )
            res = run_recorded_experiment(cfg, provider_uri=provider_uri)
            m = res["metrics"]
            rows.append(
                {
                    "run_id": res["run_id"],
                    "model_id": model_id,
                    "commission_bps_per_side": fee,
                    "slippage_bps_per_side": slip,
                    "total_return": m.get("total_return"),
                    "cagr": m.get("cagr"),
                    "sharpe": m.get("sharpe"),
                    "max_drawdown": m.get("max_drawdown"),
                    "excess_return_vs_spy": m.get("excess_return_vs_spy"),
                    "total_commission_usd": m.get("total_commission_usd"),
                    "total_slippage_usd": m.get("total_slippage_usd"),
                    "total_friction_usd": m.get("total_friction_usd"),
                    "annualized_turnover": m.get("annualized_turnover"),
                }
            )
    return rows


def run_start_date_offset_robustness(
    model_id: str = "ridge|enhanced",
    rebalance_period: int = 5,
    provider_uri: Path | str = C.QLIB_PROVIDER_URI,
) -> dict[str, Any]:
    rows = []
    for offset in range(rebalance_period):
        cfg = ExperimentConfig(
            experiment_name="alphapulse_offset_robustness",
            run_name=f"offset_{offset}_{model_id.replace('|', '_')}",
            description=f"5-day rebalance start-date robustness check (phase offset {offset}/{rebalance_period - 1}).",
            signal=SignalConfig(model_id=model_id, signal_mode="pure_alpha"),
            strategy=StrategyConfig(
                name="topk_inv_vol",
                top_k=C.DEFAULT_TOP_K,
                rebalance_period=rebalance_period,
                rebalance_offset=offset,
                max_single_weight=C.DEFAULT_MAX_SINGLE_WEIGHT,
                max_sector_weight=C.DEFAULT_MAX_SECTOR_WEIGHT,
            ),
            backtest=BacktestConfig(
                start_time="2024-01-03",
                end_time="2026-11-18",
                account=C.DEFAULT_ACCOUNT,
                deal_price="open",
                open_cost_bps=C.DEFAULT_OPEN_COST_BPS,
                close_cost_bps=C.DEFAULT_CLOSE_COST_BPS,
                slippage_bps=C.DEFAULT_SLIPPAGE_BPS,
                signal_shift_days=1,
            ),
            tags={"suite": "offset_robustness", "offset": str(offset)},
        )
        res = run_recorded_experiment(cfg, provider_uri=provider_uri)
        m = res["metrics"]
        first_trade = res["rebalance_audit"][0]["trade_date"] if res.get("rebalance_audit") else ""
        rows.append(
            {
                "run_id": res["run_id"],
                "offset": offset,
                "first_rebalance_date": first_trade,
                "total_return": m.get("total_return"),
                "cagr": m.get("cagr"),
                "sharpe": m.get("sharpe"),
                "max_drawdown": m.get("max_drawdown"),
                "excess_return_vs_spy": m.get("excess_return_vs_spy"),
                "avg_rebalance_turnover": m.get("avg_rebalance_turnover"),
                "total_friction_usd": m.get("total_friction_usd"),
            }
        )

    cagrs = [r["cagr"] for r in rows if r["cagr"] is not None]
    sharpes = [r["sharpe"] for r in rows if r["sharpe"] is not None]
    rets = [r["total_return"] for r in rows if r["total_return"] is not None]
    return {
        "model_id": model_id,
        "rebalance_period": rebalance_period,
        "offsets": rows,
        "summary": {
            "mean_total_return": round(float(np.mean(rets)), 6) if rets else 0.0,
            "std_total_return": round(float(np.std(rets, ddof=1)), 6) if len(rets) > 1 else 0.0,
            "min_total_return": round(float(np.min(rets)), 6) if rets else 0.0,
            "max_total_return": round(float(np.max(rets)), 6) if rets else 0.0,
            "mean_cagr": round(float(np.mean(cagrs)), 6) if cagrs else 0.0,
            "std_cagr": round(float(np.std(cagrs, ddof=1)), 6) if len(cagrs) > 1 else 0.0,
            "mean_sharpe": round(float(np.mean(sharpes)), 4) if sharpes else 0.0,
            "std_sharpe": round(float(np.std(sharpes, ddof=1)), 4) if len(sharpes) > 1 else 0.0,
            "min_sharpe": round(float(np.min(sharpes)), 4) if sharpes else 0.0,
            "max_sharpe": round(float(np.max(sharpes)), 4) if sharpes else 0.0,
        },
    }


def run_strategy_suite(
    model_id: str = "ridge|enhanced",
    provider_uri: Path | str = C.QLIB_PROVIDER_URI,
) -> list[dict[str, Any]]:
    strategies = ("topk_equal", "topk_inv_vol", "topk_hrp", "topk_mvo", "topk_dropout")
    rows = []
    for strat in strategies:
        cfg = ExperimentConfig(
            experiment_name="alphapulse_strategy_comparison",
            run_name=f"strat_{strat}_{model_id.replace('|', '_')}",
            description=f"Portfolio construction comparison: {strat} on {model_id}.",
            signal=SignalConfig(model_id=model_id, signal_mode="pure_alpha"),
            strategy=StrategyConfig(
                name=strat,
                top_k=C.DEFAULT_TOP_K,
                n_drop=4,
                rebalance_period=C.DEFAULT_REBALANCE_PERIOD,
                rebalance_offset=0,
                max_single_weight=C.DEFAULT_MAX_SINGLE_WEIGHT,
                max_sector_weight=C.DEFAULT_MAX_SECTOR_WEIGHT,
            ),
            backtest=BacktestConfig(
                start_time="2024-01-03",
                end_time="2026-11-18",
                account=C.DEFAULT_ACCOUNT,
                deal_price="open",
                open_cost_bps=C.DEFAULT_OPEN_COST_BPS,
                close_cost_bps=C.DEFAULT_CLOSE_COST_BPS,
                slippage_bps=C.DEFAULT_SLIPPAGE_BPS,
                signal_shift_days=1,
            ),
            tags={"suite": "strategy_comparison", "strategy": strat},
        )
        res = run_recorded_experiment(cfg, provider_uri=provider_uri)
        rows.append(
            {
                "run_id": res["run_id"],
                "strategy": strat,
                "model_id": model_id,
                "metrics": res["metrics"],
            }
        )
    return rows


def run_dynamic_capm_audit_suite(
    model_id: str = "ridge|enhanced",
    provider_uri: Path | str = C.QLIB_PROVIDER_URI,
) -> dict[str, Any]:
    """Evaluate raw_pred vs pure_alpha vs dynamic_capm both at signal level and full Qlib backtest level."""
    panel = load_signal_panel(model_id=model_id)
    signal_audit = audit_dynamic_capm_impact(panel, top_k=C.DEFAULT_TOP_K)

    backtest_rows = []
    for strat in ("topk_inv_vol", "topk_mvo"):
        for mode in ("raw_pred", "pure_alpha", "dynamic_capm"):
            cfg = ExperimentConfig(
                experiment_name="alphapulse_dynamic_capm_audit",
                run_name=f"capm_{mode}_{strat}_{model_id.replace('|', '_')}",
                description=f"Dynamic CAPM independent variable check: mode={mode}, strategy={strat}.",
                signal=SignalConfig(model_id=model_id, signal_mode=mode),
                strategy=StrategyConfig(
                    name=strat,
                    top_k=C.DEFAULT_TOP_K,
                    rebalance_period=C.DEFAULT_REBALANCE_PERIOD,
                    rebalance_offset=0,
                    max_single_weight=C.DEFAULT_MAX_SINGLE_WEIGHT,
                    max_sector_weight=C.DEFAULT_MAX_SECTOR_WEIGHT,
                ),
                backtest=BacktestConfig(
                    start_time="2024-01-03",
                    end_time="2026-11-18",
                    account=C.DEFAULT_ACCOUNT,
                    deal_price="open",
                    open_cost_bps=C.DEFAULT_OPEN_COST_BPS,
                    close_cost_bps=C.DEFAULT_CLOSE_COST_BPS,
                    slippage_bps=C.DEFAULT_SLIPPAGE_BPS,
                    signal_shift_days=1,
                ),
                tags={"suite": "dynamic_capm_audit", "signal_mode": mode, "strategy": strat},
            )
            res = run_recorded_experiment(cfg, provider_uri=provider_uri)
            m = res["metrics"]
            backtest_rows.append(
                {
                    "run_id": res["run_id"],
                    "strategy": strat,
                    "signal_mode": mode,
                    "total_return": m.get("total_return"),
                    "cagr": m.get("cagr"),
                    "sharpe": m.get("sharpe"),
                    "max_drawdown": m.get("max_drawdown"),
                    "mean_rank_ic": m.get("mean_rank_ic"),
                    "rmse_5d": m.get("rmse_5d"),
                    "mae_5d": m.get("mae_5d"),
                    "avg_rebalance_turnover": m.get("avg_rebalance_turnover"),
                    "total_friction_usd": m.get("total_friction_usd"),
                }
            )

    return {
        "model_id": model_id,
        "signal_level_audit": signal_audit,
        "backtest_comparison": backtest_rows,
    }


def run_all_validation_suites(provider_uri: Path | str = C.QLIB_PROVIDER_URI) -> dict[str, Any]:
    C.ensure_runtime_dirs()
    print("[1/6] Running 8-group acceptance benchmarks...")
    groups8 = run_acceptance_8groups(provider_uri=provider_uri)
    print("[2/6] Running transaction cost sensitivity (0/5/10/25/50 bps × 0/5 bps slippage)...")
    cost_sens = run_cost_sensitivity(provider_uri=provider_uri)
    print("[3/6] Running 5 start-date offset robustness checks...")
    offsets = run_start_date_offset_robustness(provider_uri=provider_uri)
    print("[4/6] Running strategy comparison (Equal / InvVol / HRP / MVO / TopkDropout)...")
    strategies = run_strategy_suite(provider_uri=provider_uri)
    print("[5/6] Running dynamic CAPM independent variable audit...")
    capm_audit = run_dynamic_capm_audit_suite(provider_uri=provider_uri)
    print("[6/6] Running legacy portfolio/backtest.py cross-validation...")
    cross_val = run_legacy_cross_validation(model_id="ridge|enhanced", top_k=12, cost_bps=10.0, provider_uri=provider_uri)

    bundle = {
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "acceptance_8groups": groups8,
        "cost_sensitivity": cost_sens,
        "start_date_offsets": offsets,
        "strategy_comparison": strategies,
        "dynamic_capm_audit": capm_audit,
        "legacy_cross_validation": cross_val,
    }
    out_file = C.BENCHMARKS_DIR / "validation_report.json"
    out_file.write_text(json.dumps(bundle, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Saved full validation report -> {out_file}")
    return bundle


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run AlphaPulse × Qlib acceptance & validation suites")
    parser.add_argument(
        "--suite",
        choices=["all", "8groups", "cost", "offsets", "strategies", "capm", "crossval"],
        default="all",
    )
    args = parser.parse_args(argv)
    if args.suite == "all":
        res = run_all_validation_suites()
    elif args.suite == "8groups":
        res = run_acceptance_8groups()
    elif args.suite == "cost":
        res = run_cost_sensitivity()
    elif args.suite == "offsets":
        res = run_start_date_offset_robustness()
    elif args.suite == "strategies":
        res = run_strategy_suite()
    elif args.suite == "capm":
        res = run_dynamic_capm_audit_suite()
    else:
        res = run_legacy_cross_validation()
    print(json.dumps(res if args.suite != "all" else {"generated_at": res["generated_at"], "groups": len(res["acceptance_8groups"])}, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
