"""Automated reproducibility tests for YAML-driven Qlib Workflow + MLflow Recorder experiments."""
from __future__ import annotations

import numpy as np
import pytest

from qlib_engine.workflow.experiment import (
    compare_experiments,
    get_experiment_detail,
    reproduce_experiment,
    run_recorded_experiment,
)
from qlib_engine.workflow.schema import BacktestConfig, ExperimentConfig, SignalConfig, StrategyConfig


def test_workflow_recorder_exact_reproducibility():
    cfg = ExperimentConfig(
        experiment_name="alphapulse_test_repro",
        run_name="repro_baseline_ridge",
        description="Deterministic reproducibility verification run.",
        signal=SignalConfig(model_id="ridge|enhanced", signal_mode="pure_alpha"),
        strategy=StrategyConfig(
            name="topk_inv_vol",
            top_k=12,
            rebalance_period=5,
            rebalance_offset=0,
            max_single_weight=0.10,
            max_sector_weight=0.30,
        ),
        backtest=BacktestConfig(
            start_time="2024-01-03",
            end_time="2024-06-28",
            account=1_000_000.0,
            deal_price="open",
            open_cost_bps=10.0,
            close_cost_bps=10.0,
            slippage_bps=5.0,
            signal_shift_days=1,
        ),
        tags={"suite": "pytest_repro"},
    )

    r1 = run_recorded_experiment(cfg)
    r2 = reproduce_experiment(r1["run_id"])

    assert r1["run_id"] != r2["run_id"]
    assert r1["data_version"] == r2["data_version"]
    for key in (
        "total_return",
        "cagr",
        "sharpe",
        "max_drawdown",
        "total_commission_usd",
        "total_slippage_usd",
        "trade_count",
        "final_account_usd",
    ):
        assert r1["metrics"][key] == pytest.approx(r2["metrics"][key], abs=1e-9), f"Mismatch on {key}"

    d1 = get_experiment_detail(r1["run_id"])
    d2 = get_experiment_detail(r2["run_id"])
    nav1 = np.array([row["nav_net"] for row in d1["nav"]])
    nav2 = np.array([row["nav_net"] for row in d2["nav"]])
    np.testing.assert_allclose(nav1, nav2, atol=1e-12)

    cmp = compare_experiments([r1["run_id"], r2["run_id"]])
    assert len(cmp["runs"]) == 2
    assert len(cmp["dates"]) == len(nav1)
