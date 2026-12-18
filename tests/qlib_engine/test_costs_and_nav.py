"""Automated tests for independent transaction fee & slippage accounting, NAV conservation, and hard weight limits."""
from __future__ import annotations

import numpy as np
import pytest

from qlib_engine import config as C
from qlib_engine.backtest.analytics import build_backtest_report
from qlib_engine.backtest.runner import run_qlib_backtest
from qlib_engine.workflow.schema import BacktestConfig, ExperimentConfig, SignalConfig, StrategyConfig


def _run(fee_bps: float, slip_bps: float, max_single: float = 0.10, max_sector: float = 0.30, top_k: int = 12):
    cfg = ExperimentConfig(
        experiment_name="test_costs",
        run_name=f"fee{fee_bps}_slip{slip_bps}",
        signal=SignalConfig(model_id="ridge|enhanced", signal_mode="pure_alpha"),
        strategy=StrategyConfig(
            name="topk_inv_vol",
            top_k=top_k,
            rebalance_period=5,
            rebalance_offset=0,
            max_single_weight=max_single,
            max_sector_weight=max_sector,
        ),
        backtest=BacktestConfig(
            start_time="2024-01-03",
            end_time="2024-06-28",
            account=1_000_000.0,
            deal_price="open",
            open_cost_bps=fee_bps,
            close_cost_bps=fee_bps,
            slippage_bps=slip_bps,
            signal_shift_days=1,
        ),
    )
    out = run_qlib_backtest(cfg)
    rep = build_backtest_report(out)
    return out, rep


def test_nav_conservation_and_zero_friction_identity():
    out, rep = _run(fee_bps=0.0, slip_bps=0.0)
    m = rep["metrics"]
    nav_df = rep["nav_df"]

    assert m["total_commission_usd"] == pytest.approx(0.0, abs=1e-6)
    assert m["total_slippage_usd"] == pytest.approx(0.0, abs=1e-6)
    assert m["total_return"] == pytest.approx(m["gross_total_return"], abs=1e-5)

    # Every day: account_usd == cash_usd + stock_value_usd, and nav_net == account_usd / initial
    diff_acct = np.max(np.abs(nav_df["account_usd"] - (nav_df["cash_usd"] + nav_df["stock_value_usd"])))
    assert diff_acct < 0.05
    assert nav_df["nav_net"].iloc[-1] == pytest.approx(nav_df["account_usd"].iloc[-1] / 1_000_000.0, abs=1e-5)


def test_independent_commission_and_slippage_monotonicity():
    _, r_0_0 = _run(fee_bps=0.0, slip_bps=0.0)
    out_10_0, r_10_0 = _run(fee_bps=10.0, slip_bps=0.0)
    out_10_5, r_10_5 = _run(fee_bps=10.0, slip_bps=5.0)
    _, r_50_5 = _run(fee_bps=50.0, slip_bps=5.0)

    # Strictly decreasing net return as fees or slippage rise
    assert r_0_0["metrics"]["total_return"] > r_10_0["metrics"]["total_return"]
    assert r_10_0["metrics"]["total_return"] > r_10_5["metrics"]["total_return"]
    assert r_10_5["metrics"]["total_return"] > r_50_5["metrics"]["total_return"]

    # Independent zero slippage in (10, 0) vs strictly positive slippage in (10, 5)
    assert r_10_0["metrics"]["total_slippage_usd"] == pytest.approx(0.0, abs=1e-6)
    assert r_10_0["metrics"]["total_commission_usd"] > 1_000.0
    assert r_10_5["metrics"]["total_slippage_usd"] > 500.0

    # Verify per-order fill price reflects exact +/- 5 bps slippage around open ref_price
    for o in out_10_5.executed_orders[:20]:
        expected_mult = 1.0005 if o["side"] == "BUY" else 0.9995
        assert o["deal_price"] == pytest.approx(o["ref_price"] * expected_mult, rel=1e-4)
        assert o["commission_usd"] == pytest.approx(o["trade_value_usd"] * 0.0010, rel=1e-4)


def test_live_backtest_enforces_hard_caps_and_retains_cash_when_tight():
    """Tight caps (max_single=5%, max_sector=15%, top_k=10 -> max possible 50% invested) must hold >= 50% cash."""
    out, rep = _run(fee_bps=10.0, slip_bps=5.0, max_single=0.05, max_sector=0.15, top_k=10)
    m = rep["metrics"]
    assert m["target_max_single_weight"] <= 0.05 + 1e-6
    assert m["target_max_sector_weight"] <= 0.15 + 1e-6
    assert m["avg_cash_weight"] >= 0.48
    assert m["cash_retention_rebalances"] == len(out.rebalance_audit)
