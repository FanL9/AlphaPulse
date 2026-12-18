"""Automated look-ahead / future-leakage tests for Qlib strategies, execution, and dynamic CAPM."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from qlib_engine import config as C
from qlib_engine.backtest.runner import run_qlib_backtest
from qlib_engine.data.adapter import QlibUSDataAdapter
from qlib_engine.signals.alignment import (
    compute_point_in_time_beta_60d,
    compute_point_in_time_spy_drift_5d,
)
from qlib_engine.signals.loader import load_signal_panel
from qlib_engine.workflow.schema import BacktestConfig, ExperimentConfig, SignalConfig, StrategyConfig


def test_strict_three_date_lineage_and_future_perturbation_invariance(tmp_path: Path):
    """Perturbing all prices and signals AFTER date T must leave all rebalance target weights on/before T+1 open IDENTICAL."""
    # Build two isolated mini Qlib stores over 2023-06-01 .. 2024-04-30
    raw = pd.read_parquet(C.RAW_PRICES_FILE)
    sub_px = raw[(raw["date"] >= "2023-06-01") & (raw["date"] <= "2024-04-30")].copy()
    cut_signal_date = pd.Timestamp("2024-02-15")  # Last unperturbed signal date
    cut_trade_date = pd.Timestamp("2024-02-16")   # Next trading day open execution

    # Perturbed prices: corrupt all closes on >= cut_trade_date and all opens strictly AFTER cut_trade_date
    pert_px = sub_px.copy()
    after_trade = pert_px["date"] > cut_trade_date
    on_trade = pert_px["date"] == cut_trade_date
    pert_px.loc[after_trade, ["open", "high", "low", "close", "adjOpen", "adjHigh", "adjLow", "adjClose"]] *= 3.7
    pert_px.loc[on_trade, ["close", "adjClose", "high", "adjHigh"]] *= 2.5

    p_clean = tmp_path / "clean_px.parquet"
    p_pert = tmp_path / "pert_px.parquet"
    sub_px.to_parquet(p_clean, index=False)
    pert_px.to_parquet(p_pert, index=False)

    q_clean = tmp_path / "qlib_clean"
    q_pert = tmp_path / "qlib_pert"
    QlibUSDataAdapter(provider_uri=q_clean, prices_path=p_clean, universe_path=C.UNIVERSE_FILE).build_full()
    QlibUSDataAdapter(provider_uri=q_pert, prices_path=p_pert, universe_path=C.UNIVERSE_FILE).build_full()

    # Corrupt signals strictly after cut_signal_date
    sig_clean = load_signal_panel("ridge|enhanced", start_time="2024-01-02", end_time="2024-04-30")
    sig_pert = sig_clean.copy()
    sig_pert.loc[sig_pert["date"] > cut_signal_date, "raw_pred"] *= -50.0

    cfg = ExperimentConfig(
        experiment_name="test_no_leak",
        run_name="leak_check",
        signal=SignalConfig(model_id="ridge|enhanced", signal_mode="pure_alpha"),
        strategy=StrategyConfig(
            name="topk_hrp",
            top_k=12,
            rebalance_period=5,
            rebalance_offset=0,
            max_single_weight=0.10,
            max_sector_weight=0.30,
        ),
        backtest=BacktestConfig(
            start_time="2024-01-03",
            end_time="2024-03-28",
            account=1_000_000.0,
            deal_price="open",
            open_cost_bps=10.0,
            close_cost_bps=10.0,
            slippage_bps=5.0,
            signal_shift_days=1,
        ),
    )

    out_clean = run_qlib_backtest(cfg, provider_uri=q_clean, prices_df_override=sub_px, signal_panel_override=sig_clean)
    out_pert = run_qlib_backtest(cfg, provider_uri=q_pert, prices_df_override=pert_px, signal_panel_override=sig_pert)

    # 1. Verify strict 3-date separation on every executed order: signal_date < trade_date <= settlement_date
    assert len(out_clean.executed_orders) > 0
    for o in out_clean.executed_orders:
        assert o["signal_date"] < o["trade_date"] <= o["settlement_date"]

    # 2. Verify all rebalance target weights with trade_date <= cut_trade_date are 100% IDENTICAL
    audit_c = [r for r in out_clean.rebalance_audit if r["trade_date"] <= cut_trade_date.strftime("%Y-%m-%d")]
    audit_p = [r for r in out_pert.rebalance_audit if r["trade_date"] <= cut_trade_date.strftime("%Y-%m-%d")]
    assert len(audit_c) >= 4
    assert audit_c == audit_p

    # 3. Verify all executed orders with trade_date <= cut_trade_date have identical ticker, side, shares, and open fill price
    ord_c = [o for o in out_clean.executed_orders if o["trade_date"] <= cut_trade_date.strftime("%Y-%m-%d")]
    ord_p = [o for o in out_pert.executed_orders if o["trade_date"] <= cut_trade_date.strftime("%Y-%m-%d")]
    assert len(ord_c) == len(ord_p) and len(ord_c) > 0
    for a, b in zip(ord_c, ord_p):
        assert a["trade_date"] == b["trade_date"]
        assert a["signal_date"] == b["signal_date"]
        assert a["ticker"] == b["ticker"]
        assert a["side"] == b["side"]
        assert a["raw_shares"] == pytest.approx(b["raw_shares"], rel=1e-6)
        assert a["deal_price"] == pytest.approx(b["deal_price"], rel=1e-6)


def test_dynamic_capm_point_in_time_no_lookahead():
    """Corrupting SPY and stock prices strictly after `t` must not change `spy_drift_5d` or `beta_60d` on `<= t`."""
    px = pd.read_parquet(C.RAW_PRICES_FILE, columns=["ticker", "date", "adjClose"])
    px = px[(px["date"] >= "2023-06-01") & (px["date"] <= "2024-06-28")].copy()
    cut = pd.Timestamp("2024-03-15")
    px_pert = px.copy()
    px_pert.loc[px_pert["date"] > cut, "adjClose"] *= 5.0

    check_dates = pd.Series(pd.date_range("2024-01-02", "2024-03-15", freq="B"))
    d1 = compute_point_in_time_spy_drift_5d(px, check_dates)
    d2 = compute_point_in_time_spy_drift_5d(px_pert, check_dates)
    np.testing.assert_allclose(d1.to_numpy(), d2.to_numpy(), atol=1e-12)

    keys = pd.DataFrame({"date": [pd.Timestamp("2024-02-01"), pd.Timestamp("2024-03-15")], "ticker": ["AAPL", "NVDA"]})
    b1 = compute_point_in_time_beta_60d(px, keys)
    b2 = compute_point_in_time_beta_60d(px_pert, keys)
    np.testing.assert_allclose(b1.to_numpy(), b2.to_numpy(), atol=1e-12)
