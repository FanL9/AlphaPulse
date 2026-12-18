"""Automated tests for Qlib REG_US data adapter: corporate actions, dollar-volume conservation, PIT intervals & incremental sync."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from qlib_engine import config as C
from qlib_engine.data.adapter import QlibUSDataAdapter, merge_snapshot_and_live, prepare_price_frame
from qlib_engine.data.calendar import read_qlib_calendar
from qlib_engine.data.manifest import load_manifest


def test_prepare_price_frame_corporate_actions_and_dollar_volume():
    px = pd.read_parquet(C.RAW_PRICES_FILE)
    prep = prepare_price_frame(px)
    assert not prep.empty
    assert (prep["q_split_factor"] != 1.0).sum() == 44
    assert (prep["q_div_cash"] > 0.0).sum() == 5902

    # Verify adjOpen == open * factor to machine precision
    open_err = np.max(np.abs(prep["q_open"] - prep["open"].astype(float) * prep["q_factor"]))
    assert open_err < 1e-8

    # Verify dollar-volume conservation: $close * $volume == raw_close * raw_volume
    dv_raw = prep["q_raw_close"] * prep["volume"].astype(float)
    dv_qlib = prep["q_close"] * prep["q_volume"]
    rel_err = np.max(np.abs(dv_qlib - dv_raw) / np.maximum(dv_raw, 1.0))
    assert rel_err < 1e-12


def test_qlib_store_late_listing_intervals_and_survivorship_disclosure():
    manifest = load_manifest()
    assert manifest is not None
    assert manifest["equity_instruments"] >= 99
    assert manifest["benchmark"] == "SPY"
    assert manifest["survivorship_bias"]["has_survivorship_bias"] is True
    assert "ABBV" in manifest["late_listing_tickers"]
    assert manifest["late_listing_tickers"]["ABBV"]["first_trade_date"] == "2013-01-02"

    # Confirm Qlib D.features returns NaN for ABBV prior to its 2013-01-02 spin-off listing (no back-filling)
    from qlib.data import D
    from qlib_engine.backtest.runner import ensure_qlib_initialized

    ensure_qlib_initialized()
    abbv_early = D.features(["ABBV"], ["$close"], start_time="2010-01-04", end_time="2012-12-31")
    assert abbv_early.empty or abbv_early["$close"].isna().all()
    abbv_active = D.features(["ABBV"], ["$close", "$factor"], start_time="2013-01-02", end_time="2013-01-10")
    assert len(abbv_active) > 0 and abbv_active["$close"].notna().all()


def test_incremental_update_handles_append_and_corporate_action_rewrite(tmp_path: Path):
    """Build a mini Qlib store from 2024 slice, then run incremental sync with both normal and dividend-adjusted bars."""
    raw = pd.read_parquet(C.RAW_PRICES_FILE)
    sample_tickers = ["AAPL", "MSFT", "SPY"]
    sub = raw[raw["ticker"].isin(sample_tickers) & (raw["date"] >= "2024-01-02") & (raw["date"] <= "2024-03-28")].copy()
    cut = pd.Timestamp("2024-03-15")
    hist = sub[sub["date"] <= cut].copy()
    hist_path = tmp_path / "prices_hist.parquet"
    hist.to_parquet(hist_path, index=False)

    uni = pd.read_csv(C.UNIVERSE_FILE)
    uni_sub = uni[uni["ticker"].isin(sample_tickers)].copy()
    uni_path = tmp_path / "universe.csv"
    uni_sub.to_csv(uni_path, index=False)

    qlib_dir = tmp_path / "qlib_us"
    adapter = QlibUSDataAdapter(provider_uri=qlib_dir, prices_path=hist_path, universe_path=uni_path)
    m1 = adapter.build_full(include_live=False)
    assert m1["end_date"] == "2024-03-15"

    # Simulate incoming bars after 2024-03-15 with a synthetic dividend on AAPL and normal bars on MSFT/SPY
    incoming = sub[sub["date"] > cut].copy()
    aapl_mask = (incoming["ticker"] == "AAPL") & (incoming["date"] == incoming[incoming["ticker"] == "AAPL"]["date"].min())
    incoming.loc[aapl_mask, "divCash"] = 0.25

    m2 = adapter.incremental_update(new_prices_df=incoming)
    assert m2["last_sync_mode"] == "incremental"
    assert m2["end_date"] == "2024-03-28"
    assert m2["last_sync_details"]["new_trading_days"] > 0
    assert "AAPL" in m2["last_sync_details"]["rewritten_tickers"]
    assert m2["last_sync_details"]["appended_tickers_count"] >= 2

    cal = read_qlib_calendar(qlib_dir / "calendars" / "day.txt")
    assert cal[-1] == "2024-03-28"
