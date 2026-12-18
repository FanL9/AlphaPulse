"""Phase 2 Automated Tests: NYSE Exchange Calendar, DST/Half-Days, Disclosure Cutoffs & PIT Sector Shifts."""
from __future__ import annotations

import pandas as pd
import pytest

from pit_data.calendar import (
    as_of_close_utc,
    available_trade_date_strict_premarket,
    classify_disclosure,
    is_early_close,
    is_trading_day,
    next_trading_days,
)
from pit_data.sector_map import resolve_sector_pit, sic_to_gics


def test_nyse_special_closures_and_early_closes():
    # Historical unscheduled NYSE closures that hand-coded calendars miss
    assert not is_trading_day("2012-10-29")  # Hurricane Sandy Mon
    assert not is_trading_day("2012-10-30")  # Hurricane Sandy Tue
    assert not is_trading_day("2018-12-05")  # National Day of Mourning (George H.W. Bush)
    assert not is_trading_day("2025-01-09")  # National Day of Mourning (Jimmy Carter)
    assert is_trading_day("2024-11-29")      # Black Friday open
    assert is_early_close("2024-11-29")      # 13:00 ET early close
    assert not is_early_close("2024-11-26")

    nxt = next_trading_days("2012-10-26", 2)
    assert [str(d.date()) for d in nxt] == ["2012-10-31", "2012-11-01"]


def test_dst_est_edt_and_half_day_utc_cutoffs():
    # Winter EST (UTC-5): 16:00 ET -> 21:00 UTC
    assert str(as_of_close_utc("2024-01-16")) == "2024-01-16 21:00:00+00:00"
    # Summer EDT (UTC-4): 16:00 ET -> 20:00 UTC
    assert str(as_of_close_utc("2024-07-16")) == "2024-07-16 20:00:00+00:00"
    # Black Friday EST half-day (13:00 ET -> 18:00 UTC)
    assert str(as_of_close_utc("2024-11-29")) == "2024-11-29 18:00:00+00:00"


def test_sec_disclosure_premarket_intraday_afterhours_and_weekend():
    # Pre-market 08:00 ET (13:00 UTC in Jan EST) -> usable same day
    sess, _, dt = classify_disclosure("2024-01-16T13:00:00Z")
    assert sess == "pre_market"
    assert str(dt.date()) == "2024-01-16"

    # Intraday 11:30 ET (16:30 UTC in Jan EST) -> usable at close; strict premarket defers to next day
    sess2, _, dt2 = classify_disclosure("2024-01-16T16:30:00Z")
    assert sess2 == "intraday"
    assert str(dt2.date()) == "2024-01-16"
    assert str(available_trade_date_strict_premarket("2024-01-16T16:30:00Z").date()) == "2024-01-17"

    # After-hours 16:05 ET (21:05 UTC in Jan EST) -> MUST defer to next trading day!
    sess3, _, dt3 = classify_disclosure("2024-01-16T21:05:00Z")
    assert sess3 == "after_hours"
    assert str(dt3.date()) == "2024-01-17"

    # Friday after-hours before MLK Day holiday weekend (2024-01-12 16:30 ET) -> next session is Tue 2024-01-16
    sess4, _, dt4 = classify_disclosure("2024-01-12T21:30:00Z")
    assert sess4 == "after_hours"
    assert str(dt4.date()) == "2024-01-16"

    # Saturday filing -> Monday (or Tuesday if holiday)
    sess5, _, dt5 = classify_disclosure("2024-01-13T15:00:00Z")
    assert sess5 == "non_trading_day"
    assert str(dt5.date()) == "2024-01-16"


def test_pit_sector_structural_changes_and_approximation_flags():
    # 2016-09-19 Real Estate carve-out from Financials
    amt_before = resolve_sector_pit("AMT", "2016-09-18", sic_code=6798)
    amt_after = resolve_sector_pit("AMT", "2016-09-19", sic_code=6798)
    assert amt_before.sector_pit == "Financials"
    assert amt_after.sector_pit == "Real Estate"
    assert amt_before.sector_is_approx is True

    # 2018-09-24 Communication Services overhaul
    assert resolve_sector_pit("GOOGL", "2018-09-23").sector_pit == "Information Technology"
    assert resolve_sector_pit("GOOGL", "2018-09-24").sector_pit == "Communication Services"
    assert resolve_sector_pit("DIS", "2018-09-23").sector_pit == "Consumer Discretionary"
    assert resolve_sector_pit("DIS", "2018-09-24").sector_pit == "Communication Services"

    # 2023-03-17 FinTech & Retail reclassifications
    assert resolve_sector_pit("V", "2023-03-16").sector_pit == "Information Technology"
    assert resolve_sector_pit("V", "2023-03-17").sector_pit == "Financials"
    assert resolve_sector_pit("TGT", "2023-03-16").sector_pit == "Consumer Discretionary"
    assert resolve_sector_pit("TGT", "2023-03-17").sector_pit == "Consumer Staples"

    # Generic SIC REIT obeys 2016 carve-out automatically
    assert sic_to_gics(6798, "2015-06-01") == "Financials"
    assert sic_to_gics(6798, "2017-06-01") == "Real Estate"
