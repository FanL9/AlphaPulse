"""Corrected market cap: scale errors, source order, splits and spin-offs, unverifiable counts, and no look-ahead."""
from datetime import datetime, timezone

import numpy as np
import pandas as pd
import pytest

from pit_data.market_cap import build_pit_market_cap, share_ratio

NOW = datetime(2026, 1, 1, tzinfo=timezone.utc)
COVER, BALANCE, AVERAGE = 0, 1, 2


def prices(n=250, price=100.0, volume=1e6, splits=None, sid="S"):
    days = pd.bdate_range("2024-01-01", periods=n)
    f = pd.Series(1.0, index=days)
    for k, v in (splits or {}).items():
        f.iloc[k] = v
    cum = f.cumprod().to_numpy()
    ts = pd.DatetimeIndex(days).tz_localize("UTC")
    return pd.DataFrame({"security_id": sid, "trade_date": days, "close": price / cum, "volume": volume * cum, "split_factor": f.to_numpy(), "source": "yfinance_eod", "event_time": ts, "published_at": ts, "available_from": ts})


def fact(days, at, tag, value, end=None, start=None, accn=None, cik=1, sid="S"):
    day = days.iloc[at]
    return {"security_id": sid, "cik": cik, "concept": "shares_outstanding", "tag_priority": tag, "value": value, "period_start": start, "period_end": str((end if end is not None else day - pd.Timedelta(days=5)).date()),
            "available_trade_date": str(day.date()), "published_at": pd.Timestamp(day, tz="UTC"), "available_from": pd.Timestamp(day, tz="UTC"), "accession_number": accn or f"F{at}"}


def build(p, facts, ticker="S", cik=1):
    return build_pit_market_cap(p, pd.DataFrame(facts), pd.DataFrame({"security_id": ["S"], "current_ticker": [ticker], "cik": [cik]}), NOW, "t").set_index("trade_date")


def test_waters_like_filing_uses_the_balance_sheet_not_the_misscaled_average():
    p = prices()
    d = p["trade_date"]
    t = build(p, [fact(d, 30, COVER, 98e6), fact(d, 95, BALANCE, 98.2e6), fact(d, 95, AVERAGE, 98.2e9)])
    assert t["quality_flag"].eq("OK").all()
    assert t["pit_market_cap_usd"].iloc[-1] == pytest.approx(98.2e6 * 100) and t["shares_basis"].iloc[-1] == "balance_sheet"


def test_scale_error_without_another_source_is_rescaled_against_history():
    p = prices()
    d = p["trade_date"]
    t = build(p, [fact(d, 30, COVER, 98e6), fact(d, 95, COVER, 98.2e3)])
    assert t["quality_flag"].iloc[-1] == "UNIT_CORRECTED" and t["pit_shares_split_adj"].iloc[-1] == pytest.approx(98.2e6)
    assert t["reported_shares"].iloc[-1] == 98.2e3                         # the filed number stays visible


def test_unconfirmed_jump_is_missing_until_the_next_filing_confirms_it():
    p = prices()
    d = p["trade_date"]
    t = build(p, [fact(d, 30, COVER, 50e6), fact(d, 95, COVER, 200e6), fact(d, 160, COVER, 205e6)])
    assert t["pit_market_cap_usd"].iloc[95 - 30: 160 - 30].isna().all() and t["quality_flag"].iloc[100 - 30] == "UNVERIFIED_COUNT"
    assert t["quality_flag"].iloc[-1] == "CHANGE_CONFIRMED" and t["pit_shares_split_adj"].iloc[-1] == 205e6
    two = build(p, [fact(d, 30, COVER, 50e6), fact(d, 95, COVER, 200e6), fact(d, 95, BALANCE, 201e6)])
    assert two["quality_flag"].iloc[-1] == "CHANGE_CONFIRMED"              # two sources in one filing are enough


def test_first_count_with_impossible_turnover_is_missing():
    p = prices()
    assert build(p, [fact(p["trade_date"], 90, COVER, 98e3)])["pit_market_cap_usd"].isna().all()


def test_split_applies_once_even_when_the_filing_already_restated_it():
    p = prices(splits={100: 4.0})
    d = p["trade_date"]
    # Filed after the split for a period that ended before it, with post-split numbers
    t = build(p, [fact(d, 30, COVER, 50e6), fact(d, 110, AVERAGE, 200e6, end=d.iloc[90])])
    assert t["pit_market_cap_usd"].to_numpy() == pytest.approx(np.full(len(t), 50e6 * 100))


def test_spin_off_listed_as_a_split_keeps_the_share_count():
    assert share_ratio(1.281) == (1.0, True) and share_ratio(2.002) == (2.0, True) and share_ratio(1.5) == (1.5, True)
    assert share_ratio(0.1) == (0.1, True) and share_ratio(0.4725) == (1.0, False)
    p = prices(splits={100: 1.281})
    t = build(p, [fact(p["trade_date"], 30, COVER, 50e6)])
    assert t["pit_shares_split_adj"].eq(50e6).all() and t["pit_market_cap_usd"].iloc[-1] == pytest.approx(50e6 * 100 / 1.281)


def test_reverse_split_mixed_with_a_spin_off_is_missing_until_a_new_filing():
    p = prices(splits={100: 0.4725})
    d = p["trade_date"]
    t = build(p, [fact(d, 30, COVER, 90e6), fact(d, 140, COVER, 30e6), fact(d, 140, BALANCE, 30e6)])
    assert t["quality_flag"].iloc[100 - 30] == "UNVERIFIED_SPLIT" and t["quality_flag"].iloc[-1] == "CHANGE_CONFIRMED"


def test_old_count_expires():
    p = prices(n=500)
    t = build(p, [fact(p["trade_date"], 30, COVER, 50e6)])
    assert t["is_stale_shares"].iloc[-1] and t["quality_flag"].iloc[-1] == "EXPIRED_COUNT" and t["pit_market_cap_usd"].isna().iloc[-1]


def test_other_registrant_of_a_merged_company_is_ignored():
    p = prices()
    d = p["trade_date"]
    t = build(p, [fact(d, 30, COVER, 90e6), fact(d, 95, COVER, 90e6), fact(d, 96, COVER, 30e6, cik=2), fact(d, 96, BALANCE, 30e6, cik=2)])
    assert t["pit_shares_split_adj"].eq(90e6).all()


def test_no_look_ahead():
    p = prices(n=400, splits={100: 2.0, 300: 3.0})
    d = p["trade_date"]
    facts = [fact(d, 30, COVER, 50e6), fact(d, 95, AVERAGE, 50e9), fact(d, 160, COVER, 101e6), fact(d, 310, COVER, 305e6), fact(d, 370, COVER, 9e9)]
    full = build(p, facts)
    for cut in (120, 200, 305):
        part = build(p.iloc[:cut], [f for f in facts if f["available_trade_date"] <= str(d.iloc[cut - 1].date())])
        pd.testing.assert_series_equal(part["pit_market_cap_usd"], full["pit_market_cap_usd"].loc[part.index])
        assert part["quality_flag"].equals(full["quality_flag"].loc[part.index])


def test_berkshire_class_b_uses_the_conversion_ratio():
    p = prices(price=450.0, volume=4e6)
    t = build(p, [fact(p["trade_date"], 30, AVERAGE, 1.44e6)], ticker="BRK-B")
    assert t["pit_market_cap_usd"].iloc[-1] == pytest.approx(1.44e6 * 1500 * 450) and t["cap_scope"].iloc[-1] == "entity_total_at_class_price"
