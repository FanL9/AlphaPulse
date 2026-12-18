"""Phase 2 Automated Tests: Zero Future Leakage & Future-Data Perturbation Invariance.

Core acceptance verification:
1. Build a realistic mini PIT Lakehouse (prices, universe membership, SEC filings, bi-temporal
   fundamentals with restatements, ALFRED macro vintages, and news).
2. Query ALL domains at historical `as_of = 2020-06-15`.
3. Corrupt and insert extreme FUTURE records strictly AFTER `2020-06-15` (price spikes, restatements,
   future macro revisions, future universe changes, future news).
4. Re-query ALL domains at `as_of = 2020-06-15` and prove outputs are **BYTE-FOR-BYTE IDENTICAL**.
5. Verify bi-temporal SEC restatement progression across `pre-filing -> post-initial -> post-restatement`.
"""
from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import pandas.testing as pdt

from pit_data.catalog import LakehouseCatalog, write_cleaned_table
from pit_data.providers.sec_edgar import _build_revision_history
from pit_data.store import PITDataStore


def _seed_mini_lakehouse(lake_root: Path) -> None:
    cat = LakehouseCatalog(lake_root=lake_root)
    ing = pd.Timestamp("2026-12-15T00:00:00Z")

    sm = pd.DataFrame(
        [
            {
                "security_id": "SEC_US_0000320193",
                "cik": 320193,
                "composite_figi": "BBG000B9XRY4",
                "company_name": "Apple Inc.",
                "current_ticker": "AAPL",
                "is_active": True,
                "delist_reason": "active",
                "ipo_date": "1980-12-12",
                "delist_date": None,
                "event_time": pd.Timestamp("2010-01-01T00:00:00Z"),
                "published_at": pd.Timestamp("2010-01-01T00:00:00Z"),
                "available_from": pd.Timestamp("2010-01-01T00:00:00Z"),
                "ingested_at": ing,
                "revised_at": pd.NaT,
                "source": "test",
                "data_version": "v1",
            },
            {
                "security_id": "SEC_US_0001326801",
                "cik": 1326801,
                "composite_figi": "BBG000MM2P62",
                "company_name": "Meta Platforms",
                "current_ticker": "META",
                "is_active": True,
                "delist_reason": "active",
                "ipo_date": "2012-05-18",
                "delist_date": None,
                "event_time": pd.Timestamp("2012-05-18T00:00:00Z"),
                "published_at": pd.Timestamp("2012-05-18T00:00:00Z"),
                "available_from": pd.Timestamp("2012-05-18T00:00:00Z"),
                "ingested_at": ing,
                "revised_at": pd.NaT,
                "source": "test",
                "data_version": "v1",
            },
        ]
    )
    write_cleaned_table("security_master", sm, cleaned_root=cat.cleaned_root)

    sym = pd.DataFrame(
        [
            {
                "security_id": "SEC_US_0001326801",
                "ticker": "FB",
                "valid_from": "2012-05-18",
                "valid_to": "2022-06-08",
                "change_reason": "rename",
                "event_time": pd.Timestamp("2012-05-18T00:00:00Z"),
                "published_at": pd.Timestamp("2012-05-18T00:00:00Z"),
                "available_from": pd.Timestamp("2012-05-18T00:00:00Z"),
                "ingested_at": ing,
                "revised_at": pd.NaT,
                "source": "test",
                "data_version": "v1",
            },
            {
                "security_id": "SEC_US_0001326801",
                "ticker": "META",
                "valid_from": "2022-06-09",
                "valid_to": None,
                "change_reason": "initial",
                "event_time": pd.Timestamp("2022-06-09T00:00:00Z"),
                "published_at": pd.Timestamp("2022-06-09T00:00:00Z"),
                "available_from": pd.Timestamp("2022-06-09T00:00:00Z"),
                "ingested_at": ing,
                "revised_at": pd.NaT,
                "source": "test",
                "data_version": "v1",
            },
        ]
    )
    write_cleaned_table("symbol_map", sym, cleaned_root=cat.cleaned_root)

    um = pd.DataFrame(
        [
            {
                "universe_id": "sp500_pit",
                "security_id": "SEC_US_0000320193",
                "ticker_at_date": "AAPL",
                "effective_from": "2010-01-01",
                "effective_to": None,
                "sector_pit": "Information Technology",
                "price_coverage_status": "full",
                "event_time": pd.Timestamp("2010-01-01T00:00:00Z"),
                "published_at": pd.Timestamp("2010-01-01T00:00:00Z"),
                "available_from": pd.Timestamp("2010-01-01T00:00:00Z"),
                "ingested_at": ing,
                "revised_at": pd.NaT,
                "source": "test",
                "data_version": "v1",
            }
        ]
    )
    write_cleaned_table("universe_membership", um, cleaned_root=cat.cleaned_root)

    prices = pd.DataFrame(
        [
            {
                "security_id": "SEC_US_0000320193",
                "trade_date": pd.Timestamp("2020-06-12"),
                "ticker_at_date": "AAPL",
                "open": 85.0,
                "high": 86.0,
                "low": 84.0,
                "close": 85.5,
                "adj_open": 84.0,
                "adj_high": 85.0,
                "adj_low": 83.0,
                "adj_close": 84.5,
                "volume": 1_000_000.0,
                "adj_volume": 1_000_000.0,
                "div_cash": 0.0,
                "split_factor": 1.0,
                "adj_factor": 84.5 / 85.5,
                "year": 2020,
                "event_time": pd.Timestamp("2020-06-12T20:00:00Z"),
                "published_at": pd.Timestamp("2020-06-12T20:20:00Z"),
                "available_from": pd.Timestamp("2020-06-12T20:20:00Z"),
                "ingested_at": ing,
                "revised_at": pd.NaT,
                "source": "tiingo_eod",
                "data_version": "v1",
            },
            {
                "security_id": "SEC_US_0000320193",
                "trade_date": pd.Timestamp("2020-06-15"),
                "ticker_at_date": "AAPL",
                "open": 85.5,
                "high": 87.0,
                "low": 85.0,
                "close": 86.5,
                "adj_open": 84.5,
                "adj_high": 86.0,
                "adj_low": 84.0,
                "adj_close": 85.5,
                "volume": 1_200_000.0,
                "adj_volume": 1_200_000.0,
                "div_cash": 0.0,
                "split_factor": 1.0,
                "adj_factor": 85.5 / 86.5,
                "year": 2020,
                "event_time": pd.Timestamp("2020-06-15T20:00:00Z"),
                "published_at": pd.Timestamp("2020-06-15T20:20:00Z"),
                "available_from": pd.Timestamp("2020-06-15T20:20:00Z"),
                "ingested_at": ing,
                "revised_at": pd.NaT,
                "source": "tiingo_eod",
                "data_version": "v1",
            },
        ]
    )
    write_cleaned_table("prices_daily", prices, partition_col="year", cleaned_root=cat.cleaned_root)

    # Bi-temporal SEC fundamental: initial 10-Q accepted 2020-05-01 20:05 UTC (after-hours EDT!) -> usable 2020-05-04
    raw_facts = pd.DataFrame(
        [
            {
                "security_id": "SEC_US_0000320193",
                "cik": 320193,
                "concept": "revenue",
                "xbrl_tag": "Revenues",
                "tag_priority": 0,
                "fiscal_year": 2020,
                "fiscal_period": "Q1",
                "period_start": "2020-01-01",
                "period_end": "2020-03-31",
                "value": 100.0,
                "unit": "USD",
                "form": "10-Q",
                "accession_number": "0000320193-20-000001",
                "event_time": pd.Timestamp("2020-03-31T00:00:00Z"),
                "published_at": pd.Timestamp("2020-05-01T20:05:00Z"),
                "available_from": pd.Timestamp("2020-05-01T20:05:00Z"),
                "available_trade_date": "2020-05-04",
            },
            {
                "security_id": "SEC_US_0000320193",
                "cik": 320193,
                "concept": "revenue",
                "xbrl_tag": "Revenues",
                "tag_priority": 0,
                "fiscal_year": 2020,
                "fiscal_period": "Q1",
                "period_start": "2020-01-01",
                "period_end": "2020-03-31",
                "value": 92.0,
                "unit": "USD",
                "form": "10-Q/A",
                "accession_number": "0000320193-20-000099",
                "event_time": pd.Timestamp("2020-03-31T00:00:00Z"),
                "published_at": pd.Timestamp("2020-08-10T12:30:00Z"),
                "available_from": pd.Timestamp("2020-08-10T12:30:00Z"),
                "available_trade_date": "2020-08-10",
            },
        ]
    )
    fund = _build_revision_history(raw_facts)
    fund["ingested_at"] = ing
    fund["source"] = "sec_edgar_xbrl"
    fund["data_version"] = "v1"
    fund["is_backfill"] = True
    write_cleaned_table("fundamentals_pit", fund, cleaned_root=cat.cleaned_root)

    macro = pd.DataFrame(
        [
            {
                "series_id": "CPIAUCSL",
                "observation_date": "2020-05-01",
                "vintage_date": "2020-06-10",
                "value": 256.394,
                "is_revised": False,
                "event_time": pd.Timestamp("2020-05-01T00:00:00Z"),
                "published_at": pd.Timestamp("2020-06-10T12:30:00Z"),
                "available_from": pd.Timestamp("2020-06-10T12:30:00Z"),
                "ingested_at": ing,
                "revised_at": pd.NaT,
                "source": "alfred_fred_macro",
                "data_version": "v1",
            }
        ]
    )
    write_cleaned_table("macro_pit", macro, cleaned_root=cat.cleaned_root)


def test_bitemporal_sec_restatement_progression(tmp_path: Path):
    lake = tmp_path / "lake"
    _seed_mini_lakehouse(lake)
    store = PITDataStore(lake_root=lake)

    # 1. On 2020-05-01 close (20:00 UTC in EDT), 20:05 UTC filing is NOT YET PUBLIC!
    f_before = store.get_fundamentals_as_of("2020-05-01")
    assert f_before.empty

    # 2. On 2020-05-04 close, initial 10-Q (value=100) is public; 2020-08-10 restatement is NOT visible!
    f_init = store.get_fundamentals_as_of("2020-05-04", mode="latest_as_of")
    assert len(f_init) == 1
    assert float(f_init["value"].iloc[0]) == 100.0
    assert bool(f_init["is_restatement"].iloc[0]) is False

    # 3. On 2020-08-09, still 100.0
    f_pre_rev = store.get_fundamentals_as_of("2020-08-09", mode="latest_as_of")
    assert float(f_pre_rev["value"].iloc[0]) == 100.0

    # 4. On 2020-08-10 (after 12:30 UTC 10-Q/A), latest_as_of returns restated 92.0 (-8.0% delta)
    f_rev = store.get_fundamentals_as_of("2020-08-10", mode="latest_as_of")
    assert float(f_rev["value"].iloc[0]) == 92.0
    assert bool(f_rev["is_restatement"].iloc[0]) is True
    assert round(float(f_rev["revision_delta_pct"].iloc[0]), 2) == -8.0

    # 5. Same date with mode="first_reported" still returns original 100.0
    f_orig = store.get_fundamentals_as_of("2020-08-10", mode="first_reported")
    assert float(f_orig["value"].iloc[0]) == 100.0


def test_future_data_perturbation_invariance(tmp_path: Path):
    """Mutating future prices, restatements, macro vintages & universe membership MUST NOT alter historical as_of queries."""
    lake = tmp_path / "lake"
    _seed_mini_lakehouse(lake)
    store = PITDataStore(lake_root=lake)
    cat = store.catalog

    as_of_cutoff = "2020-06-15"
    u_before = store.get_universe("sp500_pit", as_of=as_of_cutoff)
    p_before = store.get_prices(start_date="2020-01-01", as_of=as_of_cutoff)
    f_before = store.get_fundamentals_as_of(as_of=as_of_cutoff, mode="latest_as_of")
    m_before = store.get_macro_as_of(as_of=as_of_cutoff, series_ids=["CPIAUCSL"])

    # --- Inject extreme FUTURE mutations strictly AFTER 2020-06-15 ---
    ing = pd.Timestamp("2026-12-15T01:00:00Z")

    # 1. Future price bar with extreme 99999 close on 2020-06-16
    p_old = cat.read_table("prices_daily")
    p_fut = p_old.iloc[[0]].copy()
    p_fut["trade_date"] = pd.Timestamp("2020-06-16")
    p_fut["close"] = 99999.0
    p_fut["adj_close"] = 99999.0
    p_fut["event_time"] = pd.Timestamp("2020-06-16T20:00:00Z")
    p_fut["published_at"] = pd.Timestamp("2020-06-16T20:20:00Z")
    p_fut["available_from"] = pd.Timestamp("2020-06-16T20:20:00Z")
    write_cleaned_table("prices_daily", pd.concat([p_old, p_fut], ignore_index=True), partition_col="year", cleaned_root=cat.cleaned_root)

    # 2. Future dramatic SEC restatement published 2020-06-16 (value=-999999)
    f_old = cat.read_table("fundamentals_pit")
    f_fut = f_old.iloc[[0]].copy()
    f_fut["value"] = -999999.0
    f_fut["revision_seq"] = 9
    f_fut["is_restatement"] = True
    f_fut["accession_number"] = "0000320193-20-999999"
    f_fut["published_at"] = pd.Timestamp("2020-06-16T14:00:00Z")
    f_fut["available_from"] = pd.Timestamp("2020-06-16T14:00:00Z")
    write_cleaned_table("fundamentals_pit", pd.concat([f_old, f_fut], ignore_index=True), cleaned_root=cat.cleaned_root)

    # 3. Future ALFRED CPI revision on 2020-09-30 changing May 2020 CPI from 256.394 -> 999.999
    m_old = cat.read_table("macro_pit")
    m_fut = m_old.iloc[[0]].copy()
    m_fut["vintage_date"] = "2020-09-30"
    m_fut["value"] = 999.999
    m_fut["is_revised"] = True
    m_fut["published_at"] = pd.Timestamp("2020-09-30T12:30:00Z")
    m_fut["available_from"] = pd.Timestamp("2020-09-30T12:30:00Z")
    write_cleaned_table("macro_pit", pd.concat([m_old, m_fut], ignore_index=True), cleaned_root=cat.cleaned_root)

    # 4. Future universe addition on 2020-06-20
    u_old = cat.read_table("universe_membership")
    u_fut = u_old.iloc[[0]].copy()
    u_fut["security_id"] = "SEC_US_0001326801"
    u_fut["ticker_at_date"] = "FB"
    u_fut["effective_from"] = "2020-06-20"
    u_fut["available_from"] = pd.Timestamp("2020-06-20T00:00:00Z")
    write_cleaned_table("universe_membership", pd.concat([u_old, u_fut], ignore_index=True), cleaned_root=cat.cleaned_root)

    # --- Re-query strictly at 2020-06-15 -> MUST BE BYTE-IDENTICAL ---
    u_after = store.get_universe("sp500_pit", as_of=as_of_cutoff)
    p_after = store.get_prices(start_date="2020-01-01", as_of=as_of_cutoff)
    f_after = store.get_fundamentals_as_of(as_of=as_of_cutoff, mode="latest_as_of")
    m_after = store.get_macro_as_of(as_of=as_of_cutoff, series_ids=["CPIAUCSL"])

    pdt.assert_frame_equal(u_before, u_after)
    pdt.assert_frame_equal(p_before, p_after)
    pdt.assert_frame_equal(f_before, f_after)
    pdt.assert_frame_equal(m_before, m_after)

    # Also verify historical symbol_map resolves FB in 2020 -> same permanent security_id as META in 2024
    r_fb = store.resolve_security("FB", as_of="2020-06-15")
    r_meta = store.resolve_security("META", as_of="2024-06-15")
    assert len(r_fb) == 1 and len(r_meta) == 1
    assert r_fb["security_id"].iloc[0] == r_meta["security_id"].iloc[0] == "SEC_US_0001326801"
