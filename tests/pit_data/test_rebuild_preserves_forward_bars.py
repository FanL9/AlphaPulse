"""Regression: rebuilding the Lakehouse from an older price cache must not drop newer verified daily bars.

Incident (2026-12-17): the daily job appended 2026-12-15..17, then a rebuild from a cache ending 2026-12-14
deleted every price partition and rewrote only the cached bars.
"""
from __future__ import annotations

import threading
from datetime import datetime, timezone

import numpy as np
import pandas as pd
import pytest

import pit_data.pipeline as pl
from pit_data.calendar import session_close_final_utc, session_close_utc, trading_days
from pit_data.catalog import LakehouseCatalog, write_cleaned_table

KEY = ["security_id", "trade_date", "source"]
SIDS = ["SEC_A", "SEC_B", "SEC_SPY"]
CACHE_END, FORWARD_END = "2024-12-11", "2024-12-16"


def _bars(sids, start, end, source, backfill=True, base=100.0, adj=1.0) -> pd.DataFrame:
    rows = []
    for i, sid in enumerate(sids):
        for k, d in enumerate(trading_days(start, end)):
            c = base + 10 * i + k
            rows.append({
                "security_id": sid, "trade_date": pd.Timestamp(d), "ticker_at_date": sid[4:],
                "open": c, "high": c + 1, "low": c - 1, "close": c, "volume": 1000.0,
                "adj_open": c * adj, "adj_high": (c + 1) * adj, "adj_low": (c - 1) * adj, "adj_close": c * adj, "adj_volume": 1000.0,
                "div_cash": 0.0, "split_factor": 1.0, "adj_factor": adj, "is_trading_halt": False, "is_delist_day": False,
                "delisting_return": np.nan, "delisting_return_status": "none",
                "event_time": session_close_utc(d).tz_localize(None), "published_at": session_close_final_utc(d).tz_localize(None),
                "available_from": session_close_final_utc(d).tz_localize(None), "year": int(d.year),
                "ingested_at": datetime(2024, 12, 17, tzinfo=timezone.utc), "revised_at": pd.NaT,
                "source": source, "data_version": "vtest", "is_backfill": backfill,
            })
    return pd.DataFrame(rows)


def _fetcher(result):
    class _F:
        def __init__(self, *a, **k): ...
        def fetch(self, *a, **k):
            return result() if callable(result) else result
    return _F


@pytest.fixture()
def rebuild(tmp_path, monkeypatch):
    """Run the real `run_pit_pipeline` on a temporary lake, with every network provider replaced."""
    state = {"cache": _bars(SIDS, "2023-12-27", CACHE_END, "yfinance_eod"), "during_fetch": None}
    cat = LakehouseCatalog(lake_root=tmp_path / "lake")
    master = pd.DataFrame({"security_id": SIDS, "current_ticker": ["A", "B", "SPY"], "vendor_symbol_tiingo": ["A", "B", "SPY"],
                           "is_active": True, "tiingo_catalog_overlap": 1.0})
    members = pd.DataFrame({"universe_id": "sp500_pit", "security_id": SIDS[:2], "effective_from": "2010-01-01", "effective_to": None})
    facts = pd.DataFrame({"security_id": ["SEC_A"], "is_restatement": [False]})

    def news():
        if state["during_fetch"]:
            state["during_fetch"]()          # something else writes the lake while the rebuild is still fetching
        return pd.DataFrame()

    class _DQ:
        def __init__(self, *_): ...
        def run(self, **_):
            return {"run_id": "dq_test", "overall_status": "PASS", "counts": {}}

    monkeypatch.setattr(pl, "SP500ConstituentsFetcher", _fetcher({"spans": pd.DataFrame({"ticker": ["A", "B"]}), "wiki": pd.DataFrame()}))
    monkeypatch.setattr(pl, "SecurityMasterBuilder", _fetcher(lambda: {"security_master": master.copy(), "symbol_map": pd.DataFrame({"security_id": SIDS, "ticker": ["A", "B", "SPY"]})}))
    monkeypatch.setattr(pl, "SecEdgarPITFetcher", _fetcher({"sic_by_sid": {}, "filings_pit": pd.DataFrame(), "fundamentals_pit": facts}))
    monkeypatch.setattr(pl, "YFinanceActivePriceFetcher", _fetcher(lambda: state["cache"].copy()))
    monkeypatch.setattr(pl, "TiingoDelistedPriceFetcher", _fetcher({"prices": pd.DataFrame(), "perma_cache": {}, "stats": {}}))
    monkeypatch.setattr(pl, "AlfredMacroPITFetcher", _fetcher(pd.DataFrame()))
    monkeypatch.setattr(pl, "NewsPITNormalizer", _fetcher(news))
    monkeypatch.setattr(pl, "extract_corporate_actions", lambda *a: pd.DataFrame())
    monkeypatch.setattr(pl, "build_pit_market_cap", lambda *a: pd.DataFrame())
    monkeypatch.setattr(pl, "build_pit_market_cap_v1", lambda *a: pd.DataFrame())
    monkeypatch.setattr(pl, "build_sp500_pit_membership", lambda *a: members.copy())
    monkeypatch.setattr(pl, "build_fixed_99_membership", lambda *a: pd.DataFrame())
    monkeypatch.setattr(pl, "build_sector_top9_pit_membership", lambda *a: pd.DataFrame())
    monkeypatch.setattr(pl, "compute_coverage_and_bias_audit", lambda *a: {})
    monkeypatch.setattr(pl, "DataQualityMonitor", _DQ)

    def run():
        return pl.run_pit_pipeline(mode="incremental", lake_root=cat.lake_root)

    return cat, state, run


def _append_forward(cat, start="2024-12-12", end=FORWARD_END, **kw) -> pd.DataFrame:
    fwd = _bars(SIDS, start, end, "yfinance_forward", backfill=False, base=150.0, **kw)
    cur = cat.read_table("prices_daily")
    cur["trade_date"] = pd.to_datetime(cur["trade_date"])
    write_cleaned_table("prices_daily", pd.concat([cur, fwd], ignore_index=True), partition_col="year", cleaned_root=cat.cleaned_root)
    return fwd


def _read(cat) -> pd.DataFrame:
    p = cat.read_table("prices_daily")
    p["trade_date"] = pd.to_datetime(p["trade_date"])
    return p.sort_values(KEY).reset_index(drop=True)


def test_rebuild_from_older_cache_keeps_forward_bars_and_is_idempotent(rebuild):
    cat, _, run = rebuild
    run()
    assert _read(cat)["trade_date"].max() == pd.Timestamp(CACHE_END)
    fwd = _append_forward(cat)
    before = _read(cat)

    for _ in range(2):                       # the same old snapshot rebuilt twice
        res = run()
        after = _read(cat)
        assert after["trade_date"].max() == pd.Timestamp(FORWARD_END)
        assert res["snapshot"]["as_of_cutoff"] == FORWARD_END
        assert not after.duplicated(KEY).any()
        assert len(after) == len(before)
        kept = after[after["source"] == "yfinance_forward"]
        assert len(kept) == len(fwd)
        pd.testing.assert_frame_equal(
            kept[[*KEY, "open", "close", "adj_close", "published_at", "is_backfill"]].reset_index(drop=True),
            before[before["source"] == "yfinance_forward"][[*KEY, "open", "close", "adj_close", "published_at", "is_backfill"]].reset_index(drop=True),
        )


def test_bars_appended_while_the_rebuild_is_fetching_survive(rebuild):
    cat, state, run = rebuild
    run()
    state["during_fetch"] = lambda: _append_forward(cat)
    res = run()
    assert _read(cat)["trade_date"].max() == pd.Timestamp(FORWARD_END)
    assert res["carried_over_prices"]["carried_dates"] == ["2024-12-12", "2024-12-13", "2024-12-16"]


def test_rebuild_waits_for_the_price_writer_lock(rebuild):
    from pit_data.price_store import price_write_lock

    cat, _, run = rebuild
    run()
    done, started = threading.Event(), threading.Event()

    def job():
        started.set()
        run()
        done.set()

    with price_write_lock(cat.lake_root):    # the daily job is in the middle of its cycle
        t = threading.Thread(target=job)
        t.start()
        started.wait(5)
        assert not done.wait(1.5), "the rebuild published while another writer held the lock"
        _append_forward(cat)
    t.join(60)
    assert done.is_set()
    assert _read(cat)["trade_date"].max() == pd.Timestamp(FORWARD_END)


def test_fresh_vendor_bars_replace_forward_bars_without_duplicates(rebuild):
    cat, state, run = rebuild
    run()
    _append_forward(cat)
    # One security's cache is refreshed past the forward bars; the others stay at the old cutoff
    state["cache"] = pd.concat([_bars(SIDS[:1], "2023-12-27", FORWARD_END, "yfinance_eod"), _bars(SIDS, "2023-12-27", CACHE_END, "yfinance_eod").query("security_id != 'SEC_A'")], ignore_index=True)
    run()
    p = _read(cat)
    assert not p.duplicated(["security_id", "trade_date"]).any()
    late = p[p["trade_date"] > CACHE_END].groupby("security_id")["source"].unique().map(list).to_dict()
    assert late == {"SEC_A": ["yfinance_eod"], "SEC_B": ["yfinance_forward"], "SEC_SPY": ["yfinance_forward"]}


def test_invalid_or_unclosed_bars_are_not_carried_over(rebuild):
    cat, _, run = rebuild
    run()
    _append_forward(cat)
    p = _read(cat)
    bad = (p["security_id"] == "SEC_A") & (p["trade_date"] == "2024-12-16")
    p.loc[bad, ["high", "low"]] = [1.0, 500.0]
    sunday = p[(p["security_id"] == "SEC_B") & (p["trade_date"] == "2024-12-16")].assign(trade_date=pd.Timestamp("2024-12-15"))
    write_cleaned_table("prices_daily", pd.concat([p, sunday], ignore_index=True), partition_col="year", cleaned_root=cat.cleaned_root)
    res = run()
    assert res["carried_over_prices"]["rejected_rows"] == 2
    after = _read(cat)
    assert not (after["trade_date"] == "2024-12-15").any()
    assert after[after["security_id"] == "SEC_A"]["trade_date"].max() == pd.Timestamp("2024-12-13")


def test_carried_bars_follow_a_changed_adjustment_basis(rebuild):
    cat, state, run = rebuild
    run()
    _append_forward(cat)
    state["cache"] = _bars(SIDS, "2023-12-27", CACHE_END, "yfinance_eod", adj=0.98)     # history re-adjusted for a dividend
    run()
    run()
    f = _read(cat).query("source == 'yfinance_forward'")
    np.testing.assert_allclose(f["adj_factor"], 0.98)
    np.testing.assert_allclose(f["adj_close"], f["close"] * 0.98)


def test_failed_validation_or_publish_keeps_the_old_partitions(rebuild, monkeypatch):
    import pit_data.catalog as cg
    from pit_data.price_store import PriceValidationError, price_validator

    cat, _, run = rebuild
    run()
    _append_forward(cat)
    before, files = _read(cat), cg.compute_table_hash("prices_daily", cat.cleaned_root)

    dup = pd.concat([before, before.tail(1)], ignore_index=True)
    with pytest.raises(PriceValidationError, match="duplicate keys"):
        write_cleaned_table("prices_daily", dup, partition_col="year", cleaned_root=cat.cleaned_root, validate=price_validator())
    with pytest.raises(PriceValidationError, match="missing newer bars"):
        write_cleaned_table("prices_daily", before[before["trade_date"] <= CACHE_END], partition_col="year",
                            cleaned_root=cat.cleaned_root, validate=price_validator(must_contain=before.tail(1)))
    assert cg.compute_table_hash("prices_daily", cat.cleaned_root) == files

    real, calls = cg.os.replace, []

    def flaky(src, dst):                     # the second partition swap fails
        if "year=" in str(dst) and ".staging" not in str(dst):
            calls.append(dst)
            if len(calls) == 2:
                raise OSError("disk error")
        return real(src, dst)

    monkeypatch.setattr(cg.os, "replace", flaky)
    with pytest.raises(OSError, match="disk error"):
        write_cleaned_table("prices_daily", before.assign(close=before["close"] + 1), partition_col="year", cleaned_root=cat.cleaned_root)
    monkeypatch.setattr(cg.os, "replace", real)
    assert cg.compute_table_hash("prices_daily", cat.cleaned_root) == files
    assert not list(cat.cleaned_root.glob(".staging_*"))


def test_daily_sync_refills_a_gap_once_and_never_touches_existing_bars(rebuild, monkeypatch):
    import pit_data.sync_forward_bars as sf

    cat, _, run = rebuild
    run()
    _append_forward(cat, end="2024-12-12")
    p = _read(cat)                           # 12-13 exists for one security only: a half-filled day
    half = _bars(["SEC_A"], "2024-12-13", "2024-12-13", "yfinance_forward", backfill=False, base=151.0)
    write_cleaned_table("prices_daily", pd.concat([p, half], ignore_index=True), partition_col="year", cleaned_root=cat.cleaned_root)
    before = _read(cat)

    def download(tickers, start, end, **_):
        days = trading_days(start, FORWARD_END)
        out = {}
        for t in tickers:                    # the vendor agrees with the lake; new days repeat the last close
            c = before[before["security_id"] == f"SEC_{t}"].drop_duplicates("trade_date").set_index("trade_date")["close"]
            c = c.reindex(pd.DatetimeIndex(days)).ffill()
            out[t] = pd.DataFrame({"Open": c, "High": c + 1, "Low": c - 1, "Close": c, "Adj Close": c, "Volume": 10.0, "Dividends": 0.0, "Stock Splits": 0.0})
        return pd.concat(out, axis=1)

    monkeypatch.setattr(sf.yf, "download", download)
    monkeypatch.setattr(sf, "last_closed_session", lambda: pd.Timestamp(FORWARD_END))
    res = sf.sync_forward_closed_bars(lake_root=cat.lake_root)
    assert res["new_dates"] == ["2024-12-13", "2024-12-16"] and res["new_rows"] == 5
    after = _read(cat)
    assert not after.duplicated(["security_id", "trade_date"]).any()
    merged = before.merge(after, on=KEY, suffixes=("", "_after"))
    assert len(merged) == len(before) and (merged["close"] == merged["close_after"]).all()

    assert sf.sync_forward_closed_bars(lake_root=cat.lake_root)["updated"] is False
    run()                                    # and a rebuild afterwards still keeps all of it
    assert len(_read(cat)) == len(after)


def test_unfinished_writes_of_another_process_are_never_read(rebuild):
    cat, _, run = rebuild
    run()
    (cat.cleaned_root / "prices_daily" / "year=2024" / ".tmp_half.parquet").write_bytes(b"PAR1 unfinished")
    assert _read(cat)["trade_date"].max() == pd.Timestamp(CACHE_END)
    cat.table_hashes()
