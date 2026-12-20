"""Phase 2 Automated Tests: Snapshots, Cache Invalidation, Checkpoints/Resume & Data Quality Monitor."""
from __future__ import annotations

from pathlib import Path

import pandas as pd

from pit_data.catalog import LakehouseCatalog, write_cleaned_table
from pit_data.quality import DataQualityMonitor
from pit_data.store import PITDataStore


def test_snapshot_reproducibility_and_cache_invalidation(tmp_path: Path):
    cat = LakehouseCatalog(lake_root=tmp_path / "lake")
    df1 = pd.DataFrame(
        [
            {
                "security_id": "SEC_1",
                "current_ticker": "AAA",
                "delist_reason": "active",
                "event_time": pd.Timestamp("2020-01-02T21:00:00Z"),
                "published_at": pd.Timestamp("2020-01-02T21:20:00Z"),
                "available_from": pd.Timestamp("2020-01-02T21:20:00Z"),
                "ingested_at": pd.Timestamp("2026-12-15T00:00:00Z"),
                "revised_at": pd.NaT,
                "source": "test",
                "data_version": "v1",
            }
        ]
    )
    write_cleaned_table("security_master", df1, cleaned_root=cat.cleaned_root)
    snap1 = cat.register_snapshot(as_of_cutoff="2020-01-02", dq_status="PASS")
    snap2 = cat.register_snapshot(as_of_cutoff="2020-01-02", dq_status="PASS")

    # Identical data MUST produce identical content digest & snapshot_id
    assert snap1["content_digest"] == snap2["content_digest"]
    assert snap1["snapshot_id"] == snap2["snapshot_id"]

    cached_hashes = cat.table_hashes()
    valid, stale = cat.check_cache_valid(cached_hashes, ["security_master"])
    assert valid is True and stale == []

    # Mutate table -> hash MUST change and trigger cache invalidation
    df2 = pd.concat([df1, df1.assign(security_id="SEC_2", current_ticker="BBB")], ignore_index=True)
    write_cleaned_table("security_master", df2, cleaned_root=cat.cleaned_root)
    valid2, stale2 = cat.check_cache_valid(cached_hashes, ["security_master"])
    assert valid2 is False and stale2 == ["security_master"]

    snap3 = cat.register_snapshot(as_of_cutoff="2020-01-03", dq_status="PASS")
    assert snap3["content_digest"] != snap1["content_digest"]
    assert len(cat.list_snapshots()) == 2


def test_checkpoint_and_incremental_resume(tmp_path: Path):
    cat = LakehouseCatalog(lake_root=tmp_path / "lake")
    cat.save_checkpoint("tiingo_delisted_prices", "SEC_CELG", "ok", "CELG (2500 bars)")
    cat.save_checkpoint("tiingo_delisted_prices", "SEC_MISSING", "not_found", "404")

    # Simulate restart / resume: reload checkpoints from disk
    cat2 = LakehouseCatalog(lake_root=tmp_path / "lake")
    cps = cat2.load_checkpoints("tiingo_delisted_prices")
    assert cps["SEC_CELG"]["status"] == "ok"
    assert cps["SEC_MISSING"]["status"] == "not_found"

    # Upsert update on existing checkpoint key must not duplicate rows
    cat2.save_checkpoint("tiingo_delisted_prices", "SEC_CELG", "ok", "CELG (2505 bars)")
    df_cp = cat2.read_table("ingestion_checkpoints")
    assert len(df_cp[df_cp["item_key"] == "SEC_CELG"]) == 1


def test_dq_monitor_catches_injected_leakage_and_anomalies(tmp_path: Path):
    cat = LakehouseCatalog(lake_root=tmp_path / "lake")
    ing = pd.Timestamp("2026-12-15T00:00:00Z")

    # Inject: (1) available_from < published_at leakage, (2) negative close price, (3) duplicate PK
    bad_prices = pd.DataFrame(
        [
            {
                "security_id": "SEC_1",
                "trade_date": pd.Timestamp("2024-01-05"),
                "ticker_at_date": "AAA",
                "open": 10.0,
                "high": 11.0,
                "low": 9.0,
                "close": -5.0,
                "adj_close": -5.0,
                "adj_factor": 1.0,
                "div_cash": 0.0,
                "split_factor": 1.0,
                "year": 2024,
                "event_time": pd.Timestamp("2024-01-05T21:00:00Z"),
                "published_at": pd.Timestamp("2024-01-05T21:20:00Z"),
                "available_from": pd.Timestamp("2024-01-05T19:00:00Z"),  # LEAKAGE!
                "ingested_at": ing,
                "revised_at": pd.NaT,
                "source": "tiingo_eod",
                "data_version": "v1",
            },
            {
                "security_id": "SEC_1",
                "trade_date": pd.Timestamp("2024-01-05"),
                "ticker_at_date": "AAA",
                "open": 10.0,
                "high": 11.0,
                "low": 9.0,
                "close": 10.0,
                "adj_close": 10.0,
                "adj_factor": 1.0,
                "div_cash": 0.0,
                "split_factor": 1.0,
                "year": 2024,
                "event_time": pd.Timestamp("2024-01-05T21:00:00Z"),
                "published_at": pd.Timestamp("2024-01-05T21:20:00Z"),
                "available_from": pd.Timestamp("2024-01-05T21:20:00Z"),
                "ingested_at": ing,
                "revised_at": pd.NaT,
                "source": "tiingo_eod",
                "data_version": "v1",
            },
        ]
    )
    write_cleaned_table("prices_daily", bad_prices, partition_col="year", cleaned_root=cat.cleaned_root)

    report = DataQualityMonitor(cat).run()
    assert report["overall_status"] == "FAIL"
    assert report["checks"]["future_leakage_sentinels"]["status"] == "FAIL"
    assert report["checks"]["duplicates"]["status"] == "FAIL"
    assert report["checks"]["price_volume_anomalies"]["status"] == "FAIL"


def test_real_lakehouse_integrity_if_populated():
    """Verify real built Lakehouse (when present) passes leakage sentinels and key historical facts."""
    store = PITDataStore()
    if not store.catalog.table_exists("security_master"):
        return

    # 1. Renamed entity FB -> META shares one permanent security_id
    r_meta = store.resolve_security("META")
    r_fb = store.resolve_security("FB")
    assert not r_meta.empty and not r_fb.empty
    assert r_meta["security_id"].iloc[0] == r_fb["security_id"].iloc[0]

    # 2. Delisted S&P 500 companies exist in sp500_pit during their active years and NOT after exit
    sp_2018 = store.get_universe("sp500_pit", as_of="2018-06-01")
    sp_2025 = store.get_universe("sp500_pit", as_of="2025-06-01")
    assert len(sp_2018) >= 480
    assert len(sp_2025) >= 480
    assert "CELG" in set(sp_2018["ticker_at_date"])
    assert "CELG" not in set(sp_2025["ticker_at_date"])

    # 3. Real DQ latest report has ZERO critical future-leakage violations
    dq_path = store.catalog.reports_root / "dq_latest.json"
    if dq_path.exists():
        import json

        dq = json.loads(dq_path.read_text(encoding="utf-8"))
        assert dq["checks"]["future_leakage_sentinels"]["critical_violations"] == 0


def test_dq_monitor_lists_a_new_price_jump_next_to_larger_old_ones(tmp_path: Path):
    cat = LakehouseCatalog(lake_root=tmp_path / "lake")
    stamp = pd.Timestamp("2026-12-18T21:20:00Z")

    def bars(sid: str, day: str, jump: float) -> list[dict]:
        days = [pd.Timestamp(day), pd.Timestamp(day) + pd.Timedelta(days=1)]
        return [{"security_id": sid, "trade_date": d, "ticker_at_date": sid, "open": c, "high": c, "low": c, "close": c, "adj_close": c, "adj_factor": f, "div_cash": 0.0, "split_factor": 1.0,
                 "year": d.year, "event_time": stamp, "published_at": stamp, "available_from": stamp, "ingested_at": stamp, "revised_at": pd.NaT, "source": "tiingo_eod", "data_version": "v1"}
                for d, c, f in zip(days, (10.0, 10.0 * (1 + jump)), (1.0, 1.0 + jump / 10))]

    rows = [r for i in range(30) for r in bars(f"OLD{i}", "2024-01-04", 3.0 + i)] + bars("NEW", "2026-12-17", 0.9)
    write_cleaned_table("prices_daily", pd.DataFrame(rows), partition_col="year", cleaned_root=cat.cleaned_root)
    issues = DataQualityMonitor(cat).run()["issues"]
    for kind, n in (("price_volume_anomalies", 25), ("adj_factor_anomalies", 20)):
        found = [i["entity"] for i in issues if i["category"] == kind]
        assert len(found) == n + 1 and "NEW (NEW)" in found, (kind, found)
