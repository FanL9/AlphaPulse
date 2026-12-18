"""End-to-End PIT Lakehouse Ingestion, Incremental Sync, DQ & Snapshot Orchestrator.

Usage:
    python -m pit_data.pipeline --mode full          # Full free-first historical build (2010-present)
    python -m pit_data.pipeline --mode incremental   # Incremental sync (resumes rate-limited Tiingo delisted + live updates)
    python -m pit_data.pipeline --mode dq-only       # Re-run 10-category DQ monitor & register snapshot
"""
from __future__ import annotations

import argparse
import json
import logging
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd

# Import all providers so ProviderRegistry is populated
import pit_data.providers.paid_stubs  # noqa: F401
from pit_data.calendar import last_closed_session
from pit_data.catalog import LakehouseCatalog, write_cleaned_table
from pit_data.config import PIT_START_DATE, TIINGO_FREE_HOURLY_BUDGET, ensure_lake_dirs
from pit_data.price_store import (
    carry_over_newer_bars,
    drop_unclosed_bars,
    newer_verified_bars,
    price_validator,
    price_write_lock,
)
from pit_data.providers.macro import AlfredMacroPITFetcher
from pit_data.providers.news import NewsPITNormalizer
from pit_data.providers.prices import (
    TiingoDelistedPriceFetcher,
    YFinanceActivePriceFetcher,
    extract_corporate_actions,
)
from pit_data.market_cap import build_pit_market_cap
from pit_data.providers.sec_edgar import SecEdgarPITFetcher, build_pit_market_cap_v1
from pit_data.providers.security_master import SecurityMasterBuilder
from pit_data.providers.sp500_constituents import SP500ConstituentsFetcher
from pit_data.quality import DataQualityMonitor
from pit_data.universe import (
    build_fixed_99_membership,
    build_sector_top9_pit_membership,
    build_sp500_pit_membership,
    compute_coverage_and_bias_audit,
)

log = logging.getLogger("pit_data.pipeline")


def run_pit_pipeline(
    *,
    mode: str = "full",
    use_cache: bool = True,
    tiingo_max_calls: int | None = None,
    fetch_openfigi: bool = True,
    lake_root: Path | None = None,
) -> dict[str, Any]:
    """Run the complete PIT Lakehouse build or incremental update."""
    ensure_lake_dirs()
    catalog = LakehouseCatalog(lake_root=lake_root)
    now_utc = datetime.now(timezone.utc)
    data_version = f"v{now_utc.strftime('%Y%m%d_%H%M%S')}"
    budget = TIINGO_FREE_HOURLY_BUDGET if tiingo_max_calls is None else tiingo_max_calls

    if mode == "dq-only":
        dq = DataQualityMonitor(catalog)
        cov_path = catalog.reports_root / "coverage_audit.json"
        cov = json.loads(cov_path.read_text(encoding="utf-8")) if cov_path.exists() else {}
        report = dq.run(coverage_audit=cov)
        return {"mode": mode, "dq": report}

    log.info("=== [1/7] Fetching historical S&P 500 constituents (2010-present) ===")
    sp_fetcher = SP500ConstituentsFetcher()
    sp_res = sp_fetcher.fetch({"start_date": PIT_START_DATE, "use_cache": use_cache}, data_version=data_version)
    spans_df, wiki_df = sp_res["spans"], sp_res["wiki"]
    log.info("S&P 500 spans >=2010: %d rows (%d unique tickers)", len(spans_df), spans_df["ticker"].nunique())

    log.info("=== [2/7] Building Permanent Security Master & LEAN Symbol Map ===")
    sm_builder = SecurityMasterBuilder()
    sm_res = sm_builder.fetch(
        {"spans_df": spans_df, "wiki_df": wiki_df, "use_cache": use_cache, "fetch_openfigi": fetch_openfigi},
        data_version=data_version,
    )
    security_master = sm_res["security_master"]
    symbol_map = sm_res["symbol_map"]
    log.info("Security Master: %d permanent securities, %d symbol_map intervals", len(security_master), len(symbol_map))

    log.info("=== [3/7] Fetching SEC EDGAR / EdgarTools Filings, Bi-Temporal Fundamentals & SIC Codes ===")
    sec_fetcher = SecEdgarPITFetcher()
    sec_res = sec_fetcher.fetch(
        {"security_master": security_master, "use_cache": use_cache, "max_workers": 8},
        data_version=data_version,
    )
    sic_by_sid: dict[str, int] = sec_res["sic_by_sid"]
    filings_pit: pd.DataFrame = sec_res["filings_pit"]
    fundamentals_pit: pd.DataFrame = sec_res["fundamentals_pit"]
    # Enrich security_master with official SEC SIC codes
    security_master["primary_sic"] = security_master["security_id"].map(sic_by_sid)
    log.info(
        "SEC EDGAR: %d SICs mapped, %d filings_pit rows, %d fundamentals_pit rows (%d restatements)",
        len(sic_by_sid),
        len(filings_pit),
        len(fundamentals_pit),
        int(fundamentals_pit["is_restatement"].sum()) if not fundamentals_pit.empty else 0,
    )

    log.info("=== [4/7] Fetching Free-First Prices (Tier 0 Legacy + Tier 1 yfinance + Tier 2 Tiingo Delisted) ===")
    yf_fetcher = YFinanceActivePriceFetcher()
    yf_prices = yf_fetcher.fetch(
        {"security_master": security_master, "start_date": PIT_START_DATE, "use_cache": use_cache},
        data_version=data_version,
    )
    tiingo_fetcher = TiingoDelistedPriceFetcher(hourly_budget=max(1, budget), catalog=catalog)
    tiingo_res = tiingo_fetcher.fetch(
        {
            "security_master": security_master,
            "start_date": PIT_START_DATE,
            "max_new_calls": budget,
            "use_cache": use_cache,
            "include_legacy_tiingo": True,
        },
        data_version=data_version,
    )
    tiingo_prices = tiingo_res["prices"]
    perma_cache = tiingo_res["perma_cache"]
    tiingo_stats = tiingo_res["stats"]

    # Record resolved permaTickers back into security_master
    if perma_cache:
        security_master["tiingo_perma_ticker"] = security_master["vendor_symbol_tiingo"].map(perma_cache)

    prices_parts = [df for df in (tiingo_prices, yf_prices) if df is not None and not df.empty]
    prices_daily = pd.concat(prices_parts, ignore_index=True) if prices_parts else pd.DataFrame()
    if not prices_daily.empty:
        prices_daily = prices_daily.drop_duplicates(["security_id", "trade_date", "source"], keep="last").reset_index(
            drop=True
        )
    # A rebuild from an older cache must keep the verified bars the daily sync appended after that cache
    prices_daily, carried = carry_over_newer_bars(drop_unclosed_bars(prices_daily), catalog.read_table("prices_daily"))
    if carried["carried_rows"]:
        log.info("Kept %d newer verified bars from the current lake: %s", carried["carried_rows"], carried["carried_dates"])
    log.info(
        "Prices Daily: %d rows across %d unique securities (Tiingo stats: %s)",
        len(prices_daily),
        prices_daily["security_id"].nunique() if not prices_daily.empty else 0,
        tiingo_stats,
    )

    corporate_actions = extract_corporate_actions(prices_daily, security_master, now_utc, data_version)

    log.info("=== [5/7] Computing Strictly PIT Daily Market Cap & Building Dynamic Universes ===")
    pit_market_cap = build_pit_market_cap(prices_daily, fundamentals_pit, security_master, now_utc, data_version)
    # The frozen forward strategies were trained on version 1 and keep reading it
    pit_market_cap_v1 = build_pit_market_cap_v1(prices_daily, fundamentals_pit, security_master, now_utc, data_version)

    # Identify which delisted stocks with Tiingo overlap haven't been fetched yet due to free quota
    have_px_sids = set(prices_daily["security_id"].astype(str).unique()) if not prices_daily.empty else set()
    cp_map = catalog.load_checkpoints("tiingo_delisted_prices")
    not_found_sids = {k for k, v in cp_map.items() if v.get("status") == "not_found"}
    rate_limited_sids = set(
        security_master.loc[
            (security_master["is_active"] == False)  # noqa: E712
            & (security_master["tiingo_catalog_overlap"] > 0)
            & (~security_master["security_id"].isin(have_px_sids))
            & (~security_master["security_id"].isin(not_found_sids)),
            "security_id",
        ].astype(str)
    )

    sp500_mem = build_sp500_pit_membership(
        spans_df, security_master, symbol_map, prices_daily, rate_limited_sids, now_utc, data_version
    )
    fixed99_mem = build_fixed_99_membership(security_master, prices_daily, now_utc, data_version)
    sector_top9_mem = build_sector_top9_pit_membership(
        sp500_mem, prices_daily, pit_market_cap, security_master, now_utc, data_version
    )

    # Preserve any previously saved custom_* universes
    existing_custom = pd.DataFrame()
    if catalog.table_exists("universe_membership"):
        old_u = catalog.read_table("universe_membership")
        if not old_u.empty and "universe_id" in old_u.columns:
            existing_custom = old_u[old_u["universe_id"].astype(str).str.startswith("custom_")].copy()

    univ_parts = [df for df in (fixed99_mem, sp500_mem, sector_top9_mem, existing_custom) if not df.empty]
    universe_membership = pd.concat(univ_parts, ignore_index=True) if univ_parts else pd.DataFrame()

    coverage_audit = compute_coverage_and_bias_audit(
        sp500_mem, sector_top9_mem, security_master, prices_daily, fundamentals_pit, pit_market_cap
    )
    catalog.reports_root.mkdir(parents=True, exist_ok=True)
    (catalog.reports_root / "coverage_audit.json").write_text(
        json.dumps(coverage_audit, indent=2, default=str), encoding="utf-8"
    )

    log.info("=== [6/7] Fetching True PIT Macro (ALFRED/FRED) & Normalizing News PIT ===")
    macro_fetcher = AlfredMacroPITFetcher()
    macro_pit = macro_fetcher.fetch({"start_date": PIT_START_DATE, "use_cache": use_cache}, data_version=data_version)

    news_normalizer = NewsPITNormalizer()
    news_pit = news_normalizer.fetch({"security_master": security_master}, data_version=data_version)

    log.info("=== [7/7] Persisting Parquet Lakehouse, Refreshing DuckDB Catalog, DQ Monitor & Snapshot ===")
    with price_write_lock(catalog.lake_root):
        # The daily sync may have appended bars while this rebuild was fetching: merge again under the lock
        current = catalog.read_table("prices_daily")
        newer = newer_verified_bars(prices_daily, current)
        prices_daily, late = carry_over_newer_bars(prices_daily, current)
        carried = {**carried, "carried_rows": carried["carried_rows"] + late["carried_rows"],
                   "carried_dates": sorted({*carried["carried_dates"], *late["carried_dates"]})}

        write_results = {}
        # Prices first: if they fail validation, no other table has been replaced yet
        write_results["prices_daily"] = write_cleaned_table(
            "prices_daily",
            prices_daily,
            partition_col="year",
            cleaned_root=catalog.cleaned_root,
            validate=price_validator(must_contain=newer),
        )
        write_results["security_master"] = write_cleaned_table("security_master", security_master, cleaned_root=catalog.cleaned_root)
        write_results["symbol_map"] = write_cleaned_table("symbol_map", symbol_map, cleaned_root=catalog.cleaned_root)
        write_results["universe_membership"] = write_cleaned_table(
            "universe_membership", universe_membership, cleaned_root=catalog.cleaned_root
        )
        if not corporate_actions.empty:
            write_results["corporate_actions"] = write_cleaned_table(
                "corporate_actions", corporate_actions, cleaned_root=catalog.cleaned_root
            )
        if not filings_pit.empty:
            write_results["filings_pit"] = write_cleaned_table("filings_pit", filings_pit, cleaned_root=catalog.cleaned_root)
        if not fundamentals_pit.empty:
            write_results["fundamentals_pit"] = write_cleaned_table(
                "fundamentals_pit", fundamentals_pit, cleaned_root=catalog.cleaned_root
            )
        if not pit_market_cap.empty:
            write_results["pit_market_cap"] = write_cleaned_table(
                "pit_market_cap", pit_market_cap, cleaned_root=catalog.cleaned_root
            )
        if not pit_market_cap_v1.empty:
            write_results["pit_market_cap_v1"] = write_cleaned_table(
                "pit_market_cap_v1", pit_market_cap_v1, cleaned_root=catalog.cleaned_root
            )
        if not macro_pit.empty:
            write_results["macro_pit"] = write_cleaned_table("macro_pit", macro_pit, cleaned_root=catalog.cleaned_root)
        if not news_pit.empty:
            write_results["news_pit"] = write_cleaned_table("news_pit", news_pit, cleaned_root=catalog.cleaned_root)

        views = catalog.refresh_persistent_catalog()
        log.info("DuckDB catalog refreshed with %d views: %s", len(views), views)

        dq = DataQualityMonitor(catalog)
        dq_report = dq.run(coverage_audit=coverage_audit)

        univ_versions = {
            uid: {
                "unique_securities": int(g["security_id"].nunique()),
                "intervals": int(len(g)),
            }
            for uid, g in universe_membership.groupby("universe_id")
        }
        as_of_cutoff = (
            str(pd.to_datetime(prices_daily["trade_date"]).max().date())
            if not prices_daily.empty
            else str(last_closed_session().date())
        )
        snap = catalog.register_snapshot(
            as_of_cutoff=as_of_cutoff,
            universe_versions=univ_versions,
            dq_run_id=dq_report["run_id"],
            dq_status=dq_report["overall_status"],
            coverage_summary=coverage_audit.get("survivorship_bias_analysis", {}),
            notes=f"PIT Lakehouse {mode} build (Option A free-first; Tiingo delisted stats: {tiingo_stats})",
        )
        log.info("Registered Snapshot %s (DQ=%s)", snap["snapshot_id"], dq_report["overall_status"])

    return {
        "mode": mode,
        "snapshot": snap,
        "tables": write_results,
        "tiingo_stats": tiingo_stats,
        "carried_over_prices": carried,
        "dq_summary": {
            "run_id": dq_report["run_id"],
            "overall_status": dq_report["overall_status"],
            "counts": dq_report["counts"],
        },
        "coverage_summary": coverage_audit.get("survivorship_bias_analysis", {}),
    }


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
    ap = argparse.ArgumentParser(description="AlphaPulse AI PIT Financial Data Lakehouse Pipeline")
    ap.add_argument("--mode", choices=["full", "incremental", "dq-only"], default="full")
    ap.add_argument("--no-cache", action="store_true")
    ap.add_argument("--tiingo-max-calls", type=int, default=TIINGO_FREE_HOURLY_BUDGET)
    ap.add_argument("--skip-openfigi", action="store_true")
    args = ap.parse_args()

    res = run_pit_pipeline(
        mode=args.mode,
        use_cache=not args.no_cache,
        tiingo_max_calls=args.tiingo_max_calls,
        fetch_openfigi=not args.skip_openfigi,
    )
    print(json.dumps(res, indent=2, default=str))


if __name__ == "__main__":
    main()
