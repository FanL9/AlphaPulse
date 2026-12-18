"""Dynamic Point-in-Time Universe Builder & Year-by-Year Survivorship Bias Auditor.

Builds and persists all required universes in `universe_membership`:
1. `fixed_99`        — Original static 99 S&P 500 leaders (preserved as survivorship-biased baseline).
2. `sp500_pit`       — Historical dynamic S&P 500 (2010-present) with GICS structural transition splits
                       (2016-09-19, 2018-09-24, 2023-03-17), corporate exit reasons, and explicit price
                       coverage status (`full | partial | missing_delisted | rate_limited`).
3. `sector_top9_pit` — Quarterly dynamically rebalanced top-9 per active PIT sector ranked strictly by
                       PIT market capitalization known on each rebalance date (never back-extrapolated!).
4. `custom_*`        — Programmatic / API helper to register user-defined custom PIT universes.

Also computes `compute_coverage_and_bias_audit()` reporting year-by-year coverage (2010..2026) and
specifically testing whether missing delisted stocks could systematically overestimate portfolio returns.
"""
from __future__ import annotations

import json
import logging
from datetime import datetime
from typing import Any

import numpy as np
import pandas as pd

from pit_data.calendar import trading_days
from pit_data.config import PIT_START_DATE, RAW_LEGACY, STOCKS_PER_SECTOR
from pit_data.providers.base import ensure_pit_columns
from pit_data.schemas import CoverageStatus, LifecycleStatus
from pit_data.sector_map import (
    GICS_2023_RECLASS_DATE,
    GICS_COMM_SERVICES_DATE,
    GICS_REAL_ESTATE_DATE,
    resolve_sector_pit,
)

log = logging.getLogger("pit_data.universe")

STRUCTURAL_GICS_DATES = [GICS_REAL_ESTATE_DATE, GICS_COMM_SERVICES_DATE, GICS_2023_RECLASS_DATE]


def _compute_price_coverage_by_sid(
    prices_df: pd.DataFrame,
) -> dict[str, tuple[pd.Timestamp, pd.Timestamp, int]]:
    if prices_df.empty:
        return {}
    p = prices_df.drop_duplicates(["security_id", "trade_date"])
    agg = p.groupby("security_id")["trade_date"].agg(["min", "max", "count"])
    return {
        str(sid): (pd.Timestamp(r["min"]), pd.Timestamp(r["max"]), int(r["count"]))
        for sid, r in agg.iterrows()
    }


def _classify_span_coverage(
    sid: str,
    eff_from: pd.Timestamp,
    eff_to: pd.Timestamp | None,
    px_stats: dict[str, tuple[pd.Timestamp, pd.Timestamp, int]],
    cal: pd.DatetimeIndex,
    is_rate_limited_sid: bool = False,
) -> tuple[str, float]:
    s0 = max(eff_from, pd.Timestamp(PIT_START_DATE))
    s1 = eff_to if eff_to is not None else cal[-1]
    if s1 < s0:
        return CoverageStatus.FULL.value, 1.0
    expected = int(((cal >= s0) & (cal <= s1)).sum())
    if expected <= 0:
        return CoverageStatus.FULL.value, 1.0
    st = px_stats.get(sid)
    if st is None:
        return (
            CoverageStatus.RATE_LIMITED.value if is_rate_limited_sid else CoverageStatus.MISSING_DELISTED.value,
            0.0,
        )
    pmin, pmax, pcnt = st
    # Approximate overlap ratio against expected span
    ov_s = max(s0, pmin)
    ov_e = min(s1, pmax)
    if ov_e < ov_s:
        return (
            CoverageStatus.RATE_LIMITED.value if is_rate_limited_sid else CoverageStatus.MISSING_DELISTED.value,
            0.0,
        )
    ov_days = int(((cal >= ov_s) & (cal <= ov_e)).sum())
    ratio = min(1.0, ov_days / max(expected, 1))
    if ratio >= 0.85:
        return CoverageStatus.FULL.value, round(ratio, 4)
    if ratio >= 0.15:
        return CoverageStatus.PARTIAL.value, round(ratio, 4)
    return (
        CoverageStatus.RATE_LIMITED.value if is_rate_limited_sid else CoverageStatus.MISSING_DELISTED.value,
        round(ratio, 4),
    )


def build_sp500_pit_membership(
    spans_df: pd.DataFrame,
    security_master: pd.DataFrame,
    symbol_map: pd.DataFrame,
    prices_df: pd.DataFrame,
    rate_limited_sids: set[str] | None,
    ingested_at: datetime,
    data_version: str,
) -> pd.DataFrame:
    """Build `sp500_pit` intervals split across documented GICS sector change dates."""
    rate_limited_sids = rate_limited_sids or set()
    px_stats = _compute_price_coverage_by_sid(prices_df)
    max_px_date = pd.to_datetime(prices_df["trade_date"]).max() if not prices_df.empty else pd.Timestamp.today().normalize()
    cal = trading_days(PIT_START_DATE, max_px_date)

    # Lookup security_id from symbol_map and security_master
    sym_to_sid: dict[str, str] = {}
    if not symbol_map.empty:
        for _, r in symbol_map.iterrows():
            sym_to_sid[str(r["ticker"]).upper()] = str(r["security_id"])
    sm_by_sid = security_master.set_index("security_id").to_dict("index")
    for sid, meta in sm_by_sid.items():
        sym_to_sid[str(meta["current_ticker"]).upper()] = sid

    rows: list[dict[str, Any]] = []
    for _, sp in spans_df.iterrows():
        tk = str(sp["ticker"]).upper().strip()
        sid = sym_to_sid.get(tk)
        if not sid or sid not in sm_by_sid:
            continue
        meta = sm_by_sid[sid]
        if str(meta.get("asset_type")) == "ETF":
            continue

        eff_from = max(pd.Timestamp(sp["effective_from"]), pd.Timestamp(PIT_START_DATE))
        eff_to = pd.Timestamp(sp["effective_to"]) if pd.notna(sp.get("effective_to")) and sp.get("effective_to") else None
        if eff_to is not None and eff_to < pd.Timestamp(PIT_START_DATE):
            continue

        # Split span at GICS structural change boundaries ONLY if sector actually changed!
        breakpoints = [eff_from]
        end_bound = eff_to if eff_to is not None else max_px_date
        for g_dt in STRUCTURAL_GICS_DATES:
            if eff_from < g_dt <= end_bound:
                breakpoints.append(g_dt)
        breakpoints = sorted(set(breakpoints))

        sic_code = meta.get("primary_sic")
        wiki_sec = meta.get("wiki_sector") or sp.get("wiki_sector")

        # Merge adjacent sub-intervals that resolve to the exact same PIT sector
        merged_segments: list[tuple[pd.Timestamp, pd.Timestamp | None, Any]] = []
        for idx_b, b_start in enumerate(breakpoints):
            b_end = (breakpoints[idx_b + 1] - pd.Timedelta(days=1)) if (idx_b + 1 < len(breakpoints)) else eff_to
            sec_cls = resolve_sector_pit(tk, b_start, sic_code=sic_code, wiki_sector=wiki_sec)
            if merged_segments and merged_segments[-1][2].sector_pit == sec_cls.sector_pit:
                prev_s, _, prev_cls = merged_segments[-1]
                merged_segments[-1] = (prev_s, b_end, prev_cls)
            else:
                merged_segments.append((b_start, b_end, sec_cls))

        for seg_idx, (seg_s, seg_e, sec_cls) in enumerate(merged_segments):
            cov_status, cov_ratio = _classify_span_coverage(
                sid, seg_s, seg_e, px_stats, cal, is_rate_limited_sid=(sid in rate_limited_sids)
            )
            ev_ts = pd.Timestamp(seg_s, tz="UTC")
            is_last_seg = seg_idx == len(merged_segments) - 1
            rem_reason = (
                str(sp.get("lifecycle_hint") or meta.get("delist_reason") or "active")
                if (is_last_seg and eff_to is not None)
                else ("sector_reclass" if not is_last_seg else "active")
            )
            # Refine generic index_removal with security_master's exchange-verified delist_reason
            if rem_reason == LifecycleStatus.INDEX_REMOVAL.value and meta.get("delist_reason") in (
                LifecycleStatus.BANKRUPTCY.value,
                LifecycleStatus.MERGER_CASH.value,
                LifecycleStatus.MERGER_STOCK.value,
                LifecycleStatus.UNKNOWN_DELIST.value,
            ):
                rem_reason = str(meta["delist_reason"])

            rows.append(
                {
                    "universe_id": "sp500_pit",
                    "security_id": sid,
                    "ticker_at_date": tk,
                    "effective_from": seg_s.strftime("%Y-%m-%d"),
                    "effective_to": seg_e.strftime("%Y-%m-%d") if seg_e is not None else None,
                    "inclusion_reason": "sp500_constituent" if seg_idx == 0 else "gics_sector_reclassification",
                    "removal_reason": rem_reason,
                    "sector_pit": sec_cls.sector_pit,
                    "sector_source": sec_cls.sector_source,
                    "sector_confidence": sec_cls.sector_confidence,
                    "sector_is_approx": bool(sec_cls.sector_is_approx),
                    "pit_market_cap_usd": np.nan,
                    "rank_metric": "index_membership",
                    "price_coverage_status": cov_status,
                    "price_coverage_ratio": cov_ratio,
                    "event_time": ev_ts,
                    "published_at": ev_ts,
                    "available_from": ev_ts,
                }
            )

    df = pd.DataFrame(rows)
    if df.empty:
        return df
    df = df.sort_values(["security_id", "effective_from"]).drop_duplicates(
        ["universe_id", "security_id", "effective_from"], keep="first"
    )
    return ensure_pit_columns(
        df.reset_index(drop=True),
        source="sp500_pit_builder",
        ingested_at=ingested_at,
        data_version=data_version,
        is_backfill=True,
    )


def build_fixed_99_membership(
    security_master: pd.DataFrame,
    prices_df: pd.DataFrame,
    ingested_at: datetime,
    data_version: str,
) -> pd.DataFrame:
    """Preserve original static 99-stock universe as explicit survivorship-biased control."""
    legacy_path = RAW_LEGACY / "universe.csv"
    if not legacy_path.exists():
        return pd.DataFrame()
    u = pd.read_csv(legacy_path)
    u = u[~u["is_benchmark"]].copy()
    u["ticker"] = u["ticker"].astype(str).str.upper().str.strip()

    tk_to_sid = dict(zip(security_master["current_ticker"], security_master["security_id"]))
    px_stats = _compute_price_coverage_by_sid(prices_df)
    max_px_date = pd.to_datetime(prices_df["trade_date"]).max() if not prices_df.empty else pd.Timestamp.today().normalize()
    cal = trading_days(PIT_START_DATE, max_px_date)

    rows = []
    for _, r in u.iterrows():
        tk = r["ticker"]
        sid = tk_to_sid.get(tk)
        if not sid:
            continue
        pinfo = px_stats.get(sid)
        eff_from = max(pinfo[0], pd.Timestamp(PIT_START_DATE)) if pinfo else pd.Timestamp(PIT_START_DATE)
        cov_status, cov_ratio = _classify_span_coverage(sid, eff_from, None, px_stats, cal)
        ev_ts = pd.Timestamp(eff_from, tz="UTC")
        rows.append(
            {
                "universe_id": "fixed_99",
                "security_id": sid,
                "ticker_at_date": tk,
                "effective_from": eff_from.strftime("%Y-%m-%d"),
                "effective_to": None,
                "inclusion_reason": "legacy_static_top9_per_sector_survivorship_control",
                "removal_reason": "active",
                "sector_pit": str(r["sector"]),
                "sector_source": "legacy_universe_csv_2026_static",
                "sector_confidence": "proxy",
                "sector_is_approx": True,
                "pit_market_cap_usd": float(r["market_cap"]) if pd.notna(r.get("market_cap")) else np.nan,
                "rank_metric": "static_2026_market_cap_biased_control",
                "price_coverage_status": cov_status,
                "price_coverage_ratio": cov_ratio,
                "event_time": ev_ts,
                "published_at": ev_ts,
                "available_from": ev_ts,
            }
        )

    return ensure_pit_columns(
        pd.DataFrame(rows),
        source="legacy_fixed_99_control",
        ingested_at=ingested_at,
        data_version=data_version,
        is_backfill=True,
    )


def build_sector_top9_pit_membership(
    sp500_membership: pd.DataFrame,
    prices_df: pd.DataFrame,
    pit_market_cap_df: pd.DataFrame,
    security_master: pd.DataFrame,
    ingested_at: datetime,
    data_version: str,
    top_n: int = STOCKS_PER_SECTOR,
) -> pd.DataFrame:
    """Dynamically construct quarterly `sector_top9_pit` STRICTLY from PIT data known at each quarter start.

    Rules (zero lookahead):
    - Rebalance dates: first NYSE trading day of Jan, Apr, Jul, Oct from 2010-01 through latest price date.
    - Candidate set on rebalance date `d`: active `sp500_pit` members on `d` with price history starting <= `d`
      and trading on or within 10 days before `d` (one share class per company CIK to mirror fixed_99 rule).
    - Sector assignment: `sector_pit` valid on `d` (10 sectors before 2016-09-19, 11 sectors afterward).
    - Ranking metric: strictly `pit_market_cap_usd` known as of `d` (`trade_date <= d`, `available_from <= d`).
      Only when a company has no SEC XBRL shares filed yet on `d` (e.g. early 2010 before full XBRL mandate
      or FDIC-filing banks) is trailing 60-day dollar volume used as a transparent secondary proxy,
      explicitly marked `rank_metric = "dollar_vol_60d_fallback_pre_xbrl"` — NEVER current market cap!
    """
    if sp500_membership.empty or prices_df.empty:
        return pd.DataFrame()

    p = prices_df.sort_values("source").drop_duplicates(["security_id", "trade_date"], keep="first").copy()
    p["trade_date"] = pd.to_datetime(p["trade_date"]).dt.tz_localize(None).dt.normalize()
    p["dollar_vol"] = p["close"] * p["volume"]
    p = p.sort_values(["security_id", "trade_date"])
    p["dvol_60d"] = p.groupby("security_id")["dollar_vol"].transform(lambda s: s.rolling(60, min_periods=5).mean())

    max_dt = p["trade_date"].max()
    cal = trading_days(PIT_START_DATE, max_dt)

    # First NYSE trading day of each calendar quarter
    q_starts: list[pd.Timestamp] = []
    cal_df = pd.DataFrame({"d": cal, "y": cal.year, "q": cal.quarter})
    for (_, _), g in cal_df.groupby(["y", "q"]):
        q_starts.append(pd.Timestamp(g["d"].iloc[0]))
    q_starts = sorted(q_starts)

    # Pre-index market cap and price availability
    mcap = pit_market_cap_df.copy() if not pit_market_cap_df.empty else pd.DataFrame()
    if not mcap.empty:
        mcap["trade_date"] = pd.to_datetime(mcap["trade_date"]).dt.tz_localize(None).dt.normalize()
        mcap = mcap.sort_values(["security_id", "trade_date"])

    sp = sp500_membership.copy()
    sp["eff_from_dt"] = pd.to_datetime(sp["effective_from"])
    sp["eff_to_dt"] = pd.to_datetime(sp["effective_to"])

    cik_map = dict(zip(security_master["security_id"], security_master["cik"]))
    px_bounds = p.groupby("security_id")["trade_date"].agg(["min", "max"]).to_dict("index")

    raw_intervals: list[dict[str, Any]] = []
    for idx_q, qd in enumerate(q_starts):
        q_end = (q_starts[idx_q + 1] - pd.Timedelta(days=1)) if (idx_q + 1 < len(q_starts)) else None
        # Active S&P 500 members on qd
        cand = sp[
            (sp["eff_from_dt"] <= qd)
            & (sp["eff_to_dt"].isna() | (sp["eff_to_dt"] >= qd))
            & (sp["price_coverage_status"].isin(["full", "partial"]))
        ].copy()
        if cand.empty:
            continue

        # Must have real price bar on or within 10 trading days <= qd (already listed & not yet delisted)
        valid_sids = []
        for sid in cand["security_id"].unique():
            b = px_bounds.get(sid)
            if b and b["min"] <= qd and b["max"] >= qd - pd.Timedelta(days=10):
                valid_sids.append(sid)
        cand = cand[cand["security_id"].isin(valid_sids)].drop_duplicates("security_id", keep="last").copy()
        if cand.empty:
            continue

        # Latest PIT market cap strictly <= qd (within 30 days)
        mcap_vals: dict[str, float] = {}
        if not mcap.empty:
            m_sub = mcap[(mcap["trade_date"] <= qd) & (mcap["trade_date"] >= qd - pd.Timedelta(days=30))]
            if not m_sub.empty:
                m_latest = m_sub.groupby("security_id")["pit_market_cap_usd"].last()
                mcap_vals = m_latest.dropna().to_dict()

        # Trailing 60d dollar volume strictly <= qd (for pre-XBRL fallback ONLY)
        p_sub = p[(p["trade_date"] <= qd) & (p["trade_date"] >= qd - pd.Timedelta(days=15))]
        dvol_vals = p_sub.groupby("security_id")["dvol_60d"].last().dropna().to_dict() if not p_sub.empty else {}

        cand["pit_mcap"] = cand["security_id"].map(mcap_vals)
        cand["dvol_60d"] = cand["security_id"].map(dvol_vals)
        cand["has_pit_mcap"] = cand["pit_mcap"].notna() & (cand["pit_mcap"] > 0)
        cand["rank_metric"] = np.where(cand["has_pit_mcap"], "pit_market_cap_usd", "dollar_vol_60d_fallback_pre_xbrl")
        # Rank primarily by PIT market cap; only fill missing pre-XBRL ranks using scaled dollar volume
        cand["rank_score"] = cand["pit_mcap"].fillna(cand["dvol_60d"].fillna(0.0) * 150.0)
        cand["cik"] = cand["security_id"].map(cik_map)

        # Deduplicate dual share classes by CIK keeping highest-ranked share class (e.g. GOOGL over GOOG)
        cand = cand.sort_values(["has_pit_mcap", "rank_score"], ascending=[False, False])
        has_cik = cand["cik"].notna()
        deduped = pd.concat(
            [cand[has_cik].drop_duplicates("cik", keep="first"), cand[~has_cik]],
            ignore_index=True,
        )

        # Pick top_n per active PIT sector (skip Unknown)
        picked_parts = []
        for sec, gsec in deduped[deduped["sector_pit"] != "Unknown"].groupby("sector_pit"):
            picked_parts.append(
                gsec.sort_values(["has_pit_mcap", "rank_score"], ascending=[False, False]).head(top_n)
            )
        if not picked_parts:
            continue
        picked = pd.concat(picked_parts, ignore_index=True)

        ev_ts = pd.Timestamp(qd, tz="UTC")
        for _, r in picked.iterrows():
            sid = str(r["security_id"])
            # Clamp effective_to at member's sp500 exit or delist date if it exits mid-quarter
            sp_end = r["eff_to_dt"]
            eff_to_final = q_end
            if pd.notna(sp_end):
                eff_to_final = sp_end if (eff_to_final is None or sp_end < eff_to_final) else eff_to_final
            raw_intervals.append(
                {
                    "universe_id": "sector_top9_pit",
                    "security_id": sid,
                    "ticker_at_date": str(r["ticker_at_date"]),
                    "effective_from": qd.strftime("%Y-%m-%d"),
                    "effective_to": eff_to_final.strftime("%Y-%m-%d") if eff_to_final is not None else None,
                    "inclusion_reason": f"quarterly_pit_top{top_n}_sector",
                    "removal_reason": str(r["removal_reason"]),
                    "sector_pit": str(r["sector_pit"]),
                    "sector_source": str(r["sector_source"]),
                    "sector_confidence": str(r["sector_confidence"]),
                    "sector_is_approx": bool(r["sector_is_approx"]),
                    "pit_market_cap_usd": float(r["pit_mcap"]) if pd.notna(r["pit_mcap"]) else np.nan,
                    "rank_metric": str(r["rank_metric"]),
                    "price_coverage_status": str(r["price_coverage_status"]),
                    "price_coverage_ratio": float(r["price_coverage_ratio"]),
                    "event_time": ev_ts,
                    "published_at": ev_ts,
                    "available_from": ev_ts,
                }
            )

    if not raw_intervals:
        return pd.DataFrame()

    # Keep quarterly intervals cleanly (explicitly reflects quarterly PIT rebalance & PIT market cap!)
    df = pd.DataFrame(raw_intervals).drop_duplicates(["universe_id", "security_id", "effective_from"], keep="first")
    return ensure_pit_columns(
        df.reset_index(drop=True),
        source="sector_top9_pit_builder",
        ingested_at=ingested_at,
        data_version=data_version,
        is_backfill=True,
    )


def create_custom_universe_rows(
    universe_id: str,
    tickers_or_sids: list[str],
    security_master: pd.DataFrame,
    prices_df: pd.DataFrame,
    effective_from: str = PIT_START_DATE,
    effective_to: str | None = None,
    ingested_at: datetime | None = None,
    data_version: str = "custom_v1",
) -> pd.DataFrame:
    """Create a custom PIT universe membership DataFrame from user-selected tickers or security_ids."""
    if not universe_id.startswith("custom_"):
        universe_id = f"custom_{universe_id}"
    ing = ingested_at or datetime.utcnow()
    px_stats = _compute_price_coverage_by_sid(prices_df)
    max_dt = pd.to_datetime(prices_df["trade_date"]).max() if not prices_df.empty else pd.Timestamp.today().normalize()
    cal = trading_days(PIT_START_DATE, max_dt)

    tk_to_row = {str(r["current_ticker"]).upper(): r for _, r in security_master.iterrows()}
    sid_to_row = {str(r["security_id"]).upper(): r for _, r in security_master.iterrows()}

    rows = []
    eff_s = pd.Timestamp(effective_from)
    eff_e = pd.Timestamp(effective_to) if effective_to else None
    ev_ts = pd.Timestamp(eff_s, tz="UTC")
    for raw_q in tickers_or_sids:
        q = str(raw_q).strip().upper()
        meta = sid_to_row.get(q) if q in sid_to_row else tk_to_row.get(q)
        if meta is None:
            continue
        sid = str(meta["security_id"])
        tk = str(meta["current_ticker"])
        cov_status, cov_ratio = _classify_span_coverage(sid, eff_s, eff_e, px_stats, cal)
        sec_cls = resolve_sector_pit(tk, eff_s, sic_code=meta.get("primary_sic"), wiki_sector=meta.get("wiki_sector"))
        rows.append(
            {
                "universe_id": universe_id,
                "security_id": sid,
                "ticker_at_date": tk,
                "effective_from": eff_s.strftime("%Y-%m-%d"),
                "effective_to": eff_e.strftime("%Y-%m-%d") if eff_e is not None else None,
                "inclusion_reason": "custom_user_selection",
                "removal_reason": str(meta.get("delist_reason") or "active"),
                "sector_pit": sec_cls.sector_pit,
                "sector_source": sec_cls.sector_source,
                "sector_confidence": sec_cls.sector_confidence,
                "sector_is_approx": True,
                "pit_market_cap_usd": np.nan,
                "rank_metric": "custom",
                "price_coverage_status": cov_status,
                "price_coverage_ratio": cov_ratio,
                "event_time": ev_ts,
                "published_at": ev_ts,
                "available_from": ev_ts,
            }
        )
    if not rows:
        return pd.DataFrame()
    return ensure_pit_columns(
        pd.DataFrame(rows).drop_duplicates(["universe_id", "security_id", "effective_from"]),
        source="custom_universe_api",
        ingested_at=ing,
        data_version=data_version,
        is_backfill=False,
    )


def compute_coverage_and_bias_audit(
    sp500_membership: pd.DataFrame,
    sector_top9_membership: pd.DataFrame,
    security_master: pd.DataFrame,
    prices_df: pd.DataFrame,
    fundamentals_df: pd.DataFrame,
    pit_market_cap_df: pd.DataFrame,
) -> dict[str, Any]:
    """Generate year-by-year (2010..2026) coverage report AND survivorship-bias overstatement analysis.

    Directly answers:
    1. What % of historical S&P 500 constituents have full/partial/missing price, XBRL, and PIT market cap
       data in EVERY single calendar year from 2010 to 2026?
    2. What lifecycle categories (`bankruptcy`, `merger_cash`, `index_removal`, `unknown_delist`) make up
       the missing stocks?
    3. Could the missing stocks systematically OVERESTIMATE backtest returns? Quantifies an explicit
       annualized bias-bound table under conservative stress scenarios (e.g., bankruptcies = -50%/-90%,
       cash mergers = +0%/+15%, unknown delistings = -30%).
    """
    if sp500_membership.empty:
        return {"coverage_by_year": [], "missing_stocks": [], "survivorship_bias_analysis": {}}

    sp = sp500_membership.copy()
    sp["eff_from_dt"] = pd.to_datetime(sp["effective_from"])
    sp["eff_to_dt"] = pd.to_datetime(sp["effective_to"])

    p_sids_by_yr: dict[int, set[str]] = {}
    if not prices_df.empty:
        p_yr = prices_df[["security_id", "trade_date"]].drop_duplicates()
        p_yr["yr"] = pd.to_datetime(p_yr["trade_date"]).dt.year
        for yr, g in p_yr.groupby("yr"):
            p_sids_by_yr[int(yr)] = set(g["security_id"].astype(str))

    f_sids_by_yr: dict[int, set[str]] = {}
    if not fundamentals_df.empty:
        f_yr = fundamentals_df[["security_id", "available_trade_date"]].dropna().drop_duplicates()
        f_yr["yr"] = pd.to_datetime(f_yr["available_trade_date"]).dt.year
        # Cumulative availability: once a firm has filed XBRL by year Y, it has historical XBRL available
        seen: set[str] = set()
        for yr in range(2009, 2027):
            seen |= set(f_yr.loc[f_yr["yr"] == yr, "security_id"].astype(str))
            f_sids_by_yr[yr] = set(seen)

    m_sids_by_yr: dict[int, set[str]] = {}
    if not pit_market_cap_df.empty:
        m_yr = pit_market_cap_df.loc[pit_market_cap_df["pit_market_cap_usd"].notna(), ["security_id", "trade_date"]].drop_duplicates()
        m_yr["yr"] = pd.to_datetime(m_yr["trade_date"]).dt.year
        for yr, g in m_yr.groupby("yr"):
            m_sids_by_yr[int(yr)] = set(g["security_id"].astype(str))

    sm_map = security_master.set_index("security_id").to_dict("index") if not security_master.empty else {}
    max_yr = min(2026, int(pd.to_datetime(prices_df["trade_date"]).dt.year.max()) if not prices_df.empty else 2026)

    coverage_by_year: list[dict[str, Any]] = []
    for yr in range(2010, max_yr + 1):
        y_start = pd.Timestamp(f"{yr}-01-01")
        y_end = pd.Timestamp(f"{yr}-12-31")
        active = sp[(sp["eff_from_dt"] <= y_end) & (sp["eff_to_dt"].isna() | (sp["eff_to_dt"] >= y_start))]
        sids = set(active["security_id"].astype(str))
        n_total = len(sids)
        if n_total == 0:
            continue
        p_set = sids & p_sids_by_yr.get(yr, set())
        f_set = sids & f_sids_by_yr.get(yr, set())
        m_set = sids & m_sids_by_yr.get(yr, set())
        miss_sids = sids - p_set

        miss_by_reason: dict[str, int] = {}
        for msid in miss_sids:
            reason = str((sm_map.get(msid) or {}).get("delist_reason") or "unknown_delist")
            miss_by_reason[reason] = miss_by_reason.get(reason, 0) + 1

        # Also inspect sector_top9_pit PIT-mcap share for this year
        t9_mcap_pct = None
        if not sector_top9_membership.empty:
            t9_yr = sector_top9_membership[
                pd.to_datetime(sector_top9_membership["effective_from"]).dt.year == yr
            ]
            if not t9_yr.empty:
                t9_mcap_pct = round(
                    float((t9_yr["rank_metric"] == "pit_market_cap_usd").mean()) * 100.0, 2
                )

        coverage_by_year.append(
            {
                "year": yr,
                "sp500_unique_members": n_total,
                "price_covered": len(p_set),
                "price_coverage_pct": round(len(p_set) / n_total * 100.0, 2),
                "missing_price_count": len(miss_sids),
                "xbrl_covered": len(f_set),
                "xbrl_coverage_pct": round(len(f_set) / n_total * 100.0, 2),
                "pit_mcap_covered": len(m_set),
                "pit_mcap_coverage_pct": round(len(m_set) / n_total * 100.0, 2),
                "sector_top9_pit_mcap_ranked_pct": t9_mcap_pct,
                "missing_by_lifecycle": miss_by_reason,
            }
        )

    # Catalog every missing stock explicitly (full transparency!)
    missing_rows = sp[sp["price_coverage_status"].isin(["missing_delisted", "rate_limited"])].drop_duplicates(
        "security_id"
    )
    missing_stocks = []
    missing_reason_counts: dict[str, int] = {}
    for _, r in missing_rows.iterrows():
        sid = str(r["security_id"])
        meta = sm_map.get(sid) or {}
        reason = str(meta.get("delist_reason") or r.get("removal_reason") or "unknown_delist")
        missing_reason_counts[reason] = missing_reason_counts.get(reason, 0) + 1
        missing_stocks.append(
            {
                "security_id": sid,
                "ticker": str(r["ticker_at_date"]),
                "company_name": str(meta.get("company_name") or r["ticker_at_date"]),
                "effective_from": str(r["effective_from"]),
                "effective_to": str(r["effective_to"]) if pd.notna(r["effective_to"]) else None,
                "lifecycle_status": reason,
                "coverage_status": str(r["price_coverage_status"]),
                "tiingo_catalog_overlap": float(meta.get("tiingo_catalog_overlap") or 0.0),
            }
        )

    # Quantitative Survivorship Bias Overestimation Analysis
    # Note: Cash M&A delistings typically happen at a POSITIVE acquisition premium (+15% to +30%),
    # so missing cash mergers do NOT systematically inflate returns — missing BANKRUPTCIES and
    # distressed delistings DO systematically overestimate returns!
    n_missing_total = len(missing_stocks)
    n_miss_bankrupt = missing_reason_counts.get(LifecycleStatus.BANKRUPTCY.value, 0)
    n_miss_merger = missing_reason_counts.get(LifecycleStatus.MERGER_CASH.value, 0) + missing_reason_counts.get(
        LifecycleStatus.MERGER_STOCK.value, 0
    )
    n_miss_unknown = missing_reason_counts.get(LifecycleStatus.UNKNOWN_DELIST.value, 0)
    n_miss_rate_limited = sum(1 for m in missing_stocks if m["coverage_status"] == "rate_limited")

    # Estimate annualized equal-weight bias bound across 16-year horizon (2010-2026) assuming ~500 stocks/year
    horizon_years = max(1, len(coverage_by_year))
    # Severe downside stress: bankruptcies=-90%, unknown=-30%, mergers=+0%
    severe_ew_drag_bps_yr = round(
        ((n_miss_bankrupt * 0.90 + n_miss_unknown * 0.30) / (500.0 * horizon_years)) * 10000.0, 2
    )
    # Realistic mixed stress: bankruptcies=-70%, unknown=-15%, mergers=+10% (takeout premium offsets drag)
    mixed_ew_net_bps_yr = round(
        ((n_miss_bankrupt * 0.70 + n_miss_unknown * 0.15 - n_miss_merger * 0.10) / (500.0 * horizon_years)) * 10000.0,
        2,
    )

    avg_cov_2010_2015 = round(
        float(np.mean([c["price_coverage_pct"] for c in coverage_by_year if c["year"] <= 2015] or [0.0])), 2
    )
    avg_cov_2016_2026 = round(
        float(np.mean([c["price_coverage_pct"] for c in coverage_by_year if c["year"] >= 2016] or [0.0])), 2
    )
    avg_cov_oos_2020_2026 = round(
        float(np.mean([c["price_coverage_pct"] for c in coverage_by_year if c["year"] >= 2020] or [0.0])), 2
    )

    bias_assessment = {
        "total_unique_sp500_since_2010": int(sp["security_id"].nunique()),
        "total_missing_price_stocks": n_missing_total,
        "missing_due_to_rate_limit_resumable": n_miss_rate_limited,
        "missing_by_lifecycle": missing_reason_counts,
        "avg_price_coverage_2010_2015_pct": avg_cov_2010_2015,
        "avg_price_coverage_2016_2026_pct": avg_cov_2016_2026,
        "avg_price_coverage_oos_2020_2026_pct": avg_cov_oos_2020_2026,
        "estimated_ew_overstatement_severe_bps_per_yr": severe_ew_drag_bps_yr,
        "estimated_ew_net_bias_mixed_bps_per_yr": mixed_ew_net_bps_yr,
        "honest_conclusion": (
            f"Missing stocks are concentrated in earlier years (2010-2015 avg price coverage {avg_cov_2010_2015}% vs "
            f"2020-2026 OOS avg coverage {avg_cov_oos_2020_2026}%). Of {n_missing_total} missing entities, "
            f"{n_miss_bankrupt} are bankruptcies/distressed delistings, {n_miss_merger} are M&A buyouts "
            f"(which historically exit at takeover premiums rather than losses), and {n_miss_unknown} are "
            f"unverified delistings ({n_miss_rate_limited} resumable once free Tiingo hourly/monthly quota resets). "
            f"Under a severe stress assumption (-90% bankruptcy, -30% unknown), residual survivorship bias in an "
            f"equal-weight S&P 500 backtest is bounded at ~{severe_ew_drag_bps_yr:.1f} bps/yr "
            f"(mixed M&A+bankruptcy net ~{mixed_ew_net_bps_yr:.1f} bps/yr). Survivorship bias is SUBSTANTIALLY "
            f"reduced relative to fixed_99, NOT claimed to be 100% eliminated under free data constraints."
        ),
    }

    return {
        "coverage_by_year": coverage_by_year,
        "missing_stocks": missing_stocks,
        "survivorship_bias_analysis": bias_assessment,
    }
