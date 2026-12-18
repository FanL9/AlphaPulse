"""SEC EDGAR & EdgarTools Point-in-Time Filings, Bi-Temporal Fundamentals & PIT Market Cap Provider.

Reuses:
- `edgartools` (`edgar.set_identity`) for compliant SEC EDGAR identity & structured filing support
- Official SEC EDGAR JSON APIs (`submissions` + `api/xbrl/companyfacts`) under strict fair-access
  throttling (`<= 7 req/s`, well below SEC's 10 req/s policy) with local raw JSON cache & checkpoints
- Existing local `data/raw/filings_index.parquet` and `data/raw/fundamentals_xbrl.parquet`

Solves all Phase 1 SEC PIT defects:
1. Uses exact UTC `acceptanceDateTime` mapped through `pit_data.calendar.classify_disclosure()` to
   separate `pre_market`, `intraday`, `after_hours`, and `non_trading_day` disclosures (no crude
   `filingDate + 1 calendar day`).
2. Stores FULL bi-temporal revision history in `fundamentals_pit` (`revision_seq = 1, 2, ...`,
   `is_restatement`, `prior_value`, `revision_delta_pct`, `revised_at`, `superseded_at`) so `as_of`
   queries never see future restatements while seeing restatements once published.
3. Fixes legacy `_pick_tag` tag-priority lookahead bug by resolving tag preference strictly within
   each filing/revision date rather than retroactively preferring a tag introduced years later.
4. Enriches `security_master.primary_sic` from official SEC submissions for PIT industry mapping.
5. Builds daily `pit_market_cap = raw_close * split_adjusted_pit_shares` without lookahead.
"""
from __future__ import annotations

import json
import logging
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import requests

from pit_data.calendar import classify_disclosure
from pit_data.catalog import LakehouseCatalog
from pit_data.config import LAKE_RAW, PIT_START_DATE, RAW_LEGACY, SEC_MAX_RPS, SEC_USER_AGENT
from pit_data.providers.base import (
    BaseFetcher,
    ProviderMetadata,
    ProviderRegistry,
    TokenBucket,
    ensure_pit_columns,
)
from pit_data.schemas import FUNDAMENTAL_FLOW_TAGS, FUNDAMENTAL_SHARES_TAGS, FUNDAMENTAL_STOCK_TAGS

log = logging.getLogger("pit_data.providers.sec_edgar")

# Configure EdgarTools identity on module load if installed
try:
    import edgar as _edgartools

    _edgartools.set_identity(SEC_USER_AGENT)
    EDGARTOOLS_AVAILABLE = True
except Exception:
    EDGARTOOLS_AVAILABLE = False

SEC_SUBMISSIONS_URL = "https://data.sec.gov/submissions/CIK{cik:010d}.json"
SEC_FACTS_URL = "https://data.sec.gov/api/xbrl/companyfacts/CIK{cik:010d}.json"

# Reverse lookup: XBRL tag -> (concept, priority_index, kind)
_TAG_LOOKUP: dict[str, tuple[str, int, str]] = {}
for _c, _tags in FUNDAMENTAL_FLOW_TAGS.items():
    for _i, _t in enumerate(_tags):
        _TAG_LOOKUP[_t] = (_c, _i, "flow")
for _c, _tags in FUNDAMENTAL_STOCK_TAGS.items():
    for _i, _t in enumerate(_tags):
        _TAG_LOOKUP[_t] = (_c, _i, "stock")
for _i, _t in enumerate(FUNDAMENTAL_SHARES_TAGS):
    _TAG_LOOKUP[_t] = ("shares_outstanding", _i, "shares")

RELEVANT_FORMS = {"10-K", "10-Q", "10-K/A", "10-Q/A", "8-K", "8-K/A", "20-F", "20-F/A"}
FUNDAMENTAL_FORMS = {"10-K", "10-Q", "10-K/A", "10-Q/A", "20-F", "20-F/A"}
DUAL_CLASS_TICKERS = {"GOOGL", "GOOG", "FOX", "FOXA", "NWS", "NWSA", "BRK-B", "BRK-A", "UA", "UAA"}


_TLS = threading.local()


def _sec_session() -> requests.Session:
    sess = getattr(_TLS, "session", None)
    if sess is None:
        sess = requests.Session()
        sess.headers.update({"User-Agent": SEC_USER_AGENT, "Accept-Encoding": "gzip, deflate"})
        _TLS.session = sess
    return sess


def _fetch_sec_json(url: str, cache_path: Path, limiter: TokenBucket, use_cache: bool = True) -> dict[str, Any] | None:
    if use_cache and cache_path.exists():
        if cache_path.stat().st_size == 0:
            return None
        try:
            return json.loads(cache_path.read_text(encoding="utf-8"))
        except Exception:
            pass
    limiter.acquire("sec_edgar")
    try:
        r = _sec_session().get(url, timeout=25)
        if r.status_code == 404:
            cache_path.write_text("", encoding="utf-8")  # negative cache (e.g. FDIC-filing banks like FRC)
            return None
        if r.status_code != 200:
            log.debug("SEC HTTP %d for %s", r.status_code, url)
            return None
        cache_path.write_text(r.text, encoding="utf-8")
        return r.json()
    except Exception as exc:
        log.debug("SEC fetch error %s: %s", url, exc)
        return None


def _parse_submissions_to_filings(
    sub_json: dict[str, Any],
    security_id: str,
    cik: int,
    start_date: str = PIT_START_DATE,
) -> tuple[int | None, list[dict[str, Any]]]:
    sic = None
    try:
        sic_raw = sub_json.get("sic")
        if sic_raw:
            sic = int(str(sic_raw).strip())
    except Exception:
        sic = None

    recent = (sub_json.get("filings") or {}).get("recent") or {}
    forms = recent.get("form") or []
    accns = recent.get("accessionNumber") or []
    fdates = recent.get("filingDate") or []
    rdates = recent.get("reportDate") or []
    adates = recent.get("acceptanceDateTime") or []

    rows: list[dict[str, Any]] = []
    n = min(len(forms), len(accns), len(fdates))
    for i in range(n):
        form = str(forms[i] or "").strip()
        if form not in RELEVANT_FORMS:
            continue
        fdate = str(fdates[i] or "")[:10]
        if fdate < "2008-01-01":
            continue
        accn = str(accns[i] or "").strip()
        rdate = str(rdates[i] or "")[:10] if i < len(rdates) and rdates[i] else fdate
        acc_dt_raw = str(adates[i] or "").strip() if i < len(adates) else ""
        if acc_dt_raw:
            pub_ts = pd.to_datetime(acc_dt_raw, utc=True, errors="coerce")
        else:
            # Conservative fallback when acceptanceDateTime absent: after-hours 21:00 UTC on filingDate
            pub_ts = pd.to_datetime(f"{fdate}T21:00:00Z", utc=True, errors="coerce")
        if pd.isna(pub_ts):
            continue
        disc_sess, avail_utc, avail_day = classify_disclosure(pub_ts)
        ev_ts = pd.to_datetime(rdate or fdate, utc=True, errors="coerce")
        if pd.isna(ev_ts):
            ev_ts = pub_ts
        rows.append(
            {
                "accession_number": accn,
                "security_id": security_id,
                "cik": int(cik),
                "form": form,
                "is_amendment": form.endswith("/A"),
                "filing_date": fdate,
                "report_date": rdate,
                "acceptance_datetime_utc": pub_ts,
                "disclosure_session": disc_sess,
                "event_time": ev_ts,
                "published_at": pub_ts,
                "available_from": avail_utc,
                "available_trade_date": avail_day.strftime("%Y-%m-%d"),
            }
        )
    return sic, rows


_FILED_CACHE: dict[str, tuple[str, str]] = {}


def _fallback_filed_cutoff(filed: str) -> tuple[str, str]:
    cached = _FILED_CACHE.get(filed)
    if cached is not None:
        return cached
    pub_iso = f"{filed}T21:00:00Z"
    _, _, avail_day = classify_disclosure(pub_iso)
    res = (pub_iso, avail_day.strftime("%Y-%m-%d"))
    _FILED_CACHE[filed] = res
    return res


def _parse_companyfacts_bitemporal(
    facts_json: dict[str, Any],
    security_id: str,
    cik: int,
    accn_pub_map: dict[str, tuple[str, str]],
) -> list[dict[str, Any]]:
    """Extract all XBRL facts for tracked concepts WITHOUT dropping restatements (fast string-mode)."""
    facts = facts_json.get("facts") or {}
    raw_rows: list[dict[str, Any]] = []

    for taxonomy in ("us-gaap", "dei", "ifrs-full"):
        tax_block = facts.get(taxonomy) or {}
        for tag, tag_obj in tax_block.items():
            if tag not in _TAG_LOOKUP:
                continue
            concept, prio, kind = _TAG_LOOKUP[tag]
            units_obj = tag_obj.get("units") or {}
            expected_units = ("shares",) if kind == "shares" else ("USD",)
            for unit_name in expected_units:
                obs_list = units_obj.get(unit_name) or []
                for obs in obs_list:
                    form = obs.get("form")
                    if form not in FUNDAMENTAL_FORMS:
                        continue
                    val = obs.get("val")
                    if val is None:
                        continue
                    try:
                        fval = float(val)
                    except (TypeError, ValueError):
                        continue
                    if not np.isfinite(fval):
                        continue
                    filed = (obs.get("filed") or "")[:10]
                    if not filed or filed < "2008-01-01":
                        continue
                    end_dt = (obs.get("end") or "")[:10]
                    if not end_dt:
                        continue
                    start_dt = (obs.get("start") or "")[:10] if obs.get("start") else None
                    accn = (obs.get("accn") or "").strip()
                    if not accn:
                        continue

                    if accn in accn_pub_map:
                        pub_iso, avail_day_str = accn_pub_map[accn]
                    else:
                        pub_iso, avail_day_str = _fallback_filed_cutoff(filed)

                    raw_rows.append(
                        {
                            "security_id": security_id,
                            "cik": int(cik),
                            "concept": concept,
                            "xbrl_tag": tag,
                            "tag_priority": int(prio),
                            "fiscal_year": int(obs["fy"]) if obs.get("fy") else None,
                            "fiscal_period": str(obs.get("fp") or ""),
                            "period_start": start_dt,
                            "period_end": end_dt,
                            "value": fval,
                            "unit": unit_name,
                            "form": form,
                            "accession_number": accn,
                            "event_time_str": f"{end_dt}T00:00:00Z",
                            "published_at_str": pub_iso,
                            "available_trade_date": avail_day_str,
                        }
                    )
    return raw_rows


def _build_revision_history(df: pd.DataFrame) -> pd.DataFrame:
    """Resolve within-filing tag priority and compute bi-temporal revision chains cleanly."""
    if df.empty:
        return df

    # Step 1: Within the SAME (security_id, concept, period_start, period_end, accession_number),
    # pick the highest-priority XBRL tag (fixes legacy cross-filing tag lookahead bug!).
    d = df.copy()
    d["_pstart"] = d["period_start"].fillna("INSTANT")
    d = d.sort_values(["security_id", "concept", "_pstart", "period_end", "published_at", "tag_priority"])
    d = d.drop_duplicates(
        ["security_id", "concept", "_pstart", "period_end", "accession_number"], keep="first"
    )

    # Step 2: Collapse identical unchanged comparative re-reports in later filings while keeping
    # genuine restatements (value changed by > 1e-6 relative) AND formal amendments (/A).
    d = d.sort_values(["security_id", "concept", "_pstart", "period_end", "published_at", "accession_number"])
    grp_cols = ["security_id", "concept", "_pstart", "period_end"]
    prev_val = d.groupby(grp_cols)["value"].shift(1)
    rel_diff = (d["value"] - prev_val).abs() / prev_val.abs().clip(lower=1.0)
    is_first = prev_val.isna()
    is_changed = rel_diff > 1e-5
    is_amend = d["form"].str.endswith("/A", na=False)
    d = d[is_first | is_changed | is_amend].copy()

    # Step 3: Compute revision sequence, prior_value, delta %, revised_at, superseded_at
    d["revision_seq"] = d.groupby(grp_cols).cumcount() + 1
    d["is_restatement"] = d["revision_seq"] > 1
    d["prior_value"] = d.groupby(grp_cols)["value"].shift(1)
    d["revision_delta_pct"] = np.where(
        d["prior_value"].notna() & (d["prior_value"].abs() > 1e-6),
        (d["value"] - d["prior_value"]) / d["prior_value"].abs() * 100.0,
        np.nan,
    )
    d["revised_at"] = pd.Series(pd.NaT, index=d.index, dtype="datetime64[ns, UTC]")
    d.loc[d["is_restatement"], "revised_at"] = d.loc[d["is_restatement"], "published_at"]
    d["superseded_at"] = d.groupby(grp_cols)["published_at"].shift(-1)

    return d.drop(columns=["_pstart"]).reset_index(drop=True)


@ProviderRegistry.register
class SecEdgarPITFetcher(BaseFetcher[dict[str, Any], dict[str, Any], dict[str, Any]]):
    metadata = ProviderMetadata(
        name="sec_edgar_xbrl",
        domain="sec_edgar",
        tier="free",
        license="SEC EDGAR Public Domain + EdgarTools (MIT)",
        rate_limit_desc="Fair-access <= 7 req/s with per-CIK disk cache & resume",
        coverage_notes="2009-present filings (exact UTC acceptanceDateTime) & bi-temporal XBRL revisions including delisted firms.",
        requires_api_key=False,
        is_configured=True,
        is_implemented=True,
    )

    def __init__(self, max_rps: float = SEC_MAX_RPS):
        self.limiter = TokenBucket(max_per_second=max_rps)

    def transform_query(self, params: dict[str, Any]) -> dict[str, Any]:
        return {
            "security_master": params["security_master"],
            "use_cache": bool(params.get("use_cache", True)),
            "max_workers": int(params.get("max_workers", 4)),
        }

    def extract_data(self, query: dict[str, Any]) -> dict[str, Any]:
        sm: pd.DataFrame = query["security_master"].copy()
        sub_dir = LAKE_RAW / "sec_edgar" / "submissions"
        facts_dir = LAKE_RAW / "sec_edgar" / "companyfacts"
        sub_dir.mkdir(parents=True, exist_ok=True)
        facts_dir.mkdir(parents=True, exist_ok=True)

        # Build list of (security_id, cik) pairs (including predecessor CIKs)
        tasks: list[tuple[str, int]] = []
        seen_pair: set[tuple[str, int]] = set()
        for _, r in sm.iterrows():
            if str(r.get("asset_type")) == "ETF":
                continue
            sid = str(r["security_id"])
            ciks: list[int] = []
            if pd.notna(r.get("cik")):
                ciks.append(int(r["cik"]))
            try:
                preds = json.loads(r.get("predecessor_ciks_json") or "[]")
                ciks.extend(int(c) for c in preds)
            except Exception:
                pass
            for cik in ciks:
                if (sid, cik) not in seen_pair:
                    seen_pair.add((sid, cik))
                    tasks.append((sid, cik))

        log.info("SEC EDGAR PIT fetch: %d (security_id, cik) pairs (edgartools=%s)", len(tasks), EDGARTOOLS_AVAILABLE)

        sic_by_sid: dict[str, int] = {}
        all_filings: list[dict[str, Any]] = []
        all_facts: list[dict[str, Any]] = []
        missing_ciks: list[tuple[str, int]] = []

        def _worker(pair: tuple[str, int]) -> tuple[str, int, int | None, list[dict], list[dict], bool]:
            sid, cik = pair
            sub_p = sub_dir / f"CIK{cik:010d}.json"
            facts_p = facts_dir / f"CIK{cik:010d}.json"
            sub_j = _fetch_sec_json(SEC_SUBMISSIONS_URL.format(cik=cik), sub_p, self.limiter, query["use_cache"])
            sic_val = None
            f_rows: list[dict] = []
            accn_map: dict[str, tuple[pd.Timestamp, str]] = {}
            if sub_j:
                sic_val, f_rows = _parse_submissions_to_filings(sub_j, sid, cik)
                for fr in f_rows:
                    accn_map[fr["accession_number"]] = (fr["published_at"].isoformat(), fr["available_trade_date"])

            facts_j = _fetch_sec_json(SEC_FACTS_URL.format(cik=cik), facts_p, self.limiter, query["use_cache"])
            x_rows: list[dict] = []
            if facts_j:
                x_rows = _parse_companyfacts_bitemporal(facts_j, sid, cik, accn_map)
            ok = (sub_j is not None) or (facts_j is not None)
            return sid, cik, sic_val, f_rows, x_rows, ok

        done_cnt = 0
        with ThreadPoolExecutor(max_workers=query["max_workers"]) as pool:
            futs = [pool.submit(_worker, p) for p in tasks]
            for fut in as_completed(futs):
                sid, cik, sic_val, f_rows, x_rows, ok = fut.result()
                done_cnt += 1
                if done_cnt % 100 == 0 or done_cnt == len(tasks):
                    log.info("SEC EDGAR progress: %d / %d CIK pairs processed", done_cnt, len(tasks))
                if sic_val and sid not in sic_by_sid:
                    sic_by_sid[sid] = sic_val
                if f_rows:
                    all_filings.extend(f_rows)
                if x_rows:
                    all_facts.extend(x_rows)
                if not ok:
                    missing_ciks.append((sid, cik))

        # Also merge any legacy filings_index rows not already in recent submissions (older 2010-2016 filings)
        legacy_filings_path = RAW_LEGACY / "filings_index.parquet"
        if legacy_filings_path.exists():
            lf = pd.read_parquet(legacy_filings_path)
            tk_to_sid = dict(zip(sm["current_ticker"], sm["security_id"]))
            existing_accns = {r["accession_number"] for r in all_filings}
            for _, r in lf.iterrows():
                accn = str(r.get("accessionNumber") or "").strip()
                if not accn or accn in existing_accns:
                    continue
                sid = tk_to_sid.get(str(r.get("ticker", "")).upper().strip())
                if not sid:
                    continue
                form = str(r.get("form") or "").strip()
                if form not in RELEVANT_FORMS:
                    continue
                pub_ts = pd.to_datetime(r.get("acceptanceDateTime"), utc=True, errors="coerce")
                fdate = str(pd.to_datetime(r.get("filingDate")).strftime("%Y-%m-%d")) if pd.notna(r.get("filingDate")) else ""
                if pd.isna(pub_ts) and fdate:
                    pub_ts = pd.to_datetime(f"{fdate}T21:00:00Z", utc=True)
                if pd.isna(pub_ts):
                    continue
                disc_sess, avail_utc, avail_day = classify_disclosure(pub_ts)
                rdate = str(pd.to_datetime(r.get("reportDate")).strftime("%Y-%m-%d")) if pd.notna(r.get("reportDate")) else fdate
                ev_ts = pd.to_datetime(rdate or fdate, utc=True, errors="coerce")
                all_filings.append(
                    {
                        "accession_number": accn,
                        "security_id": sid,
                        "cik": int(r["cik"]) if pd.notna(r.get("cik")) else None,
                        "form": form,
                        "is_amendment": form.endswith("/A"),
                        "filing_date": fdate,
                        "report_date": rdate,
                        "acceptance_datetime_utc": pub_ts,
                        "disclosure_session": disc_sess,
                        "event_time": ev_ts if pd.notna(ev_ts) else pub_ts,
                        "published_at": pub_ts,
                        "available_from": avail_utc,
                        "available_trade_date": avail_day.strftime("%Y-%m-%d"),
                    }
                )
                existing_accns.add(accn)

        return {
            "sic_by_sid": sic_by_sid,
            "filings_rows": all_filings,
            "facts_rows": all_facts,
            "missing_ciks": missing_ciks,
        }

    def transform_data(self, raw: dict[str, Any], ingested_at: datetime, data_version: str) -> dict[str, Any]:
        filings_df = pd.DataFrame(raw["filings_rows"])
        if not filings_df.empty:
            filings_df = filings_df.drop_duplicates("accession_number", keep="first").reset_index(drop=True)
            filings_df = ensure_pit_columns(
                filings_df,
                source="sec_edgar_submissions",
                ingested_at=ingested_at,
                data_version=data_version,
                is_backfill=True,
            )

        facts_raw_df = pd.DataFrame(raw["facts_rows"])
        if not facts_raw_df.empty:
            if "published_at_str" in facts_raw_df.columns:
                facts_raw_df["published_at"] = pd.to_datetime(facts_raw_df["published_at_str"], utc=True, format="ISO8601", errors="coerce")
                facts_raw_df["available_from"] = facts_raw_df["published_at"]
                facts_raw_df["event_time"] = pd.to_datetime(facts_raw_df["event_time_str"], utc=True, format="ISO8601", errors="coerce").fillna(facts_raw_df["published_at"])
                facts_raw_df = facts_raw_df.drop(columns=["published_at_str", "event_time_str"])
            fundamentals_df = _build_revision_history(facts_raw_df)
            fundamentals_df = ensure_pit_columns(
                fundamentals_df,
                source="sec_edgar_xbrl",
                ingested_at=ingested_at,
                data_version=data_version,
                is_backfill=True,
            )
        else:
            fundamentals_df = pd.DataFrame()

        return {
            "sic_by_sid": raw["sic_by_sid"],
            "filings_pit": filings_df,
            "fundamentals_pit": fundamentals_df,
            "missing_ciks": raw["missing_ciks"],
        }


def build_pit_market_cap_v1(
    prices_df: pd.DataFrame,
    fundamentals_df: pd.DataFrame,
    security_master: pd.DataFrame,
    ingested_at: datetime,
    data_version: str,
) -> pd.DataFrame:
    """Version 1, unchanged: only the frozen forward strategies read it. Its known faults are listed in `pit_data.market_cap`.

    Compute strictly Point-in-Time daily market cap (`raw_close * split_adjusted_pit_shares`).

    No lookahead:
    - On trading day `t`, uses ONLY `shares_outstanding` filings with `available_trade_date <= t`.
    - Adjusts shares forward for any stock splits occurring strictly AFTER the filing's `period_end`
      (or `available_trade_date`) up through day `t`, using cumulative split factors.
    - Explicitly marks dual-class tickers (`cap_scope = "single_share_class"`) vs standard
      (`"entity_total"`) and flags stale shares (> 200 days since latest filing).
    """
    if prices_df.empty or fundamentals_df.empty:
        return pd.DataFrame()

    # Deduplicate prices preferring Tiingo
    p = prices_df.sort_values("source").drop_duplicates(["security_id", "trade_date"], keep="first").copy()
    p["trade_date"] = pd.to_datetime(p["trade_date"]).dt.tz_localize(None).dt.normalize()
    p = p.sort_values(["security_id", "trade_date"])

    # Extract PIT shares filings
    sh = fundamentals_df[
        (fundamentals_df["concept"] == "shares_outstanding") & (fundamentals_df["value"] > 0)
    ].copy()
    if sh.empty:
        return pd.DataFrame()
    sh["avail_dt"] = pd.to_datetime(sh["available_trade_date"]).dt.tz_localize(None).dt.normalize()
    sh["period_end_dt"] = pd.to_datetime(sh["period_end"]).dt.tz_localize(None).dt.normalize()
    # Keep latest revision available on each avail_dt per security_id
    sh = sh.sort_values(["security_id", "avail_dt", "published_at", "tag_priority"])
    sh = sh.drop_duplicates(["security_id", "avail_dt"], keep="last")

    tk_map = dict(zip(security_master["security_id"], security_master["current_ticker"]))
    out_parts: list[pd.DataFrame] = []

    sh_by_sid = {sid: g.sort_values("avail_dt") for sid, g in sh.groupby("security_id")}
    for sid, gp in p.groupby("security_id"):
        gs = sh_by_sid.get(sid)
        if gs is None or gs.empty:
            continue
        gp = gp.sort_values("trade_date").copy()
        gp["cum_split"] = gp["split_factor"].fillna(1.0).replace(0.0, 1.0).cumprod()

        # Find cumulative split at each shares filing's period_end date (fallback to avail_dt)
        ref_dates = gs["period_end_dt"].fillna(gs["avail_dt"]).values
        idx_ref = np.searchsorted(gp["trade_date"].values, ref_dates, side="right") - 1
        split_at_ref = np.where(idx_ref >= 0, gp["cum_split"].values[np.clip(idx_ref, 0, len(gp) - 1)], 1.0)

        gs_join = pd.DataFrame(
            {
                "avail_dt": gs["avail_dt"].values,
                "pit_shares_raw": gs["value"].values,
                "split_at_ref": split_at_ref,
                "shares_filing_accession": gs["accession_number"].values,
                "shares_available_from": gs["available_from"].values,
            }
        ).sort_values("avail_dt")

        merged = pd.merge_asof(
            gp[["security_id", "trade_date", "close", "cum_split", "event_time", "published_at", "available_from"]],
            gs_join,
            left_on="trade_date",
            right_on="avail_dt",
            direction="backward",
        )
        merged = merged.dropna(subset=["pit_shares_raw"]).copy()
        if merged.empty:
            continue

        # Adjust reported shares for splits occurring between shares reference date and trade_date
        split_ratio = (merged["cum_split"] / merged["split_at_ref"].clip(lower=1e-6)).clip(lower=0.01, upper=100.0)
        merged["pit_shares_split_adj"] = merged["pit_shares_raw"] * split_ratio
        merged["pit_market_cap_usd"] = merged["close"] * merged["pit_shares_split_adj"]
        merged["is_stale_shares"] = (merged["trade_date"] - merged["avail_dt"]).dt.days > 200
        tk = str(tk_map.get(sid, ""))
        merged["cap_scope"] = "single_share_class" if tk in DUAL_CLASS_TICKERS else "entity_total"
        merged = merged.rename(columns={"close": "raw_close"})
        out_parts.append(
            merged[
                [
                    "security_id",
                    "trade_date",
                    "raw_close",
                    "pit_shares_raw",
                    "pit_shares_split_adj",
                    "shares_filing_accession",
                    "shares_available_from",
                    "pit_market_cap_usd",
                    "cap_scope",
                    "is_stale_shares",
                    "event_time",
                    "published_at",
                    "available_from",
                ]
            ]
        )

    if not out_parts:
        return pd.DataFrame()
    res = pd.concat(out_parts, ignore_index=True)
    return ensure_pit_columns(
        res,
        source="pit_market_cap_derived",
        ingested_at=ingested_at,
        data_version=data_version,
        is_backfill=True,
    )
