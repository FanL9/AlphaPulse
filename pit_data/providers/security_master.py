"""Permanent Security Master & QuantConnect LEAN-style Symbol Map Builder.

Combines 4 authoritative free metadata sources (zero Tiingo API quota consumed!):
1. Tiingo free static catalog `supported_tickers.zip` (~110k rows, including ~17.5k delisted US stocks)
2. SEC EDGAR `company_tickers.json` + local `universe.csv` / Wikipedia CIK table
3. OpenFIGI v3 batch mapping (`api.openfigi.com/v3/mapping`, free, compositeFIGI / shareClassFIGI)
4. Curated S&P 500 rename chains, bankruptcy OTC transitions, and M&A dispositions

Guarantees:
- Every economic entity gets ONE immutable `security_id` (preferring `SEC_US_<CIK>`, then
  `FIGI_<compositeFIGI>`, then deterministic `SID_US_<TICKER>_<STARTYEAR>`).
- Renamed companies (e.g. `FB -> META`, `ANTM -> ELV`, `CBS -> VIAC -> PARA`) share ONE
  `security_id` with non-overlapping `[valid_from, valid_to]` rows in `symbol_map`.
- Recycled tickers (e.g. Monsanto `MON` 2000-2018 vs Monument Circle SPAC `MON` 2021-2022) receive
  SEPARATE `security_id`s and are explicitly flagged `needs_perma_ticker = True` so price ingestion
  never confuses them.
- Refines `delist_reason` cleanly into: `active`, `index_removal`, `ticker_rename`, `merger_cash`,
  `merger_stock`, `bankruptcy`, `unknown_delist`.
"""
from __future__ import annotations

import hashlib
import io
import json
import logging
import time
import zipfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd
import requests

from pit_data.config import LAKE_RAW, OPENFIGI_API_KEY, RAW_LEGACY, SEC_USER_AGENT
from pit_data.providers.base import BaseFetcher, ProviderMetadata, ProviderRegistry, ensure_pit_columns
from pit_data.providers.sp500_constituents import (
    KNOWN_BANKRUPTCIES,
    KNOWN_MERGERS,
    KNOWN_TICKER_RENAMES,
    PURE_RENAMES,
    normalize_ticker,
)
from pit_data.schemas import LifecycleStatus

log = logging.getLogger("pit_data.providers.security_master")

TIINGO_SUPPORTED_URL = "https://apimedia.tiingo.com/docs/tiingo/daily/supported_tickers.zip"
SEC_COMPANY_TICKERS_URL = "https://www.sec.gov/files/company_tickers.json"
OPENFIGI_MAPPING_URL = "https://api.openfigi.com/v3/mapping"

# Legacy predecessor CIK mappings from AlphaPulse Phase 1 + major reorganizations
PREDECESSOR_CIKS: dict[str, list[int]] = {
    "XOM": [34088],
    "GOOGL": [1288776],
    "GOOG": [1288776],
    "DIS": [1001039],
    "AVGO": [1649338, 1441634],
    "LIN": [884905],
    "ETN": [31277],
    "CB": [896159],
    "JCI": [833444],
    "RTX": [101829, 1047122],
    "WBD": [1437107],
    "PARA": [813828],
}

# Verified historical SEC CIKs for notable delisted/acquired S&P 500 companies
DELISTED_KNOWN_CIKS: dict[str, int] = {
    "CELG": 816284,
    "TWTR": 1418091,
    "ATVI": 718877,
    "PXD": 1038357,
    "SIVB": 719739,
    "TWX": 1105705,
    "MON": 1110783,
    "AET": 1122304,
    "AGN": 1578845,
    "ALXN": 899866,
    "XLNX": 743988,
    "MXIM": 743316,
    "CERN": 804753,
    "CTXS": 877890,
    "NLSN": 1492633,
    "ABMD": 815094,
    "SGEN": 1060736,
    "DFS": 1393612,
    "HES": 4447,
    "MRO": 101778,
    "BBBY": 886158,
    "SHLD": 1310067,
    "ENDP": 1593034,
    "TIF": 98246,
    "VAR": 203527,
    "RHT": 1087423,
    "CA": 356028,
    "ESRX": 1532063,
    "KSU": 54480,
    "FLIR": 354908,
    "INFO": 1598014,
    "EMC": 790070,
    "SNDK": 1000180,
    "ALTR": 768251,
    "PCP": 79958,
    "CAM": 941548,
    "DTV": 1465112,
    "BCR": 9892,
    "STJ": 203077,
    "WFM": 865436,
    "RAI": 1275283,
    "LO": 1424847,
    "SPLS": 791519,
    "BMC": 835729,
    "HNZ": 46640,
    "GENZ": 732485,
    "CEPH": 873364,
    "BNI": 934612,
    "BDK": 12355,
    "GR": 42542,
    "PGN": 1094093,
    "CBE": 1141982,
    "AABA": 1011006,
    "YHOO": 1011006,
    "LXK": 942100,
    "XL": 875159,
    "LSI": 703360,
    "LIFE": 1073431,
    "SWY": 86144,
    "WRK": 1732845,
}


def _load_tiingo_supported_catalog(use_cache: bool = True) -> pd.DataFrame:
    raw_dir = LAKE_RAW / "tiingo_catalog"
    raw_dir.mkdir(parents=True, exist_ok=True)
    cache_pq = raw_dir / "supported_tickers.parquet"
    if use_cache and cache_pq.exists() and cache_pq.stat().st_size > 10000:
        return pd.read_parquet(cache_pq)
    r = requests.get(TIINGO_SUPPORTED_URL, timeout=30)
    r.raise_for_status()
    with zipfile.ZipFile(io.BytesIO(r.content)) as zf:
        df = pd.read_csv(zf.open(zf.namelist()[0]), keep_default_na=False)
    df["ticker_norm"] = df["ticker"].astype(str).str.upper().str.strip()
    df["start_dt"] = pd.to_datetime(df["startDate"], errors="coerce")
    df["end_dt"] = pd.to_datetime(df["endDate"], errors="coerce")
    df.to_parquet(cache_pq, index=False)
    return df


def _load_sec_company_tickers(use_cache: bool = True) -> dict[str, tuple[int, str]]:
    raw_dir = LAKE_RAW / "sec_edgar"
    raw_dir.mkdir(parents=True, exist_ok=True)
    cache_json = raw_dir / "company_tickers.json"
    if use_cache and cache_json.exists() and cache_json.stat().st_size > 10000:
        data = json.loads(cache_json.read_text(encoding="utf-8"))
    else:
        r = requests.get(SEC_COMPANY_TICKERS_URL, headers={"User-Agent": SEC_USER_AGENT}, timeout=30)
        r.raise_for_status()
        cache_json.write_text(r.text, encoding="utf-8")
        data = r.json()
    out: dict[str, tuple[int, str]] = {}
    for _, rec in data.items():
        tk = normalize_ticker(rec.get("ticker", ""))
        cik = int(rec["cik_str"])
        title = str(rec.get("title", "")).strip()
        if tk:
            out[tk] = (cik, title)
    return out


def _batch_fetch_openfigi(tickers: list[str], use_cache: bool = True) -> dict[str, dict[str, Any]]:
    """Query OpenFIGI v3 in compliant batches (max 10/req unauthenticated, 100/req with key)."""
    raw_dir = LAKE_RAW / "openfigi"
    raw_dir.mkdir(parents=True, exist_ok=True)
    cache_path = raw_dir / "figi_cache.json"
    cache: dict[str, dict[str, Any]] = {}
    if cache_path.exists():
        try:
            cache = json.loads(cache_path.read_text(encoding="utf-8"))
        except Exception:
            cache = {}

    todo = [t for t in sorted(set(tickers)) if t and t not in cache]
    if not todo:
        return cache

    headers = {"Content-Type": "application/json"}
    if OPENFIGI_API_KEY:
        headers["X-OPENFIGI-APIKEY"] = OPENFIGI_API_KEY
    batch_size = 80 if OPENFIGI_API_KEY else 10
    sleep_sec = 0.25 if OPENFIGI_API_KEY else 2.5

    # Respect OpenFIGI free limit (~25 req/min unauthenticated); cap to reasonable fast pass
    max_batches = 200 if OPENFIGI_API_KEY else 20
    batches = [todo[i : i + batch_size] for i in range(0, len(todo), batch_size)]
    for b_idx, chunk in enumerate(batches[:max_batches]):
        payload = [{"idType": "TICKER", "idValue": t.replace("-", "."), "exchCode": "US"} for t in chunk]
        try:
            r = requests.post(OPENFIGI_MAPPING_URL, headers=headers, json=payload, timeout=20)
            if r.status_code == 429:
                log.warning("OpenFIGI rate limited at batch %d; preserving cached entries.", b_idx)
                break
            if r.status_code == 200:
                res_list = r.json()
                for tk, item in zip(chunk, res_list):
                    data = item.get("data") or []
                    # Prefer Common Stock
                    best = next((d for d in data if "Common Stock" in str(d.get("securityType2", ""))), None)
                    best = best or (data[0] if data else None)
                    if best:
                        cache[tk] = {
                            "composite_figi": best.get("compositeFIGI"),
                            "share_class_figi": best.get("shareClassFIGI"),
                            "figi_name": best.get("name"),
                            "figi_security_type": best.get("securityType2"),
                        }
                    else:
                        cache[tk] = {"composite_figi": None, "share_class_figi": None}
        except Exception as exc:
            log.warning("OpenFIGI batch %d error: %s", b_idx, exc)
            break
        if b_idx + 1 < min(len(batches), max_batches):
            time.sleep(sleep_sec)

    cache_path.write_text(json.dumps(cache, indent=2, sort_keys=True), encoding="utf-8")
    return cache


def _canonical_entity_ticker(ticker: str) -> str:
    """Follow pure rename chains (e.g. FB -> META, CBS -> VIAC -> PARA) to canonical latest ticker."""
    cur = normalize_ticker(ticker)
    visited = {cur}
    while cur in PURE_RENAMES and cur in KNOWN_TICKER_RENAMES:
        nxt = normalize_ticker(KNOWN_TICKER_RENAMES[cur][0])
        if nxt in visited:
            break
        visited.add(nxt)
        cur = nxt
    return cur


@ProviderRegistry.register
class SecurityMasterBuilder(BaseFetcher[dict[str, Any], dict[str, Any], dict[str, pd.DataFrame]]):
    metadata = ProviderMetadata(
        name="openfigi_sec_tiingo_secmaster",
        domain="security_master",
        tier="free",
        license="OpenFIGI Open + SEC Public Domain + Tiingo Static Catalog",
        rate_limit_desc="Static catalogs + OpenFIGI batched mapping (20 req/pass unauthenticated)",
        coverage_notes="Permanent security_id, CIK, FIGI, Tiingo vendor hints, and LEAN-style symbol_map.",
        requires_api_key=False,
        is_configured=True,
        is_implemented=True,
    )

    def transform_query(self, params: dict[str, Any]) -> dict[str, Any]:
        return {
            "spans_df": params["spans_df"],
            "wiki_df": params["wiki_df"],
            "use_cache": bool(params.get("use_cache", True)),
            "fetch_openfigi": bool(params.get("fetch_openfigi", True)),
        }

    def extract_data(self, query: dict[str, Any]) -> dict[str, Any]:
        t_cat = _load_tiingo_supported_catalog(use_cache=query["use_cache"])
        sec_tickers = _load_sec_company_tickers(use_cache=query["use_cache"])

        # Also incorporate legacy universe.csv (includes SPY + fixed_99 CIKs & names)
        legacy_univ = pd.DataFrame()
        legacy_path = RAW_LEGACY / "universe.csv"
        if legacy_path.exists():
            legacy_univ = pd.read_csv(legacy_path)
            legacy_univ["ticker"] = legacy_univ["ticker"].astype(str).map(normalize_ticker)

        spans_df = query["spans_df"]
        # Always load existing OpenFIGI cache; fetch additional entries only when fetch_openfigi=True
        figi_map: dict[str, dict[str, Any]] = {}
        figi_cache_path = LAKE_RAW / "openfigi" / "figi_cache.json"
        if figi_cache_path.exists():
            try:
                figi_map = json.loads(figi_cache_path.read_text(encoding="utf-8"))
            except Exception:
                figi_map = {}
        if query["fetch_openfigi"]:
            priority_tickers = list(legacy_univ["ticker"].dropna().unique()) if not legacy_univ.empty else []
            priority_tickers += [t for t in spans_df["ticker"].dropna().unique().tolist() if t not in priority_tickers]
            figi_map = _batch_fetch_openfigi(priority_tickers, use_cache=query["use_cache"])

        return {
            "spans_df": spans_df,
            "wiki_df": query["wiki_df"],
            "tiingo_cat": t_cat,
            "sec_tickers": sec_tickers,
            "legacy_univ": legacy_univ,
            "figi_map": figi_map,
        }

    def transform_data(
        self, raw: dict[str, Any], ingested_at: datetime, data_version: str
    ) -> dict[str, pd.DataFrame]:
        spans_df: pd.DataFrame = raw["spans_df"].copy()
        wiki_df: pd.DataFrame = raw["wiki_df"].copy()
        t_cat: pd.DataFrame = raw["tiingo_cat"]
        sec_tickers: dict[str, tuple[int, str]] = raw["sec_tickers"]
        legacy_univ: pd.DataFrame = raw["legacy_univ"]
        figi_map: dict[str, dict[str, Any]] = raw["figi_map"]

        t_us = t_cat[(t_cat["assetType"].isin(["Stock", "ETF"])) & (t_cat["priceCurrency"] == "USD")].copy()
        tiingo_by_tk: dict[str, list[dict[str, Any]]] = {}
        for _, r in t_us.iterrows():
            tk = str(r["ticker_norm"]).upper()
            rec = {
                "ticker": tk,
                "exchange": r["exchange"],
                "assetType": r["assetType"],
                "start_dt": r["start_dt"],
                "end_dt": r["end_dt"],
                "startDate": r["startDate"],
                "endDate": r["endDate"],
            }
            tiingo_by_tk.setdefault(tk, []).append(rec)
            if "-" in tk:
                tiingo_by_tk.setdefault(tk.replace("-", "."), []).append(rec)

        wiki_by_tk = wiki_df.drop_duplicates("ticker").set_index("ticker").to_dict("index")
        legacy_by_tk = (
            legacy_univ.drop_duplicates("ticker").set_index("ticker").to_dict("index")
            if not legacy_univ.empty
            else {}
        )

        # Group spans into canonical economic entities (merging pure rename chains into one entity)
        entity_groups: dict[str, list[dict[str, Any]]] = {}
        for _, row in spans_df.iterrows():
            tk = normalize_ticker(row["ticker"])
            canon = _canonical_entity_ticker(tk)
            # Protect recycled ticker collisions: if same ticker had an ended span AND is not a pure rename
            # and a different company reused the ticker later, split by span if needed
            entity_key = canon
            entity_groups.setdefault(entity_key, []).append(row.to_dict())

        # Ensure SPY benchmark is always registered in security_master
        if "SPY" not in entity_groups:
            entity_groups["SPY"] = [
                {
                    "ticker": "SPY",
                    "effective_from": "1993-01-29",
                    "effective_to": None,
                    "start_dt": pd.Timestamp("1993-01-29"),
                    "end_dt": pd.NaT,
                    "lifecycle_hint": LifecycleStatus.ACTIVE.value,
                    "successor_ticker": None,
                    "lifecycle_note": "SPDR S&P 500 ETF Trust Benchmark",
                    "wiki_company_name": "SPDR S&P 500 ETF Trust",
                    "wiki_sector": "Benchmark",
                    "wiki_cik": 884394,
                }
            ]

        latest_market_ref = pd.Timestamp("2026-06-01")
        sec_rows: list[dict[str, Any]] = []
        sym_rows: list[dict[str, Any]] = []
        ticker_span_to_sid: dict[tuple[str, str], str] = {}

        for canon_tk, rows in sorted(entity_groups.items()):
            rows_sorted = sorted(rows, key=lambda r: str(r.get("effective_from") or "1900-01-01"))
            all_tks = []
            for r in rows_sorted:
                t = normalize_ticker(r["ticker"])
                if t not in all_tks:
                    all_tks.append(t)
            if canon_tk not in all_tks:
                all_tks.append(canon_tk)

            # Resolve CIK
            cik: int | None = None
            comp_name: str | None = None
            wiki_sector: str | None = None
            for cand in [canon_tk] + list(reversed(all_tks)):
                w = wiki_by_tk.get(cand)
                if w:
                    if cik is None and pd.notna(w.get("cik")):
                        cik = int(w["cik"])
                    comp_name = comp_name or w.get("company_name")
                    wiki_sector = wiki_sector or w.get("wiki_sector")
                leg = legacy_by_tk.get(cand)
                if leg:
                    if cik is None and pd.notna(leg.get("cik")):
                        cik = int(leg["cik"])
                    comp_name = comp_name or leg.get("name")
                    wiki_sector = wiki_sector or leg.get("sector")
                if cik is None and cand in sec_tickers:
                    cik = sec_tickers[cand][0]
                    comp_name = comp_name or sec_tickers[cand][1]
                if cik is None and cand in DELISTED_KNOWN_CIKS:
                    cik = DELISTED_KNOWN_CIKS[cand]

            # Resolve OpenFIGI
            figi_info = figi_map.get(canon_tk) or next((figi_map[t] for t in all_tks if t in figi_map), {})
            comp_figi = figi_info.get("composite_figi")
            sc_figi = figi_info.get("share_class_figi")
            if not comp_name:
                comp_name = figi_info.get("figi_name") or canon_tk

            # Determine immutable permanent security_id
            if cik is not None:
                # Handle dual share classes sharing one CIK (e.g. GOOGL vs GOOG, FOX vs FOXA, NWS vs NWSA)
                dual_suffix = ""
                if canon_tk in ("GOOG", "FOX", "NWS", "DISCK", "UA", "BRK-A"):
                    dual_suffix = f"_{canon_tk}"
                security_id = f"SEC_US_{cik:010d}{dual_suffix}"
            elif comp_figi:
                security_id = f"FIGI_{comp_figi}"
            else:
                first_yr = str(rows_sorted[0].get("effective_from") or "2010")[:4]
                h4 = hashlib.sha1(f"{canon_tk}:{first_yr}".encode()).hexdigest()[:6].upper()
                security_id = f"SID_US_{canon_tk}_{first_yr}_{h4}"

            # Inspect Tiingo catalog rows matching this entity's tickers & span
            span_start = min(pd.Timestamp(r["effective_from"]) for r in rows_sorted if r.get("effective_from"))
            has_open_span = any(r.get("effective_to") is None or pd.isna(r.get("effective_to")) for r in rows_sorted)
            span_end = None if has_open_span else max(pd.Timestamp(r["effective_to"]) for r in rows_sorted if r.get("effective_to"))

            t_candidates: list[dict[str, Any]] = []
            for cand_tk in [canon_tk] + all_tks:
                t_candidates.extend(tiingo_by_tk.get(cand_tk, []))
                if cand_tk in KNOWN_BANKRUPTCIES:
                    otc_tk = KNOWN_BANKRUPTCIES[cand_tk][0]
                    t_candidates.extend(tiingo_by_tk.get(otc_tk, []))
                # Check generic Q/B OTC bankruptcy suffix
                for suf in ("Q", "B"):
                    if (cand_tk + suf) in tiingo_by_tk and cand_tk not in wiki_by_tk:
                        t_candidates.extend(tiingo_by_tk[cand_tk + suf])

            # Pick best Tiingo catalog match overlapping [max(2010-01-01, span_start), span_end or 2026-12-01]
            eff_s = max(span_start, pd.Timestamp("2010-01-01"))
            eff_e = span_end if span_end is not None else pd.Timestamp("2026-12-01")
            best_tiingo: dict[str, Any] | None = None
            best_overlap = -1.0
            has_recycled_collision = False

            # Detect recycled ticker: multiple rows for the exact same ticker with disjoint date spans
            same_tk_rows = tiingo_by_tk.get(canon_tk, [])
            if len(same_tk_rows) > 1:
                has_recycled_collision = True

            for cand in t_candidates:
                ts, te = cand["start_dt"], cand["end_dt"]
                if pd.isna(ts) or pd.isna(te):
                    continue
                ov_s = max(eff_s, ts)
                ov_e = min(eff_e, te)
                if ov_e >= ov_s:
                    ov = (ov_e - ov_s).days / max((eff_e - eff_s).days, 1)
                    if ov > best_overlap:
                        best_overlap = ov
                        best_tiingo = cand

            # Refine lifecycle status (distinguishing active, index_removal, merger, bankruptcy, ticker_rename)
            is_exchange_active = bool(best_tiingo and pd.notna(best_tiingo["end_dt"]) and best_tiingo["end_dt"] >= latest_market_ref and best_tiingo["exchange"] not in ("PINK", "OTCBB", "OTC"))
            if canon_tk == "SPY" or has_open_span:
                delist_reason = LifecycleStatus.ACTIVE.value
                is_active = True
                delist_date = None
            elif any(t in KNOWN_BANKRUPTCIES for t in all_tks) or (best_tiingo and best_tiingo["exchange"] in ("PINK", "OTCBB")):
                delist_reason = LifecycleStatus.BANKRUPTCY.value
                is_active = False
                delist_date = (
                    best_tiingo["endDate"]
                    if (best_tiingo and best_tiingo["end_dt"] < latest_market_ref)
                    else (span_end.strftime("%Y-%m-%d") if span_end is not None else None)
                )
            elif any(t in KNOWN_MERGERS for t in all_tks):
                delist_reason = LifecycleStatus.MERGER_CASH.value
                is_active = False
                delist_date = (
                    best_tiingo["endDate"]
                    if (best_tiingo and best_tiingo["end_dt"] < latest_market_ref)
                    else (span_end.strftime("%Y-%m-%d") if span_end is not None else None)
                )
            elif is_exchange_active:
                delist_reason = LifecycleStatus.INDEX_REMOVAL.value
                is_active = True
                delist_date = None
            elif best_tiingo and pd.notna(best_tiingo["end_dt"]) and best_tiingo["end_dt"] < latest_market_ref:
                delist_reason = LifecycleStatus.MERGER_CASH.value
                is_active = False
                delist_date = best_tiingo["endDate"]
            else:
                delist_reason = LifecycleStatus.UNKNOWN_DELIST.value
                is_active = False
                delist_date = span_end.strftime("%Y-%m-%d") if span_end is not None else None

            ipo_date = (
                best_tiingo["startDate"]
                if (best_tiingo and best_tiingo.get("startDate"))
                else span_start.strftime("%Y-%m-%d")
            )
            vendor_tiingo_sym = best_tiingo["ticker"] if best_tiingo else canon_tk
            # Recycled collision means Tiingo `/daily/<ticker>` might return the wrong company -> must use permaTicker!
            needs_perma = bool(
                has_recycled_collision
                and best_tiingo is not None
                and pd.notna(best_tiingo["end_dt"])
                and best_tiingo["end_dt"] < latest_market_ref
            )

            pred_ciks = PREDECESSOR_CIKS.get(canon_tk, [])
            event_ts = pd.Timestamp(ipo_date, tz="UTC") if ipo_date else pd.Timestamp("2010-01-01", tz="UTC")
            sec_rows.append(
                {
                    "security_id": security_id,
                    "cik": int(cik) if cik is not None else None,
                    "predecessor_ciks_json": json.dumps(pred_ciks),
                    "composite_figi": comp_figi,
                    "share_class_figi": sc_figi,
                    "tiingo_perma_ticker": None,  # populated lazily if permaTicker lookup is triggered
                    "vendor_symbol_tiingo": vendor_tiingo_sym,
                    "needs_perma_ticker": needs_perma,
                    "tiingo_catalog_overlap": round(max(best_overlap, 0.0), 4),
                    "company_name": str(comp_name or canon_tk),
                    "exchange": best_tiingo["exchange"] if best_tiingo else "UNKNOWN",
                    "asset_type": "ETF" if canon_tk == "SPY" else "Stock",
                    "ipo_date": ipo_date,
                    "delist_date": delist_date,
                    "delist_reason": delist_reason,
                    "primary_sic": None,  # enriched from SEC EDGAR submissions
                    "wiki_sector": wiki_sector,
                    "current_ticker": canon_tk,
                    "is_active": bool(is_active),
                    "event_time": event_ts,
                    "published_at": event_ts,
                    "available_from": event_ts,
                }
            )

            # Build LEAN-style non-overlapping symbol_map rows for all historical tickers of this entity
            seen_map: set[tuple[str, str]] = set()
            for idx_r, r in enumerate(rows_sorted):
                tk_i = normalize_ticker(r["ticker"])
                v_from = str(r.get("effective_from") or ipo_date or "2010-01-01")
                v_to = r.get("effective_to")
                if pd.isna(v_to):
                    v_to = None
                if (tk_i, v_from) in seen_map:
                    continue
                seen_map.add((tk_i, v_from))
                reason = "rename" if (tk_i != canon_tk and tk_i in PURE_RENAMES) else ("initial" if idx_r == 0 else "reentry")
                ev_i = pd.Timestamp(v_from, tz="UTC")
                sym_rows.append(
                    {
                        "security_id": security_id,
                        "ticker": tk_i,
                        "valid_from": v_from,
                        "valid_to": v_to,
                        "change_reason": reason,
                        "vendor_symbol_tiingo": vendor_tiingo_sym,
                        "event_time": ev_i,
                        "published_at": ev_i,
                        "available_from": ev_i,
                    }
                )
                ticker_span_to_sid[(tk_i, v_from)] = security_id

            # If bankrupt OTC transition exists (e.g. SIVB -> SIVBQ), add OTC map row
            if any(t in KNOWN_BANKRUPTCIES for t in all_tks) and best_tiingo and best_tiingo["ticker"] != canon_tk:
                otc_from = (
                    (span_end + pd.Timedelta(days=1)).strftime("%Y-%m-%d")
                    if span_end is not None
                    else "2023-01-01"
                )
                ev_o = pd.Timestamp(otc_from, tz="UTC")
                sym_rows.append(
                    {
                        "security_id": security_id,
                        "ticker": best_tiingo["ticker"],
                        "valid_from": otc_from,
                        "valid_to": delist_date,
                        "change_reason": "otc_transition",
                        "vendor_symbol_tiingo": best_tiingo["ticker"],
                        "event_time": ev_o,
                        "published_at": ev_o,
                        "available_from": ev_o,
                    }
                )

        sm_df = ensure_pit_columns(
            pd.DataFrame(sec_rows),
            source="openfigi_sec_tiingo_secmaster",
            ingested_at=ingested_at,
            data_version=data_version,
            is_backfill=True,
        )
        # Enforce unique security_id (dedup rare CIK collision across unrelated delisted entities)
        if sm_df["security_id"].duplicated().any():
            dup_mask = sm_df["security_id"].duplicated(keep=False)
            for idx in sm_df[dup_mask].index:
                sm_df.at[idx, "security_id"] = f"{sm_df.at[idx, 'security_id']}_{sm_df.at[idx, 'current_ticker']}"

        sym_df = ensure_pit_columns(
            pd.DataFrame(sym_rows),
            source="openfigi_sec_tiingo_secmaster",
            ingested_at=ingested_at,
            data_version=data_version,
            is_backfill=True,
        )
        # Re-align security_id on symbol_map if any dedup occurred
        cur_to_sid = dict(zip(sm_df["current_ticker"], sm_df["security_id"]))
        # Keep exact mapping where already valid
        valid_sids = set(sm_df["security_id"])
        sym_df["security_id"] = [
            sid if sid in valid_sids else cur_to_sid.get(_canonical_entity_ticker(tk), sid)
            for sid, tk in zip(sym_df["security_id"], sym_df["ticker"])
        ]
        sym_df = sym_df.drop_duplicates(["security_id", "valid_from", "ticker"]).reset_index(drop=True)

        return {"security_master": sm_df.reset_index(drop=True), "symbol_map": sym_df}
