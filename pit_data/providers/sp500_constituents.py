"""Historical S&P 500 Constituents Provider (2010-present) with corporate lifecycle classification.

Sources (100% free, permissive licenses):
1. `fja05680/sp500` (`sp500_ticker_start_end.csv`, MIT License) — verified historical spans through 2026-08-18.
2. Wikipedia `List of S&P 500 companies` (CC BY-SA 4.0) — current ~503 constituents (CIK, GICS sector,
   sub-industry, date added) + incremental reconciliation for changes after fja05680's cutoff date.

Explicitly distinguishes corporate exit types rather than lumping removals together:
- `active`: currently in S&P 500
- `ticker_rename`: same economic entity continuing under a new ticker symbol
- `index_removal`: removed from S&P 500 (e.g. market cap demotion), still actively listed on US exchange
- `bankruptcy`: Chapter 11, FDIC receivership, or distressed OTC Q/B transition
- `merger_cash` / `merger_stock`: acquired, merged, or taken private
- `spinoff_reorg`: major split/reorganization
"""
from __future__ import annotations

import io
import logging
from datetime import datetime
from pathlib import Path
from typing import Any

import pandas as pd
import requests

from pit_data.config import LAKE_RAW, PIT_START_DATE, SEC_USER_AGENT
from pit_data.providers.base import BaseFetcher, ProviderMetadata, ProviderRegistry, ensure_pit_columns
from pit_data.schemas import LifecycleStatus

log = logging.getLogger("pit_data.providers.sp500")

FJA_START_END_URL = "https://raw.githubusercontent.com/fja05680/sp500/master/sp500_ticker_start_end.csv"
WIKI_SP500_URL = "https://en.wikipedia.org/wiki/List_of_S%26P_500_companies"

# Verified S&P 500 ticker rename chains (2010-2026): old_ticker -> (new_ticker, reason)
KNOWN_TICKER_RENAMES: dict[str, tuple[str, str]] = {
    "FB": ("META", "Facebook -> Meta Platforms (2022-06-09)"),
    "ANTM": ("ELV", "Anthem -> Elevance Health (2022-06-28)"),
    "ABC": ("COR", "AmerisourceBergen -> Cencora (2023-08-30)"),
    "BLL": ("BALL", "Ball Corp ticker change (2022-05-10)"),
    "BHGE": ("BKR", "Baker Hughes GE -> Baker Hughes (2019-10-18)"),
    "BHI": ("BKR", "Baker Hughes Inc -> Baker Hughes (2017-07-03)"),
    "CBS": ("PARA", "CBS -> ViacomCBS -> Paramount Global"),
    "VIAC": ("PARA", "ViacomCBS -> Paramount Global (2022-02-16)"),
    "VIAB": ("PARA", "Viacom -> ViacomCBS -> Paramount"),
    "CCE": ("CCEP", "Coca-Cola Enterprises -> Coca-Cola Europacific"),
    "CDAY": ("DAY", "Ceridian HCM -> Dayforce (2024-02-01)"),
    "COG": ("CTRA", "Cabot Oil & Gas -> Coterra Energy (2021-10-04)"),
    "CTL": ("LUMN", "CenturyLink -> Lumen Technologies (2020-09-18)"),
    "DWDP": ("DD", "DowDuPont -> DuPont de Nemours (2019-06-03)"),
    "FBHS": ("FBIN", "Fortune Brands Home & Security -> Fortune Brands Innovations (2022-12-19)"),
    "FI": ("FISV", "Fiserv ticker change FI -> FISV (2025-11)"),
    "FLT": ("CPAY", "FleetCor -> Corpay (2024-03-25)"),
    "GPS": ("GAP", "Gap Inc ticker change GPS -> GAP (2024-08)"),
    "HFC": ("DINO", "HollyFrontier -> HF Sinclair (2022-03-14)"),
    "ADS": ("BFH", "Alliance Data Systems -> Bread Financial (2022-03)"),
    "PKI": ("RVTY", "PerkinElmer -> Revvity (2023-05-16)"),
    "NLOK": ("GEN", "NortonLifeLock -> Gen Digital (2022-11-08)"),
    "SYMC": ("GEN", "Symantec -> NortonLifeLock -> Gen Digital (2019-11-05)"),
    "RE": ("EG", "Everest Re -> Everest Group (2023-07-10)"),
    "PEAK": ("DOC", "Healthpeak Properties -> DOC (2024-03-01)"),
    "HCP": ("DOC", "HCP Inc -> Healthpeak -> DOC (2019-11-05)"),
    "HCN": ("WELL", "Health Care REIT -> Welltower (2015-09-30)"),
    "TMK": ("GL", "Torchmark -> Globe Life (2019-08-09)"),
    "JEC": ("J", "Jacobs Engineering -> Jacobs Solutions (2019-12-10)"),
    "LLL": ("LHX", "L3 Technologies -> L3Harris Technologies (2019-07-01)"),
    "HRS": ("LHX", "Harris Corp -> L3Harris Technologies (2019-07-01)"),
    "LUK": ("JEF", "Leucadia -> Jefferies Financial Group (2018-05-24)"),
    "UTX": ("RTX", "United Technologies -> Raytheon Technologies / RTX (2020-04-03)"),
    "WLTW": ("WTW", "Willis Towers Watson -> WTW (2022-01-10)"),
    "DISCA": ("WBD", "Discovery -> Warner Bros. Discovery (2022-04-11)"),
    "DISCK": ("WBD", "Discovery Class C -> Warner Bros. Discovery (2022-04-11)"),
    "KFT": ("MDLZ", "Kraft Foods -> Mondelez International (2012-10-02)"),
    "TW": ("WTW", "Towers Watson -> Willis Towers Watson"),
    "PCLN": ("BKNG", "Priceline -> Booking Holdings (2018-02-27)"),
    "MON": ("MON", "Monsanto (acquired by Bayer 2018-06-07; ticker later recycled by SPAC)"),
    "PX": ("LIN", "Praxair -> Linde plc (2018-10-31)"),
    "TYC": ("JCI", "Tyco International -> Johnson Controls International (2016-09-06)"),
    "MHFI": ("SPGI", "McGraw Hill Financial -> S&P Global (2016-04-28)"),
    "MHP": ("SPGI", "McGraw-Hill -> S&P Global"),
    "ACE": ("CB", "ACE Limited -> Chubb Limited (2016-01-15)"),
    "COH": ("TPR", "Coach -> Tapestry (2017-10-31)"),
    "KORS": ("CPRI", "Michael Kors -> Capri Holdings (2019-01-02)"),
    "WFM": ("WFM", "Whole Foods Market (acquired by Amazon 2017-08-28)"),
    "MYL": ("VTRS", "Mylan -> Viatris (2020-11-16)"),
    "AET": ("AET", "Aetna (acquired by CVS 2018-11-28)"),
    "ANDV": ("ANDV", "Andeavor (acquired by MPC 2018-10-01)"),
    "TSO": ("ANDV", "Tesoro -> Andeavor (2017-08-01)"),
    "DPS": ("KDP", "Dr Pepper Snapple -> Keurig Dr Pepper (2018-07-09)"),
    "FII": ("FHI", "Federated Investors -> Federated Hermes (2020-02-03)"),
    "FLIR": ("TDY", "FLIR Systems acquired by Teledyne (2021-05-14)"),
    "INFO": ("SPGI", "IHS Markit merged with S&P Global (2022-02-28)"),
    "KSU": ("CP", "Kansas City Southern merged with Canadian Pacific (2021-12-14)"),
    "ARNC": ("HWM", "Arconic -> Howmet Aerospace (2020-04-01)"),
    "AA": ("HWM", "Alcoa Inc -> Arconic -> Howmet (2016-11-01)"),
    "BRCM": ("AVGO", "Broadcom Corp acquired by Avago -> Broadcom Inc"),
    "HPQ": ("HPQ", "HP Inc (split HPE 2015-11-02)"),
    "HCBK": ("MTB", "Hudson City Bancorp acquired by M&T Bank"),
    "SWY": ("SWY", "Safeway acquired by Albertsons (2015-01-30)"),
    "ACT": ("AGN", "Actavis -> Allergan plc (2015-06-15)"),
    "WPI": ("AGN", "Watson Pharma -> Actavis -> Allergan"),
    "RHT": ("RHT", "Red Hat acquired by IBM (2019-07-09)"),
    "XLNX": ("AMD", "Xilinx acquired by AMD (2022-02-14)"),
    "MXIM": ("ADI", "Maxim Integrated acquired by Analog Devices (2021-08-26)"),
    "ALXN": ("ALXN", "Alexion acquired by AstraZeneca (2021-07-21)"),
    "AGN": ("AGN", "Allergan acquired by AbbVie (2020-05-08)"),
    "CELG": ("CELG", "Celgene acquired by Bristol-Myers Squibb (2019-11-20)"),
    "TWTR": ("TWTR", "Twitter taken private (2022-10-28)"),
    "ATVI": ("ATVI", "Activision Blizzard acquired by Microsoft (2023-10-13)"),
    "PXD": ("PXD", "Pioneer Natural Resources acquired by ExxonMobil (2024-05-03)"),
    "MRO": ("MRO", "Marathon Oil acquired by ConocoPhillips (2024-11-22)"),
    "HES": ("HES", "Hess Corp acquired by Chevron (2025-07-18)"),
    "DFS": ("DFS", "Discover Financial acquired by Capital One (2025-05-18)"),
    "SGEN": ("SGEN", "Seagen acquired by Pfizer (2023-12-14)"),
    "ABMD": ("ABMD", "Abiomed acquired by J&J (2022-12-22)"),
    "CERN": ("CERN", "Cerner acquired by Oracle (2022-06-08)"),
    "CTXS": ("CTXS", "Citrix taken private (2022-09-30)"),
    "NLSN": ("NLSN", "Nielsen taken private (2022-10-11)"),
    "TWX": ("TWX", "Time Warner acquired by AT&T (2018-06-15)"),
    "TIF": ("TIF", "Tiffany & Co acquired by LVMH (2021-01-07)"),
    "VAR": ("VAR", "Varian Medical acquired by Siemens Healthineers (2021-04-15)"),
    "WRK": ("SW", "WestRock merged into Smurfit Westrock (2024-07-08)"),
    "ATGE": ("ATGE", "DeVry -> Adtalem Global Education"),
    "DV": ("ATGE", "DeVry Education -> Adtalem (2017-05-24)"),
    "LSI": ("LSI", "LSI Corp acquired by Avago (2014-05-06)"),
    "LIFE": ("LIFE", "Life Technologies acquired by Thermo Fisher (2014-02-03)"),
    "LO": ("LO", "Lorillard acquired by Reynolds American (2015-06-12)"),
    "RAI": ("RAI", "Reynolds American acquired by BAT (2017-07-25)"),
    "SPLS": ("SPLS", "Staples taken private (2017-09-12)"),
    "BCR": ("BCR", "C.R. Bard acquired by BD (2017-12-29)"),
    "STJ": ("STJ", "St. Jude Medical acquired by Abbott (2017-01-04)"),
    "LVLT": ("LUMN", "Level 3 acquired by CenturyLink/Lumen (2017-11-01)"),
    "PCP": ("PCP", "Precision Castparts acquired by Berkshire Hathaway (2016-01-29)"),
    "CAM": ("CAM", "Cameron International acquired by Schlumberger (2016-04-01)"),
    "EMC": ("EMC", "EMC Corp acquired by Dell (2016-09-07)"),
    "SNDK": ("SNDK", "SanDisk acquired by Western Digital (2016-05-12)"),
    "BRCM": ("BRCM", "Broadcom Corp acquired by Avago (2016-02-01)"),
    "ALTR": ("ALTR", "Altera acquired by Intel (2015-12-28)"),
    "DTV": ("DTV", "DirecTV acquired by AT&T (2015-07-24)"),
    "KRFT": ("KHC", "Kraft Foods Group merged with Heinz -> Kraft Heinz (2015-07-06)"),
    "HNZ": ("HNZ", "H.J. Heinz taken private (2013-06-07)"),
    "DELL": ("DELL", "Dell Inc taken private 2013-10-29, re-IPO'd 2018"),
    "BMC": ("BMC", "BMC Software taken private (2013-09-10)"),
    "GENZ": ("GENZ", "Genzyme acquired by Sanofi (2011-04-08)"),
    "CEPH": ("CEPH", "Cephalon acquired by Teva (2011-10-14)"),
    "BNI": ("BNI", "Burlington Northern Santa Fe acquired by Berkshire (2010-02-12)"),
    "BDK": ("BDK", "Black & Decker merged with Stanley Works (2010-03-12)"),
    "SGP": ("SGP", "Schering-Plough merged with Merck"),
    "RX": ("RX", "IMS Health taken private (2010-02-26)"),
    "MI": ("MI", "Marshall & Ilsley acquired by BMO (2011-07-05)"),
    "NSM": ("NSM", "National Semiconductor acquired by TI (2011-09-23)"),
    "MFE": ("MFE", "McAfee acquired by Intel (2011-02-28)"),
    "AYE": ("AYE", "Allegheny Energy acquired by FirstEnergy (2011-02-25)"),
    "PGN": ("PGN", "Progress Energy merged with Duke Energy (2012-07-02)"),
    "GR": ("GR", "Goodrich acquired by United Technologies (2012-07-26)"),
    "CBE": ("CBE", "Cooper Industries acquired by Eaton (2012-11-30)"),
    "LXK": ("LXK", "Lexmark taken private (2016-11-29)"),
    "CA": ("CA", "CA Technologies acquired by Broadcom (2018-11-05)"),
    "ESRX": ("ESRX", "Express Scripts acquired by Cigna (2018-12-20)"),
    "XL": ("XL", "XL Group acquired by AXA (2018-09-12)"),
    "TMO": ("TMO", "Thermo Fisher Scientific"),
    "AABA": ("AABA", "Yahoo / Altaba liquidated (2019-10-02)"),
    "YHOO": ("AABA", "Yahoo -> Altaba (2017-06-19)"),
}

# Verified S&P 500 bankruptcy / FDIC seizure / severe distress delistings (2010-2026)
KNOWN_BANKRUPTCIES: dict[str, tuple[str, str]] = {
    "SIVB": ("SIVBQ", "FDIC receivership & Chapter 11 (2023-03-10)"),
    "FRC": ("FRCB", "FDIC receivership & JPM purchase (2023-05-01)"),
    "SBNY": ("SBNY", "FDIC receivership (2023-03-12)"),
    "BBBY": ("BBBYQ", "Chapter 11 bankruptcy (2023-04-23)"),
    "SHLD": ("SHLDQ", "Chapter 11 bankruptcy (2018-10-15)"),
    "ENDP": ("ENDPQ", "Chapter 11 bankruptcy (2022-08-16)"),
    "EKDKQ": ("EKDKQ", "Eastman Kodak Chapter 11 (2012-01-19)"),
    "MNK": ("MNK", "Mallinckrodt Chapter 11 (2020-10-12)"),
    "CHK": ("CHK", "Chesapeake Energy Chapter 11 (2020-06-28)"),
    "DO": ("DO", "Diamond Offshore Chapter 11 (2020-04-26)"),
    "NE": ("NE", "Noble Corp Chapter 11 (2020-07-31)"),
    "VAL": ("VAL", "Valaris/Ensco Chapter 11 (2020-08-19)"),
    "ESV": ("ESV", "Ensco -> Valaris Chapter 11"),
    "DF": ("DF", "Dean Foods Chapter 11 (2019-11-12)"),
    "WIN": ("WIN", "Windstream Chapter 11 (2019-02-25)"),
    "FTR": ("FTR", "Frontier Communications Chapter 11 (2020-04-14)"),
    "HTZ": ("HTZ", "Hertz Chapter 11 (2020-05-22)"),
    "JCP": ("JCP", "J.C. Penney Chapter 11 (2020-05-15)"),
    "RSH": ("RSH", "RadioShack Chapter 11 (2015-02-05)"),
    "BTU": ("BTU", "Peabody Energy Chapter 11 (2016-04-13)"),
    "BIG": ("BIG", "Big Lots Chapter 11 (2024-09-09)"),
    "SVU": ("SVU", "Supervalu distressed sale"),
    "SUNEQ": ("SUNEQ", "SunEdison Chapter 11"),
    "DNR": ("DNR", "Denbury Resources Chapter 11 (2020-07-30)"),
    "WFT": ("WFT", "Weatherford Chapter 11 (2019-07-01)"),
    "AVP": ("AVP", "Avon Products distressed acquisition"),
    "PCG": ("PCG", "PG&E Chapter 11 (2019-01-29, emerged 2020)"),
}

# Pure true ticker renames (same economic firm continuing without buyout exit)
PURE_RENAMES: set[str] = {
    "FB", "ANTM", "ABC", "BLL", "BHGE", "BHI", "CBS", "VIAC", "VIAB", "CCE",
    "CDAY", "COG", "CTL", "DWDP", "FBHS", "FI", "FLT", "GPS", "HFC", "ADS",
    "PKI", "NLOK", "SYMC", "RE", "PEAK", "HCP", "HCN", "TMK", "JEC", "LLL",
    "HRS", "LUK", "UTX", "WLTW", "DISCA", "DISCK", "KFT", "TW", "PCLN", "PX",
    "TYC", "MHFI", "MHP", "ACE", "COH", "KORS", "MYL", "TSO", "DPS", "FII",
    "ARNC", "AA", "ACT", "WPI", "KRFT", "WRK", "DV", "YHOO",
}

KNOWN_MERGERS: set[str] = {
    "MON", "WFM", "AET", "ANDV", "FLIR", "INFO", "KSU", "BRCM", "SWY", "RHT",
    "XLNX", "MXIM", "ALXN", "AGN", "CELG", "TWTR", "ATVI", "PXD", "MRO", "HES",
    "DFS", "SGEN", "ABMD", "CERN", "CTXS", "NLSN", "TWX", "TIF", "VAR", "LSI",
    "LIFE", "LO", "RAI", "SPLS", "BCR", "STJ", "LVLT", "PCP", "CAM", "EMC",
    "SNDK", "ALTR", "DTV", "HNZ", "DELL", "BMC", "GENZ", "CEPH", "BNI", "BDK",
    "SGP", "RX", "MI", "NSM", "MFE", "AYE", "PGN", "GR", "CBE", "LXK", "CA",
    "ESRX", "XL", "AABA", "HCBK",
}


def normalize_ticker(tk: str) -> str:
    return str(tk or "").strip().upper().replace(".", "-")


@ProviderRegistry.register
class SP500ConstituentsFetcher(BaseFetcher[dict[str, Any], dict[str, pd.DataFrame], dict[str, pd.DataFrame]]):
    metadata = ProviderMetadata(
        name="fja05680_wikipedia_sp500",
        domain="constituents",
        tier="free",
        license="MIT (fja05680/sp500) + CC BY-SA 4.0 (Wikipedia)",
        rate_limit_desc="Static raw CSV + single Wikipedia page fetch",
        coverage_notes="Historical S&P 500 membership spans from 1996 through present (filtered >= 2010-01-01).",
        requires_api_key=False,
        is_configured=True,
        is_implemented=True,
    )

    def transform_query(self, params: dict[str, Any]) -> dict[str, Any]:
        return {
            "start_date": str(params.get("start_date", PIT_START_DATE)),
            "use_cache": bool(params.get("use_cache", True)),
        }

    def extract_data(self, query: dict[str, Any]) -> dict[str, pd.DataFrame]:
        raw_dir = LAKE_RAW / "sp500_constituents"
        raw_dir.mkdir(parents=True, exist_ok=True)
        fja_cache = raw_dir / "fja05680_start_end.csv"
        wiki_cache = raw_dir / "wikipedia_constituents.parquet"

        if query["use_cache"] and fja_cache.exists() and fja_cache.stat().st_size > 1000:
            fja_df = pd.read_csv(fja_cache, keep_default_na=False)
        else:
            r = requests.get(FJA_START_END_URL, timeout=30)
            r.raise_for_status()
            fja_cache.write_text(r.text, encoding="utf-8")
            fja_df = pd.read_csv(io.StringIO(r.text), keep_default_na=False)

        if query["use_cache"] and wiki_cache.exists() and wiki_cache.stat().st_size > 1000:
            wiki_df = pd.read_parquet(wiki_cache)
        else:
            r_w = requests.get(WIKI_SP500_URL, headers={"User-Agent": SEC_USER_AGENT}, timeout=30)
            r_w.raise_for_status()
            tbl = pd.read_html(io.StringIO(r_w.text), attrs={"id": "constituents"})[0]
            tbl = tbl.rename(
                columns={
                    "Symbol": "ticker",
                    "Security": "company_name",
                    "GICS Sector": "wiki_sector",
                    "GICS Sub-Industry": "wiki_sub_industry",
                    "CIK": "cik",
                    "Date added": "date_added",
                }
            )
            tbl["ticker"] = tbl["ticker"].astype(str).map(normalize_ticker)
            tbl["cik"] = pd.to_numeric(tbl["cik"], errors="coerce").astype("Int64")
            wiki_df = tbl[["ticker", "company_name", "wiki_sector", "wiki_sub_industry", "cik", "date_added"]].copy()
            wiki_df.to_parquet(wiki_cache, index=False)

        return {"fja": fja_df, "wiki": wiki_df, "start_date": query["start_date"]}

    def transform_data(
        self, raw: dict[str, Any], ingested_at: datetime, data_version: str
    ) -> dict[str, pd.DataFrame]:
        fja = raw["fja"].copy()
        wiki = raw["wiki"].copy()
        start_cutoff = pd.Timestamp(raw["start_date"])

        fja["ticker_raw"] = fja["ticker"].astype(str).str.strip().str.upper()
        fja["ticker"] = fja["ticker_raw"].map(normalize_ticker)
        fja["start_dt"] = pd.to_datetime(fja["start_date"], errors="coerce")
        fja["end_dt"] = pd.to_datetime(fja["end_date"], errors="coerce")

        # Keep spans overlapping [start_cutoff, today]
        spans = fja[(fja["end_dt"].isna()) | (fja["end_dt"] >= start_cutoff)].copy()
        fja_latest_date = spans["start_dt"].max()
        if pd.isna(fja_latest_date):
            fja_latest_date = pd.Timestamp("2026-08-18")

        # Reconcile post-fja_latest_date changes against live Wikipedia constituents
        fja_active = set(spans.loc[spans["end_dt"].isna(), "ticker"])
        wiki_active = set(wiki["ticker"])
        wiki_lookup = wiki.drop_duplicates("ticker").set_index("ticker").to_dict("index")

        # Tickers in Wikipedia now but not active in fja -> added after fja_latest_date
        extra_rows = []
        for tk in sorted(wiki_active - fja_active):
            w = wiki_lookup[tk]
            dt_add = pd.to_datetime(w.get("date_added"), errors="coerce")
            if pd.isna(dt_add):
                dt_add = fja_latest_date + pd.Timedelta(days=1)
            extra_rows.append(
                {
                    "ticker_raw": tk,
                    "ticker": tk,
                    "start_date": dt_add.strftime("%Y-%m-%d"),
                    "end_date": "",
                    "start_dt": dt_add,
                    "end_dt": pd.NaT,
                    "provenance_source": "wikipedia_sp500_delta",
                }
            )

        spans["provenance_source"] = "fja05680_sp500"
        if extra_rows:
            spans = pd.concat([spans, pd.DataFrame(extra_rows)], ignore_index=True)

        # Tickers active in fja but no longer in Wikipedia -> removed after fja_latest_date
        post_cutoff_removed = fja_active - wiki_active
        if post_cutoff_removed:
            mask = spans["end_dt"].isna() & spans["ticker"].isin(post_cutoff_removed)
            spans.loc[mask, "end_dt"] = fja_latest_date + pd.Timedelta(days=1)
            spans.loc[mask, "end_date"] = (fja_latest_date + pd.Timedelta(days=1)).strftime("%Y-%m-%d")

        # Enrich with preliminary lifecycle classification & successor ticker hint
        lifecycle_list = []
        successor_list = []
        note_list = []
        for _, r in spans.iterrows():
            tk = r["ticker"]
            if pd.isna(r["end_dt"]):
                lifecycle_list.append(LifecycleStatus.ACTIVE.value)
                successor_list.append(None)
                note_list.append("Active S&P 500 constituent")
            elif tk in KNOWN_BANKRUPTCIES:
                otc_tk, reason = KNOWN_BANKRUPTCIES[tk]
                lifecycle_list.append(LifecycleStatus.BANKRUPTCY.value)
                successor_list.append(otc_tk)
                note_list.append(reason)
            elif tk in PURE_RENAMES:
                new_tk, reason = KNOWN_TICKER_RENAMES[tk]
                lifecycle_list.append(LifecycleStatus.TICKER_RENAME.value)
                successor_list.append(new_tk)
                note_list.append(reason)
            elif tk in KNOWN_MERGERS:
                _, reason = KNOWN_TICKER_RENAMES.get(tk, (tk, "Corporate acquisition / merger"))
                lifecycle_list.append(LifecycleStatus.MERGER_CASH.value)
                successor_list.append(KNOWN_TICKER_RENAMES.get(tk, (None, ""))[0])
                note_list.append(reason)
            else:
                # Refined in security_master builder once Tiingo/yfinance active status is cross-checked
                lifecycle_list.append(LifecycleStatus.INDEX_REMOVAL.value)
                successor_list.append(None)
                note_list.append("Removed from S&P 500 (refined by exchange activity check)")

        spans["lifecycle_hint"] = lifecycle_list
        spans["successor_ticker"] = successor_list
        spans["lifecycle_note"] = note_list

        # Attach Wikipedia metadata where available
        spans["wiki_company_name"] = spans["ticker"].map(lambda t: (wiki_lookup.get(t) or {}).get("company_name"))
        spans["wiki_sector"] = spans["ticker"].map(lambda t: (wiki_lookup.get(t) or {}).get("wiki_sector"))
        spans["wiki_cik"] = spans["ticker"].map(lambda t: (wiki_lookup.get(t) or {}).get("cik"))

        # PIT temporal columns for index membership changes
        spans["effective_from"] = spans["start_dt"].dt.strftime("%Y-%m-%d")
        spans["effective_to"] = spans["end_dt"].dt.strftime("%Y-%m-%d")
        spans.loc[spans["end_dt"].isna(), "effective_to"] = None

        spans["event_time"] = pd.to_datetime(spans["start_dt"], utc=True)
        spans["published_at"] = spans["event_time"]
        spans["available_from"] = spans["event_time"]
        spans = ensure_pit_columns(
            spans,
            source="fja05680_wikipedia_sp500",
            ingested_at=ingested_at,
            data_version=data_version,
            is_backfill=True,
        )
        return {"spans": spans.reset_index(drop=True), "wiki": wiki.reset_index(drop=True)}
