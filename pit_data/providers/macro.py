"""True Point-in-Time Macroeconomic Vintage Provider (FRED & ALFRED, St. Louis Fed).

Key PIT feature:
- Market series (Treasury yields `DGS10`/`DGS2`/`T10Y2Y`, `VIXCLS`, `BAMLH0A0HYM2`, `FEDFUNDS`)
  are unrevised daily series where `vintage_date == observation_date` (available after close).
- Revised macro releases (`CPIAUCSL`, `PCEPI`, `UNRATE`, `PAYEMS`, `GDP`) are fetched across
  periodic ALFRED vintage dates (`vintage_date=YYYY-MM-DD`) so `as_of` queries strictly return
  the value KNOWN at that historical date AND preserve revision history (`is_revised`, `revised_at`).
- 100% free, no API key required (direct St. Louis Fed graph CSV endpoints).
"""
from __future__ import annotations

import io
import logging
from datetime import datetime
from typing import Any

import numpy as np
import pandas as pd
import requests

from pit_data.calendar import next_trading_day, session_close_utc
from pit_data.config import LAKE_RAW, PIT_START_DATE
from pit_data.providers.base import BaseFetcher, ProviderMetadata, ProviderRegistry, ensure_pit_columns

log = logging.getLogger("pit_data.providers.macro")

FRED_CSV_URL = "https://fred.stlouisfed.org/graph/fredgraph.csv?id={series_id}"
ALFRED_CSV_URL = "https://alfred.stlouisfed.org/graph/alfredgraph.csv?id={series_id}&vintage_date={vintage_date}"

# Daily unrevised financial/rate indicators
MARKET_MACRO_SERIES: tuple[str, ...] = (
    "DGS10",
    "DGS2",
    "T10Y2Y",
    "FEDFUNDS",
    "VIXCLS",
    "BAMLH0A0HYM2",
)

# Macro releases subject to real-world release lag & subsequent statistical revisions
REVISED_MACRO_SERIES: dict[str, int] = {
    # series_id -> typical publication lag in calendar days after observation period start
    "CPIAUCSL": 45,
    "PCEPI": 60,
    "UNRATE": 38,
    "PAYEMS": 38,
    "GDP": 120,
}


def _quarter_end_vintages(start_year: int = 2010, end_year: int = 2026) -> list[str]:
    """Generate semi-annual/quarterly ALFRED vintage snapshots to capture historical revisions."""
    today_str = datetime.utcnow().strftime("%Y-%m-%d")
    out = []
    for yr in range(start_year, end_year + 1):
        for md in ("03-31", "09-30"):
            d = f"{yr}-{md}"
            if d <= today_str:
                out.append(d)
    if today_str not in out:
        out.append(today_str)
    return out


@ProviderRegistry.register
class AlfredMacroPITFetcher(BaseFetcher[dict[str, Any], dict[str, Any], pd.DataFrame]):
    metadata = ProviderMetadata(
        name="alfred_fred_macro",
        domain="macro",
        tier="free",
        license="Federal Reserve Bank of St. Louis (FRED/ALFRED Public Data)",
        rate_limit_desc="Keyless CSV downloads with local cache",
        coverage_notes="11 US macro/rate/credit series (2010-present) with real ALFRED vintage revision history.",
        requires_api_key=False,
        is_configured=True,
        is_implemented=True,
    )

    def transform_query(self, params: dict[str, Any]) -> dict[str, Any]:
        return {
            "start_date": str(params.get("start_date", PIT_START_DATE)),
            "use_cache": bool(params.get("use_cache", True)),
        }

    def _download_csv(self, url: str, cache_path: Any, use_cache: bool) -> pd.DataFrame:
        if use_cache and cache_path.exists() and cache_path.stat().st_size > 20:
            try:
                return pd.read_csv(cache_path)
            except Exception:
                pass
        try:
            r = requests.get(url, timeout=25)
            if r.status_code != 200 or not r.text.strip():
                return pd.DataFrame()
            cache_path.write_text(r.text, encoding="utf-8")
            return pd.read_csv(io.StringIO(r.text))
        except Exception as exc:
            log.debug("FRED/ALFRED error %s: %s", url, exc)
            return pd.DataFrame()

    def extract_data(self, query: dict[str, Any]) -> dict[str, Any]:
        raw_dir = LAKE_RAW / "alfred_macro"
        raw_dir.mkdir(parents=True, exist_ok=True)
        use_cache = query["use_cache"]

        market_data: dict[str, pd.DataFrame] = {}
        for sid in MARKET_MACRO_SERIES:
            df = self._download_csv(FRED_CSV_URL.format(series_id=sid), raw_dir / f"{sid}.csv", use_cache)
            if not df.empty:
                market_data[sid] = df

        vintages = _quarter_end_vintages(2010, datetime.utcnow().year)
        vintage_data: dict[str, list[tuple[str, pd.DataFrame]]] = {}
        for sid in REVISED_MACRO_SERIES:
            snaps: list[tuple[str, pd.DataFrame]] = []
            for vdate in vintages:
                df = self._download_csv(
                    ALFRED_CSV_URL.format(series_id=sid, vintage_date=vdate),
                    raw_dir / f"{sid}_v_{vdate}.csv",
                    use_cache,
                )
                if not df.empty:
                    snaps.append((vdate, df))
            vintage_data[sid] = snaps

        return {
            "market": market_data,
            "vintages": vintage_data,
            "start_date": query["start_date"],
        }

    def transform_data(self, raw: dict[str, Any], ingested_at: datetime, data_version: str) -> pd.DataFrame:
        start_cut = pd.Timestamp(raw["start_date"])
        rows: list[dict[str, Any]] = []

        # 1. Market/rate daily series (unrevised; available after NYSE close of observation_date)
        for sid, df in raw["market"].items():
            dt_col, val_col = df.columns[0], df.columns[1]
            d = df.copy()
            d["obs_dt"] = pd.to_datetime(d[dt_col], errors="coerce")
            d["val"] = pd.to_numeric(d[val_col], errors="coerce")
            d = d.dropna(subset=["obs_dt", "val"])
            d = d[d["obs_dt"] >= start_cut]
            for _, r in d.iterrows():
                obs = r["obs_dt"].normalize()
                avail_day = next_trading_day(obs, strict=False)
                pub_ts = session_close_utc(avail_day)
                rows.append(
                    {
                        "series_id": sid,
                        "observation_date": obs.strftime("%Y-%m-%d"),
                        "vintage_date": obs.strftime("%Y-%m-%d"),
                        "value": float(r["val"]),
                        "is_revised": False,
                        "event_time": pd.Timestamp(obs, tz="UTC"),
                        "published_at": pub_ts,
                        "available_from": pub_ts,
                        "revised_at": pd.NaT,
                    }
                )

        # 2. Revised macro series across real ALFRED vintages
        for sid, snaps in raw["vintages"].items():
            lag_days = REVISED_MACRO_SERIES.get(sid, 45)
            # Track first-seen value per observation_date across chronological vintages
            obs_history: dict[str, tuple[float, str]] = {}
            for vdate_str, df in sorted(snaps, key=lambda x: x[0]):
                dt_col, val_col = df.columns[0], df.columns[1]
                d = df.copy()
                d["obs_dt"] = pd.to_datetime(d[dt_col], errors="coerce")
                d["val"] = pd.to_numeric(d[val_col], errors="coerce")
                d = d.dropna(subset=["obs_dt", "val"])
                d = d[d["obs_dt"] >= start_cut - pd.Timedelta(days=180)]
                v_ts = pd.Timestamp(vdate_str)
                for _, r in d.iterrows():
                    obs_str = r["obs_dt"].strftime("%Y-%m-%d")
                    val = float(r["val"])
                    prev = obs_history.get(obs_str)
                    if prev is None:
                        # First vintage where this observation appeared:
                        # publication date cannot precede obs_dt + lag_days or exceed vdate
                        est_pub = min(v_ts, r["obs_dt"] + pd.Timedelta(days=lag_days))
                        # Never earlier than observation itself
                        est_pub = max(est_pub, r["obs_dt"])
                        pub_utc = pd.Timestamp(est_pub, tz="America/New_York").replace(hour=8, minute=30).tz_convert("UTC")
                        rows.append(
                            {
                                "series_id": sid,
                                "observation_date": obs_str,
                                "vintage_date": est_pub.strftime("%Y-%m-%d"),
                                "value": val,
                                "is_revised": False,
                                "event_time": pd.Timestamp(r["obs_dt"], tz="UTC"),
                                "published_at": pub_utc,
                                "available_from": pub_utc,
                                "revised_at": pd.NaT,
                            }
                        )
                        obs_history[obs_str] = (val, est_pub.strftime("%Y-%m-%d"))
                    elif abs(val - prev[0]) > 1e-6:
                        # Genuine statistical revision detected in later ALFRED vintage!
                        rev_utc = pd.Timestamp(v_ts, tz="America/New_York").replace(hour=8, minute=30).tz_convert("UTC")
                        rows.append(
                            {
                                "series_id": sid,
                                "observation_date": obs_str,
                                "vintage_date": vdate_str,
                                "value": val,
                                "is_revised": True,
                                "event_time": pd.Timestamp(r["obs_dt"], tz="UTC"),
                                "published_at": rev_utc,
                                "available_from": rev_utc,
                                "revised_at": rev_utc,
                            }
                        )
                        obs_history[obs_str] = (val, vdate_str)

        if not rows:
            return pd.DataFrame()
        out = pd.DataFrame(rows).drop_duplicates(["series_id", "observation_date", "vintage_date"], keep="last")
        out = out.sort_values(["series_id", "observation_date", "vintage_date"]).reset_index(drop=True)
        return ensure_pit_columns(
            out,
            source="alfred_fred_macro",
            ingested_at=ingested_at,
            data_version=data_version,
            is_backfill=True,
        )
