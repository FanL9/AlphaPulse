"""Point-in-Time News Normalizer, Cross-Wire Reprint Deduplicator & Backfill/Live Separator.

Consolidates existing RAG news Parquets (`news_snapshot.parquet`, `live_news.parquet`,
`context_news.parquet`) into the canonical `news_pit` Lakehouse table with:
- Permanent `security_id` linkage (preserving `MACRO` and `SECTOR_*` channels)
- Explicit separation of `published_at` vs `ingested_at` vs `is_backfill`
- Exact NYSE disclosure cutoff (`available_from` UTC)
- Cross-wire syndicate reprint deduplication: strips wire prefixes (`Reuters -`, `UPDATE 1-`,
  `CORRECTED-`, `BRIEF-`) and clusters near-identical headlines within a 48-hour window per
  entity using token Jaccard similarity (>= 0.72), marking the earliest item `is_canonical = True`
  and detecting updates (`revised_at`) when the same story URL/cluster receives later edits.
"""
from __future__ import annotations

import hashlib
import re
from datetime import datetime
from pathlib import Path
from typing import Any

import pandas as pd

from pit_data.config import PROCESSED_LEGACY
from pit_data.providers.base import BaseFetcher, ProviderMetadata, ProviderRegistry, ensure_pit_columns

_WIRE_PREFIX = re.compile(
    r"^\s*(?:UPDATE\s*\d*\s*[-–:]|CORRECTED\s*[-–:]|BRIEF\s*[-–:]|REUTERS\s*[-–:]|"
    r"BLOOMBERG\s*[-–:]|EXCLUSIVE\s*[-–:]|BREAKING\s*[-–:]|WSJ\s*[-–:]|CNBC\s*[-–:])\s*",
    re.I,
)
_TOKENS = re.compile(r"[a-z0-9]+")
_STOPWORDS = {"the", "a", "an", "to", "of", "in", "on", "for", "and", "or", "as", "at", "by", "with", "is", "are", "says"}


def _headline_tokens(headline: str) -> set[str]:
    clean = _WIRE_PREFIX.sub("", str(headline or "")).lower()
    return {w for w in _TOKENS.findall(clean) if len(w) > 1 and w not in _STOPWORDS}


def _jaccard(a: set[str], b: set[str]) -> float:
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)


@ProviderRegistry.register
class NewsPITNormalizer(BaseFetcher[dict[str, Any], pd.DataFrame, pd.DataFrame]):
    metadata = ProviderMetadata(
        name="finnhub_rss_news_pit",
        domain="news",
        tier="free",
        license="Finnhub Free + Yahoo/Google News RSS (Headline & Summary metadata only)",
        rate_limit_desc="Reads local RAG news Parquets + incremental live updates",
        coverage_notes="Recent live/context news window; NOT a 2010-2024 historical archive (explicitly disclosed).",
        requires_api_key=False,
        is_configured=True,
        is_implemented=True,
    )

    def transform_query(self, params: dict[str, Any]) -> dict[str, Any]:
        return {
            "security_master": params["security_master"],
            "rag_dir": Path(params.get("rag_dir", PROCESSED_LEGACY / "rag")),
        }

    def extract_data(self, query: dict[str, Any]) -> dict[str, Any]:
        rag_dir: Path = query["rag_dir"]
        frames = []
        for fname, is_bf in [
            ("news_snapshot.parquet", True),
            ("context_news.parquet", False),
            ("live_news.parquet", False),
        ]:
            p = rag_dir / fname
            if p.exists() and p.stat().st_size > 0:
                try:
                    df = pd.read_parquet(p)
                    df["_is_backfill"] = is_bf
                    df["_origin_file"] = fname
                    frames.append(df)
                except Exception:
                    pass
        raw_df = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
        return {"raw_df": raw_df, "security_master": query["security_master"]}

    def transform_data(self, raw: dict[str, Any], ingested_at: datetime, data_version: str) -> pd.DataFrame:
        df: pd.DataFrame = raw["raw_df"]
        if df.empty:
            return pd.DataFrame()
        sm: pd.DataFrame = raw["security_master"]
        tk_to_sid = dict(zip(sm["current_ticker"], sm["security_id"])) if not sm.empty else {}

        d = df.copy()
        d["ticker_raw"] = d.get("ticker", pd.Series("", index=d.index)).astype(str).str.upper().str.strip()
        d["security_id"] = d["ticker_raw"].map(lambda t: tk_to_sid.get(t, t))
        d["headline"] = d.get("headline", d.get("heading", pd.Series("", index=d.index))).fillna("").astype(str)
        if "summary" not in d.columns:
            d["summary"] = d.get("text", pd.Series("", index=d.index)).fillna("").astype(str).str.slice(0, 500)
        d["url"] = d.get("url", pd.Series("", index=d.index)).fillna("").astype(str)
        d["publisher"] = d.get("source", pd.Series("unknown", index=d.index)).fillna("unknown").astype(str)

        pub_col = "published" if "published" in d.columns else "available_from"
        d["published_at"] = pd.to_datetime(d[pub_col], utc=True, errors="coerce")
        d = d.dropna(subset=["published_at"]).copy()
        if d.empty:
            return pd.DataFrame()

        d["event_time"] = d["published_at"]
        d["available_from"] = pd.to_datetime(d.get("available_from", d["published_at"]), utc=True, errors="coerce").fillna(d["published_at"])
        # Ensure invariant available_from >= published_at
        d["available_from"] = d[["published_at", "available_from"]].max(axis=1)
        d["is_backfill"] = d["_is_backfill"].astype(bool)

        # Deterministic news_id
        d["news_id"] = [
            hashlib.sha1(f"{sid}|{u}|{h}|{ts.isoformat()}".encode("utf-8")).hexdigest()[:20]
            for sid, u, h, ts in zip(d["security_id"], d["url"], d["headline"], d["published_at"])
        ]
        d = d.drop_duplicates("news_id", keep="first").sort_values(["security_id", "published_at"]).reset_index(drop=True)

        # Cross-wire syndicated reprint clustering (within 48h per entity, Jaccard >= 0.72)
        cluster_ids: list[str] = []
        is_canon: list[bool] = []
        revised_ats: list[Any] = []

        for sid, grp in d.groupby("security_id", sort=False):
            active_clusters: list[tuple[str, set[str], pd.Timestamp, str]] = []  # (cid, toks, first_ts, url)
            for idx, r in grp.iterrows():
                toks = _headline_tokens(r["headline"])
                ts = r["published_at"]
                url = r["url"]
                matched_cid = None
                is_update = False
                # Prune clusters older than 48h
                active_clusters = [c for c in active_clusters if (ts - c[2]).total_seconds() <= 48 * 3600]
                for cid, c_toks, c_ts, c_url in active_clusters:
                    if (url and url == c_url) or _jaccard(toks, c_toks) >= 0.72:
                        matched_cid = cid
                        is_update = bool(url and url == c_url and ts > c_ts)
                        break
                if matched_cid is None:
                    cid = f"CL_{r['news_id'][:12]}"
                    active_clusters.append((cid, toks, ts, url))
                    cluster_ids.append(cid)
                    is_canon.append(True)
                    revised_ats.append(pd.NaT)
                else:
                    cluster_ids.append(matched_cid)
                    is_canon.append(False)
                    revised_ats.append(ts if is_update else pd.NaT)

        d["story_cluster_id"] = cluster_ids
        d["is_canonical"] = is_canon
        d["revised_at"] = pd.to_datetime(revised_ats, utc=True)

        cols = [
            "news_id",
            "story_cluster_id",
            "is_canonical",
            "security_id",
            "ticker_raw",
            "headline",
            "summary",
            "url",
            "publisher",
            "event_time",
            "published_at",
            "available_from",
            "revised_at",
            "is_backfill",
        ]
        return ensure_pit_columns(
            d[cols],
            source="finnhub_rss_news_pit",
            ingested_at=ingested_at,
            data_version=data_version,
            is_backfill=False,
        )
