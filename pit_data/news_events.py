"""Phase 5: news snapshot audit and a verifiable earnings-news event study.

Works only on the existing `news_pit` snapshot (no new API calls). Steps:

1. `dedup_news`: drop macro rows, keep the canonical item of each syndicated story cluster, then drop
   repeated URLs and repeated normalized headlines of the same security on the same NYSE session.
2. `validate_mapping`: a row is kept only if its `security_id` exists and its raw ticker maps to that
   security in `symbol_map` on the publication date (point-in-time ticker history).
3. `validate_availability`: re-derives the earliest usable NYSE session from `published_at` with
   `pit_data.calendar.classify_disclosure` and flags rows whose stored timestamps are inconsistent
   (available before publication, ingested before publication, event after publication).
4. `classify_earnings_news` + `verify_against_sec`: an earnings-results headline counts as an event only
   if the same company has an SEC 8-K, 10-Q or 10-K that became available within [-3, +1] NYSE sessions
   of the news session, so every event can be checked against EDGAR.
5. `event_returns`: signal at the close of the news session T, entry at the open of T+1 and exit at the
   open of T+1+h (h = 1, 5), minus SPY over the same window: identical timing to the Qlib backtests.
"""
from __future__ import annotations

import re
from typing import Any

import numpy as np
import pandas as pd

from pit_data.calendar import classify_disclosure

_EARNINGS_POS = re.compile(
    r"(\b(q[1-4]|first[- ]quarter|second[- ]quarter|third[- ]quarter|fourth[- ]quarter|quarterly|fiscal)\b.*"
    r"\b(results|earnings|eps|revenue|profit|sales)\b)"
    r"|(\b(earnings|results|eps|profit|revenue)\b.*\b(beat|beats|miss|misses|tops|top|surpass|exceed|exceeds|falls short|tops estimates)\b)"
    r"|(\b(beat|beats|miss|misses|tops)\b.*\b(estimates|expectations|consensus)\b)"
    r"|(\breports?\b.*\b(earnings|results)\b)|(\bposts?\b.*\b(earnings|results|profit|loss)\b)",
    re.IGNORECASE,
)
_EARNINGS_NEG = re.compile(
    r"\b(preview|ahead of|what to expect|expectations for|will report|to report|set to report|earnings date|"
    r"earnings call transcript|call transcript|options|implied move|week ahead|calendar|upcoming|"
    r"could|should you|buy before|before earnings)\b",
    re.IGNORECASE,
)


def normalize_headline(h: str) -> str:
    h = re.sub(r"^(update\s*\d*|corrected|brief|exclusive)\s*[-:]\s*", "", str(h or "").strip(), flags=re.IGNORECASE)
    return re.sub(r"[^a-z0-9 ]+", "", h.lower()).strip()


def classify_earnings_news(headline: str) -> bool:
    h = str(headline or "")
    return bool(_EARNINGS_POS.search(h)) and not bool(_EARNINGS_NEG.search(h))


def _session_of(ts: pd.Timestamp) -> tuple[str, pd.Timestamp]:
    sess, _, day = classify_disclosure(ts)
    return sess, pd.Timestamp(day).normalize()


def dedup_news(news: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, Any]]:
    d = news.copy()
    n0 = len(d)
    d = d[d["security_id"].astype(str) != "MACRO"]
    n_company = len(d)
    if "is_canonical" in d.columns:
        d = d[d["is_canonical"].fillna(True).astype(bool)]
    n_canon = len(d)
    d = d.sort_values("published_at", kind="mergesort")
    d = d.drop_duplicates(["security_id", "url"], keep="first")
    n_url = len(d)
    d["headline_norm"] = d["headline"].map(normalize_headline)
    d["pub_day"] = pd.to_datetime(d["published_at"], utc=True).dt.tz_convert("America/New_York").dt.date
    d = d.drop_duplicates(["security_id", "headline_norm", "pub_day"], keep="first")
    audit = {
        "raw_rows": int(n0),
        "company_rows": int(n_company),
        "after_story_cluster_canonical": int(n_canon),
        "after_url_dedup": int(n_url),
        "after_headline_day_dedup": int(len(d)),
        "removed_total_company_rows": int(n_company - len(d)),
    }
    return d.reset_index(drop=True), audit


def validate_mapping(news: pd.DataFrame, symbol_map: pd.DataFrame, security_master: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, Any]]:
    sm = symbol_map.copy()
    sm["ticker"] = sm["ticker"].astype(str).str.upper()
    sm["vf"] = pd.to_datetime(sm["valid_from"], errors="coerce")
    sm["vt"] = pd.to_datetime(sm["valid_to"], errors="coerce").fillna(pd.Timestamp("2262-01-01"))
    known = set(security_master["security_id"].astype(str))
    d = news.copy()
    d["tk"] = d["ticker_raw"].astype(str).str.upper().str.replace(".", "-", regex=False)
    d["pub_date"] = pd.to_datetime(d["published_at"], utc=True).dt.tz_convert(None).dt.normalize()
    m = d[["news_id", "security_id", "tk", "pub_date"]].merge(sm[["security_id", "ticker", "vf", "vt"]], on="security_id", how="left")
    m["ok"] = (m["ticker"] == m["tk"]) & (m["vf"] <= m["pub_date"]) & (m["pub_date"] <= m["vt"])
    m["same_ticker_other_period"] = (m["ticker"] == m["tk"]) & ~m["ok"]
    agg = m.groupby("news_id").agg(ok=("ok", "any"), other=("same_ticker_other_period", "any"))
    d = d.merge(agg, left_on="news_id", right_index=True, how="left")
    d["mapping_status"] = np.where(
        ~d["security_id"].isin(known),
        "unknown_security",
        np.where(d["ok"].fillna(False), "pit_match", np.where(d["other"].fillna(False), "ticker_outside_validity", "ticker_mismatch")),
    )
    audit = {k: int(v) for k, v in d["mapping_status"].value_counts().items()}
    kept = d[d["mapping_status"] == "pit_match"].drop(columns=["ok", "other"])
    return kept.reset_index(drop=True), audit


def validate_availability(news: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, Any]]:
    d = news.copy()
    pub = pd.to_datetime(d["published_at"], utc=True)
    av = pd.to_datetime(d["available_from"], utc=True)
    ing = pd.to_datetime(d["ingested_at"], utc=True)
    evt = pd.to_datetime(d["event_time"], utc=True)
    sess = [_session_of(ts) for ts in pub]
    d["disclosure_session"] = [s for s, _ in sess]
    d["available_trade_date"] = [t for _, t in sess]
    d["flag_available_before_published"] = av < pub
    d["flag_ingested_before_published"] = ing < pub
    d["flag_event_after_published"] = evt > pub
    bad = d["flag_available_before_published"] | d["flag_ingested_before_published"] | d["flag_event_after_published"]
    audit = {
        "checked": int(len(d)),
        "available_before_published": int(d["flag_available_before_published"].sum()),
        "ingested_before_published": int(d["flag_ingested_before_published"].sum()),
        "event_after_published": int(d["flag_event_after_published"].sum()),
        "dropped_inconsistent": int(bad.sum()),
        "retrospective_backfill_rows": int(d["is_backfill"].fillna(False).astype(bool).sum()) if "is_backfill" in d.columns else None,
        "sessions": {str(k): int(v) for k, v in d["disclosure_session"].value_counts().items()},
    }
    return d[~bad].reset_index(drop=True), audit


def verify_against_sec(
    events: pd.DataFrame,
    filings: pd.DataFrame,
    sessions: pd.DatetimeIndex,
    before: int = 3,
    after: int = 1,
) -> pd.DataFrame:
    """Attach the nearest SEC 8-K/10-Q/10-K that became available within [-before, +after] NYSE sessions."""
    fl = filings[filings["form"].astype(str).str.upper().isin(["8-K", "10-Q", "10-K", "8-K/A", "10-Q/A", "10-K/A"])].copy()
    fl["avail"] = pd.to_datetime(fl["available_trade_date"], errors="coerce").dt.normalize()
    fl = fl.dropna(subset=["avail"])
    sess_ns = sessions.to_numpy(dtype="datetime64[ns]")
    fl["pos"] = np.searchsorted(sess_ns, fl["avail"].to_numpy(dtype="datetime64[ns]"), side="left")
    by_sec = {sid: g for sid, g in fl.groupby("security_id")}
    rows = []
    for r in events.itertuples(index=False):
        pos = int(np.searchsorted(sess_ns, np.datetime64(pd.Timestamp(r.available_trade_date)), side="left"))
        g = by_sec.get(r.security_id)
        hit = None
        if g is not None:
            cand = g[(g["pos"] >= pos - before) & (g["pos"] <= pos + after)].copy()
            if not cand.empty:
                cand["dist"] = (cand["pos"] - pos).abs()
                cand["prio"] = cand["form"].str.upper().str.startswith("10").astype(int) * -1
                hit = cand.sort_values(["dist", "prio"]).iloc[0]
        rows.append(
            {
                "sec_verified": hit is not None,
                "sec_form": None if hit is None else str(hit["form"]),
                "sec_accession": None if hit is None else str(hit["accession_number"]),
                "sec_available_trade_date": None if hit is None else hit["avail"].strftime("%Y-%m-%d"),
                "sec_session_offset": None if hit is None else int(hit["pos"] - pos),
            }
        )
    return pd.concat([events.reset_index(drop=True), pd.DataFrame(rows)], axis=1)


def first_event_per_cluster(events: pd.DataFrame, sessions: pd.DatetimeIndex, gap: int = 10) -> pd.DataFrame:
    """Collapse repeated earnings headlines of the same company into one event (earliest session)."""
    if events.empty:
        return events
    sess_ns = sessions.to_numpy(dtype="datetime64[ns]")
    e = events.copy()
    e["pos"] = np.searchsorted(sess_ns, pd.to_datetime(e["available_trade_date"]).to_numpy(dtype="datetime64[ns]"), side="left")
    e = e.sort_values(["security_id", "pos", "published_at"])
    new_cluster = e.groupby("security_id")["pos"].diff().fillna(gap + 1) > gap
    e["cluster"] = new_cluster.cumsum()
    first = e.drop_duplicates("cluster", keep="first").copy()
    first["n_headlines"] = e.groupby("cluster").size().reindex(first["cluster"]).to_numpy()
    return first.drop(columns=["cluster"]).reset_index(drop=True)


def event_returns(
    events: pd.DataFrame,
    adj_open: pd.DataFrame,
    adj_close: pd.DataFrame,
    spy_open: pd.Series,
    spy_close: pd.Series,
    horizons: tuple[int, ...] = (1, 5),
    peers: list[str] | None = None,
) -> pd.DataFrame:
    """Abnormal returns vs SPY (`car_open_{h}d`) and vs an equal-weight peer pool excluding the event stock
    (`car_peer_{h}d`). Signal at close of T (news session), entry at open T+1, exit at open T+1+h."""
    dates = adj_open.index
    dn = dates.to_numpy(dtype="datetime64[ns]")
    out = []
    for r in events.itertuples(index=False):
        sid = r.security_id
        if sid not in adj_open.columns:
            continue
        t = int(np.searchsorted(dn, np.datetime64(pd.Timestamp(r.available_trade_date)), side="left"))
        if t <= 0 or t >= len(dates):
            continue
        rec = {"news_id": r.news_id, "security_id": sid, "event_session": dates[t].strftime("%Y-%m-%d")}
        c0, c1 = adj_close[sid].iloc[t - 1], adj_close[sid].iloc[t]
        s0, s1 = spy_close.iloc[t - 1], spy_close.iloc[t]
        rec["reaction_ar_day0"] = float(c1 / c0 - s1 / s0) if np.all(np.isfinite([c0, c1, s0, s1])) else np.nan
        for h in horizons:
            if t + 1 + h >= len(dates):
                rec[f"car_open_{h}d"] = np.nan
                continue
            o0, o1 = adj_open[sid].iloc[t + 1], adj_open[sid].iloc[t + 1 + h]
            m0, m1 = spy_open.iloc[t + 1], spy_open.iloc[t + 1 + h]
            ok = np.all(np.isfinite([o0, o1, m0, m1])) and o0 > 0 and m0 > 0
            rec[f"car_open_{h}d"] = float(o1 / o0 - m1 / m0) if ok else np.nan
            if peers:
                pool = [p for p in peers if p != sid and p in adj_open.columns]
                pr = adj_open[pool].iloc[t + 1 + h] / adj_open[pool].iloc[t + 1] - 1.0
                pr = pr[np.isfinite(pr)]
                rec[f"car_peer_{h}d"] = float(o1 / o0 - 1.0 - pr.mean()) if ok and len(pr) >= 10 else np.nan
        out.append(rec)
    return pd.DataFrame(out)


def summarize_car(x: pd.Series, clusters: pd.Series | None = None) -> dict[str, Any]:
    """Mean / median abnormal return, naive t, and a date-clustered t (events on the same session share
    market shocks, so the clustered t averages per session first and tests across sessions)."""
    s = pd.to_numeric(x, errors="coerce")
    ok = s.notna()
    v = s[ok].to_numpy(dtype=np.float64)
    n = len(v)
    if n == 0:
        return {"n": 0}
    sd = float(np.std(v, ddof=1)) if n > 1 else float("nan")
    out = {
        "n": int(n),
        "mean_bp": round(float(np.mean(v)) * 1e4, 1),
        "median_bp": round(float(np.median(v)) * 1e4, 1),
        "t_stat": round(float(np.mean(v) / (sd / np.sqrt(n))), 2) if n > 2 and sd > 0 else None,
        "hit_rate": round(float(np.mean(v > 0)), 3),
    }
    if clusters is not None:
        g = pd.Series(v, index=clusters[ok].to_numpy()).groupby(level=0).mean().to_numpy()
        m = len(g)
        gsd = float(np.std(g, ddof=1)) if m > 1 else float("nan")
        out["n_sessions"] = int(m)
        out["t_stat_session_clustered"] = round(float(np.mean(g) / (gsd / np.sqrt(m))), 2) if m > 2 and gsd > 0 else None
    return out
