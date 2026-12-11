"""On-demand real-time single-ticker news ingestion (15-min TTL) and catalyst/sentiment pulse engine.

Solves the 24-hour staleness gap of daily batch ingestion:
  1. `refresh_ticker_news(ticker, ttl_minutes=15)`: fetches recent single-stock headlines from Finnhub (if key set),
     yfinance, and Google News RSS (fallback), deduplicates against the active RAG store, embeds only new items on
     CPU, and writes them immediately into the Haystack DocumentStore (MongoDB Atlas or in-memory).
  2. `get_live_catalysts(ticker, as_of=None, refresh=True)`: tags every news item in the trailing 30-day point-in-time
     window with structured event categories (`earnings_guidance`, `regulatory_legal`, `ma_restructuring`,
     `product_ai_contract`, `analyst_capital`) and directional lexical tone, returning a quantitative News Sentiment
     Impulse and Catalyst Alert summary for both the UI and the online Risk/Explanation agents.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timedelta, timezone
from email.utils import parsedate_to_datetime
from functools import lru_cache
import logging
import re
import threading
import time
import xml.etree.ElementTree as ET

from haystack import Document
import pandas as pd
import requests

from rag.config import CONTEXT_NEWS_FILE, FINNHUB_API_KEY, LIVE_NEWS_FILE, NEWS_SNAPSHOT
from rag.news import (
    MACRO_TICKER, fetch_macro_news, fetch_sector_news, fetch_yahoo_rss,
    save_context_news, save_live_news, ticker_sector_name, ticker_sector_tag,
    to_chunks, universe,
)
from rag.retrieve import as_of_timestamp, build_filters
from rag.store import atlas_reachable, embed_texts, get_store, store_initialized, to_documents, write

log = logging.getLogger("rag.live_news")

_REFRESH_LOCK = threading.Lock()
_LAST_REFRESH: dict[str, float] = {}
_LIVE_NEWS_DOCS: dict[str, Document] = {}


@lru_cache(maxsize=1)
def _snapshot_news_df() -> pd.DataFrame:
    frames = []
    for p in (NEWS_SNAPSHOT, LIVE_NEWS_FILE, CONTEXT_NEWS_FILE):
        if p.exists():
            try:
                frames.append(pd.read_parquet(p))
            except Exception as exc:
                log.warning("failed reading news parquet %s: %s", p, exc)
    if not frames:
        return pd.DataFrame()
    df = pd.concat(frames, ignore_index=True).drop_duplicates("chunk_id", keep="last").reset_index(drop=True)
    df["_avail_ts"] = pd.to_datetime(df["available_from"])
    return df


def clear_snapshot_cache() -> None:
    _snapshot_news_df.cache_clear()


def _query_news_docs(ticker: str, t: pd.Timestamp, since: pd.Timestamp) -> list[Document]:
    """Query active store when MongoDB or memory_store is warm; otherwise read news_snapshot directly (<10ms)."""
    if store_initialized() or atlas_reachable():
        docs = get_store().filter_documents(filters=build_filters("news", t, ticker, since))
        by_id = {d.id: d for d in docs}
    else:
        snap = _snapshot_news_df()
        by_id = {}
        if not snap.empty:
            sub = snap[(snap["ticker"] == ticker) & (snap["_avail_ts"] >= since) & (snap["_avail_ts"] <= t)]
            for d in to_documents(sub.drop(columns=["_avail_ts"]), pd.DataFrame()):
                by_id[d.id] = d
    since_iso, t_iso = since.strftime("%Y-%m-%dT%H:%M:%S"), t.strftime("%Y-%m-%dT%H:%M:%S")
    for cid, d in list(_LIVE_NEWS_DOCS.items()):
        av = d.meta.get("available_from") or ""
        if d.meta.get("ticker") == ticker and since_iso <= av <= t_iso:
            by_id[cid] = d
    return list(by_id.values())

CATALYST_RULES = [
    ("earnings_guidance", "Earnings & Guidance", re.compile(
        r"\b(earnings|eps|revenue|quarterly results|q[1-4]|guidance|outlook|forecast|beat|miss|margin|profit)\b", re.I)),
    ("regulatory_legal", "Regulatory & Legal", re.compile(
        r"\b(sec|doj|ftc|antitrust|lawsuit|litigation|probe|investigation|subpoena|tariff|export control|ban|fda|faa|recall|fine|settlement|cyber)\b", re.I)),
    ("ma_restructuring", "M&A & Restructuring", re.compile(
        r"\b(acqui\w+|merger|takeover|buyout|spin-?off|divest\w+|layoff|restructur\w+|ceo|cfo|resign\w+)\b", re.I)),
    ("product_ai_contract", "Product, AI & Contracts", re.compile(
        r"\b(launch\w*|unveil\w*|partner\w*|contract|deal|backlog|order|chip|gpu|ai|cloud|approval|trial|pipeline)\b", re.I)),
    ("analyst_capital", "Ratings & Capital Return", re.compile(
        r"\b(upgrade\w*|downgrade\w*|price target|overweight|underweight|buyback|repurchase|dividend|split|offering|debt)\b", re.I)),
]

_POS_WORDS = {
    "beat", "beats", "beating", "surge", "surges", "surged", "jump", "jumps", "rally", "rallies", "record",
    "upgrade", "upgraded", "raises", "raised", "boost", "boosts", "strong", "growth", "outperform", "buyback",
    "approval", "approved", "win", "wins", "partnership", "expands", "expansion", "bullish", "exceeds", "exceeded",
}
_NEG_WORDS = {
    "miss", "misses", "missed", "plunge", "plunges", "drop", "drops", "fall", "falls", "slump", "cut", "cuts",
    "lower", "lowers", "lowered", "downgrade", "downgraded", "probe", "investigation", "lawsuit", "sue", "sued",
    "recall", "halt", "delay", "delayed", "fine", "fined", "ban", "restriction", "tariff", "weak", "warning",
    "warns", "deficit", "impairment", "restatement", "breach", "cyberattack", "layoff", "layoffs", "bearish",
}
_WORD_RE = re.compile(r"[a-z]+")


def score_headline_sentiment(text: str) -> float:
    words = _WORD_RE.findall((text or "").lower())
    if not words:
        return 0.0
    pos = sum(w in _POS_WORDS for w in words)
    neg = sum(w in _NEG_WORDS for w in words)
    if pos == 0 and neg == 0:
        return 0.0
    return round((pos - neg) / (pos + neg + 1.0), 3)


def classify_catalysts(text: str) -> list[dict]:
    tags = []
    for code, label, pat in CATALYST_RULES:
        if pat.search(text or ""):
            tags.append({"code": code, "label": label})
    return tags or [{"code": "general", "label": "General Market News"}]


def _fetch_single_finnhub(ticker: str, days: int = 7) -> pd.DataFrame:
    if not FINNHUB_API_KEY:
        return pd.DataFrame()
    import finnhub
    end = datetime.now(timezone.utc).replace(tzinfo=None)
    start = end - timedelta(days=days)
    client = finnhub.Client(api_key=FINNHUB_API_KEY)
    items = client.company_news(ticker.replace("-", "."), _from=f"{start:%Y-%m-%d}", to=f"{end:%Y-%m-%d}") or []
    rows = []
    for it in items[:80]:
        if not it.get("url") or not it.get("headline") or not it.get("datetime"):
            continue
        rows.append({
            "ticker": ticker,
            "headline": it["headline"],
            "summary": it.get("summary") or "",
            "published": pd.Timestamp(it["datetime"], unit="s"),
            "url": it["url"],
            "provider": it.get("source", "Finnhub"),
            "source": "Finnhub",
        })
    return pd.DataFrame(rows)


def _fetch_single_rss(ticker: str, company: str) -> pd.DataFrame:
    """Fast keyless fallback via Google News RSS when Finnhub/yfinance is unavailable or rate-limited."""
    q = requests.utils.quote(f'"{ticker}" OR "{company.split()[0]}" stock')
    url = f"https://news.google.com/rss/search?q={q}+when:7d&hl=en-US&gl=US&ceid=US:en"
    r = requests.get(url, timeout=6, headers={"User-Agent": "Mozilla/5.0"})
    r.raise_for_status()
    root = ET.fromstring(r.content)
    rows = []
    for item in root.findall("./channel/item")[:25]:
        title = (item.findtext("title") or "").strip()
        link = (item.findtext("link") or "").strip()
        pub = item.findtext("pubDate")
        source_el = item.find("source")
        provider = source_el.text.strip() if source_el is not None and source_el.text else "Google News"
        if not title or not link or not pub:
            continue
        # Strip trailing " - Source" from Google News titles
        if " - " in title:
            title = title.rsplit(" - ", 1)[0].strip()
        try:
            dt = pd.Timestamp(parsedate_to_datetime(pub)).tz_convert("UTC").tz_localize(None)
        except Exception:
            continue
        rows.append({
            "ticker": ticker,
            "headline": title,
            "summary": "",
            "published": dt,
            "url": link,
            "provider": provider,
            "source": "GoogleNewsRSS",
        })
    return pd.DataFrame(rows)


def refresh_ticker_news(ticker: str, ttl_minutes: float = 15.0, force: bool = False) -> dict:
    """Refresh live news for one stock into Parquet (`LIVE_NEWS_FILE`) and the active RAG store if older than `ttl_minutes`."""
    tk = ticker.upper().strip()
    u = universe()
    names = dict(zip(u.ticker, u.name))
    if tk not in names:
        return {"ticker": tk, "refreshed": False, "added": 0, "reason": "unknown_ticker"}

    now = time.time()
    with _REFRESH_LOCK:
        last = _LAST_REFRESH.get(tk, 0.0)
        if not force and (now - last) < ttl_minutes * 60.0:
            return {"ticker": tk, "refreshed": False, "added": 0, "age_seconds": round(now - last, 1)}

    frames: list[pd.DataFrame] = []
    sources_used: list[str] = []
    errors: list[str] = []

    # 1. Primary keyed channel: Finnhub (full 7-day window)
    if FINNHUB_API_KEY:
        try:
            fh = _fetch_single_finnhub(tk, days=7)
            if not fh.empty:
                frames.append(fh)
                sources_used.append("Finnhub")
        except Exception as exc:
            msg = f"Finnhub: {exc}"
            errors.append(msg)
            log.warning("live Finnhub refresh failed for %s: %s", tk, exc)

    # 2. Fast keyless channel: Yahoo Finance Ticker RSS (always supplements when Finnhub has <5 rows or failed)
    if sum(len(f) for f in frames) < 5:
        try:
            yhrss = fetch_yahoo_rss(tk, limit=25)
            if not yhrss.empty:
                frames.append(yhrss)
                sources_used.append("YahooFinanceRSS")
        except Exception as exc:
            msg = f"YahooFinanceRSS: {exc}"
            errors.append(msg)
            log.warning("live Yahoo Finance RSS failed for %s: %s", tk, exc)

    # 3. Secondary keyless fallback: yfinance get_news
    if not frames:
        try:
            from rag.news import fetch_yfinance
            yf_df = fetch_yfinance([tk], count=20)
            if not yf_df.empty:
                frames.append(yf_df)
                sources_used.append("yfinance")
        except Exception as exc:
            msg = f"yfinance: {exc}"
            errors.append(msg)
            log.warning("live yfinance news failed for %s: %s", tk, exc)

    # 4. Google News RSS supplement / fallback (logged on error, never silently swallowed)
    if sum(len(f) for f in frames) < 15:
        try:
            rss_df = _fetch_single_rss(tk, names[tk])
            if not rss_df.empty:
                frames.append(rss_df)
                sources_used.append("GoogleNewsRSS")
        except Exception as exc:
            msg = f"GoogleNewsRSS: {exc}"
            errors.append(msg)
            log.warning("live Google News RSS failed for %s: %s", tk, exc)

    now_done = time.time()
    with _REFRESH_LOCK:
        if sources_used:
            _LAST_REFRESH[tk] = now_done
        else:
            # Short 60-second failure backoff instead of a full 15-minute lockout
            _LAST_REFRESH[tk] = now_done - max(0.0, ttl_minutes * 60.0 - 60.0)

    if not frames:
        return {"ticker": tk, "refreshed": False, "added": 0, "sources": [], "errors": errors}

    chunks = to_chunks(pd.concat(frames, ignore_index=True))
    if chunks.empty:
        return {"ticker": tk, "refreshed": True, "added": 0, "sources": sources_used, "errors": errors}

    t_now = pd.Timestamp(datetime.now(timezone.utc).replace(tzinfo=None))
    existing = _query_news_docs(tk, t_now + pd.Timedelta(days=1), t_now - pd.Timedelta(days=14))
    existing_ids = {d.id for d in existing}
    existing_heads = {(d.meta.get("heading") or "").lower().strip() for d in existing}

    new_chunks = chunks[
        ~chunks.chunk_id.isin(existing_ids) & ~chunks.heading.str.lower().str.strip().isin(existing_heads)
    ].reset_index(drop=True)

    if new_chunks.empty:
        return {"ticker": tk, "refreshed": True, "added": 0, "sources": sources_used, "errors": errors}

    # Always persist locally to LIVE_NEWS_FILE and refresh the in-process parquet cache
    save_live_news(new_chunks)
    clear_snapshot_cache()

    if store_initialized() or atlas_reachable():
        emb = pd.DataFrame({
            "chunk_id": new_chunks.chunk_id,
            "embedding": list(embed_texts(new_chunks.content.tolist())),
        })
        docs = to_documents(new_chunks, emb)
        written = write(docs, get_store())
    else:
        docs = to_documents(new_chunks, pd.DataFrame())
        written = len(docs)
    for d in docs:
        _LIVE_NEWS_DOCS[d.id] = d
    return {"ticker": tk, "refreshed": True, "added": int(written), "sources": sources_used, "errors": errors}


def get_live_catalysts(ticker: str, as_of=None, refresh: bool = True, limit: int = 12) -> dict:
    """Point-in-time catalyst stream, sentiment impulse, and news buzz for `ticker`."""
    tk = ticker.upper().strip()
    t = as_of_timestamp(as_of)
    now_utc = pd.Timestamp(datetime.now(timezone.utc).replace(tzinfo=None))
    is_live = (now_utc - t).total_seconds() < 36 * 3600

    refresh_info = {"refreshed": False, "added": 0}
    if refresh and is_live:
        try:
            refresh_info = refresh_ticker_news(tk, ttl_minutes=15.0)
        except Exception as exc:
            log.warning("refresh_ticker_news error for %s: %s", tk, exc)
            refresh_info = {"refreshed": False, "added": 0, "error": str(exc)}

    docs = _query_news_docs(tk, t, t - pd.Timedelta(days=30))
    docs = sorted(docs, key=lambda d: d.meta.get("published") or "", reverse=True)

    items = []
    tones_7d, tones_30d = [], []
    cat_counts_7d: dict[tuple[str, str], int] = {}
    cat_counts_30d: dict[tuple[str, str], int] = {}
    count_24h = 0
    count_7d = 0

    for d in docs:
        pub = pd.Timestamp(d.meta["published"])
        if pub > t:
            continue
        age_days = (t - pub).total_seconds() / 86400.0
        body = d.content.split("\n", 1)[-1]
        tone = score_headline_sentiment(body)
        cats = classify_catalysts(body)
        tones_30d.append(tone)
        if age_days <= 7.0:
            tones_7d.append(tone)
            count_7d += 1
        if age_days <= 1.0:
            count_24h += 1
        for c in cats:
            if c["code"] != "general":
                key = (c["code"], c["label"])
                cat_counts_30d[key] = cat_counts_30d.get(key, 0) + 1
                if age_days <= 7.0:
                    cat_counts_7d[key] = cat_counts_7d.get(key, 0) + 1
        if len(items) < limit:
            items.append({
                "chunk_id": d.id,
                "published": d.meta["published"],
                "date": d.meta["published"][:10],
                "headline": d.meta.get("heading") or body[:120],
                "summary": body,
                "url": d.meta.get("url"),
                "source": d.meta.get("source"),
                "sentiment": tone,
                "stance": "positive" if tone > 0.12 else "negative" if tone < -0.12 else "neutral",
                "catalysts": cats,
            })

    mean_7d = float(sum(tones_7d) / len(tones_7d)) if tones_7d else 0.0
    mean_30d = float(sum(tones_30d) / len(tones_30d)) if tones_30d else 0.0
    if count_7d > 0:
        window_days = 7
        effective_sentiment = round(mean_7d, 3)
        effective_window_label = "7d"
    elif tones_30d:
        window_days = 30
        effective_sentiment = round(mean_30d, 3)
        effective_window_label = "30d fallback"
    else:
        window_days = 0
        effective_sentiment = 0.0
        effective_window_label = "no recent news"

    impulse = round(mean_7d - mean_30d, 3) if count_7d > 0 else 0.0
    avg_weekly = len(tones_30d) / (30.0 / 7.0) if tones_30d else 0.0
    avg_daily = len(tones_30d) / 30.0 if tones_30d else 0.0
    buzz_ratio = round(count_7d / max(avg_weekly, 1.0), 2) if tones_30d else 0.0

    has_major_event = any(
        c["code"] in ("regulatory_legal", "ma_restructuring", "earnings_guidance")
        for it in items[:3]
        for c in it["catalysts"]
    )
    alert_level = "normal"
    if count_7d > 0 and (
        (buzz_ratio >= 2.0 and count_7d >= 6)
        or count_24h >= max(8, 2.5 * avg_daily)
        or (count_7d >= 3 and (abs(mean_7d) >= 0.15 or abs(impulse) >= 0.15))
    ):
        alert_level = "elevated"
    if count_7d >= 3 and (
        (has_major_event and (abs(mean_7d) >= 0.18 or abs(impulse) >= 0.18))
        or abs(mean_7d) >= 0.30
    ):
        alert_level = "high"

    active_cats = cat_counts_7d if cat_counts_7d else cat_counts_30d
    top_cat_pairs = sorted(active_cats.items(), key=lambda kv: kv[1], reverse=True)[:3]
    top_themes = [label for (_code, label), _cnt in top_cat_pairs]
    top_codes = [code for (code, _label), _cnt in top_cat_pairs]

    return {
        "ticker": tk,
        "as_of": t.isoformat(),
        "is_live": is_live,
        "refresh": refresh_info,
        "news_count_7d": count_7d,
        "window_days": window_days,
        "effective_window_label": effective_window_label,
        "effective_sentiment": effective_sentiment,
        "counts": {"last_24h": count_24h, "last_7d": count_7d, "last_30d": len(tones_30d)},
        "sentiment_7d": round(mean_7d, 3),
        "sentiment_30d": round(mean_30d, 3),
        "sentiment_impulse": impulse,
        "buzz_ratio": buzz_ratio,
        "alert_level": alert_level,
        "dominant_catalysts": top_themes,
        "dominant_catalyst_codes": top_codes,
        "items": items,
    }


def batch_refresh_catalysts(
    tickers: list[str],
    as_of=None,
    refresh: bool = True,
    limit: int = 5,
    max_workers: int = 4,
) -> dict[str, dict]:
    """Fetch live catalysts for a batch of tickers concurrently (polite concurrency for AI Fund rebalancing)."""
    unique = list(dict.fromkeys(tk.upper().strip() for tk in tickers if tk))
    if not unique:
        return {}
    if not refresh or len(unique) <= 2:
        return {tk: get_live_catalysts(tk, as_of=as_of, refresh=refresh, limit=limit) for tk in unique}

    results: dict[str, dict] = {}
    workers = max(1, min(int(max_workers), len(unique)))
    with ThreadPoolExecutor(max_workers=workers, thread_name_prefix="live_news") as pool:
        futs = {pool.submit(get_live_catalysts, tk, as_of, True, limit): tk for tk in unique}
        for fut in as_completed(futs):
            tk = futs[fut]
            try:
                results[tk] = fut.result()
            except Exception as exc:
                log.warning("batch_refresh_catalysts failed for %s: %s", tk, exc)
                results[tk] = get_live_catalysts(tk, as_of=as_of, refresh=False, limit=limit)
    return results


def refresh_context_news(ticker: str | None = None, ttl_minutes: float = 30.0, force: bool = False) -> dict:
    """On-demand refresh of MACRO and (optionally) the GICS SECTOR_<sector> news channel for `ticker`."""
    sec_name = ticker_sector_name(ticker) if ticker else None
    sec_tag = ticker_sector_tag(ticker) if ticker else None
    keys = [MACRO_TICKER] + ([sec_tag] if sec_tag else [])
    now = time.time()
    todo = []
    with _REFRESH_LOCK:
        for k in keys:
            last = _LAST_REFRESH.get(k, 0.0)
            if force or (now - last) >= ttl_minutes * 60.0:
                _LAST_REFRESH[k] = now
                todo.append(k)
    if not todo:
        return {"refreshed": False, "added": 0, "channels": keys}

    frames = []
    if MACRO_TICKER in todo:
        try:
            df = fetch_macro_news(limit=25)
            if not df.empty:
                frames.append(df)
        except Exception as exc:
            log.warning("live MACRO refresh failed: %s", exc)
    if sec_tag and sec_tag in todo and sec_name:
        try:
            df = fetch_sector_news(sectors=[sec_name], per_sector=12)
            if not df.empty:
                frames.append(df)
        except Exception as exc:
            log.warning("live SECTOR refresh failed for %s: %s", sec_name, exc)

    if not frames:
        return {"refreshed": True, "added": 0, "channels": todo}
    chunks = to_chunks(pd.concat(frames, ignore_index=True))
    if chunks.empty:
        return {"refreshed": True, "added": 0, "channels": todo}

    save_context_news(chunks)
    clear_snapshot_cache()
    if store_initialized() or atlas_reachable():
        emb = pd.DataFrame({
            "chunk_id": chunks.chunk_id,
            "embedding": list(embed_texts(chunks.content.tolist())),
        })
        docs = to_documents(chunks, emb)
        written = write(docs, get_store())
    else:
        docs = to_documents(chunks, pd.DataFrame())
        written = len(docs)
    for d in docs:
        _LIVE_NEWS_DOCS[d.id] = d
    return {"refreshed": True, "added": int(written), "channels": todo}


def get_context_news(
    ticker: str,
    as_of=None,
    refresh: bool = False,
    window_days: int = 14,
    limit_macro: int = 3,
    limit_sector: int = 3,
) -> dict:
    """Point-in-time MACRO and GICS SECTOR news headlines for `ticker` (strictly available_from <= as_of)."""
    tk = ticker.upper().strip()
    t = as_of_timestamp(as_of)
    now_utc = pd.Timestamp(datetime.now(timezone.utc).replace(tzinfo=None))
    is_live = (now_utc - t).total_seconds() < 36 * 3600
    if refresh and is_live:
        try:
            refresh_context_news(tk, ttl_minutes=30.0)
        except Exception as exc:
            log.warning("context news refresh error for %s: %s", tk, exc)

    since = t - pd.Timedelta(days=window_days)
    sec_name = ticker_sector_name(tk)
    sec_tag = ticker_sector_tag(tk)

    def _collect(tag: str, limit: int) -> list[dict]:
        docs = _query_news_docs(tag, t, since)
        docs = sorted(docs, key=lambda d: d.meta.get("published") or "", reverse=True)
        out = []
        for d in docs:
            pub = pd.Timestamp(d.meta["available_from"])
            if pub > t:
                continue
            body = d.content.split("\n", 1)[-1]
            tone = score_headline_sentiment(body)
            out.append({
                "chunk_id": d.id,
                "ticker": tag,
                "doc_type": "news",
                "form": "news",
                "section": d.meta.get("section") or ("Macro News" if tag == MACRO_TICKER else "Sector News"),
                "date": str(d.meta["published"])[:10],
                "available_from": d.meta["available_from"],
                "heading": d.meta.get("heading") or body[:120],
                "url": d.meta.get("url"),
                "source": d.meta.get("source"),
                "sentiment": tone,
                "catalysts": classify_catalysts(body),
                "content": d.content,
            })
            if len(out) >= limit:
                break
        return out

    return {
        "ticker": tk,
        "as_of": t.isoformat(),
        "sector_name": sec_name,
        "sector_tag": sec_tag,
        "macro_news": _collect(MACRO_TICKER, limit_macro),
        "sector_news": _collect(sec_tag, limit_sector) if sec_tag else [],
    }
