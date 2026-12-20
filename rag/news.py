"""Company, macro and GICS-sector news for RAG: headline + summary + link only (never full article text).

Channels:
* Individual tickers (99 S&P 500 leaders): Finnhub company news when FINNHUB_API_KEY is set, else yfinance;
* MACRO (`ticker = "MACRO"`): Federal Reserve / FOMC rates, CPI inflation, tariffs, trade & regulatory macro news
  via Finnhub `general_news` (prioritized when key set) with Google News RSS fallback/supplement;
* SECTOR (`ticker = "SECTOR_<GICS>"`): sector policy and industry cycle news for each of the 11 GICS sectors in
  `data/raw/universe.csv` via Google News RSS.

Every item becomes one chunk, de-duplicated by (ticker, URL) and (ticker, headline), stamped with UTC
`available_from = published` and `expire_at = published + NEWS_TTL_DAYS`. Compatible with both MongoDB Atlas
(TTL index) and local Parquet storage (`CONTEXT_NEWS_FILE` / `NEWS_SNAPSHOT`).

Usage:
    python -m rag.news snapshot      # fetch company news into frozen data/processed/rag/news_snapshot.parquet
    python -m rag.news context       # fetch MACRO + 11 SECTOR_* news into context_news.parquet (and store if set)
    python -m rag.news update        # daily job: fetch recent company + MACRO + SECTOR news and write to store
"""
from __future__ import annotations

from datetime import datetime, timedelta, timezone
from email.utils import parsedate_to_datetime
from functools import lru_cache
import hashlib
import re
import sys
import threading
import time
import xml.etree.ElementTree as ET

import pandas as pd
import requests

from rag.config import CONTEXT_NEWS_FILE, FINNHUB_API_KEY, LIVE_NEWS_FILE, NEWS_BACKFILL_DAYS, NEWS_SNAPSHOT, NEWS_TTL_DAYS, RAW

_SUFFIX = re.compile(r"\b(inc|corp|corporation|company|co|plc|ltd|holdings|group|the|class [a-c])\b\.?|[(),.]", re.I)
_GENERIC = {"general", "american", "united", "bank", "first", "international", "union", "southern", "the"}

MACRO_TICKER = "MACRO"
_MACRO_RE = re.compile(
    r"\b(fed|federal reserve|fomc|powell|interest rate|rate cut|rate hike|cpi|pce|inflation|payroll|jobs report|"
    r"gdp|recession|treasury|yield|tariff|tariffs|trade war|export control|sanction|antitrust|sec|doj|ftc|"
    r"geopolitic|opec|oil shock|shutdown|debt ceiling|stimulus|china trade)\b",
    re.I,
)
MACRO_RSS_QUERIES = [
    "Federal Reserve interest rates FOMC CPI inflation economy",
    "US tariffs trade policy export controls geopolitics stock market",
    "US Treasury yields recession regulation antitrust SEC DOJ",
]
SECTOR_RSS_QUERIES = {
    "Communication Services": "US streaming digital advertising telecom 5G antitrust regulation",
    "Consumer Discretionary": "US consumer spending retail sales EV auto demand travel hospitality",
    "Consumer Staples": "US grocery retail consumer packaged goods beverage inflation pricing",
    "Energy": "OPEC crude oil prices US refining margins LNG energy policy",
    "Financials": "US big banks net interest income credit card spending investment banking Fed",
    "Health Care": "FDA drug approval Medicare drug pricing GLP-1 pharma health insurance",
    "Industrials": "US aerospace defense backlog manufacturing PMI infrastructure freight rail",
    "Information Technology": "AI chips semiconductor export controls cloud capex enterprise software",
    "Materials": "copper gold steel industrial gases chemical demand mining prices",
    "Real Estate": "US commercial real estate data center REITs industrial logistics mortgage rates",
    "Utilities": "US electric utilities AI data center power demand grid regulation renewable energy",
}


def sector_ticker(sector: str) -> str:
    """Canonical RAG tag for a GICS sector, e.g. 'Information Technology' -> 'SECTOR_INFORMATION_TECHNOLOGY'."""
    slug = re.sub(r"[^A-Z0-9]+", "_", str(sector or "").upper()).strip("_")
    return f"SECTOR_{slug}" if slug else "SECTOR_UNKNOWN"


def is_context_ticker(ticker: str | None) -> bool:
    t = str(ticker or "").upper()
    return t == MACRO_TICKER or t.startswith("SECTOR_")


@lru_cache(maxsize=1)
def _universe_full() -> pd.DataFrame:
    u = pd.read_csv(RAW / "universe.csv")
    return u[~u.is_benchmark].reset_index(drop=True)


def universe() -> pd.DataFrame:
    return _universe_full()[["ticker", "name"]].copy()


def company_names() -> dict[str, str]:
    """Names of every stock the page shows: the 99 and the other members of the S&P 500."""
    from pit_data import current_members
    more = current_members.members()
    return {**dict(zip(more.ticker, more.name)), **dict(zip(_universe_full().ticker, _universe_full().name))}


def all_sectors() -> list[str]:
    return sorted(_universe_full()["sector"].dropna().unique().tolist())


def ticker_sector_name(ticker: str | None) -> str | None:
    if not ticker:
        return None
    u = _universe_full()
    m = u.loc[u.ticker == ticker.upper(), "sector"]
    return str(m.iloc[0]) if len(m) else None


def ticker_sector_tag(ticker: str | None) -> str | None:
    sec = ticker_sector_name(ticker)
    return sector_ticker(sec) if sec else None


def name_key(name: str) -> str:
    """Short company name used to test relevance, e.g. 'Alphabet', 'Walt Disney', 'General Electric'."""
    words = [w for w in _SUFFIX.sub(" ", name).split() if w]
    if not words:
        return name
    return " ".join(words[:2]) if words[0].lower() in _GENERIC and len(words) > 1 else words[0]


def is_relevant(ticker: str, name: str, text: str) -> bool:
    """The headline or summary must mention the ticker or company name (context tags MACRO/SECTOR_* pass)."""
    if is_context_ticker(ticker):
        return bool((text or "").strip())
    pattern = rf"(\b{re.escape(ticker.split('-')[0])}\b|{re.escape(name_key(name))})"
    return re.search(pattern, text, re.I if len(name_key(name)) > 3 else 0) is not None


def fetch_google_rss(query: str, ticker: str, limit: int = 20, window: str = "7d") -> pd.DataFrame:
    """Fetch keyless headlines from Google News RSS for a query and tag them under `ticker`."""
    q = requests.utils.quote(query)
    url = f"https://news.google.com/rss/search?q={q}+when:{window}&hl=en-US&gl=US&ceid=US:en"
    r = requests.get(url, timeout=8, headers={"User-Agent": "Mozilla/5.0"})
    r.raise_for_status()
    root = ET.fromstring(r.content)
    rows = []
    for item in root.findall("./channel/item")[:limit]:
        title = (item.findtext("title") or "").strip()
        link = (item.findtext("link") or "").strip()
        pub = item.findtext("pubDate")
        source_el = item.find("source")
        provider = source_el.text.strip() if source_el is not None and source_el.text else "Google News"
        if not title or not link or not pub:
            continue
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


def fetch_macro_news(limit: int = 40) -> pd.DataFrame:
    """Fetch MACRO (Fed, CPI, tariffs, regulatory, geopolitical) news: Finnhub general_news first, RSS fallback."""
    frames = []
    if FINNHUB_API_KEY:
        try:
            import finnhub
            client = finnhub.Client(api_key=FINNHUB_API_KEY)
            items = client.general_news("general", min_id=0) or []
            rows = []
            for it in items:
                head = (it.get("headline") or "").strip()
                summ = (it.get("summary") or "").strip()
                if not it.get("url") or not head or not it.get("datetime"):
                    continue
                if not _MACRO_RE.search(f"{head} {summ}"):
                    continue
                rows.append({
                    "ticker": MACRO_TICKER,
                    "headline": head,
                    "summary": summ,
                    "published": pd.Timestamp(it["datetime"], unit="s"),
                    "url": it["url"],
                    "provider": it.get("source", "Finnhub"),
                    "source": "FinnhubGeneral",
                })
                if len(rows) >= limit:
                    break
            if rows:
                frames.append(pd.DataFrame(rows))
        except Exception as exc:
            print(f"  Finnhub general_news failed ({exc}); falling back to Google News RSS")

    if not frames or sum(len(f) for f in frames) < 10:
        per_q = max(8, limit // len(MACRO_RSS_QUERIES))
        for q in MACRO_RSS_QUERIES:
            try:
                df = fetch_google_rss(q, MACRO_TICKER, limit=per_q, window="7d")
                if not df.empty:
                    frames.append(df)
            except Exception:
                continue
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def fetch_sector_news(sectors: list[str] | None = None, per_sector: int = 12) -> pd.DataFrame:
    """Fetch GICS sector policy and industry cycle news via Google News RSS (`SECTOR_<GICS>`)."""
    targets = sectors or all_sectors()
    frames = []
    for sec in targets:
        tag = sector_ticker(sec)
        q = SECTOR_RSS_QUERIES.get(sec, f"US {sec} industry policy earnings outlook")
        for attempt in range(2):
            try:
                df = fetch_google_rss(q, tag, limit=per_sector, window="7d")
                if not df.empty:
                    frames.append(df)
                break
            except Exception as exc:
                if attempt == 0 and "429" in str(exc):
                    time.sleep(2.5)
                    continue
                print(f"  Sector RSS failed for {sec}: {exc}")
        time.sleep(0.8)
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def fetch_yahoo_rss(ticker: str, limit: int = 25) -> pd.DataFrame:
    """Fetch keyless company headlines from Yahoo Finance RSS for `ticker`."""
    sym = ticker.upper().strip()
    url = f"https://feeds.finance.yahoo.com/rss/2.0/headline?s={requests.utils.quote(sym)}&region=US&lang=en-US"
    r = requests.get(url, timeout=8, headers={"User-Agent": "Mozilla/5.0"})
    r.raise_for_status()
    root = ET.fromstring(r.content)
    rows = []
    for item in root.findall("./channel/item")[:limit]:
        title = (item.findtext("title") or "").strip()
        link = (item.findtext("link") or "").strip()
        pub = item.findtext("pubDate")
        desc = (item.findtext("description") or "").strip()
        if not title or not link or not pub:
            continue
        try:
            dt = pd.Timestamp(parsedate_to_datetime(pub)).tz_convert("UTC").tz_localize(None)
        except Exception:
            continue
        rows.append({
            "ticker": sym,
            "headline": title,
            "summary": desc,
            "published": dt,
            "url": link,
            "provider": "Yahoo Finance",
            "source": "YahooFinanceRSS",
        })
    return pd.DataFrame(rows)


def fetch_yfinance(tickers: list[str], count: int = 50) -> pd.DataFrame:
    import yfinance as yf
    rows = []
    for t in tickers:
        try:
            items = yf.Ticker(t).get_news(count=count, tab="news") or []
        except Exception as e:
            print(f"  yfinance news failed for {t}: {e}")
            continue
        for it in items:
            c = it.get("content", it) if isinstance(it, dict) else {}
            if not isinstance(c, dict):
                continue
            url = (
                (c.get("canonicalUrl") or {}).get("url")
                or (c.get("clickThroughUrl") or {}).get("url")
                or c.get("link")
                or it.get("link")
            )
            title = (c.get("title") or it.get("title") or "").strip()
            pub_raw = c.get("pubDate") or c.get("displayTime") or it.get("providerPublishTime")
            if not url or not title or pub_raw is None:
                continue
            try:
                if isinstance(pub_raw, (int, float)):
                    dt = pd.Timestamp(pub_raw, unit="s")
                else:
                    ts = pd.Timestamp(pub_raw)
                    dt = ts.tz_convert("UTC").tz_localize(None) if ts.tzinfo else ts
            except Exception:
                continue
            prov = (c.get("provider") or {}).get("displayName", "") if isinstance(c.get("provider"), dict) else str(c.get("publisher") or "")
            rows.append({
                "ticker": t,
                "headline": title,
                "summary": c.get("summary") or c.get("description") or "",
                "published": dt,
                "url": url,
                "provider": prov or "Yahoo Finance",
                "source": "yfinance",
            })
        time.sleep(0.2)
    return pd.DataFrame(rows)


FINNHUB_PAGE = 240


def _finnhub_window(client, symbol: str, start: datetime, end: datetime) -> list[dict]:
    for attempt in range(3):
        try:
            items = client.company_news(symbol, _from=f"{start:%Y-%m-%d}", to=f"{end:%Y-%m-%d}")
            break
        except Exception as e:
            print(f"  Finnhub failed for {symbol} ({e}); retrying in 30s")
            time.sleep(30)
    else:
        return []
    time.sleep(1.1)
    if len(items) < FINNHUB_PAGE or end.date() <= start.date():
        return items
    mid = start + (end - start) / 2
    return (_finnhub_window(client, symbol, start, mid)
            + _finnhub_window(client, symbol, mid + timedelta(days=1), end))


def fetch_finnhub(tickers: list[str], start: datetime, end: datetime) -> pd.DataFrame:
    import finnhub
    client = finnhub.Client(api_key=FINNHUB_API_KEY)
    rows = []
    for i, t in enumerate(tickers):
        items = _finnhub_window(client, t.replace("-", "."), start, end)
        for it in items:
            if not it.get("url") or not it.get("headline"):
                continue
            rows.append({"ticker": t, "headline": it["headline"], "summary": it.get("summary") or "",
                         "published": pd.Timestamp(it["datetime"], unit="s"), "url": it["url"],
                         "provider": it.get("source", ""), "source": "Finnhub"})
        if (i + 1) % 10 == 0:
            print(f"  Finnhub: {i + 1}/{len(tickers)} tickers, {len(rows):,} items", flush=True)
    return pd.DataFrame(rows)


def fetch_news(days: int) -> pd.DataFrame:
    tickers = universe().ticker.tolist()
    end = datetime.now(timezone.utc).replace(tzinfo=None)
    if FINNHUB_API_KEY:
        return fetch_finnhub(tickers, end - timedelta(days=days), end)
    print("FINNHUB_API_KEY is not set; using yfinance (latest items only)")
    return fetch_yfinance(tickers)


def to_chunks(news: pd.DataFrame) -> pd.DataFrame:
    """One chunk per relevant (ticker, URL), supporting company tickers, MACRO, and SECTOR_<GICS>."""
    if news.empty:
        return pd.DataFrame()
    names = company_names()
    news = news.drop_duplicates(["ticker", "url"]).copy()
    news = news[~news.assign(h=news.headline.str.lower().str.strip()).duplicated(["ticker", "h"])]
    keep = [is_relevant(r.ticker, names.get(r.ticker, r.ticker), f"{r.headline} {r.summary}")
            for r in news.itertuples()]
    news = news[keep]
    rows = []
    for r in news.itertuples():
        summary = re.sub(r"\s+", " ", str(r.summary or "")).strip()
        if r.ticker == MACRO_TICKER:
            section = "Macro News"
        elif str(r.ticker).startswith("SECTOR_"):
            section = "Sector News"
        else:
            section = "News"
        prefix = f"[{r.ticker} | {section.lower()} | published {r.published:%Y-%m-%d} | {r.provider or r.source}]"
        rows.append({
            "chunk_id": hashlib.sha1(f"{r.ticker}|{r.url}".encode()).hexdigest(),
            "ticker": r.ticker, "doc_type": "news", "form": "news", "section": section, "heading": r.headline,
            "published": r.published, "available_from": r.published, "source": r.source, "url": r.url,
            "section_found": True, "expire_at": r.published + pd.Timedelta(days=NEWS_TTL_DAYS),
            "content": f"{prefix}\n{r.headline.strip()}. {summary}".strip(),
        })
    return pd.DataFrame(rows)


def save_context_news(chunks: pd.DataFrame) -> pd.DataFrame:
    """Merge MACRO and SECTOR_* news chunks into local Parquet (`CONTEXT_NEWS_FILE`) with TTL pruning."""
    return _merge_parquet_chunks(chunks, CONTEXT_NEWS_FILE)


def save_live_news(chunks: pd.DataFrame) -> pd.DataFrame:
    """Merge freshly fetched company news chunks into local Parquet (`LIVE_NEWS_FILE`) with TTL pruning."""
    return _merge_parquet_chunks(chunks, LIVE_NEWS_FILE)


_PARQUET_LOCK = threading.Lock()


def _merge_parquet_chunks(chunks: pd.DataFrame, target_path) -> pd.DataFrame:
    if chunks.empty:
        return pd.read_parquet(target_path) if target_path.exists() else pd.DataFrame()
    now_utc = pd.Timestamp(datetime.now(timezone.utc).replace(tzinfo=None))
    with _PARQUET_LOCK:
        if target_path.exists():
            old = pd.read_parquet(target_path)
            if "expire_at" in old.columns:
                old = old[pd.to_datetime(old["expire_at"]) >= now_utc]
            seen = set(zip(old.ticker, old.heading.str.lower().str.strip()))
            seen_ids = set(old.chunk_id)
            new = chunks[[(t, h.lower().strip()) not in seen and c not in seen_ids
                          for t, h, c in zip(chunks.ticker, chunks.heading, chunks.chunk_id)]]
            combined = pd.concat([old, new], ignore_index=True)
        else:
            combined = chunks.copy()
        target_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = target_path.with_suffix(f".{threading.get_ident()}.tmp")
        try:
            combined.to_parquet(tmp, index=False)
            tmp.replace(target_path)
        except OSError:
            try:
                tmp.unlink(missing_ok=True)
            except OSError:
                pass
            try:
                combined.to_parquet(target_path, index=False)
            except OSError:
                pass
        return combined


def build_snapshot() -> pd.DataFrame:
    """Fetch company news and freeze it, keeping existing snapshot chunk_ids unchanged for evaluation."""
    chunks = to_chunks(fetch_news(NEWS_BACKFILL_DAYS))
    if NEWS_SNAPSHOT.exists():
        old = pd.read_parquet(NEWS_SNAPSHOT)
        seen = set(zip(old.ticker, old.heading.str.lower().str.strip()))
        new = chunks[[(t, h.lower().strip()) not in seen and c not in set(old.chunk_id)
                      for t, h, c in zip(chunks.ticker, chunks.heading, chunks.chunk_id)]]
        print(f"snapshot had {len(old):,} chunks; adding {len(new):,} new ones")
        chunks = pd.concat([old, new], ignore_index=True)
    NEWS_SNAPSHOT.parent.mkdir(parents=True, exist_ok=True)
    chunks.to_parquet(NEWS_SNAPSHOT, index=False)
    print(f"saved {len(chunks):,} news chunks for {chunks.ticker.nunique()} tickers "
          f"({chunks.published.min():%Y-%m-%d} to {chunks.published.max():%Y-%m-%d}) -> {NEWS_SNAPSHOT}")
    return chunks


def update_context_news(sectors: list[str] | None = None, store=None, write_store: bool = True) -> int:
    """Fetch MACRO and GICS SECTOR_* news, persist locally to Parquet, and optionally write to DocumentStore."""
    frames = [f for f in (fetch_macro_news(), fetch_sector_news(sectors=sectors)) if not f.empty]
    if not frames:
        return 0
    chunks = to_chunks(pd.concat(frames, ignore_index=True))
    if chunks.empty:
        return 0
    save_context_news(chunks)
    if not write_store:
        return len(chunks)
    from rag.store import atlas_reachable, embed_texts, store_initialized, to_documents, write
    if store is not None or atlas_reachable() or store_initialized():
        emb = pd.DataFrame({"chunk_id": chunks.chunk_id, "embedding": list(embed_texts(chunks.content.tolist()))})
        return write(to_documents(chunks, emb), store)
    return len(chunks)


def update(days: int = 3, store=None, include_context: bool = True) -> int:
    """Daily job: fetch recent company news plus MACRO and 11 SECTOR_* channels and write to the store."""
    from rag.store import embed_texts, to_documents, write
    frames = [fetch_news(days)]
    if include_context:
        for fn in (fetch_macro_news, fetch_sector_news):
            try:
                df = fn()
                if not df.empty:
                    frames.append(df)
            except Exception as exc:
                print(f"  context news fetch skipped ({exc})")
    valid_frames = [f for f in frames if not f.empty]
    if not valid_frames:
        return 0
    chunks = to_chunks(pd.concat(valid_frames, ignore_index=True))
    if chunks.empty:
        return 0
    ctx_chunks = chunks[chunks.ticker.map(is_context_ticker)]
    if not ctx_chunks.empty:
        save_context_news(ctx_chunks)
    co_chunks = chunks[~chunks.ticker.map(is_context_ticker)]
    if not co_chunks.empty:
        save_live_news(co_chunks)
    from rag.store import atlas_reachable, store_initialized
    if store is not None or atlas_reachable() or store_initialized():
        emb = pd.DataFrame({"chunk_id": chunks.chunk_id, "embedding": list(embed_texts(chunks.content.tolist()))})
        return write(to_documents(chunks, emb), store)
    return len(chunks)


def main():
    cmd = sys.argv[1] if len(sys.argv) > 1 else "snapshot"
    if cmd == "snapshot":
        build_snapshot()
    elif cmd == "context":
        n = update_context_news(write_store=True)
        print(f"updated {n:,} MACRO + SECTOR context news chunks -> {CONTEXT_NEWS_FILE}")
    else:
        print(f"wrote {update():,} news documents")


if __name__ == "__main__":
    main()
