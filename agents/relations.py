"""Lightweight supply-chain, partner, customer & competitor context builder for online multi-agent analysis.

Loads `data/processed/company_relations.json` (gracefully degrading to [] when absent) and builds a strictly
Point-in-Time (`available_from <= as_of`, `date <= as_of`) external context package combining:
  1. Recent MACRO & GICS SECTOR policy/industry news (last 7-14 days);
  2. Related companies' 5-trading-day price moves (flagging |ret_5d| >= 4% as notable spillover moves)
     and their recent 7-day news headlines strictly available by `as_of`.
"""
from __future__ import annotations

from functools import lru_cache
import json
from pathlib import Path

import pandas as pd

from rag.config import RAW, RELATIONS_FILE
from rag.live_news import _query_news_docs, get_context_news, score_headline_sentiment
from rag.retrieve import as_of_timestamp

NOTABLE_MOVE_5D = 0.04   # >= 4% 5-day move in a key supplier/customer/peer is flagged


@lru_cache(maxsize=1)
def _load_relations_map() -> dict[str, list[dict]]:
    if not RELATIONS_FILE.exists():
        return {}
    try:
        data = json.loads(RELATIONS_FILE.read_text(encoding="utf-8"))
        return data.get("relations") or {}
    except Exception:
        return {}


def get_related_companies(ticker: str) -> list[dict]:
    """Return up to 5 related companies for `ticker` (empty list if relations file is missing)."""
    return list(_load_relations_map().get(str(ticker or "").upper().strip(), []))


@lru_cache(maxsize=1)
def _snapshot_closes() -> dict[str, pd.Series]:
    p = RAW / "prices_tiingo.parquet"
    if not p.exists():
        return {}
    df = pd.read_parquet(p, columns=["ticker", "date", "adjClose"])
    df["date"] = pd.to_datetime(df["date"]).dt.tz_localize(None).dt.normalize()
    df = df.sort_values(["ticker", "date"])
    return {tk: g.set_index("date")["adjClose"] for tk, g in df.groupby("ticker", sort=False)}


def _pit_ret_5d(ticker: str, as_of: pd.Timestamp, live_prices: pd.DataFrame | None = None) -> tuple[float | None, str | None]:
    """Point-in-time trailing 5-trading-day return for `ticker` from the closes known at `as_of`.

    The bar of as_of's own day counts only from that day's close on (20:00 UTC, the convention of
    rag.retrieve.as_of_timestamp): an intraday as_of must not see the close of the session still trading."""
    day = as_of.normalize()
    if as_of < day + pd.Timedelta(hours=20):
        day -= pd.Timedelta(days=1)
    parts = []
    snap = _snapshot_closes().get(ticker)
    if snap is not None and not snap.empty:
        parts.append(snap)
    if live_prices is not None and not live_prices.empty and "ticker" in live_prices.columns:
        sub = live_prices[live_prices["ticker"] == ticker]
        if not sub.empty:
            s = sub.assign(date=pd.to_datetime(sub["date"]).dt.tz_localize(None).dt.normalize())
            parts.append(s.set_index("date")["adjClose"])
    if not parts:
        return None, None
    ser = pd.concat(parts)
    ser = ser[~ser.index.duplicated(keep="last")].sort_index()
    ser = ser[ser.index <= day].dropna()
    if len(ser) < 6:
        return None, None
    ret = float(ser.iloc[-1] / ser.iloc[-6] - 1.0)
    return round(ret, 4), f"{ser.index[-1]:%Y-%m-%d}"


def build_external_context(
    ticker: str,
    as_of=None,
    live_prices: pd.DataFrame | None = None,
    refresh_context: bool = False,
    news_days: int = 7,
    max_peer_news_per_co: int = 2,
) -> dict:
    """Build strictly point-in-time Macro/Sector news + Related-Company spillover context for `ticker`."""
    tk = str(ticker or "").upper().strip()
    t = as_of_timestamp(as_of)
    since = t - pd.Timedelta(days=news_days)

    # 1. MACRO & SECTOR policy/cycle news (PIT)
    ctx_news = get_context_news(tk, as_of=t, refresh=refresh_context, window_days=max(news_days, 14),
                                limit_macro=3, limit_sector=3)

    # 2. Related companies (supplier / customer / partner / competitor) 5d return & 7d news (PIT)
    rels = get_related_companies(tk)
    related_items = []
    peer_passages = []

    for r in rels:
        rtk = str(r["ticker"]).upper()
        ret5, px_date = _pit_ret_5d(rtk, t, live_prices=live_prices) if r.get("in_universe", True) else (None, None)
        notable = bool(ret5 is not None and abs(ret5) >= NOTABLE_MOVE_5D)

        if refresh_context and r.get("in_universe", True):
            # live run: the stored company news can be days old (the daily news ingest needs MongoDB), so fetch
            # the related company's latest headlines first; a failing feed only leaves its news empty
            try:
                from rag.live_news import refresh_ticker_news
                refresh_ticker_news(rtk, ttl_minutes=60.0)
            except Exception:
                pass
        docs = _query_news_docs(rtk, t, since) if r.get("in_universe", True) else []
        docs = sorted(docs, key=lambda d: d.meta.get("published") or "", reverse=True)
        news_items = []
        for d in docs:
            av = pd.Timestamp(d.meta["available_from"])
            if av > t:
                continue
            body = d.content.split("\n", 1)[-1]
            item = {
                "chunk_id": d.id,
                "ticker": rtk,
                "relation": r["relation"],
                "date": str(d.meta["published"])[:10],
                "available_from": d.meta["available_from"],
                "heading": d.meta.get("heading") or body[:120],
                "url": d.meta.get("url"),
                "source": d.meta.get("source"),
                "sentiment": score_headline_sentiment(body),
                "content": d.content,
            }
            news_items.append(item)
            if len(news_items) >= max_peer_news_per_co:
                break

        related_items.append({
            "ticker": rtk,
            "name": r.get("name", rtk),
            "relation": r["relation"],
            "in_universe": bool(r.get("in_universe", True)),
            "note": r.get("note", ""),
            "ret_5d": ret5,
            "price_date": px_date,
            "notable_move": notable,
            "recent_news": news_items,
        })

        # Promote the freshest headline of each related company into citable external passages
        if news_items:
            top = news_items[0]
            mv_str = f" (5d return {100 * ret5:+.1f}%)" if ret5 is not None else ""
            peer_passages.append({
                "chunk_id": top["chunk_id"],
                "doc_type": "news",
                "ticker": rtk,
                "evidence_scope": "supply_chain",
                "relation": r["relation"],
                "form": f"Peer/Chain ({r['relation']})",
                "date": top["date"],
                "available_from": top["available_from"],
                "section": f"Related {r['relation'].title()} News",
                "heading": f"{rtk} [{r['relation']}]{mv_str}: {top['heading']}",
                "url": top["url"],
                "source": top["source"],
                "score": 0.55 if notable else 0.45,
                "content": top["content"],
            })

    # Collect citable external passages (capped: <=2 macro, <=2 sector, <=3 related companies)
    macro_passages = [
        {**m, "evidence_scope": "macro", "form": "Macro News", "score": 0.50}
        for m in ctx_news.get("macro_news", [])[:2]
    ]
    sector_passages = [
        {**s, "evidence_scope": "sector", "form": "Sector News", "score": 0.55}
        for s in ctx_news.get("sector_news", [])[:2]
    ]
    # Sort peer passages so notable movers come first
    notable_set = {x["ticker"] for x in related_items if x["notable_move"]}
    peer_passages.sort(key=lambda p: (p["ticker"] in notable_set, p["date"]), reverse=True)

    return {
        "ticker": tk,
        "as_of": t.isoformat(),
        "sector_name": ctx_news.get("sector_name"),
        "sector_tag": ctx_news.get("sector_tag"),
        "macro_news": ctx_news.get("macro_news", []),
        "sector_news": ctx_news.get("sector_news", []),
        "related_companies": related_items,
        "external_passages": sector_passages + macro_passages + peer_passages[:3],
    }


def external_context_text(ext: dict | None, citation_map: dict[str, int] | None = None) -> str:
    """Format Macro/Sector policy news and Related-Company 5d movers/news for LLM agent prompts."""
    if not ext:
        return ""
    cmap = citation_map or {}
    lines = [
        f"EXTERNAL CONTEXT (distinct from {ext.get('ticker')}-specific filings/news; strictly point-in-time <= {str(ext.get('as_of', ''))[:10]}):"
    ]

    sec_news = ext.get("sector_news") or []
    mac_news = ext.get("macro_news") or []
    if sec_news or mac_news:
        lines.append(f"Macro & Sector Policy ({ext.get('sector_name') or 'Sector'} / MACRO):")
        for item in sec_news[:2]:
            ref = f" [{cmap[item['chunk_id']]}]" if item["chunk_id"] in cmap else ""
            lines.append(f"  - [SECTOR {item['date']}]{ref} {item['heading']}")
        for item in mac_news[:2]:
            ref = f" [{cmap[item['chunk_id']]}]" if item["chunk_id"] in cmap else ""
            lines.append(f"  - [MACRO {item['date']}]{ref} {item['heading']}")
    else:
        lines.append("Macro & Sector Policy: no recent macro/sector headlines available by this date.")

    rels = ext.get("related_companies") or []
    if rels:
        lines.append("Supply-Chain, Partner & Competitor Spillover (7-day news & 5-day return):")
        for r in rels:
            mv = f"{100 * r['ret_5d']:+.1f}% (5d)" if r["ret_5d"] is not None else "5d move n/a (off-universe)"
            flag = " [NOTABLE MOVE]" if r.get("notable_move") else ""
            head_str = ""
            if r.get("recent_news"):
                top = r["recent_news"][0]
                ref = f" [{cmap[top['chunk_id']]}]" if top["chunk_id"] in cmap else ""
                head_str = f" | News {top['date']}{ref}: {top['heading']}"
            lines.append(f"  - {r['ticker']} ({r['name']}, {r['relation']}): {mv}{flag}{head_str}")
    return "\n".join(lines)
