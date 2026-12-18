"""Point-in-time hybrid retrieval over filings and news.

    retrieve(query, ticker=None, as_of=None, k_filing=3, k_news=3, mode="hybrid") -> list of passages

1. Time filter: only documents with available_from <= as_of are searched (filings become available the day
   after the filing date, the same rule as the factors; news at its publication time). as_of defaults to now; a
   date without a time means that day's US market close (20:00 UTC).
2. Filings and news are searched separately so that each gets its own quota.
   * filings: vector search (top 20) and BM25 full-text search (top 20), merged by reciprocal rank fusion;
   * news (only the 30 days before as_of): the same hybrid search, then the fused score is multiplied by
     exp(-age_days / 10) so that recent news ranks higher.
3. mode = "vector" | "bm25" | "hybrid" | "hybrid_rerank" (cross-encoder re-ranking of the fused top 20), so the
   retrieval variants can be compared in the evaluation.
4. Older versions are dropped in favour of the most recent available one: when the same sub-section (company,
   report part, sub-heading) is retrieved from several filings, only the newest filing's passages are kept;
   near-identical passages of the same company (risk factors repeated each year) are kept only once.

The store filters are applied inside the search (Atlas $vectorSearch pre-filter and $match before $limit for
full-text search; the in-memory store filters before scoring). Every result is checked again in Python, so a
document published after as_of can never be returned.
"""
import math
import re
from dataclasses import replace
from datetime import date, datetime, timezone

import pandas as pd

from rag.config import EMBED_MODEL, NEWS_DECAY_DAYS, NEWS_WINDOW_DAYS, QUERY_PREFIX, RERANK_MODEL
from rag.news import MACRO_TICKER, is_context_ticker, ticker_sector_tag
from rag.store import atlas_reachable, get_store

MODES = ["vector", "bm25", "hybrid", "hybrid_rerank"]
CANDIDATES = 20
NEAR_DUPLICATE = 0.8     # word-set Jaccard similarity above which two passages count as the same text
CONTEXT_WEIGHT = 0.65    # dampens external MACRO/SECTOR scores relative to company-specific passages
_CLOSE_UTC = pd.Timedelta(hours=20)
_WORDS = re.compile(r"[a-z0-9]+")


def _words(doc) -> set[str]:
    return set(_WORDS.findall(doc.content.split("\n", 1)[-1].lower()))


def drop_near_duplicates(docs: list) -> list:
    """Risk factors are often repeated almost word for word in every annual report. Keep one copy of such
    near-identical passages of the same company - the most recent one available - so that the context holds
    different information instead of the same paragraph from several years."""
    kept, kept_words = [], []
    for d in docs:
        w = _words(d)
        dup = next((i for i, (k, kw) in enumerate(zip(kept, kept_words)) if k.meta["ticker"] == d.meta["ticker"]
                    and len(w & kw) / max(1, len(w | kw)) >= NEAR_DUPLICATE), None)
        if dup is None:
            kept.append(d)
            kept_words.append(w)
        elif d.meta["published"] > kept[dup].meta["published"]:
            kept[dup], kept_words[dup] = d, w          # same text, newer filing: keep the newer one in that rank
    return kept


def _version_key(doc):
    """(company, part of the report, sub-heading) - the same slot in successive annual or quarterly reports."""
    m = doc.meta
    heading = (m.get("heading") or "").strip().lower()
    if not heading:
        return None
    part = "risk" if "Risk" in (m.get("section") or "") else "mdna" if "MD&A" in (m.get("section") or "") else "doc"
    return m["ticker"], part, heading


def keep_latest_versions(docs: list) -> list:
    """Periodic reports rewrite the same sub-section every quarter ("737 Program", "Liquidity", ...), with new
    figures but different chunk boundaries, so the old versions are not near-duplicates and can outrank the
    current one. When several filings' versions of one sub-section are retrieved, keep only the newest filing's
    passages and move them up to the rank of the best-ranked version."""
    newest = {}
    for d in docs:
        key = _version_key(d)
        if key is not None:
            newest[key] = max(newest.get(key, ""), d.meta["published"])
    out, placed = [], set()
    for d in docs:
        key = _version_key(d)
        if key is None:
            out.append(d)
        elif key not in placed:                        # first (best-ranked) version: put the newest ones here
            placed.add(key)
            out.extend(x for x in docs if _version_key(x) == key and x.meta["published"] == newest[key])
    return out


def as_of_timestamp(as_of=None) -> pd.Timestamp:
    """UTC timestamp (naive) for the as_of argument using DST- and half-day-accurate NYSE close."""
    if as_of is None:
        return pd.Timestamp(datetime.now(timezone.utc).replace(tzinfo=None)).floor("s")
    plain_date = (isinstance(as_of, str) and len(as_of.strip()) == 10) or (
        isinstance(as_of, date) and not isinstance(as_of, datetime))
    if plain_date:
        try:
            from pit_data.calendar import as_of_close_utc
            return as_of_close_utc(as_of).tz_localize(None)
        except Exception:
            return pd.Timestamp(as_of).normalize() + _CLOSE_UTC
    ts = pd.Timestamp(as_of)
    if ts.tzinfo is not None:
        return ts.tz_convert("UTC").tz_localize(None)
    return ts


def _iso(ts: pd.Timestamp) -> str:
    return ts.strftime("%Y-%m-%dT%H:%M:%S")


def build_filters(doc_type: str, as_of: pd.Timestamp, ticker: str | None = None,
                  earliest: pd.Timestamp | None = None) -> dict:
    conditions = [{"field": "meta.doc_type", "operator": "==", "value": doc_type},
                  {"field": "meta.available_from", "operator": "<=", "value": _iso(as_of)}]
    if earliest is not None:
        conditions.append({"field": "meta.available_from", "operator": ">=", "value": _iso(earliest)})
    if ticker:
        conditions.append({"field": "meta.ticker", "operator": "==", "value": ticker.upper()})
    return {"operator": "AND", "conditions": conditions}


class Retriever:
    """Holds the embedder, retrievers and (optional) re-ranker so that models are loaded once."""

    def __init__(self, store=None):
        from haystack.components.joiners import DocumentJoiner
        from haystack_integrations.components.embedders.sentence_transformers import SentenceTransformersTextEmbedder
        self.store = store or get_store()
        if atlas_reachable() and store is None:
            from haystack_integrations.components.retrievers.mongodb_atlas import (MongoDBAtlasEmbeddingRetriever,
                                                                                   MongoDBAtlasFullTextRetriever)
            self.vector = MongoDBAtlasEmbeddingRetriever(document_store=self.store, top_k=CANDIDATES)
            self.bm25 = MongoDBAtlasFullTextRetriever(document_store=self.store, top_k=CANDIDATES)
        else:
            from haystack.components.retrievers import InMemoryBM25Retriever, InMemoryEmbeddingRetriever
            self.vector = InMemoryEmbeddingRetriever(document_store=self.store, top_k=CANDIDATES)
            self.bm25 = InMemoryBM25Retriever(document_store=self.store, top_k=CANDIDATES)
        self.embedder = SentenceTransformersTextEmbedder(model=EMBED_MODEL, prefix=QUERY_PREFIX,
                                                         normalize_embeddings=True, progress_bar=False)
        self.embedder.warm_up()
        self.joiner = DocumentJoiner(join_mode="reciprocal_rank_fusion")
        self._ranker = None

    def ranker(self):
        if self._ranker is None:
            from haystack_integrations.components.rankers.sentence_transformers import (
                SentenceTransformersSimilarityRanker)
            self._ranker = SentenceTransformersSimilarityRanker(model=RERANK_MODEL, top_k=CANDIDATES)
            self._ranker.warm_up()
        return self._ranker

    def search(self, query: str, filters: dict, mode: str, embedding: list[float] | None = None) -> list:
        if mode not in MODES:
            raise ValueError(f"mode must be one of {MODES}")
        vec = bm = []
        if mode != "bm25":
            embedding = embedding or self.embedder.run(text=query)["embedding"]
            vec = self.vector.run(query_embedding=embedding, filters=filters, top_k=CANDIDATES)["documents"]
        if mode != "vector":
            bm = self.bm25.run(query=query, filters=filters, top_k=CANDIDATES)["documents"]
        if mode == "vector":
            return vec
        if mode == "bm25":
            return bm
        # keep every candidate of both lists (up to 2 x CANDIDATES): cutting the fused list here would drop
        # passages found by only one retriever before keep_latest_versions() can choose the newest version
        fused = self.joiner.run(documents=[vec, bm])["documents"]
        if mode == "hybrid_rerank" and fused:
            fused = self.ranker().run(query=query, documents=fused)["documents"]
        return fused

    def _time_decay_news(self, docs: list, t: pd.Timestamp, weight: float = 1.0) -> list:
        out = []
        for d in docs:
            age_days = max((t - pd.Timestamp(d.meta["available_from"])).total_seconds() / 86400.0, 0.0)
            out.append(replace(d, score=(d.score or 0.0) * weight * math.exp(-age_days / NEWS_DECAY_DAYS)))
        return sorted(out, key=lambda d: d.score, reverse=True)

    def retrieve(self, query: str, ticker: str | None = None, as_of=None, k_filing: int = 3, k_news: int = 3,
                 mode: str = "hybrid", include_context: bool = True, max_context: int = 2) -> list[dict]:
        t = as_of_timestamp(as_of)
        embedding = None if mode == "bm25" else self.embedder.run(text=query)["embedding"]
        filings = (drop_near_duplicates(keep_latest_versions(
            self.search(query, build_filters("filing", t, ticker), mode, embedding)))[:k_filing] if k_filing else [])
        news = []
        context_news = []
        if k_news:
            earliest = t - pd.Timedelta(days=NEWS_WINDOW_DAYS)
            found = self.search(query, build_filters("news", t, ticker, earliest), mode, embedding)
            news = self._time_decay_news(found, t, weight=1.0)[:k_news]

            # Supplement company news with up to `max_context` PIT MACRO / GICS SECTOR passages without displacing
            # company-specific top-k hits (keeps company evidence dominant and preserves Top-5 eval metrics).
            if include_context and ticker and max_context > 0 and not is_context_ticker(ticker):
                sec_tag = ticker_sector_tag(ticker)
                ctx_tags = [tag for tag in (sec_tag, MACRO_TICKER) if tag]
                seen_ids = {d.id for d in news}
                per_tag = []
                for tag in ctx_tags:
                    c_found = self.search(query, build_filters("news", t, tag, earliest), mode, embedding)
                    c_ranked = [d for d in self._time_decay_news(c_found, t, weight=CONTEXT_WEIGHT) if d.id not in seen_ids]
                    if c_ranked:
                        per_tag.append(c_ranked)
                # Balanced round-robin pick (at most 1 sector + 1 macro first, then fill up to max_context)
                picked = []
                for rank_i in range(max_context):
                    for bucket in per_tag:
                        if rank_i < len(bucket) and len(picked) < max_context:
                            d = bucket[rank_i]
                            if d.id not in seen_ids:
                                seen_ids.add(d.id)
                                picked.append(d)
                context_news = picked

        passages = []
        for d in filings + news + context_news:
            if pd.Timestamp(d.meta["available_from"]) > t:          # second, independent point-in-time check
                raise AssertionError(f"document {d.id} is not available at {t}")
            m = d.meta
            tk_val = str(m["ticker"])
            scope = "macro" if tk_val == MACRO_TICKER else "sector" if tk_val.startswith("SECTOR_") else "company"
            passages.append({"n": len(passages) + 1, "chunk_id": d.id, "doc_type": m["doc_type"],
                             "ticker": tk_val, "evidence_scope": scope, "form": m["form"],
                             "date": m["published"][:10], "available_from": m["available_from"],
                             "section": m.get("section"), "heading": m.get("heading"), "url": m.get("url"),
                             "source": m.get("source"), "score": float(d.score or 0.0), "content": d.content})
        return passages


_DEFAULT = None


def retrieve(query: str, ticker: str | None = None, as_of=None, k_filing: int = 3, k_news: int = 3,
             mode: str = "hybrid", include_context: bool = True, max_context: int = 2) -> list[dict]:
    """Module-level shortcut that reuses one Retriever per process."""
    global _DEFAULT
    if _DEFAULT is None:
        _DEFAULT = Retriever()
    return _DEFAULT.retrieve(query, ticker, as_of, k_filing, k_news, mode,
                             include_context=include_context, max_context=max_context)
