"""Incremental ingestion used by the daily update (data_pipeline/live_update.py).

New 10-K / 10-Q filings found by the daily update are chunked, embedded and written to the document store;
recent news is fetched and written as well. Writes are idempotent (chunk_id keys), so running the job twice adds
nothing. The text of new filings is also saved next to the snapshot text (data/raw/sec_10k_text,
data/raw/sec_10q_text) so that the corpus can always be rebuilt from files.

Ingestion only runs when the MongoDB Atlas store is configured (MONGO_URI); the in-memory store is rebuilt from
the parquet files instead and is meant for development and evaluation.
"""
import logging
import pandas as pd

from rag.chunking import chunk_filing, n_tokens
from rag.corpus import save_text, text_path
from rag.store import atlas_configured, embed_texts, get_store, to_documents, write

log = logging.getLogger("rag.ingest")


def ingest_filings(filings: list[tuple[dict, str]], store=None) -> int:
    """`filings`: (row, plain text) pairs, row with ticker, form, filingDate, accessionNumber, url."""
    rows = []
    for row, text in filings:
        if row["form"] not in ("10-K", "10-Q"):
            continue
        try:
            save_text(text_path(row["ticker"], row["form"], row["filingDate"]), text)
        except OSError as exc:
            # In Docker ./data is mounted read-only; live text is persisted in MongoDB filing_text instead.
            log.info("skipping snapshot file write on read-only mount (%s)", exc)
        rows.extend(chunk_filing(row, text))
    if not rows:
        return 0
    chunks = pd.DataFrame(rows)
    chunks["n_tokens"] = [n_tokens(c) for c in chunks.content]
    emb = pd.DataFrame({"chunk_id": chunks.chunk_id, "embedding": list(embed_texts(chunks.content.tolist()))})
    return write(to_documents(chunks, emb), store or get_store())


def daily(new_filings: list[tuple[dict, str]], news_days: int = 3) -> dict:
    """RAG part of the daily update; returns counts for the update log. Filing and news steps are isolated."""
    if not atlas_configured():
        return {"rag": "skipped (MONGO_URI not set)"}
    from rag.news import update as update_news
    store = get_store()
    out: dict = {}
    try:
        out["rag_filing_chunks"] = ingest_filings(new_filings, store)
    except Exception as exc:
        log.exception("RAG filing ingestion failed")
        out["rag_filing_error"] = f"{type(exc).__name__}: {exc}"
    try:
        out["rag_news"] = update_news(news_days, store)
    except Exception as exc:
        log.exception("RAG news ingestion failed")
        out["rag_news_error"] = f"{type(exc).__name__}: {exc}"
    return out
