"""Embedding of chunks and the Haystack document store.

* Embeddings: BAAI/bge-small-en-v1.5 (384 dimensions, runs on CPU and fits in the Docker image; DeepSeek has no
  embedding API). Vectors are L2-normalised, so cosine similarity equals the dot product. They are cached in
  data/processed/rag/embeddings.parquet (float16, keyed by chunk_id), so only new chunks are embedded again.
* Store: MongoDB Atlas (the `mongodb/mongodb-atlas-local` Docker image, which supports $vectorSearch and $search)
  when MONGO_URI is set in .env, otherwise Haystack's in-memory store built from the parquet files. Both are
  filled with the same documents, so retrieval code and evaluation work the same way on either.

Document fields: id = chunk_id, content = context prefix + chunk text, embedding, and meta with ticker, doc_type,
form, section, heading, published, available_from (ISO strings, UTC), source, url, section_found and, for news
only, expire_at (a datetime used by the MongoDB TTL index).

Usage:
    python -m rag.store embed          # embed new chunks into the cache
    python -m rag.store load           # create the Atlas indexes and write all documents (needs MONGO_URI)
"""
import os
import sys
import time

import numpy as np
import pandas as pd
from haystack import Document

from rag.config import (CHUNKS_FILE, CONTEXT_NEWS_FILE, EMBED_DIM, EMBED_MODEL, EMBEDDINGS_FILE, FULLTEXT_INDEX,
                        MONGO_COLLECTION, MONGO_DB, MONGO_URI_ENV, NEWS_SNAPSHOT, VECTOR_INDEX)

META_FIELDS = ["ticker", "doc_type", "form", "section", "heading", "published", "available_from", "source", "url",
               "section_found"]
_MODEL = None


def model():
    global _MODEL
    if _MODEL is None:
        from sentence_transformers import SentenceTransformer
        _MODEL = SentenceTransformer(EMBED_MODEL, device="cpu")
    return _MODEL


def embed_texts(texts: list[str], batch_size: int = 64) -> np.ndarray:
    return model().encode(texts, batch_size=batch_size, normalize_embeddings=True, show_progress_bar=False,
                          convert_to_numpy=True).astype(np.float32)


def load_embeddings() -> pd.DataFrame:
    if not EMBEDDINGS_FILE.exists():
        return pd.DataFrame({"chunk_id": pd.Series(dtype=str), "embedding": pd.Series(dtype=object)})
    return pd.read_parquet(EMBEDDINGS_FILE)


def embed_chunks(chunks: pd.DataFrame, save_every: int = 5000) -> pd.DataFrame:
    """Embed every chunk that is not in the cache yet; returns the cache for all chunks."""
    cache = load_embeddings()
    todo = chunks[~chunks.chunk_id.isin(cache.chunk_id)]
    print(f"{len(chunks):,} chunks, {len(todo):,} to embed", flush=True)
    t0, parts = time.time(), [cache]
    for i in range(0, len(todo), save_every):
        part = todo.iloc[i:i + save_every]
        vec = embed_texts(part.content.tolist()).astype(np.float16)
        parts.append(pd.DataFrame({"chunk_id": part.chunk_id.values, "embedding": list(vec)}))
        cache = pd.concat(parts, ignore_index=True)
        parts = [cache]
        cache.to_parquet(EMBEDDINGS_FILE, index=False)          # resumable
        done = i + len(part)
        print(f"  {done:,}/{len(todo):,}  {(time.time() - t0) / 60:.1f} min", flush=True)
    return cache


def _iso(ts) -> str | None:
    return None if pd.isna(ts) else pd.Timestamp(ts).strftime("%Y-%m-%dT%H:%M:%S")


def to_documents(chunks: pd.DataFrame, embeddings: pd.DataFrame) -> list[Document]:
    allow_unembedded = embeddings.empty
    emb = {} if allow_unembedded else dict(zip(embeddings.chunk_id, embeddings.embedding))
    docs = []
    for r in chunks.to_dict("records"):
        has_vec = r["chunk_id"] in emb
        if not has_vec and not allow_unembedded:
            continue
        meta = {k: r.get(k) for k in META_FIELDS}
        meta["published"], meta["available_from"] = _iso(r["published"]), _iso(r["available_from"])
        meta["section_found"] = bool(r.get("section_found", True))
        if r["doc_type"] == "news" and pd.notna(r.get("expire_at")):
            meta["expire_at"] = pd.Timestamp(r["expire_at"]).to_pydatetime()
        meta = {k: (None if isinstance(v, float) and np.isnan(v) else v) for k, v in meta.items()}
        vec = np.asarray(emb[r["chunk_id"]], dtype=np.float32).tolist() if has_vec else None
        docs.append(Document(id=r["chunk_id"], content=r["content"], meta=meta, embedding=vec))
    return docs


def all_chunks() -> pd.DataFrame:
    """Filing chunks plus the frozen news snapshot and MACRO/SECTOR context news (if they exist)."""
    parts = [pd.read_parquet(p) for p in (CHUNKS_FILE, NEWS_SNAPSHOT, CONTEXT_NEWS_FILE) if p.exists()]
    if not parts:
        return pd.DataFrame()
    return pd.concat(parts, ignore_index=True).drop_duplicates("chunk_id", keep="last").reset_index(drop=True)


# ------------------------------------------------------------------ stores
_ATLAS_OK: bool | None = None


def atlas_configured() -> bool:
    return bool(os.getenv(MONGO_URI_ENV))


def atlas_reachable() -> bool:
    """Quick connectivity check so an unstarted local MongoDB falls back cleanly to memory_store."""
    global _ATLAS_OK
    if _ATLAS_OK is not None:
        return _ATLAS_OK
    uri = os.getenv(MONGO_URI_ENV, "").strip()
    if not uri:
        _ATLAS_OK = False
        return False
    import socket
    if uri.startswith(("mongodb://localhost:27017", "mongodb://127.0.0.1:27017")):
        try:
            with socket.create_connection(("127.0.0.1", 27017), timeout=0.3):
                pass
        except OSError:
            _ATLAS_OK = False
            return False
    try:
        from pymongo import MongoClient
        MongoClient(uri, serverSelectionTimeoutMS=1500, connectTimeoutMS=1500).admin.command("ping")
        _ATLAS_OK = True
    except Exception:
        _ATLAS_OK = False
    return _ATLAS_OK


def atlas_store():
    from haystack.utils import Secret
    from haystack_integrations.document_stores.mongodb_atlas import MongoDBAtlasDocumentStore
    return MongoDBAtlasDocumentStore(mongo_connection_string=Secret.from_env_var(MONGO_URI_ENV),
                                     database_name=MONGO_DB, collection_name=MONGO_COLLECTION,
                                     vector_search_index=VECTOR_INDEX, full_text_search_index=FULLTEXT_INDEX)


def memory_store(chunks: pd.DataFrame | None = None):
    """In-memory store with the same documents (used when no MongoDB is available, and for tests)."""
    from haystack.document_stores.in_memory import InMemoryDocumentStore
    chunks = all_chunks() if chunks is None else chunks
    store = InMemoryDocumentStore(bm25_algorithm="BM25Okapi", embedding_similarity_function="cosine", shared=False)
    if not chunks.empty:
        emb = load_embeddings()
        # to_documents() skips chunks without a cached embedding. The MACRO / SECTOR_* context news is refreshed
        # daily and never enters the cache, so embed it here (a few hundred short chunks at most, by the TTL).
        context = chunks.ticker.astype(str).map(lambda t: t == "MACRO" or t.startswith("SECTOR_"))
        missing = chunks[context & ~chunks.chunk_id.isin(emb.chunk_id)]
        if not emb.empty and len(missing):
            extra = pd.DataFrame({"chunk_id": missing.chunk_id.values,
                                  "embedding": list(embed_texts(missing.content.tolist()).astype(np.float16))})
            emb = pd.concat([emb, extra], ignore_index=True)
        store.write_documents(to_documents(chunks, emb))
    return store


_STORE = None


def store_initialized() -> bool:
    return _STORE is not None


def get_store():
    """Atlas when MONGO_URI is reachable, otherwise the in-memory store (built once per process)."""
    global _STORE
    if _STORE is None:
        _STORE = atlas_store() if atlas_reachable() else memory_store()
    return _STORE


def create_atlas_indexes() -> None:
    """Vector index, full-text index, a unique chunk id index and the 90-day TTL index for news."""
    from pymongo import MongoClient
    from pymongo.operations import SearchIndexModel
    coll = MongoClient(os.environ[MONGO_URI_ENV])[MONGO_DB][MONGO_COLLECTION]
    if MONGO_COLLECTION not in coll.database.list_collection_names():
        coll.database.create_collection(MONGO_COLLECTION)
    coll.create_index("id", unique=True)
    coll.create_index("meta.expire_at", expireAfterSeconds=0)        # only news documents carry expire_at
    existing = {ix["name"] for ix in coll.list_search_indexes()}
    models = []
    if VECTOR_INDEX not in existing:
        models.append(SearchIndexModel(name=VECTOR_INDEX, type="vectorSearch", definition={"fields": [
            {"type": "vector", "path": "embedding", "numDimensions": EMBED_DIM, "similarity": "cosine"},
            {"type": "filter", "path": "meta.ticker"},
            {"type": "filter", "path": "meta.doc_type"},
            {"type": "filter", "path": "meta.available_from"},
        ]}))
    if FULLTEXT_INDEX not in existing:
        models.append(SearchIndexModel(name=FULLTEXT_INDEX, type="search", definition={"mappings": {
            "dynamic": False,
            "fields": {"content": {"type": "string", "analyzer": "lucene.standard"},
                       "meta": {"type": "document", "fields": {
                           "ticker": {"type": "token"}, "doc_type": {"type": "token"},
                           "available_from": {"type": "token"}}}}}}))
    if models:
        coll.create_search_indexes(models)
    for _ in range(60):                                  # wait until both indexes can be queried
        status = {ix["name"]: ix.get("queryable", False) for ix in coll.list_search_indexes()}
        if status.get(VECTOR_INDEX) and status.get(FULLTEXT_INDEX):
            return
        time.sleep(5)
    raise RuntimeError(f"search indexes not ready: {status}")


def write(docs: list[Document], store=None) -> int:
    """Idempotent write: documents with an existing chunk_id are overwritten."""
    from haystack.document_stores.types import DuplicatePolicy
    store = store or get_store()
    n = 0
    for i in range(0, len(docs), 2000):
        n += store.write_documents(docs[i:i + 2000], policy=DuplicatePolicy.OVERWRITE)
    return n


def main():
    cmd = sys.argv[1] if len(sys.argv) > 1 else "embed"
    chunks = all_chunks()
    if cmd == "embed":
        embed_chunks(chunks)
    elif cmd == "load":
        if not atlas_configured():
            raise SystemExit(f"set {MONGO_URI_ENV} in .env (for example mongodb://localhost:27017/?directConnection=true)")
        create_atlas_indexes()
        n = write(to_documents(chunks, embed_chunks(chunks)), atlas_store())
        print(f"wrote {n:,} documents to {MONGO_DB}.{MONGO_COLLECTION}")


if __name__ == "__main__":
    main()
