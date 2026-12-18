"""Settings for the RAG pipeline. Secrets and connection strings come only from .env."""
import os
import sys
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "data_pipeline"))      # reuse the snapshot pipeline (filing_text, config)
load_dotenv(ROOT / ".env")
os.environ.setdefault("HF_HOME", str(ROOT / "data" / "hf_cache"))      # model files stay with the project, not in the user profile
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

RAW = ROOT / "data" / "raw"
PROCESSED = ROOT / "data" / "processed"
RAG_DATA = PROCESSED / "rag"
TEXT_DIRS = {"10-K": RAW / "sec_10k_text", "10-Q": RAW / "sec_10q_text"}
CHUNKS_FILE = RAG_DATA / "chunks.parquet"
EMBEDDINGS_FILE = RAG_DATA / "embeddings.parquet"
NEWS_SNAPSHOT = RAG_DATA / "news_snapshot.parquet"
LIVE_NEWS_FILE = RAG_DATA / "live_news.parquet"
CONTEXT_NEWS_FILE = RAG_DATA / "context_news.parquet"
RELATIONS_FILE = PROCESSED / "company_relations.json"
EVAL_DIR = RAG_DATA / "eval"

CORPUS_FROM = "2023-01-01"                 # filings in the RAG corpus
NEWS_BACKFILL_DAYS = 90
NEWS_TTL_DAYS = 90                         # news chunks expire from MongoDB after this many days
NEWS_WINDOW_DAYS = 30                      # news older than this (relative to as_of) is not retrieved
NEWS_DECAY_DAYS = 10                       # news score weight = exp(-age_days / NEWS_DECAY_DAYS)

# chunk sizes in tokens of the embedding model's tokenizer
CHUNK_TARGET = (300, 450)
CHUNK_MAX = 600

EMBED_MODEL = os.getenv("RAG_EMBED_MODEL", "BAAI/bge-small-en-v1.5")
EMBED_DIM = 384
QUERY_PREFIX = "Represent this sentence for searching relevant passages: "   # bge query instruction
RERANK_MODEL = os.getenv("RAG_RERANK_MODEL", "BAAI/bge-reranker-base")

# MongoDB Atlas (local Atlas image in Docker). When MONGO_URI is not set, an in-memory store is used instead.
MONGO_URI_ENV = "MONGO_URI"
MONGO_DB = os.getenv("MONGO_DB", "swe402")
MONGO_COLLECTION = "rag_chunks"
VECTOR_INDEX = "vector_index"
FULLTEXT_INDEX = "fulltext_index"

FINNHUB_API_KEY = os.getenv("FINNHUB_API_KEY")
