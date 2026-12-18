"""AlphaPulse AI Point-in-Time (PIT) Financial Data Infrastructure.

Provides:
- Unified OpenBB-style Provider/Fetcher layer (TET pattern) with rate limiting & checkpoints
- Three-layer Parquet Lakehouse (raw / cleaned / features) + DuckDB Catalog & ASOF query engine
- Permanent security identifiers & LEAN-style symbol_map (handling renames, M&A, bankruptcies, recycled tickers)
- Bi-temporal SEC EDGAR fundamentals & acceptanceDateTime NYSE session cutoffs
- True vintage-aware ALFRED macro series & cross-wire deduplicated news
- Automated 10-category Data Quality Monitor, content-hashed snapshots & cache invalidation
"""

from pit_data.config import LAKE_ROOT, CATALOG_PATH

__all__ = ["LAKE_ROOT", "CATALOG_PATH"]
