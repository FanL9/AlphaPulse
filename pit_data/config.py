"""Configuration and canonical directory paths for the PIT Lakehouse."""
from __future__ import annotations

import os
from pathlib import Path
from dotenv import load_dotenv

ROOT = Path(os.getenv("ALPHAPULSE_ROOT", str(Path(__file__).resolve().parents[1])))
load_dotenv(ROOT / ".env")

DATA_ROOT = Path(os.getenv("ALPHAPULSE_DATA_DIR", str(ROOT / "data")))
RAW_LEGACY = DATA_ROOT / "raw"
PROCESSED_LEGACY = DATA_ROOT / "processed"

LAKE_ROOT = Path(os.getenv("PIT_LAKE_ROOT", str(DATA_ROOT / "lake")))
LAKE_RAW = LAKE_ROOT / "raw"
LAKE_CLEANED = LAKE_ROOT / "cleaned"
LAKE_FEATURES = LAKE_ROOT / "features"
LAKE_REPORTS = LAKE_ROOT / "reports"
CATALOG_PATH = Path(os.getenv("PIT_CATALOG_PATH", str(LAKE_ROOT / "catalog.duckdb")))


def ensure_lake_dirs() -> None:
    """Create Lakehouse directories when running on a writable volume."""
    for d in (LAKE_ROOT, LAKE_RAW, LAKE_CLEANED, LAKE_FEATURES, LAKE_REPORTS):
        try:
            d.mkdir(parents=True, exist_ok=True)
        except OSError:
            pass


# Credentials (strictly read from environment; never hardcoded)
TIINGO_API_KEY = os.getenv("TIINGO_API_KEY", "").strip()
FINNHUB_API_KEY = os.getenv("FINNHUB_API_KEY", "").strip()
SEC_USER_AGENT = os.getenv(
    "SEC_USER_AGENT",
    "AlphaPulseAI-Research/2.0 (alphapulse-research@example.com)",
).strip()
OPENFIGI_API_KEY = os.getenv("OPENFIGI_API_KEY", "").strip()

# Optional future paid provider keys (reserved extension slots)
EODHD_API_KEY = os.getenv("EODHD_API_KEY", "").strip()
POLYGON_API_KEY = os.getenv("POLYGON_API_KEY", "").strip()
NORGATE_DATA_DIR = os.getenv("NORGATE_DATA_DIR", "").strip()

# Research defaults
PIT_START_DATE = "2010-01-01"
BENCHMARK_TICKER = "SPY"
STOCKS_PER_SECTOR = 9

# Free-tier Tiingo conservative limits (never bypass official caps)
TIINGO_FREE_HOURLY_BUDGET = int(os.getenv("TIINGO_FREE_HOURLY_BUDGET", "44"))
TIINGO_FREE_MONTHLY_SYMBOLS = int(os.getenv("TIINGO_FREE_MONTHLY_SYMBOLS", "480"))
TIINGO_POWER_ENABLED = os.getenv("TIINGO_POWER_ENABLED", "0").strip() in ("1", "true", "True")

# SEC EDGAR fair-access throttle (< 10 req/s official policy -> target 7 req/s)
SEC_MAX_RPS = float(os.getenv("SEC_MAX_RPS", "7.0"))
