"""Configuration for the isolated Microsoft Qlib research engine."""
from __future__ import annotations

import os
from pathlib import Path

ROOT = Path(os.getenv("ALPHAPULSE_ROOT", str(Path(__file__).resolve().parents[1]))).resolve()
DATA_DIR = Path(os.getenv("ALPHAPULSE_DATA_DIR", str(ROOT / "data"))).resolve()
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"
MODEL_DIR = ROOT / "models"

# Core read-only input snapshots from AlphaPulse
RAW_PRICES_FILE = Path(os.getenv("QLIB_RAW_PRICES", str(RAW_DIR / "prices_tiingo.parquet")))
UNIVERSE_FILE = Path(os.getenv("QLIB_UNIVERSE_FILE", str(RAW_DIR / "universe.csv")))
TEST_PREDICTIONS_FILE = Path(
    os.getenv("QLIB_TEST_PREDICTIONS", str(PROCESSED_DIR / "model_selection" / "test_predictions.parquet"))
)
CV_PREDICTIONS_FILE = Path(
    os.getenv("QLIB_CV_PREDICTIONS", str(PROCESSED_DIR / "model_selection" / "cv_predictions.parquet"))
)
MODEL_SELECTION_DIR = PROCESSED_DIR / "model_selection"
LIVE_STORE_ENV = os.getenv("LIVE_STORE", "")

# Qlib writable persistence root (mounted as a Docker volume in production)
QLIB_DATA_ROOT = Path(os.getenv("QLIB_DATA_ROOT", str(DATA_DIR / "qlib"))).resolve()
QLIB_PROVIDER_URI = Path(os.getenv("QLIB_PROVIDER_URI", str(QLIB_DATA_ROOT / "us_data"))).resolve()
QLIB_MANIFEST_FILE = QLIB_PROVIDER_URI / "meta" / "dataset_manifest.json"
MLFLOW_DB_PATH = QLIB_DATA_ROOT / "mlflow.db"
MLFLOW_ARTIFACT_DIR = QLIB_DATA_ROOT / "mlruns"
JOBS_DIR = QLIB_DATA_ROOT / "jobs"
BENCHMARKS_DIR = QLIB_DATA_ROOT / "benchmarks"
CONFIGS_DIR = Path(__file__).resolve().parent / "configs"

# US Equity Market (REG_US) defaults
QLIB_REGION = "us"
BENCHMARK_TICKER = "SPY"
UNIVERSE_NAME = "sp500_leaders99"
ALL_INSTRUMENTS_NAME = "all"

# Default institutional backtest parameters (all configurable via YAML / API)
DEFAULT_ACCOUNT = 1_000_000.0
DEFAULT_TOP_K = 12
DEFAULT_REBALANCE_PERIOD = 5
DEFAULT_REBALANCE_OFFSET = 0
DEFAULT_MAX_SINGLE_WEIGHT = 0.10
DEFAULT_MAX_SECTOR_WEIGHT = 0.30
DEFAULT_OPEN_COST_BPS = 10.0       # 10 bps buy commission
DEFAULT_CLOSE_COST_BPS = 10.0      # 10 bps sell commission
DEFAULT_SLIPPAGE_BPS = 5.0         # 5 bps per side (buy +5 bps, sell -5 bps), controlled independently
DEFAULT_MIN_COST = 0.0
DEFAULT_DEAL_PRICE = "open"        # T close signal -> T+1 open execution
DEFAULT_TRADE_UNIT = 1             # US stocks trade in single shares
DEFAULT_LIMIT_THRESHOLD = None     # No daily price limit bands on US equities
DEFAULT_EXPERIMENT_NAME = "alphapulse_qlib_us"

# Dynamic CAPM constants (aligned with research/model_selection/serving.py)
SPY_DRIFT_SPAN = 60
SPY_DRIFT_MIN_PERIODS = 20
SPY_DRIFT_CLIP = (-0.006, 0.006)
BETA_WINDOW = 60
BETA_MIN_PERIODS = 20
BETA_CLIP = (0.2, 2.5)
BETA_DEFAULT = 1.0

# Survivorship bias metadata explicitly attached to datasets & experiments
SURVIVORSHIP_BIAS_DISCLOSURE = {
    "has_survivorship_bias": True,
    "severity": "material",
    "universe_name": UNIVERSE_NAME,
    "stock_count": 99,
    "construction_rule": (
        "Static cross-section of 99 S&P 500 leaders selected using current S&P 500 membership, "
        "current market capitalization top-9 per GICS sector, and first_trade_date <= 2015-12-31."
    ),
    "pit_compliance": (
        "Price series, corporate actions, signals, and rebalancing strictly enforce Point-in-Time "
        "availability (T-1 close signal -> T open execution), and each ticker's active interval in "
        "Qlib instruments starts at its true first trading date (e.g., LIN 2018-10-01). However, "
        "membership itself is static and carries survivorship / look-ahead selection bias."
    ),
    "extension_hook": "qlib_engine.data.feature_bridge.PointInTimeUniverseProvider",
}


def mlflow_tracking_uri() -> str:
    """Return a cross-platform SQLite tracking URI for MLflow / Qlib Recorder."""
    uri = os.getenv("QLIB_MLFLOW_URI")
    if uri:
        return uri
    QLIB_DATA_ROOT.mkdir(parents=True, exist_ok=True)
    MLFLOW_ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)
    return f"sqlite:///{MLFLOW_DB_PATH.as_posix()}"


def ensure_runtime_dirs() -> None:
    for d in (QLIB_DATA_ROOT, QLIB_PROVIDER_URI, MLFLOW_ARTIFACT_DIR, JOBS_DIR, BENCHMARKS_DIR):
        d.mkdir(parents=True, exist_ok=True)
