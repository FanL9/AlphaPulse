"""Settings of the back end. Secrets and connection strings come only from .env or the environment."""
import os
import sys
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[1]
for _p in (ROOT, ROOT / "data_pipeline"):          # reuse the data pipeline (script-style imports) and research code
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))
load_dotenv(ROOT / ".env")

LIVE_STORE = os.getenv("LIVE_STORE", "mongodb://localhost:27017/swe402")   # MongoDB URI or a Parquet folder
MODEL_FILE = Path(os.getenv("MODEL_FILE", ROOT / "models" / "final_model.joblib"))
UNIVERSE_FILE = ROOT / "data" / "raw" / "universe.csv"
SNAPSHOT_PRICES = ROOT / "data" / "raw" / "prices_tiingo.parquet"   # history before the live price window
SELECTION_DIR = ROOT / "data" / "processed" / "model_selection"


def _served_version() -> int:
    """Version of the served model (models/final_model.json); version 1 files have no version key."""
    try:
        import json
        return int(json.loads(MODEL_FILE.with_suffix(".json").read_text()).get("version", 1))
    except (OSError, ValueError):
        return 1


# The test results, test predictions and CV predictions shown next to a forecast must belong to the served model:
# version 1 (ridge|enhanced) uses the files at the top of SELECTION_DIR, versions 2 and 3 their own subfolders.
SERVED_VERSION = _served_version()
_VERSION_DIR = SELECTION_DIR / f"v{SERVED_VERSION}" if SERVED_VERSION > 1 else SELECTION_DIR
TEST_RESULTS = _VERSION_DIR / "test_results.json"
TEST_PREDICTIONS = _VERSION_DIR / "test_predictions.parquet"
CV_PREDICTIONS = (_VERSION_DIR / "cv_predictions.parquet") if SERVED_VERSION > 1 else (SELECTION_DIR / "cv_predictions_v1.parquet")
FRONTEND_DIR = ROOT / "frontend"

HORIZON = 5                     # trading days of the forecast (the training target)
BENCHMARK = "SPY"
CACHE_SECONDS = 60              # how long API responses built from the store are reused
# The app keeps the live store fresh itself (daily update and hourly refresh in a child process). In Docker the
# separate updater container does this, so docker-compose.yml sets RUN_UPDATER=0 for the api.
RUN_UPDATER = os.getenv("RUN_UPDATER", "1").lower() not in ("0", "false", "no")
DISCLAIMER = "For educational purposes only. Not investment advice."
