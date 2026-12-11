"""Shared settings for the data snapshot pipeline."""
from pathlib import Path
import os

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
RAW = DATA / "raw"
PROCESSED = DATA / "processed"
for _d in (RAW, PROCESSED):
    try:
        _d.mkdir(parents=True, exist_ok=True)
    except OSError:
        pass  # read-only volume in Docker

load_dotenv(ROOT / ".env")

START_DATE = "2010-01-01"          # first trading day kept in the snapshot
STOCKS_PER_SECTOR = 9              # 11 GICS sectors x 9 = 99 stocks
BENCHMARK = "SPY"

# SEC asks automated clients to identify themselves; set SEC_USER_AGENT in .env
SEC_USER_AGENT = os.getenv("SEC_USER_AGENT", "swe402-coursework-data-pipeline research@example.com")
TIINGO_API_KEY = os.getenv("TIINGO_API_KEY")

# Companies whose SEC filer (CIK) changed after a reorganisation; the older
# filings sit under the predecessor CIKs, listed newest first.
PREDECESSOR_CIKS = {
    "XOM": [34088],              # Exxon Mobil Corp -> ExxonMobil Holdings Corp (2026)
    "GOOGL": [1288776],          # Google Inc. -> Alphabet Inc. (2015)
    "DIS": [1001039],            # TWDC Enterprises 18 -> The Walt Disney Company (2019)
    "AVGO": [1649338, 1441634],  # Avago Technologies -> Broadcom Pte -> Broadcom Inc.
    "LIN": [884905],             # Praxair / Linde Inc -> Linde plc (2018)
    "ETN": [31277],              # Eaton Corp -> Eaton Corp plc (2012)
}
