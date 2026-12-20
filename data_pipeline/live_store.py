"""Storage for the live data that the web app reads.

The frozen research snapshot (data/raw, data/processed) is never modified after it was built. Everything that the
daily update downloads goes into a separate live store instead:

    prices         rolling window of daily bars per ticker (replaced on every update)
    filings        SEC filing index (10-K, 10-Q, 8-K and amendments)
    filing_scores  Loughran-McDonald word counts of each 10-K / 10-Q
    filing_text    plain text of new 10-Ks, for the RAG pipeline
    features       raw and z-scored factors (and the frozen agent factors) of the most recent trading days
    predictions    forecasts of the final model, one per stock and day, later settled with the realised return
    quotes         latest intraday price of each stock (hourly refresh; shown on the page, never a model input)
    quotes_sp500   the same for the S&P 500 stocks outside the model's 99; kept apart, so the paper fund never sees them
    update_log     one record per daily update run
    hourly_log     one record per hourly refresh

Two back ends share one interface: MongoDB (used in Docker) and a folder of Parquet files (for local development
and tests without a database). `open_store()` picks one from a MongoDB URI or a folder path.
"""
from __future__ import annotations

import math
import os
import time
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

COLLECTIONS = ["prices", "filings", "filing_scores", "filing_text", "features", "predictions", "quotes",
               "quotes_sp500", "update_log", "hourly_log"]
KEYS = {  # fields that identify one document in each collection
    "prices": ["ticker", "date"],
    "filings": ["accessionNumber"],
    "filing_scores": ["accessionNumber"],
    "filing_text": ["accessionNumber"],
    "features": ["ticker", "date"],
    "predictions": ["model_id", "ticker", "date"],
    "quotes": ["ticker"],
    "quotes_sp500": ["ticker"],
}


class FileStore:
    """One Parquet file per collection in a folder."""

    def __init__(self, folder: str | Path):
        self.folder = Path(folder)
        self.folder.mkdir(parents=True, exist_ok=True)

    def _path(self, name: str) -> Path:
        return self.folder / f"{name}.parquet"

    def _write(self, name: str, df: pd.DataFrame) -> None:
        """Write to a temporary file and swap it in, so that a reader (the API) never sees a half-written file.
        On Windows the swap fails while a reader has the file open, so it is retried for a few seconds."""
        tmp = self.folder / f"{name}.{os.getpid()}.tmp"
        df.to_parquet(tmp, index=False)
        for attempt in range(50):
            try:
                os.replace(tmp, self._path(name))
                return
            except PermissionError:
                if attempt == 49:
                    raise
                time.sleep(0.1)

    def read(self, name: str, ticker: str | None = None) -> pd.DataFrame:
        p = self._path(name)
        if not p.exists():
            return pd.DataFrame()
        df = pd.read_parquet(p)
        return df[df.ticker == ticker].reset_index(drop=True) if ticker else df

    def upsert(self, name: str, df: pd.DataFrame) -> int:
        """Insert rows, replacing existing rows with the same key."""
        if df.empty:
            return 0
        old = self.read(name)
        new = pd.concat([old, df], ignore_index=True) if len(old) else df
        self._write(name, new.drop_duplicates(KEYS[name], keep="last"))
        return len(df)

    def replace_tickers(self, name: str, df: pd.DataFrame) -> int:
        """Replace all rows of the tickers present in `df`."""
        old = self.read(name)
        if len(old):
            old = old[~old.ticker.isin(df.ticker.unique())]
        self._write(name, pd.concat([old, df], ignore_index=True))
        return len(df)

    def log(self, record: dict, name: str = "update_log") -> None:
        self._write(name, pd.concat([self.read(name), pd.DataFrame([_clean(record)])], ignore_index=True))

    def last_log(self, name: str = "update_log") -> dict | None:
        log = self.read(name)
        return None if log.empty else log.iloc[-1].to_dict()


class MongoStore:
    """Collections in a MongoDB database (the database name is taken from the URI, default `swe402`)."""

    def __init__(self, uri: str, client=None):
        from pymongo import MongoClient, ASCENDING
        self.client = client or MongoClient(uri, serverSelectionTimeoutMS=10_000)
        db_name = uri.rsplit("/", 1)[-1].split("?")[0] if uri.count("/") >= 3 else ""
        self.db = self.client[db_name or "swe402"]
        for name, keys in KEYS.items():
            self.db[name].create_index([(k, ASCENDING) for k in keys], unique=True)

    def read(self, name: str, ticker: str | None = None) -> pd.DataFrame:
        query = {"ticker": ticker} if ticker else {}
        return pd.DataFrame(list(self.db[name].find(query, {"_id": 0})))

    def upsert(self, name: str, df: pd.DataFrame) -> int:
        from pymongo import ReplaceOne
        if df.empty:
            return 0
        if self.db[name].estimated_document_count() == 0:     # first load: plain bulk insert
            self.db[name].insert_many(_records(df.drop_duplicates(KEYS[name], keep="last")), ordered=False)
            return len(df)
        ops = [ReplaceOne({k: r[k] for k in KEYS[name]}, r, upsert=True) for r in _records(df)]
        for i in range(0, len(ops), 5000):
            self.db[name].bulk_write(ops[i:i + 5000], ordered=False)
        return len(ops)

    def replace_tickers(self, name: str, df: pd.DataFrame) -> int:
        self.db[name].delete_many({"ticker": {"$in": list(df.ticker.unique())}})
        if len(df):
            self.db[name].insert_many(_records(df))
        return len(df)

    def log(self, record: dict, name: str = "update_log") -> None:
        self.db[name].insert_one(_clean(record))

    def last_log(self, name: str = "update_log") -> dict | None:
        return self.db[name].find_one(sort=[("started_at", -1)], projection={"_id": 0})


def _clean(record: dict) -> dict:
    """Convert pandas/numpy values to plain Python values that both back ends can store."""
    out = {}
    for k, v in record.items():
        if v is pd.NaT:
            v = None
        elif isinstance(v, pd.Timestamp):
            v = v.to_pydatetime()
        elif hasattr(v, "item") and not isinstance(v, (list, dict)):
            v = v.item()
        if isinstance(v, float) and math.isnan(v):
            v = None
        out[k] = v
    return out


def _records(df: pd.DataFrame) -> list[dict]:
    return [_clean(r) for r in df.to_dict("records")]


def open_store(location: str):
    """`mongodb://host:port/db` -> MongoStore, anything else is treated as a folder -> FileStore."""
    if location.startswith(("mongodb://", "mongodb+srv://")):
        return MongoStore(location)
    return FileStore(location)


def utcnow() -> datetime:
    return datetime.now(timezone.utc).replace(microsecond=0, tzinfo=None)
