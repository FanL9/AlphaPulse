"""The S&P 500 stocks of today that the served 5-day model does not cover, read from the point-in-time lake.

The model, the paper fund and the live store keep working on the 99 stocks of data/raw/universe.csv. These functions only
add what the page shows for the other members: names, daily bars, filings, market cap and the ranks of the S&P 500 models.
Everything is read-only, and without a lake every function returns an empty result, so the page falls back to the 99.
"""
from __future__ import annotations

import logging
import threading
import time
from pathlib import Path
from typing import Any, Callable

import pandas as pd

from pit_data.catalog import LakehouseCatalog

ROOT = Path(__file__).resolve().parents[1]
UNIVERSE_FILE = ROOT / "data" / "raw" / "universe.csv"
SIGNALS = ROOT / "data" / "qlib" / "forward_control" / "signals"
# The control group holds a score of every member for every day; its inputs use the corrected market cap.
MODELS = {"ctl_orig_base32": "Base32", "ctl_orig_deepseek_pareto": "DeepSeek-enhanced", "ctl_challenger_ensemble_deepseek": "Ensemble + DeepSeek"}
HEADLINE = "ctl_challenger_ensemble_deepseek"
MEMBER_COLS = ["ticker", "name", "sector", "cik", "security_id"]
# These stocks have yfinance bars throughout; one source for the whole history keeps the adjusted prices consistent
BAR_SQL = """SELECT trade_date AS date, open, high, low, close, adj_open, adj_high, adj_low, adj_close, adj_volume, split_factor, source FROM prices_daily
WHERE security_id = ? QUALIFY ROW_NUMBER() OVER (PARTITION BY trade_date ORDER BY CASE WHEN source LIKE 'yfinance%' THEN 0 ELSE 1 END, ingested_at DESC) = 1 ORDER BY date"""

log = logging.getLogger("current_members")
_CACHE: dict[str, tuple[float, Any]] = {}
_LOCK = threading.RLock()


def _cached(key: str, fn: Callable[[], Any], ttl: float) -> Any:
    with _LOCK:
        hit = _CACHE.get(key)
        if hit and time.time() - hit[0] < ttl:
            return hit[1]
        _CACHE[key] = (time.time(), fn())
        return _CACHE[key][1]


def clear() -> None:
    with _LOCK:
        _CACHE.clear()


def members() -> pd.DataFrame:
    """Members of the index today that are not among the 99: ticker, name, sector, cik, security_id."""
    def build() -> pd.DataFrame:
        try:
            df = LakehouseCatalog().query_df("""
                SELECT m.ticker_at_date AS ticker, s.company_name AS name, m.sector_pit AS sector, CAST(s.cik AS BIGINT) AS cik, m.security_id
                FROM universe_membership m JOIN security_master s USING (security_id)
                WHERE m.universe_id = 'sp500_pit' AND m.effective_to IS NULL ORDER BY ticker""")
        except Exception as exc:
            log.warning("no S&P 500 members from the lake: %s", exc)
            return pd.DataFrame(columns=MEMBER_COLS)
        core = set(pd.read_csv(UNIVERSE_FILE, usecols=["ticker"]).ticker)
        return df[~df.ticker.isin(core)].drop_duplicates("ticker").reset_index(drop=True)
    df = _cached("members", build, 900)
    if df.empty:
        with _LOCK:
            _CACHE.pop("members", None)              # the lake may be in the middle of a rebuild: look again next time
    return df


def member(ticker: str) -> dict[str, Any] | None:
    m = members()
    row = m[m.ticker == ticker.upper()]
    return None if row.empty else row.iloc[0].to_dict()


def daily_bars(ticker: str) -> pd.DataFrame:
    """All daily bars of one of these stocks, adjusted and as traded."""
    m = member(ticker)
    if m is None:
        return pd.DataFrame()
    return _cached(f"bars:{ticker}", lambda: LakehouseCatalog().query_df(BAR_SQL, [m["security_id"]]), 300)


def last_closes() -> pd.DataFrame:
    """The closes of the last sessions (ticker, date, close): what an intraday price is compared with."""
    m = members()
    if m.empty:
        return pd.DataFrame(columns=["ticker", "date", "close"])
    px = LakehouseCatalog().query_df("""
        SELECT security_id, trade_date AS date, close FROM prices_daily
        WHERE CAST(trade_date AS DATE) >= (SELECT MAX(CAST(trade_date AS DATE)) FROM prices_daily) - 10
        QUALIFY ROW_NUMBER() OVER (PARTITION BY security_id, trade_date ORDER BY CASE WHEN source LIKE 'yfinance%' THEN 0 ELSE 1 END, ingested_at DESC) = 1""")
    return px.merge(m[["security_id", "ticker"]], on="security_id")[["ticker", "date", "close"]]


def filings(ticker: str) -> pd.DataFrame:
    """Filings of one stock as of the last lake update, in the layout of the live store."""
    m = member(ticker)
    if m is None:
        return pd.DataFrame()
    df = LakehouseCatalog().query_df("SELECT form, filing_date AS \"filingDate\", report_date AS \"reportDate\", accession_number AS \"accessionNumber\" FROM filings_pit WHERE security_id = ?", [m["security_id"]])
    acc = df.accessionNumber.str.replace("-", "", regex=False)
    return df.assign(url=f"https://www.sec.gov/Archives/edgar/data/{m['cik']}/" + acc + "/")


def market_cap(ticker: str) -> float | None:
    """The latest verified market cap (version 2), or None."""
    m = member(ticker)
    if m is None:
        return None
    df = LakehouseCatalog().query_df("SELECT pit_market_cap_usd AS cap FROM pit_market_cap WHERE security_id = ? ORDER BY trade_date DESC LIMIT 1", [m["security_id"]])
    return float(df.cap.iloc[0]) if len(df) and pd.notna(df.cap.iloc[0]) else None


def xbrl_facts(ticker: str) -> pd.DataFrame:
    """Reported numbers of one stock in the layout of data/raw/fundamentals_xbrl.parquet."""
    m = member(ticker)
    if m is None:
        return pd.DataFrame()
    df = LakehouseCatalog().query_df("""
        SELECT xbrl_tag AS tag, unit, period_start AS start, period_end AS "end", value AS val, form, timezone('America/New_York', published_at) AS filed
        FROM fundamentals_pit WHERE security_id = ?""", [m["security_id"]])
    for c in ("start", "end", "filed"):
        df[c] = pd.to_datetime(df[c], errors="coerce").dt.normalize().astype("datetime64[ns]")
    return df.assign(ticker=ticker.upper())


def ranks() -> pd.DataFrame:
    """Rank of every S&P 500 stock in each model on its latest day: ticker, model, rank, n, date. Rank 1 is the best score."""
    def build() -> pd.DataFrame:
        out = []
        for model in MODELS:
            path = SIGNALS / f"{model}.parquet"
            if path.exists():
                d = pd.read_parquet(path, columns=["date", "ticker", "pred"])
                d = d[(d.date == d.date.max()) & d.pred.notna()]
                out.append(pd.DataFrame({"ticker": d.ticker, "model": model, "rank": d.pred.rank(ascending=False, method="min").astype(int), "n": len(d), "date": d.date}))
        return pd.concat(out, ignore_index=True) if out else pd.DataFrame(columns=["ticker", "model", "rank", "n", "date"])
    return _cached("ranks", build, 120)


def stock_ranks(ticker: str) -> list[dict[str, Any]]:
    r = ranks()
    return [{"model": x.model, "label": MODELS[x.model], "rank": int(x.rank), "n": int(x.n), "date": f"{pd.Timestamp(x.date):%Y-%m-%d}"}
            for x in r[r.ticker == ticker.upper()].itertuples()]
