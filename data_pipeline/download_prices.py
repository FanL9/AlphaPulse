"""Step 1b: download the daily price snapshot.

Main source: Tiingo end-of-day API (raw and split/dividend-adjusted OHLCV,
dividends and split factors). The free plan allows about 50 requests per hour,
so the script waits and retries when it is rate limited, and caches each ticker
so an interrupted run can resume.

Backup source: yfinance, used in the notebook to cross-check Tiingo prices.

Usage:
    python download_prices.py tiingo
    python download_prices.py yfinance
Outputs: data/raw/prices_tiingo.parquet, data/raw/prices_yfinance.parquet
"""
import sys
import time
from pathlib import Path

import pandas as pd
import requests
import yfinance as yf

from config import RAW, START_DATE, TIINGO_API_KEY

CACHE = RAW / "_cache_tiingo"


def tiingo_one(ticker: str, session: requests.Session) -> pd.DataFrame:
    url = f"https://api.tiingo.com/tiingo/daily/{ticker}/prices"
    while True:
        try:
            r = session.get(url, params={"startDate": START_DATE}, timeout=60)
        except requests.RequestException as e:   # network hiccup: wait and retry
            print(f"  connection error at {ticker} ({type(e).__name__}); retrying in 60s", flush=True)
            time.sleep(60)
            continue
        if r.status_code == 429 or "hourly request allocation" in r.text.lower():
            print(f"  rate limited at {ticker}; waiting 10 minutes", flush=True)
            time.sleep(600)
            continue
        r.raise_for_status()
        df = pd.DataFrame(r.json())
        df["date"] = pd.to_datetime(df["date"]).dt.tz_localize(None).dt.normalize()
        df.insert(0, "ticker", ticker)
        return df


def download_tiingo(tickers: list[str]) -> pd.DataFrame:
    CACHE.mkdir(exist_ok=True)
    s = requests.Session()
    s.headers.update({"Content-Type": "application/json", "Authorization": f"Token {TIINGO_API_KEY}"})
    for i, t in enumerate(tickers, 1):
        f = CACHE / f"{t}.parquet"
        if f.exists():
            continue
        df = tiingo_one(t, s)
        df.to_parquet(f, index=False)
        print(f"[{i}/{len(tickers)}] {t}: {len(df)} rows {df.date.min().date()} -> {df.date.max().date()}", flush=True)
        time.sleep(1)
    return pd.concat([pd.read_parquet(CACHE / f"{t}.parquet") for t in tickers], ignore_index=True)


def download_yfinance(tickers: list[str]) -> pd.DataFrame:
    raw = yf.download(tickers, start=START_DATE, auto_adjust=False, actions=True,
                      group_by="ticker", progress=False, threads=True)
    frames = []
    for t in tickers:
        df = raw[t].dropna(how="all").reset_index()
        df.columns = [c.lower().replace(" ", "_") for c in df.columns]
        df.insert(0, "ticker", t)
        frames.append(df)
    out = pd.concat(frames, ignore_index=True)
    out["date"] = pd.to_datetime(out["date"]).dt.tz_localize(None)
    return out


def main():
    source = sys.argv[1] if len(sys.argv) > 1 else "tiingo"
    tickers = pd.read_csv(RAW / "universe.csv").ticker.tolist()
    if source == "tiingo":
        df = download_tiingo(tickers)
    else:
        df = download_yfinance(tickers)
    out = RAW / f"prices_{source}.parquet"
    df.to_parquet(out, index=False)
    print(f"saved {len(df):,} rows, {df.ticker.nunique()} tickers -> {out}")


if __name__ == "__main__":
    main()
