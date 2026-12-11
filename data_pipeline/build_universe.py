"""Step 1a: build the stock universe.

Takes the current S&P 500 constituents (Wikipedia), looks up each company's
market capitalisation (yfinance), drops companies listed after 2015, and keeps
the largest STOCKS_PER_SECTOR companies in each of the 11 GICS sectors.
SPY is added as the market benchmark.

Output: data/raw/universe.csv
"""
import io
import time

import pandas as pd
import requests
import yfinance as yf

from config import RAW, STOCKS_PER_SECTOR, BENCHMARK

# A stock must have traded for at least ~10 years so that the 2010-2020
# training window is not dominated by a handful of tickers.
MAX_FIRST_TRADE_DATE = pd.Timestamp("2015-12-31")

WIKI_URL ="https://en.wikipedia.org/wiki/List_of_S%26P_500_companies"


def load_sp500() -> pd.DataFrame:
    html = requests.get(WIKI_URL, headers={"User-Agent": "Mozilla/5.0"}, timeout=30).text
    table = pd.read_html(io.StringIO(html), attrs={"id": "constituents"})[0]
    table = table.rename(columns={
        "Symbol": "ticker", "Security": "name", "GICS Sector": "sector",
        "GICS Sub-Industry": "sub_industry", "CIK": "cik", "Date added": "date_added",
        "Founded": "founded",
    })
    table["ticker"] = table["ticker"].str.replace(".", "-", regex=False)  # BRK.B -> BRK-B
    table["cik"] = table["cik"].astype(int)
    return table[["ticker", "name", "sector", "sub_industry", "cik", "date_added"]]


def market_caps(tickers: list[str]) -> pd.Series:
    caps = {}
    for i, t in enumerate(tickers, 1):
        for attempt in range(3):
            try:
                caps[t] = yf.Ticker(t).fast_info["market_cap"]
                break
            except Exception:
                time.sleep(2 * (attempt + 1))
        if i % 50 == 0:
            print(f"  market caps: {i}/{len(tickers)}")
    return pd.Series(caps, name="market_cap")


def first_trade_dates(tickers: list[str]) -> pd.Series:
    """First available daily bar per ticker (used to drop recently listed stocks)."""
    hist = yf.download(tickers, period="max", interval="1mo", auto_adjust=True,
                       progress=False, group_by="ticker", threads=True)
    out = {}
    for t in tickers:
        close = hist[t]["Close"].dropna() if t in hist.columns.get_level_values(0) else pd.Series(dtype=float)
        out[t] = close.index.min() if len(close) else pd.NaT
    return pd.Series(out)


def main():
    sp = load_sp500()
    print(f"S&P 500 constituents: {len(sp)} tickers, {sp.sector.nunique()} sectors")
    sp = sp.join(market_caps(sp.ticker.tolist()), on="ticker")
    missing = sp.market_cap.isna().sum()
    print(f"market cap missing for {missing} tickers")
    # One share class per company (e.g. keep GOOGL, drop GOOG)
    sp = sp.sort_values("market_cap", ascending=False).drop_duplicates("cik")
    # Only consider the 20 largest per sector, then require enough price history
    cand = sp.dropna(subset=["market_cap"]).groupby("sector", group_keys=False).head(20).copy()
    cand["first_trade_date"] = cand.ticker.map(first_trade_dates(cand.ticker.tolist()))
    too_short = cand[cand.first_trade_date > MAX_FIRST_TRADE_DATE]
    print(f"excluded (listed after {MAX_FIRST_TRADE_DATE.date()}): {', '.join(too_short.ticker)}")
    picked = (cand[cand.first_trade_date <= MAX_FIRST_TRADE_DATE]
                .groupby("sector", group_keys=False)
                .head(STOCKS_PER_SECTOR)
                .sort_values(["sector", "market_cap"], ascending=[True, False]))
    picked["is_benchmark"] = False
    bench = pd.DataFrame([{"ticker": BENCHMARK, "name": "SPDR S&P 500 ETF Trust", "sector": "Benchmark",
                           "sub_industry": "ETF", "cik": 884394, "date_added": None,
                           "market_cap": None, "is_benchmark": True}])
    universe = pd.concat([picked, bench], ignore_index=True)
    universe["snapshot_date"] = pd.Timestamp.today().normalize().date()
    universe.to_csv(RAW / "universe.csv", index=False)
    print(universe.groupby("sector").ticker.apply(lambda s: ", ".join(s)).to_string())
    print(f"saved {len(universe)} rows -> {RAW / 'universe.csv'}")


if __name__ == "__main__":
    main()
