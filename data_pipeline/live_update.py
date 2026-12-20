"""Daily update of the live data store: prices, SEC filings and factors.

Runs after the US market close on trading days. Each run

  1. downloads the last WINDOW_DAYS calendar days of daily bars for every ticker from Tiingo. The whole window is
     downloaded again each time, so that dividend and split re-adjustments of past prices stay consistent. When
     Tiingo is rate limited or fails, the remaining tickers come from yfinance (the two vendors agreed on 99.96% of
     daily returns in Notebook 2a, Section 3.5). A ticker that fails in both keeps its previous window;
  2. checks SEC EDGAR for new 10-K, 10-Q and 8-K filings and scores each new 10-K / 10-Q with the
     Loughran-McDonald dictionary (filing_text.py); the text of new 10-Ks is kept for the RAG pipeline;
  3. recomputes the 24 factors with factors.py, exactly as in the training data, and stores the latest
     FEATURE_DAYS trading days;
  4. once the final model exists (models/final_model.joblib), logs its 5-day forecast for the latest trading day
     and fills in the realised 5-day return of earlier forecasts, which is the forward test
     (backend/forward_test.py: each stock-day is logged once and never back-filled);
  5. if the RAG document store is configured (MONGO_URI), chunks, embeds and indexes the new 10-K / 10-Q text
     and the latest company news (rag/ingest.py); steps 4 and 5 are optional and cannot break steps 1-3;
  6. writes a log record (sources used, new filings, stale tickers, errors).

While the NYSE is open, a quote job stores the latest price of every stock every QUOTE_SECONDS, as fast as the
Tiingo free plan allows (50 requests an hour, 1,000 a day). One request to Tiingo's IEX endpoint returns all tickers
at once (real-time IEX prices), so the job stays within TIINGO_IEX_PER_HOUR and TIINGO_IEX_PER_DAY requests; when
that budget is used up or Tiingo fails, the prices come from yfinance 5-minute bars (about 15 minutes delayed), at
most once every YF_MIN_SECONDS. Each quote run also checks the paper fund's trailing stops and take-profit levels.
The other S&P 500 stocks (about 400, pit_data/current_members.py) are shown on the page only. Their quotes come from
yfinance every SP500_QUOTE_SECONDS, about 15 minutes delayed: Tiingo's free plan answers for 500 different symbols a
month, fewer than the index has. They are stored apart (quotes_sp500) and reach neither the model nor the paper fund;
their daily bars come from the lake.
An hourly refresh (weekdays 07:05-22:05 New York time) does the same and also checks SEC EDGAR for new filings, so
the page shows filings published during the day. Neither changes the forecasts: the model was trained on daily
closes, so a forecast is made once a day from the final close. If the store is behind the latest final close (a
missed run, or a vendor that had no bar yet), the hourly job runs the full update instead.

With PAPER_FUND_AUTO_REBALANCE=1 the AI fund manager (LLM_MODEL_FUND, else the deep LLM in .env) reviews the paper
fund at live quotes during the session, with the first quote update every AI_REVIEW_SECONDS, using the forecast made
from the previous close, the new prices and the latest news. A review is a check, not an order to trade: keeping
the book unchanged is the default, and a held position is only resized when its weight moves by at least the
fund's rebalance band. The token cost of each review is recorded (AI_USAGE_FILE in the store folder) and no review
starts once the day's cost has reached AI_REVIEW_BUDGET_CNY. A review runs in its own thread; the store lock is held
only while its trades are executed, so quotes and exit checks go on meanwhile. After the close, the daily update
still runs an event-driven review (5 trading days since the last one, idle cash, a regime change, exits) if no
review was made that day.
Only final daily bars are stored: the bar of a session that has not closed yet is dropped.

On the first run the empty store is seeded with the recent part of the frozen snapshot's filing index and tone
scores, so only filings published after the snapshot are downloaded. The snapshot itself is never modified.

Usage:
    python live_update.py                # one update now
    python live_update.py --hourly       # one hourly refresh now (the full update if the store is behind)
    python live_update.py --schedule     # catch up now, then the daily update, the hourly refresh, the quote job
                                         # and the AI fund reviews
The store is a MongoDB URI or a folder, taken from --store or LIVE_STORE in .env.
"""
import argparse
import json
import logging
import os
import sys
import threading
import time
import traceback
from collections import deque
from datetime import date

import pandas as pd
import requests
import yfinance as yf

from config import RAW, PROCESSED, SEC_USER_AGENT, TIINGO_API_KEY, BENCHMARK
from factors import FEATURES, Z_FEATURES, compute_features
from filing_text import download_text, score_text
from live_store import open_store, utcnow
from sec_index import FORMS, COLS, sec_get

sys.path.insert(0, str(RAW.parents[1]))
from backend.market_calendar import TRADING_DAY, last_closed_session  # noqa: E402
from ops.jobs import track  # noqa: E402
from pit_data import current_members  # noqa: E402

WINDOW_DAYS = 550          # calendar days of prices kept (> 1 year needed by the 252-day factors)
FEATURE_DAYS = 10          # most recent trading days written to the features collection
SEED_DAYS = 1100           # filings taken over from the snapshot on the first run
SCORED_FORMS = {"10-K", "10-Q"}
SCHEDULE = {"day_of_week": "mon-fri", "hour": 18, "minute": 30, "timezone": "America/New_York"}
HOURLY = {"day_of_week": "mon-fri", "hour": "7-22", "minute": 5, "timezone": "America/New_York"}
LOCK_STALE_SECONDS = 180   # a scheduler lock whose heartbeat is older than this was left by a stopped scheduler
# Tiingo free plan: 50 requests an hour and 1,000 a day. The quote budget leaves 5 an hour and about 200 a day
# for the other Tiingo calls (the daily update downloads one window per ticker after the close).
TIINGO_IEX_PER_HOUR = 45
TIINGO_IEX_PER_DAY = 800
QUOTE_SECONDS = 3600 // TIINGO_IEX_PER_HOUR        # 80 s: one quote request for all tickers
YF_MIN_SECONDS = 300       # yfinance 5-minute bars change at most every 5 minutes
SP500_QUOTE_SECONDS = 300  # the S&P 500 stocks outside the 99, from the same bars
SP500_AFTER_CLOSE = 20     # minutes: those bars are 15 minutes late, so the last ones arrive after the close
MARKET_OPEN, MARKET_CLOSE = 9 * 60 + 30, 16 * 60 + 5   # New York time; 5 minutes after 16:00 catch the closing print
AI_REVIEW_SECONDS = 70 * 60   # one AI fund review every 70 minutes in the session: 6 a day, about 0.9 CNY with
                              # deepseek-v4-pro (one review: about 10k input and 7.5k output tokens, 0.15 CNY off-peak)
AI_BUDGET_CNY = float(os.getenv("AI_REVIEW_BUDGET_CNY", "1.0"))   # daily cap on the reviews' token cost
AI_USAGE_FILE = "ai_review_usage.jsonl"
# DeepSeek API prices in CNY per million tokens (api-docs.deepseek.com/zh-cn/quick_start/pricing, December 2026):
# (cache-hit input, cache-miss input, output) at peak; off-peak is half price. Peak: weekdays 09:00-12:00 and
# 14:00-18:00 Beijing time. Other models are costed at deepseek-v4-pro prices (an upper bound).
LLM_PRICES_CNY = {"deepseek-v4-pro": (0.30, 9.0, 27.0), "deepseek-flash": (0.04, 2.0, 8.0)}

log = logging.getLogger("live_update")
NEW_FILING_TEXT: list[tuple[dict, str]] = []     # (filing row, plain text) downloaded in the current run
AI_BUSY = threading.Lock()                        # at most one AI fund review at a time
AI_LAST = {"at": 0.0}                             # start time of the latest AI fund review
RUN_LOCK = threading.Lock()                       # the daily and the hourly job never write at the same time


class RateLimited(Exception):
    pass


# ----------------------------------------------------------------------- prices
def tiingo_window(session: requests.Session, ticker: str, start: str) -> pd.DataFrame:
    r = session.get(f"https://api.tiingo.com/tiingo/daily/{ticker}/prices", params={"startDate": start}, timeout=60)
    if r.status_code == 429 or "request allocation" in r.text.lower():
        raise RateLimited(ticker)
    r.raise_for_status()
    df = pd.DataFrame(r.json())
    df["date"] = pd.to_datetime(df["date"]).dt.tz_localize(None).dt.normalize()
    df.insert(0, "ticker", ticker)
    return df


def yfinance_window(tickers: list[str], start: str) -> dict[str, pd.DataFrame]:
    """Download from yfinance and convert to Tiingo's column layout."""
    raw = yf.download(tickers, start=start, auto_adjust=False, actions=True, group_by="ticker",
                      progress=False, threads=True)
    out = {}
    for t in tickers:
        if t not in raw.columns.get_level_values(0):
            continue
        d = raw[t].dropna(how="all").reset_index()
        d.columns = [c.lower().replace(" ", "_") for c in d.columns]
        if d.empty:
            continue
        f = d.adj_close / d.close      # yfinance close is split-adjusted only; adj_close also includes dividends
        out[t] = pd.DataFrame({
            "ticker": t, "date": pd.to_datetime(d.date).dt.tz_localize(None),
            "open": d.open, "high": d.high, "low": d.low, "close": d.close, "volume": d.volume,
            "adjOpen": d.open * f, "adjHigh": d.high * f, "adjLow": d.low * f, "adjClose": d.adj_close,
            "adjVolume": d.volume, "divCash": d.dividends, "splitFactor": d.stock_splits.replace(0, 1)})
    return out


def valid_window(df: pd.DataFrame, last: pd.Timestamp) -> bool:
    return (len(df) > 0 and df.close.gt(0).all() and df.adjClose.gt(0).all()
            and not df.date.duplicated().any() and df.date.max() <= last)


def final_bars(df: pd.DataFrame, last: pd.Timestamp) -> pd.DataFrame:
    """Drop the bar of a session that has not closed yet (yfinance returns one during trading hours)."""
    return df[df.date <= last].reset_index(drop=True)


def update_prices(store, tickers: list[str]) -> dict:
    start = (pd.Timestamp(date.today()) - pd.Timedelta(days=WINDOW_DAYS)).strftime("%Y-%m-%d")
    last = last_closed_session()
    got, failed = {}, []
    if TIINGO_API_KEY:
        s = requests.Session()
        s.headers.update({"Content-Type": "application/json", "Authorization": f"Token {TIINGO_API_KEY}"})
        for i, t in enumerate(tickers):
            try:
                df = final_bars(tiingo_window(s, t, start), last)
                if valid_window(df, last):
                    got[t] = df.assign(source="tiingo")
                    continue
            except RateLimited:
                log.info("Tiingo rate limit reached after %d tickers; switching to yfinance", i)
                break
            except (requests.RequestException, ValueError, KeyError) as e:
                log.warning("Tiingo failed for %s: %s", t, e)
            time.sleep(0.5)
    rest = [t for t in tickers if t not in got]
    if rest:
        try:
            for t, df in yfinance_window(rest, start).items():
                df = final_bars(df, last)
                if valid_window(df, last):
                    got[t] = df.assign(source="yfinance")
        except Exception as e:                                 # yfinance raises many exception types
            log.warning("yfinance failed: %s", e)
    failed = [t for t in tickers if t not in got]
    if BENCHMARK not in got:
        raise RuntimeError("no prices for the SPY benchmark from either source; the store was left unchanged")
    if got:
        store.replace_tickers("prices", pd.concat(got.values(), ignore_index=True))
    sources = pd.Series({t: d.source.iloc[0] for t, d in got.items()}).value_counts().to_dict()
    log.info("prices: %s; failed: %s", sources, failed or "none")
    return {"price_sources": sources, "price_failures": failed}


class RequestBudget:
    """Requests made to one vendor in the last hour and the last day, so a free plan's limits are never hit."""

    def __init__(self, per_hour: int, per_day: int):
        self.per_hour, self.per_day, self.calls = per_hour, per_day, deque()

    def available(self) -> bool:
        now = time.time()
        while self.calls and now - self.calls[0] > 86400:
            self.calls.popleft()
        last_hour = sum(1 for t in self.calls if now - t <= 3600)
        return last_hour < self.per_hour and len(self.calls) < self.per_day

    def spend(self) -> None:
        self.calls.append(time.time())


TIINGO_IEX = RequestBudget(TIINGO_IEX_PER_HOUR, TIINGO_IEX_PER_DAY)
YF_LAST = {"at": 0.0}       # time of the last yfinance quote download


def tiingo_quotes(tickers: list[str]) -> dict[str, tuple[float, pd.Timestamp]]:
    """Real-time IEX price of every ticker in one Tiingo request: {ticker: (price, time)}."""
    TIINGO_IEX.spend()
    r = requests.get("https://api.tiingo.com/iex/", params={"tickers": ",".join(tickers), "token": TIINGO_API_KEY},
                     timeout=30)
    if r.status_code == 429:
        raise RateLimited("Tiingo IEX")
    r.raise_for_status()
    out = {}
    for q in r.json():
        price, at = q.get("tngoLast") or q.get("last"), q.get("lastSaleTimestamp") or q.get("timestamp")
        if q.get("ticker") and price and at:
            out[q["ticker"].upper()] = (float(price), pd.Timestamp(at))
    return out


def yfinance_quotes(tickers: list[str], shared: bool = True) -> dict[str, tuple[float, pd.Timestamp]]:
    """Latest yfinance 5-minute bar of every ticker (about 15 minutes delayed): {ticker: (price, time)}."""
    if shared:                  # the pause between two downloads counts for the 99 only
        YF_LAST["at"] = time.time()
    raw = yf.download(tickers, period="1d", interval="5m", auto_adjust=False, group_by="ticker", prepost=False,
                      progress=False, threads=True)
    have = set(raw.columns.get_level_values(0)) if len(raw) else set()
    out = {}
    for t in tickers:
        close = raw[t]["Close"].dropna() if t in have else pd.Series(dtype=float)
        if not close.empty:
            at = pd.Timestamp(close.index[-1])
            out[t] = (float(close.iloc[-1]), at.tz_localize("America/New_York") if at.tzinfo is None else at)
    return out


def update_quotes(store, tickers: list[str]) -> dict:
    """Latest intraday price of every ticker with the change from the previous session's close: Tiingo IEX
    (real time) within the request budget, otherwise yfinance 5-minute bars. Only shown on the page and used by the
    paper fund's exit rules; the model never uses it."""
    got, source = {}, {}
    if TIINGO_API_KEY and TIINGO_IEX.available():
        try:
            got = tiingo_quotes(tickers)
            source = dict.fromkeys(got, "Tiingo IEX (real time)")
        except Exception as e:                          # rate limit, network or vendor error: fall back below
            log.warning("Tiingo IEX quotes failed: %s", e)
    rest = [t for t in tickers if t not in got]
    if rest and time.time() - YF_LAST["at"] >= YF_MIN_SECONDS:
        try:
            yq = yfinance_quotes(rest)
            got.update(yq)
            source.update(dict.fromkeys(yq, "yfinance 5-minute bars (about 15 minutes delayed)"))
        except Exception as e:                          # yfinance raises many exception types
            log.warning("yfinance quotes failed: %s", e)
    if not got:
        return {"quotes": 0, "quote_time": None, "quote_failures": sorted(tickers)}
    rows = quote_rows(got, source, store.read("prices")[["ticker", "date", "close"]])
    store.upsert("quotes", pd.DataFrame(rows))
    latest = max(r["quote_time"] for r in rows)
    log.info("quotes: %d of %d tickers (%s), latest %s UTC", len(rows), len(tickers),
             ", ".join(f"{n} {s.split(' ')[0]}" for s, n in pd.Series(source).value_counts().items()), latest)
    return {"quotes": len(rows), "quote_time": latest, "quote_failures": sorted(set(tickers) - set(got))}


def quote_rows(got: dict[str, tuple[float, pd.Timestamp]], source: dict[str, str], prices: pd.DataFrame) -> list[dict]:
    """Quotes with their change from the previous session's close (`prices`: ticker, date, close)."""
    prices = prices.assign(date=pd.to_datetime(prices.date))
    prices = prices[prices.date >= prices.date.max() - pd.Timedelta(days=30)]
    rows, now = [], utcnow()
    for t, (price, at) in got.items():
        at = at.tz_convert("America/New_York")
        session = at.tz_localize(None).normalize()
        before = prices[(prices.ticker == t) & (prices.date < session)].sort_values("date")
        prev = before.iloc[-1] if len(before) else None
        # the change is given only against the session just before (not when the store is still behind)
        prev_ok = prev is not None and prev.date == session - TRADING_DAY
        rows.append({"ticker": t, "price": price, "quote_time": at.tz_convert("UTC").tz_localize(None),
                     "session_date": session, "prev_date": prev.date if prev is not None else None,
                     "prev_close": float(prev.close) if prev is not None else None,
                     "change": price / float(prev.close) - 1 if prev_ok else None,
                     "source": source[t], "fetched_at": now})
    return rows


def update_sp500_quotes(store) -> dict:
    """Latest prices of the S&P 500 stocks outside the 99 (see the module docstring)."""
    tickers = current_members.members().ticker.tolist()
    got = yfinance_quotes(tickers, shared=False) if tickers else {}
    if got:
        rows = quote_rows(got, dict.fromkeys(got, "yfinance 5-minute bars (about 15 minutes delayed)"), current_members.last_closes())
        store.upsert("quotes_sp500", pd.DataFrame(rows))
        log.info("S&P 500 quotes: %d of %d tickers", len(rows), len(tickers))
    return {"quotes_sp500": len(got), "asked": len(tickers)}


# ---------------------------------------------------------------------- filings
def seed_filings(store) -> None:
    """Copy the recent part of the frozen snapshot into an empty store."""
    if not store.read("filings").empty:
        return
    cutoff = pd.Timestamp(date.today()) - pd.Timedelta(days=SEED_DAYS)
    idx = pd.read_parquet(RAW / "filings_index.parquet")
    scores = pd.read_parquet(PROCESSED / "filing_sentiment.parquet")
    store.upsert("filings", idx[idx.filingDate >= cutoff].drop_duplicates("accessionNumber"))
    store.upsert("filing_scores", scores[(scores.filingDate >= cutoff) & (scores.status == "ok")])
    log.info("seeded the store with snapshot filings since %s", cutoff.date())


def recent_filings(session: requests.Session, ticker: str, cik: int) -> pd.DataFrame:
    sub = sec_get(session, f"https://data.sec.gov/submissions/CIK{cik:010d}.json")
    df = pd.DataFrame(sub["filings"]["recent"])
    df = df[[c for c in COLS if c in df.columns]]
    df = df[df.form.isin(FORMS)].copy()
    df.insert(0, "cik", cik)
    df.insert(0, "ticker", ticker)
    return df


def update_filings(store, universe: pd.DataFrame) -> dict:
    seed_filings(store)
    known = set(store.read("filings").get("accessionNumber", pd.Series(dtype=str)))
    s = requests.Session()
    s.headers.update({"User-Agent": SEC_USER_AGENT, "Accept-Encoding": "gzip, deflate"})
    frames, errors = [], []
    for row in universe.itertuples():
        try:
            frames.append(recent_filings(s, row.ticker, int(row.cik)))
        except Exception as e:
            errors.append(row.ticker)
            log.warning("SEC index failed for %s: %s", row.ticker, e)
    idx = pd.concat(frames, ignore_index=True)
    cutoff = (pd.Timestamp(date.today()) - pd.Timedelta(days=SEED_DAYS)).strftime("%Y-%m-%d")
    new = idx[~idx.accessionNumber.isin(known) & (idx.filingDate >= cutoff)].drop_duplicates("accessionNumber").copy()
    new["filingDate"] = pd.to_datetime(new.filingDate)
    new["reportDate"] = pd.to_datetime(new.reportDate, errors="coerce")
    new["acceptanceDateTime"] = pd.to_datetime(new.acceptanceDateTime, errors="coerce", utc=True)
    acc = new.accessionNumber.str.replace("-", "", regex=False)
    new["url"] = ("https://www.sec.gov/Archives/edgar/data/" + new.cik.astype(str) + "/" + acc + "/"
                  + new.primaryDocument)
    store.upsert("filings", new)

    scored = set(store.read("filing_scores").get("accessionNumber", pd.Series(dtype=str)))
    todo = new[new.form.isin(SCORED_FORMS) & ~new.accessionNumber.isin(scored)]
    rows, texts = [], []
    for r in todo.to_dict("records"):
        text, status = download_text(r["url"])
        keep = {k: r[k] for k in ["ticker", "cik", "form", "filingDate", "reportDate", "acceptanceDateTime",
                                  "accessionNumber", "url"]}
        if text is None:
            log.warning("could not download %s %s (%s)", r["ticker"], r["form"], status)
            continue                       # not stored, so the next run tries again
        rows.append({**keep, "status": status, **score_text(text, r["form"])})
        if r["form"] == "10-K":
            texts.append({**keep, "text": text})
        NEW_FILING_TEXT.append((keep, text))           # handed to the RAG step after this one
    store.upsert("filing_scores", pd.DataFrame(rows))
    store.upsert("filing_text", pd.DataFrame(texts))
    counts = new.form.value_counts().to_dict()
    log.info("filings: %d new %s, %d scored", len(new), counts, len(rows))
    return {"new_filings": counts, "filings_scored": len(rows), "filing_index_failures": errors}


def update_rag(news: bool = True) -> dict:
    """Chunk, embed and index new 10-K/10-Q text and, in the daily run, recent news (rag/ingest.py). Optional: the
    price and factor update does not depend on it, so a missing dependency or an error here is only logged."""
    try:
        from rag.ingest import atlas_configured, daily, get_store, ingest_filings
    except ImportError as e:
        return {"rag": f"skipped ({e})"}
    if news:
        out = daily(list(NEW_FILING_TEXT))
    elif not atlas_configured():
        out = {"rag": "skipped (MONGO_URI not set)"}
    else:
        out = {"rag_filing_chunks": ingest_filings(list(NEW_FILING_TEXT), get_store())}
    log.info("rag: %s", out)
    return out


# --------------------------------------------------------------------- features
def update_features(store, universe: pd.DataFrame) -> dict:
    prices = store.read("prices")
    feat = compute_features(prices.drop(columns="source"), store.read("filing_scores"), store.read("filings"))
    days = sorted(feat.date.unique())[-FEATURE_DAYS:]
    feat = feat[feat.date.isin(days)]
    clusters = (pd.read_parquet(PROCESSED / "model_dataset.parquet", columns=["ticker", "risk_cluster"])
                .drop_duplicates("ticker"))
    source = prices.drop_duplicates("ticker").set_index("ticker").source
    out = (feat[["ticker", "date", "was_missing", "adjClose"] + FEATURES + Z_FEATURES]
           .merge(universe[["ticker", "sector"]], on="ticker", how="left")
           .merge(clusters, on="ticker", how="left")
           .assign(price_source=lambda d: d.ticker.map(source), updated_at=utcnow()))
    store.upsert("features", out)
    latest = out[out.date == out.date.max()]
    stale = sorted(latest.loc[latest.was_missing, "ticker"])
    log.info("features: %d rows for %s .. %s; stale tickers on the latest day: %s",
             len(out), pd.Timestamp(days[0]).date(), pd.Timestamp(days[-1]).date(), stale or "none")
    return {"data_through": pd.Timestamp(days[-1]), "stale_tickers": stale}


def update_predictions(store) -> dict:
    """Forecasts of the final model for the new feature days, and the realised returns of earlier forecasts
    (backend/forward_test.py). Skipped until the Model Selection Agent has saved the final model."""
    from backend.forward_test import daily
    out = daily(store)
    log.info("predictions: %s", out)
    return out


# -------------------------------------------------------------------------- run
def run_update(location: str) -> dict:
    with RUN_LOCK, track("daily_update", "Daily update after the close", link="#/datacenter") as job:
        record = _run_update(location)
        if record["status"] != "ok":
            job.fail(str(record.get("error")))
        return record


def _run_update(location: str) -> dict:
    store = open_store(location)
    universe = pd.read_csv(RAW / "universe.csv")
    record = {"started_at": utcnow(), "status": "ok"}
    NEW_FILING_TEXT.clear()
    try:
        record.update(update_prices(store, universe.ticker.tolist()))
        record.update(update_filings(store, universe[~universe.is_benchmark]))
        record.update(update_features(store, universe))
    except Exception as e:
        record.update(status="failed", error=f"{type(e).__name__}: {e}")
        log.error("update failed:\n%s", traceback.format_exc())
    if record["status"] == "ok":          # forecasts need today's factors
        try:
            record.update(update_predictions(store))
        except Exception as e:
            record["prediction_error"] = f"{type(e).__name__}: {e}"
            log.error("prediction logging failed (prices and factors are unaffected):\n%s", traceback.format_exc())
        try:
            from portfolio.paper_fund import mark_to_market
            px_all = store.read("prices")
            preds = store.read("predictions")
            latest_fc = latest_forecasts(preds)
            if not px_all.empty:
                st_f = mark_to_market(store, px_all, universe[~universe.is_benchmark], forecasts=latest_fc, check_stops=True)
                record["paper_fund_equity"] = st_f.get("equity")
                record["paper_fund_exits"] = int(st_f.get("exits_since_review") or 0)
                if os.getenv("PAPER_FUND_AUTO_REBALANCE", "0").lower() in ("1", "true", "yes") and latest_fc is not None:
                    from portfolio.paper_fund import DEFAULT_CONFIG, ai_review_reasons
                    from portfolio.risk import market_regime
                    reg = market_regime(px_all)["regime"]
                    floor = float((st_f.get("regime_cash_floors") or DEFAULT_CONFIG["regime_cash_floors"]).get(reg, 0.0))
                    reasons = ai_review_reasons(st_f, str(st_f.get("last_mtm_date")), reg, floor)
                    record["paper_fund_review_reasons"] = reasons
                    if reasons:                     # event driven: only when something calls for a review
                        from agents.fund_manager import run_ai_rebalance
                        from agents.fund_manager import manager_config
                        try:
                            res = run_ai_rebalance(store, latest_fc, px_all, universe[~universe.is_benchmark],
                                                   store.read("filings"),
                                                   instruction="Review triggered by: " + "; ".join(reasons))
                        finally:
                            record_ai_usage(location, manager_config()["model"], "after close")
                        record["paper_fund_rebalance_trades"] = len(res.get("trades") or [])
        except Exception as e:
            record["paper_fund_error"] = f"{type(e).__name__}: {e}"
            log.error("paper fund daily MTM failed (prices and forecasts are unaffected):\n%s", traceback.format_exc())
    try:
        record.update(update_rag())
    except Exception as e:
        record["rag_error"] = f"{type(e).__name__}: {e}"
        log.error("RAG update failed (prices and factors are unaffected):\n%s", traceback.format_exc())
    try:
        from pit_data.pipeline import run_pit_pipeline
        with track("lake_rebuild", "Rebuild of the point-in-time lake", need_gb=5.5, proceed=True, link="#/datacenter"):
            pit_res = run_pit_pipeline(mode="incremental", use_cache=True, tiingo_max_calls=15, fetch_openfigi=False)
        record["pit_snapshot_id"] = (pit_res.get("snapshot") or {}).get("snapshot_id")
        record["pit_dq_status"] = (pit_res.get("dq_summary") or {}).get("overall_status")
        log.info("PIT Lakehouse incremental sync succeeded: %s (DQ=%s)", record["pit_snapshot_id"], record["pit_dq_status"])
    except Exception as e:
        record["pit_sync_error"] = f"{type(e).__name__}: {e}"
        log.error("PIT Lakehouse incremental sync failed (core update unaffected):\n%s", traceback.format_exc())
    qlib_url = os.getenv("QLIB_ENGINE_URL", "").strip().rstrip("/")
    if qlib_url:
        try:
            r = requests.post(f"{qlib_url}/internal/data/sync", json={"force_full": False}, timeout=180)
            if r.ok:
                payload = r.json()
                record["qlib_data_version"] = payload.get("qlib_data_version") or payload.get("data_version")
                log.info("Qlib incremental sync succeeded: %s", record["qlib_data_version"])
            else:
                record["qlib_sync_error"] = f"HTTP {r.status_code}: {r.text[:200]}"
                log.warning("Qlib incremental sync returned %s", r.status_code)
        except Exception as e:
            record["qlib_sync_error"] = f"{type(e).__name__}: {e}"
            log.warning("Qlib incremental sync skipped/failed (core update unaffected): %s", e)
    # Phase 4 Forward Shadow Daily Update (zero-retrain, zero-LLM, idempotent)
    if os.getenv("FORWARD_SHADOW_ENABLED", "1").lower() not in ("0", "false", "no"):
        try:
            from data_pipeline.run_daily_forward_shadow import run_daily_forward_shadow

            fwd_res = run_daily_forward_shadow(trigger_source="live_update_post_close")
            record["forward_shadow_status"] = fwd_res.get("status")
            record["forward_shadow_run_id"] = fwd_res.get("run_id")
            log.info("Forward shadow post-close update finished: %s (%s)", fwd_res.get("status"), fwd_res.get("run_id"))
        except Exception as e:
            record["forward_shadow_error"] = f"{type(e).__name__}: {e}"
            log.error("Forward shadow post-close update failed (core update unaffected):\n%s", traceback.format_exc())
    record["finished_at"] = utcnow()
    store.log({k: (str(v) if isinstance(v, (dict, list)) else v) for k, v in record.items()})
    return record


def ai_auto() -> bool:
    return os.getenv("PAPER_FUND_AUTO_REBALANCE", "0").lower() in ("1", "true", "yes")


def latest_forecasts(preds: pd.DataFrame) -> pd.DataFrame | None:
    """Forecasts of the latest date, from one model (the one with the longest forecast record if several logged)."""
    if preds is None or preds.empty or "date" not in preds.columns:
        return None
    fc = preds[preds.date == preds.date.max()].copy()
    if "model_id" in fc.columns and fc.model_id.nunique() > 1:
        counts = preds.model_id.value_counts()
        fc = fc[fc.model_id == max(fc.model_id.unique(), key=lambda m: counts.get(m, 0))]
    return fc


def llm_cost_cny(model: str, usage: dict, when: pd.Timestamp | None = None) -> float:
    """Cost of one LLM call in CNY from its token usage (see LLM_PRICES_CNY)."""
    hit, miss, out = LLM_PRICES_CNY.get(model, LLM_PRICES_CNY["deepseek-v4-pro"])
    bj = (when or pd.Timestamp.now(tz="UTC")).tz_convert("Asia/Shanghai")
    peak = bj.dayofweek < 5 and (9 <= bj.hour < 12 or 14 <= bj.hour < 18)
    cached = usage.get("cached_input", 0)
    cost = (cached * hit + (usage.get("input", 0) - cached) * miss + usage.get("output", 0) * out) / 1e6
    return cost if peak else cost / 2


def record_ai_usage(location: str, model: str, kind: str) -> float:
    """Append the token usage of the latest AI review to AI_USAGE_FILE; returns its cost in CNY."""
    from agents.common import LAST_USAGE
    now = pd.Timestamp.now(tz="UTC")
    cost = llm_cost_cny(model, LAST_USAGE, now)
    if not location.startswith("mongodb"):
        with open(os.path.join(location, AI_USAGE_FILE), "a") as f:
            f.write(json.dumps({"at": f"{now:%Y-%m-%dT%H:%M:%SZ}", "day": f"{now.tz_convert('America/New_York'):%Y-%m-%d}",
                                "kind": kind, "model": model, **LAST_USAGE, "cost_cny": round(cost, 4)}) + "\n")
    return cost


def ai_spent_today(location: str) -> tuple[float, float, float]:
    """(CNY spent on AI reviews in today's New York trading day, cost of the latest review, its time in epoch s)."""
    path = os.path.join(location, AI_USAGE_FILE)
    if location.startswith("mongodb") or not os.path.exists(path):
        return 0.0, 0.0, 0.0
    rows = [json.loads(line) for line in open(path) if line.strip()]
    if not rows:
        return 0.0, 0.0, 0.0
    today = f"{pd.Timestamp.now(tz='America/New_York'):%Y-%m-%d}"
    return (sum(r["cost_cny"] for r in rows if r["day"] == today), rows[-1]["cost_cny"],
            pd.Timestamp(rows[-1]["at"]).timestamp())


def ai_review_at_quotes(location: str) -> None:
    """One AI fund-manager review at the latest quotes (runs in its own thread; see the module docstring)."""
    from agents.fund_manager import manager_config, run_ai_rebalance
    from portfolio.paper_fund import _load_state
    try:
        store = open_store(location)
        universe = pd.read_csv(RAW / "universe.csv")
        q = store.read("quotes")
        quotes = {r["ticker"]: r for r in q.to_dict("records")} if not q.empty and "ticker" in q.columns else {}
        fc = latest_forecasts(store.read("predictions"))
        if not quotes or fc is None:
            return
        st = _load_state(store, "ai_alpha_1m") or {}
        reasons = [f"scheduled intraday check at the latest quotes (every {AI_REVIEW_SECONDS // 60} minutes). This is "
                   "a check, not an order to trade: keep every holding at its current weight unless the new prices, "
                   "news or risk numbers clearly call for a change"]
        if st.get("exits_since_review"):
            reasons.append(f"{st['exits_since_review']} stop / take-profit exits since the last review")
        started = time.time()
        try:
            res = run_ai_rebalance(store, fc, store.read("prices"), universe[~universe.is_benchmark],
                                   store.read("filings"), quotes=quotes, refresh_news=True, execute_lock=RUN_LOCK,
                                   instruction="Review triggered by: " + "; ".join(reasons))
        finally:
            cost = record_ai_usage(location, manager_config()["model"], "intraday")
        trades = res.get("trades") or []
        log.info("AI fund review: %d trades in %.0f s, cost %.3f CNY (%s)", len(trades), time.time() - started, cost,
                 ", ".join(f"{t['side']} {t['ticker']} {t['shares']}" for t in trades) or "hold")
    except Exception:
        log.error("AI fund review failed:\n%s", traceback.format_exc())
    finally:
        AI_BUSY.release()


def start_ai_review(location: str) -> None:
    """Start an AI review in the background when it is due and the day's budget allows another one."""
    if not ai_auto() or time.time() - AI_LAST["at"] < AI_REVIEW_SECONDS:
        return
    spent, last, last_at = ai_spent_today(location)
    if time.time() - last_at < AI_REVIEW_SECONDS:     # e.g. after a restart: the last review is still recent
        AI_LAST["at"] = last_at
        return
    if spent + max(last, 0.05) > AI_BUDGET_CNY:
        return
    if AI_BUSY.acquire(blocking=False):
        AI_LAST["at"] = time.time()
        threading.Thread(target=ai_review_at_quotes, args=[location], name="ai_review", daemon=True).start()


def behind(store) -> bool:
    """True when the last update failed or its data ends before the latest final close."""
    last = store.last_log() or {}
    through = last.get("data_through")
    return last.get("status") != "ok" or through is None or pd.Timestamp(through) < last_closed_session()


def update_paper_fund_intraday(store, universe: pd.DataFrame) -> dict:
    """Hourly: trailing stops and take profit of the paper fund at the latest quotes (exits only, no LLM)."""
    from portfolio.paper_fund import intraday_review
    q = store.read("quotes")
    quotes = {r["ticker"]: r for r in q.to_dict("records")} if not q.empty and "ticker" in q.columns else {}
    if not quotes:
        return {"paper_fund_intraday": "no quotes"}
    return intraday_review(store, store.read("prices"), universe[~universe.is_benchmark], quotes)


def market_open(now=None, extra_minutes: int = 0) -> bool:
    """True on an NYSE trading day between MARKET_OPEN and MARKET_CLOSE (plus `extra_minutes`) New York time."""
    now = pd.Timestamp.now(tz="America/New_York") if now is None else pd.Timestamp(now).tz_convert("America/New_York")
    minutes = now.hour * 60 + now.minute
    return TRADING_DAY.is_on_offset(now.tz_localize(None).normalize()) and MARKET_OPEN <= minutes < MARKET_CLOSE + extra_minutes


def run_quotes(location: str) -> dict | None:
    """Quote job while the market is open: latest prices and the paper fund's exit rules (no log record).
    Skipped while the daily or hourly job runs, and when the store is behind (the hourly job catches up)."""
    if not market_open() or not RUN_LOCK.acquire(timeout=30):     # the S&P 500 quotes hold the lock for a few seconds
        return None
    new_quotes = False
    try:
        store = open_store(location)
        if behind(store):
            return None
        universe = pd.read_csv(RAW / "universe.csv")
        record = update_quotes(store, universe.ticker.tolist())
        if record["quotes"]:
            try:
                record.update(update_paper_fund_intraday(store, universe))
            except Exception:
                log.error("paper fund check failed:\n%s", traceback.format_exc())
            new_quotes = True
        return record
    except Exception:
        log.error("quote job failed:\n%s", traceback.format_exc())
        return None
    finally:
        RUN_LOCK.release()
        if new_quotes:                            # after the lock is released: the review needs it to trade
            start_ai_review(location)


def run_sp500_quotes(location: str) -> dict | None:
    """Quotes of the other S&P 500 stocks. Takes the same lock, because two yfinance downloads must not overlap."""
    if not market_open(extra_minutes=SP500_AFTER_CLOSE) or not RUN_LOCK.acquire(timeout=30):
        return None
    try:
        return update_sp500_quotes(open_store(location))
    except Exception:
        log.error("S&P 500 quote job failed (the 99 stocks are unaffected):\n%s", traceback.format_exc())
        return None
    finally:
        RUN_LOCK.release()


def run_hourly(location: str) -> dict:
    """Hourly refresh: latest prices and new filings, or the full update when the store is behind."""
    store = open_store(location)
    if behind(store):
        log.info("the store is behind the latest close (%s): running the full update", last_closed_session().date())
        return run_update(location)
    with RUN_LOCK:
        universe = pd.read_csv(RAW / "universe.csv")
        record = {"started_at": utcnow(), "status": "ok"}
        NEW_FILING_TEXT.clear()
        for name, step in [("quotes", lambda: update_quotes(store, universe.ticker.tolist())),
                           ("filings", lambda: update_filings(store, universe[~universe.is_benchmark])),
                           # exits only in the regular session: pre-market IEX prints are thin
                           ("paper_fund", lambda: update_paper_fund_intraday(store, universe) if market_open()
                                          else {"paper_fund_intraday": "market closed"}),
                           ("rag", lambda: update_rag(news=False))]:
            try:                                  # each step on its own: one failing source does not stop the rest
                record.update(step())
            except Exception as e:
                record.update({"status": "partial", f"{name}_error": f"{type(e).__name__}: {e}"})
                log.error("hourly %s step failed:\n%s", name, traceback.format_exc())
        record["finished_at"] = utcnow()
        store.log({k: (str(v) if isinstance(v, (dict, list)) else v) for k, v in record.items()}, name="hourly_log")
        return record


class SchedulerLock:
    """At most one scheduler per folder store: a lock file with a heartbeat, so that the lock of a stopped
    scheduler expires after LOCK_STALE_SECONDS. (With MongoDB a single updater container runs the schedule.)"""

    def __init__(self, location: str):
        self.path = None if location.startswith("mongodb") else os.path.join(location, "scheduler.lock")

    def acquire(self) -> bool:
        if self.path is None:
            return True
        try:
            with open(self.path) as f:
                held = json.load(f)
            if held["pid"] != os.getpid() and time.time() - held["beat"] < LOCK_STALE_SECONDS:
                return False
        except (OSError, ValueError, KeyError):
            pass
        self.beat()
        return True

    def held_by_other(self) -> bool:
        """True when another live scheduler (fresh heartbeat) updates this folder store."""
        if self.path is None:
            return False
        try:
            with open(self.path) as f:
                held = json.load(f)
            return held["pid"] != os.getpid() and time.time() - held["beat"] < LOCK_STALE_SECONDS
        except (OSError, ValueError, KeyError):
            return False

    def beat(self) -> None:
        if self.path:
            tmp = f"{self.path}.{os.getpid()}"
            with open(tmp, "w") as f:
                json.dump({"pid": os.getpid(), "beat": time.time()}, f)
            os.replace(tmp, self.path)

    def release(self) -> None:
        try:
            if self.path:
                os.remove(self.path)
        except OSError:
            pass


def run_scheduler(location: str) -> None:
    from apscheduler.schedulers.blocking import BlockingScheduler
    from apscheduler.triggers.cron import CronTrigger
    lock = SchedulerLock(location)
    if not lock.acquire():
        log.info("another scheduler is already updating %s; not starting a second one", location)
        return
    sched = BlockingScheduler(timezone="UTC")
    sched.add_job(run_update, CronTrigger(**SCHEDULE), args=[location], id="daily", coalesce=True,
                  max_instances=1, misfire_grace_time=3 * 3600)
    sched.add_job(run_hourly, CronTrigger(**HOURLY), args=[location], id="hourly", coalesce=True,
                  max_instances=1, misfire_grace_time=1800)
    sched.add_job(run_quotes, "interval", seconds=QUOTE_SECONDS, args=[location], id="quotes", coalesce=True,
                  max_instances=1, misfire_grace_time=QUOTE_SECONDS)
    sched.add_job(run_sp500_quotes, "interval", seconds=SP500_QUOTE_SECONDS, args=[location], id="quotes_sp500", coalesce=True,
                  max_instances=1, misfire_grace_time=SP500_QUOTE_SECONDS)
    sched.add_job(lock.beat, "interval", seconds=60, id="heartbeat")
    try:
        run_hourly(location)                      # catch up now: the full update if the store is behind
        log.info("quotes every %d s while the NYSE is open (%02d:%02d-%02d:%02d New York time)", QUOTE_SECONDS,
                 *divmod(MARKET_OPEN, 60), *divmod(MARKET_CLOSE, 60))
        for job in sched.get_jobs():
            if job.id not in ("heartbeat", "quotes", "quotes_sp500"):
                log.info("next %s run: %s", job.id, job.trigger.get_next_fire_time(None, pd.Timestamp.now(tz="UTC")))
        sched.start()
    finally:
        lock.release()


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--store", default=os.getenv("LIVE_STORE", "mongodb://localhost:27017/swe402"),
                   help="MongoDB URI or folder for the live store")
    p.add_argument("--schedule", action="store_true", help="keep running: daily update after the close, hourly refresh")
    p.add_argument("--hourly", action="store_true", help="one hourly refresh (the full update if the store is behind)")
    p.add_argument("--skip-if-scheduler", action="store_true",
                   help="with --hourly: do nothing when a running scheduler (e.g. inside the app) already updates "
                        "the store; used by the Windows scheduled task so that two processes never write at once")
    args = p.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    logging.getLogger("apscheduler").setLevel(logging.WARNING)     # no log line for every heartbeat
    if args.skip_if_scheduler and SchedulerLock(args.store).held_by_other():
        log.info("a running scheduler already updates %s; skipping this run", args.store)
        return
    if args.schedule:
        run_scheduler(args.store)
    elif args.hourly:
        print(run_hourly(args.store))
    else:
        rec = run_update(args.store)
        print({k: v for k, v in rec.items()})


if __name__ == "__main__":
    main()
