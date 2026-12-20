"""FastAPI back end of the SWE402 Quantitative Stock Forecaster, FinRAG & Multi-Agent Risk/Portfolio System.

Endpoints
    GET  /api/health                         liveness check
    GET  /api/status                         data freshness, model & walk-forward test summary, live market regime
    GET  /api/regime                         market volatility, breadth, dispersion & signal-health regime gate
    GET  /api/quotes                         latest intraday price: the 99 every 80 s, the other S&P 500 stocks every 5 min
    GET  /api/universe                       the 99 stocks with sector and latest forecast; ?scope=sp500 adds the other members
    GET  /api/sp500/{ticker}                 ranks of one stock in the S&P 500 models
    GET  /api/prices/{ticker}                adjusted daily bars since 2010 (snapshot + live window)
    GET  /api/forecasts                      latest 5-day forecast of every stock, ranked
    GET  /api/forecast/{ticker}              forecast, uncertainty band, chart path and factor contributions
    POST /api/predict                        forecast and uncertainty band of the final model for new input values
    GET  /api/filings/{ticker}               latest SEC filings with Loughran-McDonald tone
    GET  /api/xbrl/{ticker}                  point-in-time SEC XBRL financials, margins, cash flows & valuation
    GET  /api/catalysts/{ticker}             15-min on-demand live news refresh, catalyst tags & sentiment impulse
    GET  /api/risk/{ticker}                  quantitative risk firewall (VaR/CVaR, stop-loss) & Kelly position sizing
    GET  /api/portfolio/optimize             cross-sectional HRP / Mean-Variance / Inv-Vol portfolio optimizer
    GET  /api/portfolio/backtest             walk-forward net-of-cost equity curve & institutional performance metrics
    GET  /api/orders                         simulated paper orders logged by the agent action tool
    GET  /api/forward-test                   realised performance of the logged forecasts
    GET  /api/forward-test/progress          open forecasts so far: realised after k of 5 days vs forecast x k/5
    POST /api/ask                            cited answer from SEC filings, XBRL facts and live news (RAG)
    POST /api/analyze/{ticker}               start multi-agent analysis for a user request (background job)
    GET  /api/analyze/jobs/{job_id}          state of that job, with step events and final analysis
    GET  /api/analyze/jobs/{job_id}/stream   Server-Sent Events (SSE) real-time stream of agent reasoning steps
    GET  /api/analyses/{ticker}              latest stored analyses of a stock
    GET  /api/memos/{analysis_id}            download Markdown institutional investment & risk memo
"""
from __future__ import annotations

import ast
import json
import logging
import math
import subprocess
import sys
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager
from datetime import date, datetime, timezone
from functools import lru_cache

import numpy as np
import pandas as pd
import requests
from fastapi import Body, FastAPI, HTTPException, Query
from fastapi.middleware.gzip import GZipMiddleware
from fastapi.responses import JSONResponse, PlainTextResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from backend import config as C
from alpha_factors import INST_FACTOR_LABELS  # noqa: E402 (backend.config puts data_pipeline on sys.path)
from backend import forward_test as FT
from backend import ops_routes, research_client
from backend.market_calendar import last_closed_session, next_trading_days
from live_store import open_store
from ops.http_guard import SameOriginOnly, safe_id
from ops.jobs import track
from pit_data import current_members

log = logging.getLogger("backend")
_UPDATER: dict = {"process": None}


@asynccontextmanager
async def lifespan(_app):
    """Start the updater's schedule in a child process when RUN_UPDATER=1, and warm the caches in the background."""
    if C.RUN_UPDATER:
        folder = None if C.LIVE_STORE.startswith("mongodb") else store().folder
        out = open(folder / "updater.log", "a") if folder else None
        _UPDATER["process"] = subprocess.Popen(
            [sys.executable, str(C.ROOT / "data_pipeline" / "live_update.py"), "--schedule", "--store", C.LIVE_STORE],
            cwd=C.ROOT, stdout=out, stderr=subprocess.STDOUT if out else None)
        log.info("updater started (pid %s)", _UPDATER["process"].pid)
    ops_routes.start_monitor(C.LIVE_STORE)
    research_client.autostart = True          # the Qlib engine starts when the Research Lab first needs it
    threading.Thread(target=warm_caches, daemon=True, name="warm-caches").start()
    yield
    p = _UPDATER["process"]
    if p is not None and p.poll() is None:
        p.terminate()


app = FastAPI(title="SWE402 Quantitative Stock Forecaster & Multi-Agent Risk API", version="2.0", lifespan=lifespan,
              description="5-day return forecasts, FinRAG/XBRL intelligence, multi-agent risk firewall and portfolio optimization for 99 US large-cap stocks. " + C.DISCLAIMER)
app.add_middleware(GZipMiddleware, minimum_size=2000)
app.add_middleware(SameOriginOnly)


@app.middleware("http")
async def revalidate_page_files(request, call_next):
    response = await call_next(request)
    if not request.url.path.startswith("/api"):
        response.headers["Cache-Control"] = "no-cache"
    return response


FACTOR_LABELS = {
    "ret_1d": "1-day return", "ret_5d": "5-day return", "ret_20d": "20-day return", "ret_60d": "60-day return",
    "ret_120d": "120-day return", "mom_12_1": "12-month momentum (skipping the last month)",
    "vol_20d": "20-day volatility", "vol_60d": "60-day volatility", "vol_ratio": "Volatility ratio (20d / 60d)",
    "beta_60d": "Market beta (60 days)", "hl_range_20d": "Average daily high-low range (20 days)",
    "rsi_14": "RSI (14 days)", "dist_52w_high": "Distance to the 52-week high",
    "volume_ratio": "Volume ratio (5d / 60d)", "log_dollar_vol": "Dollar volume (liquidity)",
    "resid_ret_20d": "Stock-specific 20-day return (beta-adjusted)",
    "lm_negative": "Negative words in the latest 10-K/10-Q", "lm_positive": "Positive words in the latest 10-K/10-Q",
    "lm_uncertainty": "Uncertainty words in the latest 10-K/10-Q",
    "lm_litigious": "Litigious words in the latest 10-K/10-Q", "lm_net_tone": "Net tone of the latest 10-K/10-Q",
    "lm_neg_change": "Change in negative tone since the previous report",
    "days_since_filing": "Days since the latest 10-K/10-Q", "n_8k_30d": "8-K event filings in the last 30 days",
    **INST_FACTOR_LABELS,
}
AGENT_LABELS = {
    "agent_1": "Downside market sensitivity (120 days, sector-neutral)",
    "agent_2": "Change in negative tone x recent intraday moves",
    "agent_3": "Net filing tone minus intraday drift (sector-neutral)",
    "agent_4": "Sensitivity to large market moves (120 days)",
    "agent_5": "Trend efficiency of the 20-day return",
    "agent_6": "Volume on up days minus down days (20 days)",
    "agent_7": "Intraday reversal x unusual 8-K activity",
    "agent_8": "Share of up days (60 days)",
}


# ----------------------------------------------------------------------------- helpers
@lru_cache(maxsize=1)
def store():
    import os, socket
    explicit = os.getenv("LIVE_STORE")
    if explicit and not explicit.startswith(("mongodb://", "mongodb+srv://")):
        return open_store(explicit)
    if C.LIVE_STORE.startswith(("mongodb://localhost:27017", "mongodb://127.0.0.1:27017")):
        try:
            with socket.create_connection(("127.0.0.1", 27017), timeout=0.3):
                pass
        except OSError:
            return open_store(str(C.ROOT / "data" / "live_store_local"))
    try:
        from pymongo import MongoClient
        probe = MongoClient(C.LIVE_STORE, serverSelectionTimeoutMS=1500, connectTimeoutMS=1500)
        probe.admin.command("ping")
        return open_store(C.LIVE_STORE)
    except Exception:
        if explicit:
            log.warning("Configured MongoDB LIVE_STORE unreachable (%s); falling back to local FileStore", explicit)
        return open_store(str(C.ROOT / "data" / "live_store_local"))


_CACHE: dict = {}
_CACHE_LOCKS: dict = {}
_CACHE_GUARD = threading.Lock()
_REFRESHING: set = set()


def _key_lock(key: str) -> threading.Lock:
    with _CACHE_GUARD:
        return _CACHE_LOCKS.setdefault(key, threading.Lock())


def _refresh(key: str, fn) -> None:
    try:
        with _key_lock(key):
            _CACHE[key] = (time.time(), fn())
    except Exception:
        log.exception("background refresh of %s failed; the previous value is kept", key)
    finally:
        with _CACHE_GUARD:
            _REFRESHING.discard(key)


def cached(key: str, fn, ttl: float = C.CACHE_SECONDS):
    """Value of fn(), rebuilt after `ttl` seconds without making a request wait for it (stale-while-revalidate).

    When the value is older than `ttl`, the old value is returned at once and one background thread rebuilds it.
    Only the first call for a key (after a server start) waits for fn(), and calls arriving during that first build
    wait for the same build instead of each starting their own."""
    hit = _CACHE.get(key)
    if hit:
        if time.time() - hit[0] >= ttl:
            with _CACHE_GUARD:
                start = key not in _REFRESHING
                _REFRESHING.add(key)
            if start:
                threading.Thread(target=_refresh, args=(key, fn), daemon=True, name=f"refresh:{key}").start()
        return hit[1]
    with _key_lock(key):
        hit = _CACHE.get(key)
        if hit:
            return hit[1]
        value = fn()
        _CACHE[key] = (time.time(), value)
        return value


def warm_caches() -> None:
    """Build the slow shared values right after the server starts, so the first visitor does not wait for them."""
    t0 = time.time()
    steps = [("forecasts", lambda: latest_forecasts()), ("regime", lambda: current_regime()),
             ("freshness", lambda: freshness()), ("status", lambda: status()),
             ("xbrl tables", lambda: __import__("rag.xbrl_facts", fromlist=["_pit_tables"])._pit_tables())]
    for name, step in steps:
        try:
            step()
        except Exception:
            log.exception("warm-up step %s failed", name)
    log.info("caches warmed in %.1f s", time.time() - t0)


def clean(value):
    """Make pandas / numpy values JSON-safe: NaN -> null, timestamps -> ISO strings."""
    if isinstance(value, dict):
        return {k: clean(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [clean(v) for v in value]
    if isinstance(value, pd.DataFrame):
        return clean(value.to_dict("records"))
    if value is None or value is pd.NaT:
        return None
    if isinstance(value, (pd.Timestamp, np.datetime64, datetime, date)):
        ts = pd.Timestamp(value)
        return None if pd.isna(ts) else (ts.strftime("%Y-%m-%d") if ts == ts.normalize() else ts.isoformat())
    if hasattr(value, "item") and not isinstance(value, (str, bytes)):
        value = value.item()
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def ok(payload) -> JSONResponse:
    return JSONResponse(clean(payload))


@lru_cache(maxsize=1)
def universe() -> pd.DataFrame:
    u = pd.read_csv(C.UNIVERSE_FILE)
    return u[~u.is_benchmark][["ticker", "name", "sector", "sub_industry"]].reset_index(drop=True)


def check_ticker(ticker: str) -> str:
    t = ticker.upper()
    if t not in set(universe().ticker):
        if current_members.member(t) is not None:
            raise HTTPException(404, f"{t} has no 5-day forecast: the served model covers 99 stocks. Its ranks in the S&P 500 models are shown instead.")
        raise HTTPException(404, f"{ticker} is not one of the 99 stocks covered by the model.")
    return t


def check_member(ticker: str) -> str:
    """One of the 99, or another S&P 500 stock: prices, filings, financials and news exist for both."""
    t = ticker.upper()
    if t not in set(universe().ticker) and current_members.member(t) is None:
        raise HTTPException(404, f"{ticker} is not in the S&P 500 list of this app.")
    return t


def model_meta() -> dict | None:
    meta_file = C.MODEL_FILE.with_suffix(".json")
    return cached("model_meta", lambda: json.loads(meta_file.read_text()) if meta_file.exists() else None, ttl=30.0)


@lru_cache(maxsize=1)
def test_share_up() -> float | None:
    f = C.TEST_PREDICTIONS
    return float((pd.read_parquet(f, columns=["y"]).y > 0).mean()) if f.exists() else None


def factor_label(col: str) -> str:
    if col in INST_FACTOR_LABELS:
        return INST_FACTOR_LABELS[col]
    name = col[2:] if col.startswith("z_") else col
    return AGENT_LABELS.get(name) or FACTOR_LABELS.get(name, name)


def combined_prices(days_tail: int = 420) -> pd.DataFrame:
    """Merged trailing daily prices (snapshot + live store) across all 99 stocks + SPY for risk & portfolio math."""
    def build():
        frames = []
        if C.SNAPSHOT_PRICES.exists():
            sp = pd.read_parquet(C.SNAPSHOT_PRICES, columns=["ticker", "date", "adjOpen", "adjHigh", "adjLow", "adjClose", "adjVolume"])
            sp["date"] = pd.to_datetime(sp.date).dt.tz_localize(None).dt.normalize()
            cutoff = sp.date.max() - pd.Timedelta(days=days_tail * 2)
            frames.append(sp[sp.date >= cutoff])
        live = store().read("prices")
        if not live.empty:
            cols = [c for c in ["ticker", "date", "adjOpen", "adjHigh", "adjLow", "adjClose", "adjVolume"] if c in live.columns]
            lv = live[cols].copy()
            lv["date"] = pd.to_datetime(lv.date).dt.tz_localize(None).dt.normalize()
            frames.append(lv)
        if not frames:
            return pd.DataFrame()
        df = pd.concat(frames, ignore_index=True).drop_duplicates(["ticker", "date"], keep="last")
        return df.sort_values(["ticker", "date"]).reset_index(drop=True)
    return cached("combined_prices", build, ttl=60.0)


def latest_forecasts() -> pd.DataFrame:
    """The current model's forecasts for its latest logged day (or computed from the stored window / snapshot)."""
    def build():
        meta = model_meta()
        if meta is None:
            return pd.DataFrame()
        from research.model_selection.serving import apply_dynamic_capm
        mid = FT.model_id(meta)
        logged = store().read("predictions")
        mine = logged[logged.model_id == mid] if not logged.empty and "model_id" in logged.columns else pd.DataFrame()
        if not mine.empty:
            mine = mine.assign(date=pd.to_datetime(mine.date))
            day_df = mine[mine.date == mine.date.max()].assign(logged=True).reset_index(drop=True)
            return apply_dynamic_capm(day_df, window_features(), combined_prices())
        if not store().read("prices").empty:
            return FT.forecast_rows(store(), FT.load_bundle()).assign(logged=False)
        # Fallback before first live update: compute from the frozen snapshot's latest trading window
        if C.SNAPSHOT_PRICES.exists():
            from factors import compute_features
            px = pd.read_parquet(C.SNAPSHOT_PRICES)
            px["date"] = pd.to_datetime(px.date).astype("datetime64[ns]")
            px = px[px.date >= px.date.max() - pd.Timedelta(days=550)].copy()
            tone = pd.read_parquet(C.ROOT / "data" / "processed" / "filing_sentiment.parquet")
            fl = pd.read_parquet(C.ROOT / "data" / "raw" / "filings_index.parquet")
            feat = compute_features(px, tone, fl)
            feat = feat[~feat.was_missing].reset_index(drop=True)
            bundle = FT.load_bundle()
            sec = FT.sectors()
            from research.model_selection.serving import model_inputs, predict as serve_predict
            out = serve_predict(feat, px, sec, [feat.date.max()], bundle, filings=fl)
            f_fn = FT.model_fn(bundle)
            X = model_inputs(feat, px, sec, meta, out[["date", "ticker"]], filings=fl)
            base = f_fn(X)
            for j, c in enumerate(meta["columns"]):
                X0 = X.copy()
                X0[:, j] = 0.0
                out[f"c_{c}"] = base - f_fn(X0)
                if c.startswith(("agent_", "inst_")):
                    out[c] = X[:, j]
            out["market_part"] = out["market_drift"]
            close_s = feat.set_index(["date", "ticker"]).adjClose
            out["close"] = close_s.reindex(pd.MultiIndex.from_frame(out[["date", "ticker"]])).to_numpy()
            out["rank"] = out.groupby("date")["alpha"].rank(ascending=False, method="min").astype(int)
            out["n_stocks"] = out.groupby("date").ticker.transform("size")
            return out.assign(model_id=mid, horizon_days=C.HORIZON, logged=False)
        return pd.DataFrame()
    return cached("latest_forecasts", build)


def _log_user_request(endpoint: str, ticker: str | None, request_text: str, summary: str, extra: dict | None = None) -> None:
    doc = {
        "request_id": uuid.uuid4().hex[:16],
        "created_at": datetime.now(timezone.utc).replace(tzinfo=None).isoformat(),
        "endpoint": endpoint,
        "ticker": ticker,
        "user_request": request_text,
        "response_summary": summary[:500],
        **(extra or {}),
    }
    try:
        s = store()
        if hasattr(s, "db"):
            s.db["user_requests"].insert_one(doc)
        else:
            with open(s.folder / "user_requests.jsonl", "a", encoding="utf-8") as fh:
                fh.write(json.dumps(doc, default=str) + "\n")
    except Exception:
        pass


# ----------------------------------------------------------------------------- endpoints
@app.get("/api/health")
def health():
    return {"status": "ok"}


def parse_logged(v):
    if isinstance(v, str) and v[:1] in "{[":
        try:
            return ast.literal_eval(v)
        except (ValueError, SyntaxError):
            pass
    return v


@lru_cache(maxsize=1)
def schedule_triggers() -> dict:
    from apscheduler.triggers.cron import CronTrigger
    from live_update import HOURLY, SCHEDULE
    return {"daily_update": CronTrigger(**SCHEDULE), "hourly_refresh": CronTrigger(**HOURLY)}


def freshness() -> dict:
    last = store().last_log() or {}
    hourly = store().last_log("hourly_log") or {}
    quotes_df = store().read("quotes")
    latest_close = last_closed_session()
    through = pd.Timestamp(last["data_through"]) if last.get("data_through") is not None else None
    now = pd.Timestamp.now(tz="UTC")
    nxt = {k: t.get_next_fire_time(None, now) for k, t in schedule_triggers().items()}
    return {
        "latest_close": latest_close, "behind": through is None or through < latest_close,
        "quotes_at": pd.to_datetime(quotes_df.quote_time).max() if "quote_time" in quotes_df else None,
        "last_refresh": {k: parse_logged(hourly.get(k)) for k in ["started_at", "finished_at", "status", "quotes",
                                                                  "new_filings"]} if hourly else None,
        "schedule": {"daily_update": "weekdays 18:30 New York time (forecasts from the final close)",
                     "hourly_refresh": "weekdays 07:05-22:05 New York time (latest prices and new filings)",
                     "quotes": "every 80 s while the NYSE is open (Tiingo IEX real time, within the free plan's "
                               "50 requests an hour; yfinance 5-minute bars as fallback)",
                     "quotes_sp500": "every 5 min for the other S&P 500 stocks (yfinance, about 15 minutes delayed)",
                     "updater": "in this app" if C.RUN_UPDATER else "separate updater service"},
        "next": {k: v.astimezone(timezone.utc).replace(tzinfo=None) if v else None for k, v in nxt.items()}}


def current_regime() -> dict:
    def build():
        from portfolio.risk import market_regime
        px = combined_prices()
        ft_eval = FT.evaluation(store(), FT.model_id(model_meta()) if model_meta() else None)
        rec_ic = (ft_eval.get("summary") or {}).get("mean_rank_ic")
        if rec_ic is None and C.TEST_RESULTS.exists():
            tr = json.loads(C.TEST_RESULTS.read_text())
            rec_ic = tr["results"][tr["chosen"]]["pooled"].get("rank_IC")
        return market_regime(px, recent_ic=rec_ic)
    return cached("current_regime", build, ttl=60.0)


@app.get("/api/regime")
def get_regime():
    return ok(current_regime())


@app.get("/api/status")
def status():
    last = store().last_log() or {}
    meta = model_meta()
    test = None
    if C.TEST_RESULTS.exists():
        tr = json.loads(C.TEST_RESULTS.read_text())
        if tr.get("chosen") in tr.get("results", {}):
            r = tr["results"][tr["chosen"]]
            test = {"period": tr["test_period"], "years": tr["years"], "rank_ic_by_year": r["per_year"]["rank_IC"],
                    "pooled": {k: r["pooled"].get(k) for k in ["rank_IC", "R2_oos", "hit_rate", "long_short_bp"]},
                    "share_up": test_share_up()}
    fc = latest_forecasts()
    upd = {k: parse_logged(last.get(k)) for k in ["started_at", "finished_at", "status", "price_sources",
                                                  "price_failures", "stale_tickers", "new_filings", "predictions",
                                                  "error"]}
    return ok({
        "data_through": last.get("data_through") or (fc.date.max() if len(fc) else None),
        "last_update": upd, **freshness(),
        "forecast_date": fc.date.max() if len(fc) else None,
        "forecasts_logged": bool(fc.logged.iloc[0]) if len(fc) else None,
        "regime": current_regime(),
        "model": None if meta is None else {
            "id": FT.model_id(meta), "version": meta.get("version", 1),
            "candidate": meta.get("candidate"), "model": meta["model"], "feature_set": meta["feature_set"],
            "n_inputs": len(meta["columns"]), "components": meta["components"], "trained_on": meta["trained_on"],
            "band": {k: meta.get("band", {}).get(k) for k in ["calibrated_on", "test_coverage"]}},
        "test": test, "horizon_days": C.HORIZON, "disclaimer": C.DISCLAIMER})


@app.get("/api/quotes")
def quotes():
    q, more = store().read("quotes"), store().read("quotes_sp500")
    cols = ["ticker", "price", "change", "prev_close", "prev_date", "session_date", "quote_time", "source"]
    at = None if q.empty else pd.to_datetime(q.quote_time).max()
    frames = [d[cols] for d in (q, more) if len(d)]
    if not frames:
        return ok({"quotes": [], "quotes_at": None})
    return ok({"quotes": pd.concat(frames, ignore_index=True).drop_duplicates("ticker").sort_values("ticker"), "quotes_at": at})


@app.get("/api/universe")
def get_universe(scope: str = Query("model", pattern="^(model|sp500)$", description="model: the 99 stocks with a forecast; sp500: every member of the index")):
    u = universe()
    fc = latest_forecasts()
    if len(fc):
        u = u.merge(fc[["ticker", "pred_ret_5d", "rank"]], on="ticker", how="left")
    if scope == "sp500":
        more = current_members.members()[["ticker", "name", "sector"]]
        r = current_members.ranks()
        r = r[r.model == current_members.HEADLINE][["ticker", "rank", "n"]].rename(columns={"rank": "sp500_rank", "n": "sp500_n"})
        u = pd.concat([u.assign(has_forecast=True), more.assign(has_forecast=False)], ignore_index=True).merge(r, on="ticker", how="left")
    return ok(u.sort_values(["sector", "ticker"]))


@app.get("/api/sp500/{ticker}")
def sp500_ranks(ticker: str):
    """Rank of one stock in the three S&P 500 models of the control group. A rank orders stocks; it is not a return."""
    t = check_member(ticker)
    return ok({"ticker": t, "has_forecast": t in set(universe().ticker), "models": current_members.stock_ranks(t), "headline": current_members.HEADLINE})


BAR_COLS = ["adjOpen", "adjHigh", "adjLow", "adjClose", "adjVolume"]


@lru_cache(maxsize=1)
def snapshot_prices() -> dict:
    if not C.SNAPSHOT_PRICES.exists():
        return {}
    p = pd.read_parquet(C.SNAPSHOT_PRICES, columns=["ticker", "date"] + BAR_COLS)
    p["date"] = pd.to_datetime(p.date).astype("datetime64[ns]")
    return {t: d.drop(columns="ticker").sort_values("date").reset_index(drop=True) for t, d in p.groupby("ticker")}


def price_history(t: str) -> tuple[pd.DataFrame, str | None]:
    def build():
        if current_members.member(t) is not None:
            bars = current_members.daily_bars(t)
            names = {"adj_open": "adjOpen", "adj_high": "adjHigh", "adj_low": "adjLow", "adj_close": "adjClose", "adj_volume": "adjVolume"}
            return bars.rename(columns=names)[["date"] + BAR_COLS], "lake (yfinance)"
        live = store().read("prices", ticker=t)
        source = live.source.iloc[-1] if len(live) and "source" in live.columns else None
        if len(live):
            live = live.assign(date=pd.to_datetime(live.date).astype("datetime64[ns]"))[["date"] + BAR_COLS]
            live = live.sort_values("date").reset_index(drop=True)
        snap = snapshot_prices().get(t)
        if snap is None or snap.empty:
            return live, source
        if live.empty:
            return snap, "snapshot"
        both = snap.merge(live, on="date", suffixes=("_s", ""))
        price_k = (both.adjClose / both.adjClose_s).median() if len(both) else 1.0
        vol_k = (both.adjVolume / both.adjVolume_s.replace(0, np.nan)).median() if len(both) else 1.0
        old = snap[snap.date < live.date.min()].copy()
        old[["adjOpen", "adjHigh", "adjLow", "adjClose"]] *= price_k
        old["adjVolume"] *= vol_k if np.isfinite(vol_k) else 1.0
        return pd.concat([old, live], ignore_index=True), source
    return cached(f"history:{t}", build)


@app.get("/api/prices/{ticker}")
def prices(ticker: str, days: int | None = Query(None, ge=5, le=10000)):
    t = check_member(ticker)
    px, source = price_history(t)
    if px.empty:
        raise HTTPException(503, "No prices yet. Run the daily update first.")
    if days:
        px = px.tail(days)
    bars = px.rename(columns={"adjOpen": "open", "adjHigh": "high", "adjLow": "low", "adjClose": "close",
                              "adjVolume": "volume"})
    bars[["open", "high", "low", "close"]] = bars[["open", "high", "low", "close"]].round(4)
    bars["volume"] = bars.volume.round(0)
    return ok({"ticker": t, "source": source, "adjusted": True, "first_date": bars.date.iloc[0],
               "bars": bars})


@app.get("/api/forecasts")
def forecasts():
    fc = latest_forecasts()
    if fc.empty:
        raise HTTPException(503, "No forecasts yet: the final model or the live data is missing.")
    out = fc.merge(universe(), on="ticker", how="left").sort_values("rank")
    out["stock_alpha_5d"] = out["alpha"] if "alpha" in out.columns else (out.pred_ret_5d - out.market_part)
    out["market_drift"] = out["market_drift"] if "market_drift" in out.columns else out["market_part"]
    cols = [
        "rank", "ticker", "name", "sector", "pred_ret_5d", "stock_alpha_5d",
        "market_drift", "beta_60d", "spy_drift_5d",
        "lo80", "hi80", "lo95", "hi95", "pred_rank_pct", "close",
    ]
    cols = [c for c in cols if c in out.columns]
    return ok({"date": fc.date.max(), "model_id": fc.model_id.iloc[0], "logged": bool(fc.logged.iloc[0]),
               "n_stocks": len(fc), "horizon_days": C.HORIZON, "forecasts": out[cols], "disclaimer": C.DISCLAIMER})


def window_features() -> pd.DataFrame:
    def build():
        if not store().read("prices").empty:
            return FT.window(store())[0]
        from factors import compute_features
        px = pd.read_parquet(C.SNAPSHOT_PRICES)
        px["date"] = pd.to_datetime(px.date).astype("datetime64[ns]")
        px = px[px.date >= px.date.max() - pd.Timedelta(days=550)].copy()
        tone = pd.read_parquet(C.ROOT / "data" / "processed" / "filing_sentiment.parquet")
        fl = pd.read_parquet(C.ROOT / "data" / "raw" / "filings_index.parquet")
        feat = compute_features(px, tone, fl)
        return feat[~feat.was_missing].reset_index(drop=True)
    return cached("window_features", build)


def forecasts_on(as_of=None) -> pd.DataFrame:
    if as_of is not None:
        try:
            as_of = pd.Timestamp(as_of)
        except ValueError:
            raise HTTPException(422, f"as_of must be a date (YYYY-MM-DD), not {as_of!r}.")
        as_of = as_of.tz_convert(None) if as_of.tzinfo else as_of
    latest = latest_forecasts()
    if as_of is None or (len(latest) and as_of >= latest.date.max()):
        return latest
    if model_meta() is None:
        return pd.DataFrame()
    w = window_features()
    full = w.mom_12_1.notna().groupby(w.date).mean() > 0.5
    days = pd.DatetimeIndex(sorted(full.index[full]))
    if days.empty or as_of < days[0]:
        first = f"{days[0]:%Y-%m-%d}" if len(days) else "none yet"
        raise HTTPException(404, f"as_of {as_of:%Y-%m-%d} is too early: forecasts can be rebuilt only from ({first}).")
    day = days[days <= as_of][-1]

    def build():
        from research.model_selection.serving import apply_dynamic_capm
        mid = FT.model_id(model_meta())
        logged = store().read("predictions")
        if not logged.empty and "model_id" in logged.columns:
            mine = logged[(logged.model_id == mid) & (pd.to_datetime(logged.date) == day)]
            if not mine.empty:
                day_df = mine.assign(date=pd.to_datetime(mine.date), logged=True).reset_index(drop=True)
                return apply_dynamic_capm(day_df, w, combined_prices())
        if not store().read("prices").empty:
            return FT.forecast_rows(store(), FT.load_bundle(), dates=[day]).assign(logged=False)
        px = pd.read_parquet(C.SNAPSHOT_PRICES)
        px["date"] = pd.to_datetime(px.date).astype("datetime64[ns]")
        px = px[px.date >= px.date.max() - pd.Timedelta(days=550)].copy()
        fl = pd.read_parquet(C.ROOT / "data" / "raw" / "filings_index.parquet")
        bundle = FT.load_bundle()
        meta = bundle["meta"]
        sec = FT.sectors()
        from research.model_selection.serving import model_inputs, predict as serve_predict
        out = serve_predict(w, px, sec, [day], bundle, filings=fl)
        f_fn = FT.model_fn(bundle)
        X = model_inputs(w, px, sec, meta, out[["date", "ticker"]], filings=fl)
        base = f_fn(X)
        for j, c in enumerate(meta["columns"]):
            X0 = X.copy()
            X0[:, j] = 0.0
            out[f"c_{c}"] = base - f_fn(X0)
            if c.startswith(("agent_", "inst_")):
                out[c] = X[:, j]
        out["market_part"] = out["market_drift"]
        close_s = w.set_index(["date", "ticker"]).adjClose
        out["close"] = close_s.reindex(pd.MultiIndex.from_frame(out[["date", "ticker"]])).to_numpy()
        out["rank"] = out.groupby("date")["alpha"].rank(ascending=False, method="min").astype(int)
        out["n_stocks"] = out.groupby("date").ticker.transform("size")
        return out.assign(model_id=mid, horizon_days=C.HORIZON, logged=False)
    return cached(f"forecasts@{day:%Y-%m-%d}", build)


def forecast_payload(ticker: str, as_of=None, top: int = 8) -> dict:
    t = check_ticker(ticker)
    fc = forecasts_on(as_of)
    if fc.empty or t not in set(fc.ticker):
        raise HTTPException(503, f"No forecast for {t} on that day (no fresh price, or no model yet).")
    r = fc[fc.ticker == t].iloc[0]
    meta = model_meta()
    contrib = pd.DataFrame([{"input": c, "label": factor_label(c), "contribution": r[f"c_{c}"],
                             "formula": (meta.get("agent_formulas") or {}).get(c)} for c in meta["columns"]])
    contrib = contrib.reindex(contrib.contribution.abs().sort_values(ascending=False).index)
    feats = store().read("features", ticker=t)
    frow = feats[pd.to_datetime(feats.date) == r.date] if "date" in feats else feats
    if frow.empty:
        w = window_features()
        frow = w[(w.ticker == t) & (w.date == r.date)]
    z = {} if frow.empty else {c[2:]: frow.iloc[0][c] for c in frow.columns if c.startswith("z_")}
    raw = {} if frow.empty else {c: frow.iloc[0][c] for c in FACTOR_LABELS if c in frow.columns}
    days = next_trading_days(r.date, C.HORIZON)
    k = np.arange(1, C.HORIZON + 1)
    sig = r.sigma_5d / np.sqrt(C.HORIZON)
    q = meta.get("band", {})
    path = pd.DataFrame({"date": days, "forecast": r.close * (1 + r.pred_ret_5d * k / C.HORIZON)})
    for level, (lo, hi) in {"80": ("q10", "q90"), "95": ("q025", "q975")}.items():
        if lo in q:
            path[f"lo{level}"] = r.close * (1 + r.pred_ret_5d * k / C.HORIZON + q[lo] * sig * np.sqrt(k))
            path[f"hi{level}"] = r.close * (1 + r.pred_ret_5d * k / C.HORIZON + q[hi] * sig * np.sqrt(k))
    rng = raw.get("hl_range_20d")
    rng = float(rng) if rng is not None and np.isfinite(rng) else 0.0
    path["open"] = np.r_[r.close, path.forecast.to_numpy()[:-1]]
    body = (path.forecast - path.open).abs()
    wick = np.maximum(0.0, rng * path.forecast - body) / 2
    path["high"] = np.maximum(path.open, path.forecast) + wick
    path["low"] = np.minimum(path.open, path.forecast) - wick
    mkt_drift = float(r["market_drift"]) if "market_drift" in r.index and pd.notna(r["market_drift"]) else float(r.market_part)
    stock_alpha = float(r["alpha"]) if "alpha" in r.index and pd.notna(r["alpha"]) else float(r.pred_ret_5d - mkt_drift)
    beta_val = float(r["beta_60d"]) if "beta_60d" in r.index and pd.notna(r["beta_60d"]) else None
    spy_drift_val = float(r["spy_drift_5d"]) if "spy_drift_5d" in r.index and pd.notna(r["spy_drift_5d"]) else None
    return clean({
        "ticker": t, **universe().set_index("ticker").loc[t, ["name", "sector"]].to_dict(),
        "as_of": r.date, "close": r.close, "horizon_days": C.HORIZON, "target_date": days[-1],
        "pred_ret_5d": r.pred_ret_5d, "band80": [r.get("lo80"), r.get("hi80")], "band95": [r.get("lo95"), r.get("hi95")],
        "rank": r["rank"], "n_stocks": r.n_stocks, "percentile": r.pred_rank_pct,
        "market_part": mkt_drift, "market_drift": mkt_drift, "beta_60d": beta_val, "spy_drift_5d": spy_drift_val,
        "stock_part": stock_alpha,
        "contributions": contrib.head(top), "other_contribution": contrib.contribution.iloc[top:].sum(),
        "factors_z": z, "factors_raw": raw, "path": path, "model_id": r.model_id, "logged": bool(r.logged),
        "in_sample": bool(pd.Timestamp(r.date) <= pd.Timestamp(meta["trained_on"][1])),
        "price_source": None if frow.empty else frow.iloc[0].get("price_source"), "disclaimer": C.DISCLAIMER})


@app.get("/api/forecast/{ticker}")
def forecast(ticker: str, top: int = Query(8, ge=1, le=45),
             as_of: str | None = Query(None, description="YYYY-MM-DD: the forecast made on that day")):
    return ok(forecast_payload(ticker, as_of, top))


class PredictRequest(BaseModel):
    inputs: dict[str, float | None] = Field(
        ..., description="input name -> value for the saved final model; missing or null inputs default to 0")
    vol_60d: float | None = Field(None, gt=0, description="60-day daily return volatility for 80%/95% bands")
    ticker: str | None = Field(None, max_length=10)
    beta_60d: float | None = Field(None, ge=0.0, le=5.0, description="optional 60-day market beta (clipped to [0.2, 2.5])")
    as_of: str | None = Field(None, description="optional YYYY-MM-DD point-in-time cutoff for dynamic SPY drift")


@app.post("/api/predict")
def predict(req: PredictRequest):
    from research.model_selection.serving import (
        BAND_LEVELS, BETA_CLIP, BETA_DEFAULT, compute_spy_drift_5d, extract_beta_60d, predict_alpha,
    )
    bundle = FT.load_bundle()
    meta = bundle["meta"]
    cols = meta["columns"]
    unknown = sorted(set(req.inputs) - set(cols))
    if unknown:
        raise HTTPException(422, {"error": "unknown input names", "unknown": unknown, "expected": cols})
    missing = [c for c in cols if req.inputs.get(c) is None or not math.isfinite(req.inputs[c])]
    x = np.array([[0.0 if c in missing else float(req.inputs[c]) for c in cols]], dtype=np.float32)
    stock_alpha = float(predict_alpha(bundle, x)[0])

    px = combined_prices()
    if req.as_of is not None:
        try:
            as_of_dt = pd.Timestamp(req.as_of).tz_localize(None).normalize()
        except ValueError:
            raise HTTPException(422, f"as_of must be a date (YYYY-MM-DD), not {req.as_of!r}.")
    else:
        as_of_dt = pd.to_datetime(px["date"]).max().normalize() if not px.empty else pd.Timestamp.now().normalize()

    spy_drift = float(compute_spy_drift_5d(px, [as_of_dt])[0])
    if req.beta_60d is not None and math.isfinite(req.beta_60d):
        beta = float(np.clip(req.beta_60d, BETA_CLIP[0], BETA_CLIP[1]))
    elif req.ticker:
        rows_df = pd.DataFrame([{"date": as_of_dt, "ticker": req.ticker.upper()}])
        beta = float(extract_beta_60d(window_features(), rows_df, prices=px)[0])
    else:
        beta = BETA_DEFAULT
    mkt = beta * spy_drift
    pred = stock_alpha + mkt

    out = {
        "ticker": req.ticker,
        "pred_ret_5d": pred,
        "market_part": mkt,
        "market_drift": mkt,
        "beta_60d": beta,
        "spy_drift_5d": spy_drift,
        "stock_alpha_5d": stock_alpha,
        "horizon_days": C.HORIZON,
        "model": meta["candidate"],
        "n_inputs": len(cols),
        "missing_inputs": missing,
    }
    if req.vol_60d:
        sigma = req.vol_60d * math.sqrt(C.HORIZON)
        band = meta.get("band", {})
        out["sigma_5d"] = sigma
        out["bands"] = {level: [pred + band[lo] * sigma, pred + band[hi] * sigma]
                        for level, (lo, hi) in BAND_LEVELS.items() if lo in band}
    out["disclaimer"] = C.DISCLAIMER
    _log_user_request("/api/predict", req.ticker, f"predict({len(req.inputs)} inputs)", f"pred={pred:+.5f}")
    return ok(out)


def member_filings(t: str) -> tuple[pd.DataFrame, str]:
    """Filings of an S&P 500 stock outside the 99, asked from SEC EDGAR when its page is opened (at most once an hour);
    without an answer, those of the last lake update."""
    def build():
        from config import SEC_USER_AGENT
        from sec_index import COLS, FORMS
        m = current_members.member(t)
        try:
            r = requests.get(f"https://data.sec.gov/submissions/CIK{m['cik']:010d}.json", headers={"User-Agent": SEC_USER_AGENT}, timeout=15)
            r.raise_for_status()
            f = pd.DataFrame(r.json()["filings"]["recent"])
            f = f[f.form.isin(FORMS)][[c for c in COLS if c in f.columns]].copy()
            f["url"] = f"https://www.sec.gov/Archives/edgar/data/{m['cik']}/" + f.accessionNumber.str.replace("-", "", regex=False) + "/" + f.primaryDocument
            return f, "SEC EDGAR"
        except (requests.RequestException, ValueError, KeyError) as exc:
            log.warning("SEC filings of %s from the lake: %s", t, exc)
            return current_members.filings(t), "last lake update"
    return cached(f"member_filings:{t}:{int(time.time() // 3600)}", build, ttl=3600.0)


@app.get("/api/filings/{ticker}")
def filings(ticker: str, limit: int = Query(12, ge=1, le=50)):
    t = check_member(ticker)
    if current_members.member(t) is not None:
        f, source = member_filings(t)
        f = f.assign(filingDate=pd.to_datetime(f.filingDate)).sort_values("filingDate", ascending=False).head(limit)
        return ok({"ticker": t, "source": source, "filings": f[[c for c in ["form", "filingDate", "reportDate", "items", "primaryDocDescription", "url"] if c in f.columns]]})
    f = store().read("filings", ticker=t)
    if f.empty and (C.ROOT / "data" / "raw" / "filings_index.parquet").exists():
        snap = pd.read_parquet(C.ROOT / "data" / "raw" / "filings_index.parquet")
        f = snap[snap.ticker == t].copy()
    if f.empty:
        return ok({"ticker": t, "filings": []})
    f = f.assign(filingDate=pd.to_datetime(f.filingDate)).sort_values("filingDate", ascending=False).head(limit)
    s = store().read("filing_scores", ticker=t)
    if s.empty and (C.ROOT / "data" / "processed" / "filing_sentiment.parquet").exists():
        ss = pd.read_parquet(C.ROOT / "data" / "processed" / "filing_sentiment.parquet")
        s = ss[ss.ticker == t].copy()
    if not s.empty:
        w = s.mdna_words.clip(lower=1)
        s = s.assign(net_tone=(s.mdna_positive - s.mdna_negative) / w, negative=s.mdna_negative / w,
                     uncertainty=s.mdna_uncertainty / w)[["accessionNumber", "net_tone", "negative", "uncertainty"]]
        f = f.merge(s, on="accessionNumber", how="left")
    keep = [c for c in ["form", "filingDate", "reportDate", "items", "primaryDocDescription", "url", "net_tone",
                        "negative", "uncertainty"] if c in f.columns]
    return ok({"ticker": t, "filings": f[keep]})


@app.get("/api/xbrl/{ticker}")
def xbrl_facts(ticker: str, as_of: str | None = None, quarters: int = Query(4, ge=1, le=12)):
    t = check_member(ticker)
    from rag.xbrl_facts import lookup_xbrl_facts
    return ok(lookup_xbrl_facts(t, as_of=as_of, quarters=quarters))


@app.get("/api/catalysts/{ticker}")
def catalysts(ticker: str, as_of: str | None = None, refresh: bool = Query(True)):
    t = check_member(ticker)
    from rag.live_news import get_live_catalysts
    return ok(get_live_catalysts(t, as_of=as_of, refresh=refresh, limit=10))


@app.get("/api/risk/{ticker}")
def stock_risk(
    ticker: str,
    as_of: str | None = None,
    capital: float = Query(100_000.0, ge=1_000.0, le=100_000_000.0),
    risk_profile: str = Query("moderate", pattern="^(conservative|moderate|aggressive)$"),
):
    t = check_ticker(ticker)
    fc = forecast_payload(t, as_of=as_of)
    from agents.filing_facts import filing_overview
    from portfolio.risk import evaluate_stock_risk
    ov = filing_overview(t, fc["as_of"])
    px = combined_prices()
    return ok(evaluate_stock_risk(t, fc, px, overview=ov, capital=capital, risk_profile=risk_profile, regime_info=current_regime()))


@app.get("/api/portfolio/optimize")
def portfolio_optimize(
    method: str = Query("hrp", pattern="^(hrp|mean_variance|inv_vol)$"),
    mode: str = Query("long_only", pattern="^(long_only|long_short)$"),
    top_k: int = Query(15, ge=5, le=30),
    capital: float = Query(100_000.0, ge=1_000.0, le=100_000_000.0),
    max_single_weight: float = Query(0.08, ge=0.02, le=0.25),
    max_sector_weight: float = Query(0.25, ge=0.10, le=0.60),
    apply_regime_gate: bool = Query(True),
):
    fc = latest_forecasts()
    if fc.empty:
        raise HTTPException(503, "No forecasts available for portfolio optimization.")
    from portfolio.optimizer import build_portfolio
    key = f"opt:{method}:{mode}:{top_k}:{capital}:{max_single_weight}:{max_sector_weight}:{apply_regime_gate}:{fc.date.max()}"
    return ok(cached(key, lambda: build_portfolio(
        fc, combined_prices(), universe(), method=method, mode=mode, top_k=top_k,
        capital=capital, max_single_weight=max_single_weight, max_sector_weight=max_sector_weight,
        apply_regime_gate=apply_regime_gate,
    ), ttl=60.0))


@app.get("/api/portfolio/backtest")
def portfolio_backtest(
    top_k: int = Query(12, ge=5, le=25),
    cost_bps: float = Query(10.0, ge=0.0, le=50.0),
):
    test_file = C.TEST_PREDICTIONS
    meta = model_meta()
    if not test_file.exists() or meta is None:
        raise HTTPException(503, "Walk-forward test predictions not found.")
    cand = meta["candidate"]

    def build():
        from portfolio.backtest import simulate_strategy
        preds = pd.read_parquet(test_file)
        col = cand if cand in preds.columns else [c for c in preds.columns if c not in ("fold", "date", "ticker", "y")][0]
        px = pd.read_parquet(C.SNAPSHOT_PRICES, columns=["ticker", "date", "adjClose"])
        return simulate_strategy(preds, px, pred_col=col, top_k=top_k, cost_bps=cost_bps, rebalance_step=5)

    return ok(cached(f"bt:{cand}:{top_k}:{cost_bps}", build, ttl=300.0))


@app.get("/api/orders")
def list_paper_orders(limit: int = Query(20, ge=1, le=100)):
    s = store()
    if hasattr(s, "db"):
        docs = list(s.db["paper_orders"].find({}, {"_id": 0}).sort("created_at", -1).limit(limit))
    else:
        path, docs = s.folder / "paper_orders.jsonl", []
        if path.exists():
            for line in path.read_text(encoding="utf-8").splitlines():
                try:
                    docs.append(json.loads(line))
                except ValueError:
                    continue
        docs = sorted(docs, key=lambda d: d.get("created_at") or "", reverse=True)[:limit]
    return ok({"orders": docs})


@app.get("/api/forward-test")
def forward_test():
    meta = model_meta()
    return ok(cached("forward_test", lambda: FT.evaluation(store(), FT.model_id(meta) if meta else None)))


@app.get("/api/forward-test/accuracy.csv")
def forward_test_accuracy_csv():
    """Accuracy of every settled forecast of every model, one row per forecast day (the file the updater writes)."""
    table = FT.accuracy_table(store())
    body = table.round(5).to_csv(index=False) if len(table) else "no settled forecasts yet\n"
    return PlainTextResponse(body, media_type="text/csv",
                             headers={"Content-Disposition": "attachment; filename=forward_test_accuracy.csv"})


@app.get("/api/forward-test/progress")
def forward_test_progress():
    meta = model_meta()
    return ok(cached("forward_progress", lambda: FT.progress(store(), FT.model_id(meta) if meta else None)))


class AskRequest(BaseModel):
    question: str = Field(..., min_length=3, max_length=500)
    ticker: str | None = None
    as_of: str | None = None


@app.post("/api/ask")
def ask(req: AskRequest):
    t = check_ticker(req.ticker) if req.ticker else None
    try:
        from rag.answer import answer
        res = answer(req.question, t, req.as_of)
    except Exception as e:
        raise HTTPException(503, f"Question answering is not available: {type(e).__name__}: {e}")
    passages = [{k: p.get(k) for k in ["n", "ticker", "evidence_scope", "form", "date", "section", "url", "doc_type"]}
                | {"text": p.get("content", "").split("\n", 1)[-1][:600]} for p in res.get("passages", [])]
    _log_user_request("/api/ask", t, req.question, res.get("answer", ""), {"citations_valid": res.get("citations_valid")})
    return ok({k: res.get(k) for k in ["question", "ticker", "as_of", "answer", "citations", "citations_valid",
                                       "live_news_refresh", "xbrl", "disclaimer"]} | {"passages": passages})


# ----------------------------------------------------------------------------- agent analysis (background jobs + SSE)
ANALYSIS_REUSE_SECONDS = 1800
ANALYSIS_TIMEOUT_SECONDS = 600
_POOL = ThreadPoolExecutor(max_workers=3, thread_name_prefix="agents")
_JOBS: dict[str, dict] = {}
_JOBS_LOCK = threading.Lock()


class AnalyzeRequest(BaseModel):
    user_request: str | None = Field(None, max_length=600, description="optional natural-language goal or focus for the Supervisor agent")
    capital: float = Field(100_000.0, ge=1_000.0, le=100_000_000.0)
    risk_profile: str = Field("moderate", pattern="^(conservative|moderate|aggressive)$")
    as_of: str | None = None


def _run_job(job: dict):
    with track("agent_analysis", f"Agent analysis of {job['ticker']}", link=f"#{job['ticker']}") as tracked:
        _analyse(job)
        if job["status"] == "failed":
            tracked.fail(str(job["error"]))


def _analyse(job: dict):
    try:
        from agents import analyze as run_agents
    except ImportError:
        job.update(status="failed", error="The online agents are not available in this version.", finished=time.time())
        return

    def push_event(ev: dict):
        with _JOBS_LOCK:
            job["events"].append(clean(ev))

    try:
        result = clean(run_agents(
            job["ticker"],
            as_of=job["as_of"],
            user_request=job["user_request"],
            capital=job["capital"],
            risk_profile=job["risk_profile"],
            on_event=push_event,
        ))
        with _JOBS_LOCK:
            job.update(status="done", result=result, error=None, finished=time.time())
    except Exception as e:
        log.exception("agent analysis of %s failed", job["ticker"])
        with _JOBS_LOCK:
            job.update(status="failed", error=f"Agent analysis failed: {type(e).__name__}: {e}", finished=time.time())


def _job_view(job: dict) -> dict:
    out = {k: job[k] for k in ["job_id", "ticker", "as_of", "user_request", "capital", "risk_profile", "status", "error", "events"]}
    out["elapsed_s"] = round((job["finished"] or time.time()) - job["started"], 1)
    if job["status"] == "done":
        out["result"] = job["result"]
    return out


@app.post("/api/analyze/{ticker}")
def analyze(
    ticker: str,
    as_of: str | None = Query(None, description="YYYY-MM-DD: analyse the forecast of that day"),
    body: AnalyzeRequest | None = Body(default=None),
):
    """Start the multi-agent analysis for a stock and optional user request, returning its job id for polling or SSE."""
    t = check_ticker(ticker)
    eff_as_of = as_of or (body.as_of if body else None)
    if eff_as_of is not None:
        try:
            eff_as_of = f"{pd.Timestamp(eff_as_of):%Y-%m-%d}"
        except ValueError:
            raise HTTPException(422, f"as_of must be a date (YYYY-MM-DD), not {eff_as_of!r}.")
    user_req = (body.user_request or "").strip() if body else ""
    cap = float(body.capital) if body else 100_000.0
    prof = body.risk_profile if body else "moderate"

    fc = latest_forecasts()
    key = (t, eff_as_of, user_req.lower(), round(cap, 0), prof, f"{fc.date.max():%Y-%m-%d}" if len(fc) else None)
    now = time.time()
    with _JOBS_LOCK:
        for jid, j in list(_JOBS.items()):
            if j["status"] == "running" and now - j["started"] > ANALYSIS_TIMEOUT_SECONDS:
                j.update(status="failed", error="The analysis timed out.", finished=now)
            if j["finished"] and now - j["finished"] > ANALYSIS_REUSE_SECONDS:
                del _JOBS[jid]
        job = next((j for j in _JOBS.values() if j["key"] == key and j["status"] != "failed"), None)
        if job is None:
            job = {
                "job_id": uuid.uuid4().hex[:12],
                "key": key,
                "ticker": t,
                "as_of": eff_as_of,
                "user_request": user_req,
                "capital": cap,
                "risk_profile": prof,
                "status": "running",
                "events": [],
                "started": now,
                "finished": None,
                "result": None,
                "error": None,
            }
            _JOBS[job["job_id"]] = job
            _POOL.submit(_run_job, job)
    return ok(_job_view(job))


@app.get("/api/analyze/jobs/{job_id}")
def analyze_job(job_id: str):
    job = _JOBS.get(job_id)
    if job is None:
        raise HTTPException(404, "Unknown or expired analysis job.")
    return ok(_job_view(job))


@app.get("/api/analyze/jobs/{job_id}/stream")
def stream_analyze_job(job_id: str):
    """Server-Sent Events (SSE) endpoint streaming live multi-agent step transitions and final output."""
    if job_id not in _JOBS:
        raise HTTPException(404, "Unknown or expired analysis job.")

    def event_gen():
        sent = 0
        while True:
            with _JOBS_LOCK:
                job = _JOBS.get(job_id)
                if job is None:
                    yield f"event: error\ndata: {json.dumps({'error': 'Job expired'})}\n\n"
                    return
                evs = list(job["events"][sent:])
                st = job["status"]
                elapsed = round((job["finished"] or time.time()) - job["started"], 1)
                err = job["error"]
                res = job["result"] if st == "done" else None
            for ev in evs:
                sent += 1
                yield f"event: step\ndata: {json.dumps(ev)}\n\n"
            if st == "done":
                yield f"event: done\ndata: {json.dumps({'job_id': job_id, 'elapsed_s': elapsed, 'result': res})}\n\n"
                return
            if st == "failed":
                yield f"event: failed\ndata: {json.dumps({'job_id': job_id, 'error': err})}\n\n"
                return
            yield f"event: heartbeat\ndata: {json.dumps({'elapsed_s': elapsed})}\n\n"
            time.sleep(0.6)

    return StreamingResponse(
        event_gen(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "Connection": "keep-alive", "X-Accel-Buffering": "no"},
    )


@app.get("/api/analyses/{ticker}")
def analyses(ticker: str, limit: int = Query(5, ge=1, le=50)):
    t = check_ticker(ticker)
    fields = ["analysis_id", "created_at", "as_of", "user_request", "forecast_date", "pred_ret_5d",
              "confidence", "evidence_view", "explanation", "risk_sizing"]
    s = store()
    if hasattr(s, "db"):
        docs = list(s.db["analyses"].find({"ticker": t}, {"_id": 0, **{f: 1 for f in fields}})
                    .sort("created_at", -1).limit(limit))
    else:
        path, docs = s.folder / "analyses.jsonl", []
        if path.exists():
            for line in path.read_text(encoding="utf-8").splitlines():
                try:
                    d = json.loads(line)
                except ValueError:
                    continue
                if d.get("ticker") == t:
                    docs.append({f: d.get(f) for f in fields})
        docs = sorted(docs, key=lambda d: d.get("created_at") or "", reverse=True)[:limit]
    return ok({"ticker": t, "analyses": docs})


@app.get("/api/memos/{analysis_id}")
def download_memo(analysis_id: str):
    """Download the generated Markdown institutional memo for an analysis."""
    if not safe_id(analysis_id):
        raise HTTPException(404, "Unknown analysis.")
    s = store()
    md = None
    tk = "stock"
    if hasattr(s, "db"):
        doc = s.db["analyses"].find_one({"analysis_id": analysis_id}, {"_id": 0, "ticker": 1, "memo_markdown": 1})
        if doc:
            tk = doc.get("ticker", "stock")
            md = doc.get("memo_markdown")
    else:
        memo_path = s.folder / "memos" / f"{analysis_id}.md"
        if memo_path.exists():
            md = memo_path.read_text(encoding="utf-8")
        path = s.folder / "analyses.jsonl"
        if path.exists():
            for line in path.read_text(encoding="utf-8").splitlines():
                try:
                    d = json.loads(line)
                    if d.get("analysis_id") == analysis_id:
                        tk = d.get("ticker", tk)
                        md = md or d.get("memo_markdown")
                        break
                except ValueError:
                    continue
    if not md:
        raise HTTPException(404, "Memo not found.")
    return PlainTextResponse(
        md,
        media_type="text/markdown; charset=utf-8",
        headers={"Content-Disposition": f'attachment; filename="{tk}_research_memo_{analysis_id[:8]}.md"'},
    )


# ------------------------------------------------------------------ $1M AI Paper-Trading Fund
def _live_quotes_map() -> dict:
    q = store().read("quotes")
    if q.empty or "ticker" not in q.columns or "price" not in q.columns:
        return {}
    return {r["ticker"]: r for r in q.to_dict("records")}


def _all_filings_df() -> pd.DataFrame:
    live = store().read("filings")
    snap_path = C.ROOT / "data" / "raw" / "filings_index.parquet"
    snap = pd.read_parquet(snap_path) if snap_path.exists() else pd.DataFrame()
    if live.empty:
        return snap
    if snap.empty:
        return live
    return pd.concat([snap, live], ignore_index=True).drop_duplicates(
        subset=[c for c in ("ticker", "accessionNumber") if c in snap.columns], keep="last"
    )


class FundRebalanceRequest(BaseModel):
    instruction: str | None = Field(None, max_length=600)
    tier: str = Field("deep", pattern="^(deep|fast)$")
    refresh_news: bool = True


class FundExecuteRequest(BaseModel):
    targets: dict[str, float] = Field(..., description="Map of ticker -> target portfolio weight (0.0 to 0.10)")
    market_view: str = Field("", max_length=1500)
    risk_notes: str = Field("", max_length=1500)
    theses: dict[str, str] = Field(default_factory=dict)
    convictions: dict[str, str] = Field(default_factory=dict)
    manager_label: str = Field("manual", max_length=80)


class FundResetRequest(BaseModel):
    confirm: bool = False
    initial_capital: float = Field(1_000_000.0, ge=10_000.0, le=100_000_000.0)


@app.get("/api/fund")
def get_paper_fund():
    """Live $1,000,000 AI Paper-Trading Fund dashboard, holdings, NAV curve vs SPY/HRP, trades & decisions."""
    from agents.fund_manager import manager_config
    from portfolio.paper_fund import fund_dashboard
    dash = fund_dashboard(
        store(), combined_prices(), universe(),
        forecasts=latest_forecasts(), quotes=_live_quotes_map(),
    )
    dash["manager"] = manager_config()
    return ok(dash)


@app.post("/api/fund/mark-to-market")
def refresh_paper_fund_mtm():
    """Force mark-to-market revaluation and automatic ATR stop-loss check."""
    from agents.fund_manager import manager_config
    from portfolio.paper_fund import fund_dashboard
    dash = fund_dashboard(
        store(), combined_prices(), universe(),
        forecasts=latest_forecasts(), quotes=_live_quotes_map(),
    )
    dash["manager"] = manager_config()
    return ok(dash)


@app.post("/api/fund/rebalance")
def rebalance_paper_fund(req: FundRebalanceRequest = Body(default_factory=FundRebalanceRequest)):
    """Run an autonomous DeepSeek/LLM Portfolio Manager rebalance on the $1,000,000 paper fund."""
    fc = latest_forecasts()
    if fc.empty:
        raise HTTPException(503, "No forecasts available for AI rebalancing.")
    from agents.fund_manager import manager_config, run_ai_rebalance
    try:
        res = run_ai_rebalance(
            store=store(),
            forecasts=fc,
            prices=combined_prices(),
            universe_df=universe(),
            filings=_all_filings_df(),
            quotes=_live_quotes_map(),
            instruction=req.instruction,
            tier=req.tier,
            refresh_news=req.refresh_news,
        )
    except RuntimeError as exc:
        raise HTTPException(503, str(exc)) from exc
    except Exception as exc:
        log.exception("AI paper fund rebalance failed")
        raise HTTPException(500, f"AI rebalance failed: {exc}") from exc
    res["dashboard"]["manager"] = manager_config(tier_override=req.tier)
    _log_user_request(
        "/api/fund/rebalance", "FUND",
        req.instruction or f"AI rebalance ({req.tier})",
        res["decision"].get("market_view", ""),
        {"decision_id": res["decision"]["decision_id"], "n_trades": len(res["trades"])},
    )
    return ok(res)


@app.post("/api/fund/execute")
def execute_paper_fund_targets(req: FundExecuteRequest):
    """Execute explicit target weights through deterministic risk guardrails
    (10% stock / 18% correlated cluster / 30% sector / regime cash floor / 10 bps cost)."""
    from agents.fund_manager import manager_config
    from portfolio.paper_fund import execute_target_weights
    res = execute_target_weights(
        store=store(),
        raw_targets=req.targets,
        prices=combined_prices(),
        universe_df=universe(),
        decision_meta={
            "provider": "external",
            "model": req.manager_label,
            "market_view": req.market_view,
            "risk_notes": req.risk_notes,
        },
        forecasts=latest_forecasts(),
        quotes=_live_quotes_map(),
        theses=req.theses,
        convictions=req.convictions,
    )
    res["dashboard"]["manager"] = manager_config()
    return ok(res)


@app.post("/api/fund/reset")
def reset_paper_fund(req: FundResetRequest):
    """Reset the paper-trading fund back to cash (requires confirm=true)."""
    if not req.confirm:
        raise HTTPException(422, "Set confirm=true to reset the paper-trading fund.")
    from agents.fund_manager import manager_config
    from portfolio.paper_fund import fund_dashboard, reset_fund
    reset_fund(
        store(), combined_prices(), universe(),
        forecasts=latest_forecasts(), quotes=_live_quotes_map(),
        initial_capital=req.initial_capital,
    )
    dash = fund_dashboard(
        store(), combined_prices(), universe(),
        forecasts=latest_forecasts(), quotes=_live_quotes_map(),
    )
    dash["manager"] = manager_config()
    return ok(dash)


from backend.research_routes import router as research_router
from backend.data_routes import router as data_router
from backend.factor_routes import router as factor_router

app.include_router(research_router)
app.include_router(data_router)
app.include_router(factor_router)
app.include_router(ops_routes.router)

if C.FRONTEND_DIR.exists():
    app.mount("/", StaticFiles(directory=C.FRONTEND_DIR, html=True), name="frontend")
