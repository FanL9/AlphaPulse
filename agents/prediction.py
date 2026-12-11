"""Prediction agent's tool: the final model's 5-day forecast for one stock, computed by code (no LLM).

    get_forecast(ticker, as_of=None) -> dict
    forecast_text(forecast) -> str            # compact text for the other agents' prompts

The number always comes from the model, through the same function that serves the forecast page
(backend.main.forecast_payload): the forecast of the latest trading day on or before as_of, the logged one when
the live store has it, otherwise computed from the stored price window. Days whose long-horizon factors are not
covered by the stored window are refused, and days inside the training data are flagged in_sample.

Besides the forecast, band, rank and the inputs with the largest contributions, the result carries what the
agents need to judge it:
* calibration: in the development cross-validation (2019-2023, never the test set), how often stocks whose
  forecast was this far from the middle of the cross-section beat the median stock over the next 5 days;
* test-set summary of the chosen model (rank IC, hit rate), fixed when the model was selected;
* track record: the settled forecasts of the forward-test log for this stock (only outcomes known by as_of);
* confidence_ceiling: the highest confidence the analysis may report, from how extreme the forecast is in the
  cross-section (top/bottom 10% -> high, top/bottom 30% -> medium, otherwise low). The agents can only lower it.
"""
from __future__ import annotations

import json
import os
from functools import lru_cache
import requests

import numpy as np
import pandas as pd

from agents.common import CONFIDENCE  # noqa: F401  (also loads .env)
from backend import config as BC

TOP_INPUTS = 8
BUCKETS = [(0.8, "top or bottom 10%", "high"), (0.4, "top or bottom 30%", "medium"), (0.0, "middle 40%", "low")]


def open_live_store():
    """The back end's live store (LIVE_STORE in .env or the environment), shared with the API."""
    from backend.main import store
    return store()


def bucket(percentile: float) -> tuple[str, str]:
    """(bucket name, confidence ceiling) from the forecast's cross-sectional percentile (0..1)."""
    extremity = abs(percentile - 0.5) * 2
    for threshold, name, level in BUCKETS:
        if extremity >= threshold:
            return name, level
    return BUCKETS[-1][1], BUCKETS[-1][2]


@lru_cache(maxsize=4)
def calibration(candidate: str) -> dict:
    """Per bucket, from the development CV predictions: share of stocks beating the median stock's 5-day return
    in the forecast's direction, and the mean return relative to the median in that direction (basis points)."""
    cv = pd.read_parquet(BC.CV_PREDICTIONS, columns=["date", "y", candidate]).dropna()
    pct = cv.groupby("date")[candidate].rank(pct=True)
    rel = cv.y - cv.groupby("date").y.transform("median")
    side = np.sign(pct - 0.5)
    names = pct.map(lambda p: bucket(p)[0])
    out = {}
    for name in names.unique():
        m = names == name
        out[name] = {"cv_beat_median_rate": round(float(((rel[m] > 0) == (side[m] > 0)).mean()), 4),
                     "cv_mean_relative_bp": round(float(1e4 * (side[m] * rel[m]).mean()), 1), "cv_rows": int(m.sum())}
    return out


@lru_cache(maxsize=1)
def test_summary() -> dict:
    path = BC.TEST_RESULTS
    if not path.exists():
        return {}
    d = json.loads(path.read_text())
    m = d["results"][d["chosen"]]["mean_over_years"]
    return {"period": d["test_period"], "rank_ic": round(m["rank_IC"], 4), "hit_rate": round(m["hit_rate"], 4),
            "long_short_bp": round(m["long_short_bp"], 1)}


def _track_record(ticker: str, model_id: str, t: pd.Timestamp) -> dict:
    """Settled forecasts of this stock in the forward-test log whose outcome was known by as_of."""
    logged = open_live_store().read("predictions")
    if logged.empty or "realised_ret_5d" not in logged:
        return {"settled": 0}
    s = logged[(logged.ticker == ticker) & (logged.model_id == model_id)].dropna(subset=["realised_ret_5d"])
    s = s[pd.to_datetime(s.outcome_date) <= t] if "outcome_date" in s else s.iloc[0:0]
    if s.empty:
        return {"settled": 0}
    s = s.sort_values("date")
    return {"settled": int(len(s)),
            "sign_hit_rate": round(float(((s.pred_ret_5d > 0) == (s.realised_ret_5d > 0)).mean()), 3),
            "mean_abs_error": round(float((s.pred_ret_5d - s.realised_ret_5d).abs().mean()), 4),
            "last": [{"date": f"{pd.Timestamp(r.date):%Y-%m-%d}", "forecast": round(float(r.pred_ret_5d), 4),
                      "realised": round(float(r.realised_ret_5d), 4)} for r in s.tail(5).itertuples()]}


def _fetch_forecast_via_api(ticker: str, day: str | None) -> tuple[dict, dict]:
    """Call the FastAPI prediction endpoint over HTTP (Task 2d requirement), falling back to in-process only in
    standalone CLI / offline evaluation runs when the HTTP server is not listening."""
    base_url = os.getenv("INTERNAL_API_URL", "http://127.0.0.1:8000").rstrip("/")
    if base_url.lower() not in ("", "none", "inprocess"):
        params = {"top": TOP_INPUTS}
        if day is not None:
            params["as_of"] = day
        url = f"{base_url}/api/forecast/{ticker.upper()}"
        try:
            resp = requests.get(url, params=params, timeout=(0.4, 5.0))
            if resp.status_code == 200:
                return resp.json(), {"transport": "http_api", "endpoint": f"GET {url}", "status_code": 200}
            if resp.status_code in (404, 422, 503):
                detail = resp.json().get("detail", resp.text)
                raise LookupError(f"no forecast: {detail}")
        except (requests.RequestException, OSError):
            pass

    from fastapi import HTTPException
    from backend.main import forecast_payload
    try:
        payload = forecast_payload(ticker.upper(), day, top=TOP_INPUTS)
        return payload, {"transport": "in_process_fallback", "endpoint": f"forecast_payload({ticker.upper()})"}
    except HTTPException as e:
        raise LookupError(f"no forecast: {e.detail}") from e


def get_forecast(ticker: str, as_of=None) -> dict:
    """The forecast from the FastAPI model endpoint, plus calibration, test summary, track record and ceiling."""
    from backend.main import model_meta
    day = None if as_of is None else f"{pd.Timestamp(as_of):%Y-%m-%d}"
    f, api_call = _fetch_forecast_via_api(ticker.upper(), day)
    meta = model_meta()
    name, ceiling = bucket(float(f["percentile"]))
    t = pd.Timestamp(as_of).normalize() if as_of is not None else pd.Timestamp.now().normalize()
    f = {k: v for k, v in f.items() if k not in ("path", "disclaimer")}
    return {**f, "date": f["as_of"],
            "api_call": api_call,
            "model": {"id": f["model_id"], "candidate": meta["candidate"], "trained_on": meta["trained_on"],
                      "in_sample": f["in_sample"]},
            "bucket": name, "confidence_ceiling": ceiling, "calibration": calibration(meta["candidate"]).get(name, {}),
            "test": test_summary(), "track_record": _track_record(f["ticker"], f["model_id"], t)}


def pct(x: float | None, digits: int = 2) -> str:
    return "n/a" if x is None else f"{100 * x:+.{digits}f}%"


def forecast_text(f: dict) -> str:
    beta_s = f" (beta={f['beta_60d']:.2f} x SPY 5d drift {pct(f.get('spy_drift_5d'))})" if f.get("beta_60d") is not None else ""
    lines = [f"Model forecast for {f['ticker']} made at the close of {f['date']} for the next {f['horizon_days']} "
             f"trading days (to {f['target_date']}): {pct(f['pred_ret_5d'])} "
             f"(80% band {pct(f['band80'][0], 1)} to {pct(f['band80'][1], 1)}; 95% band {pct(f['band95'][0], 1)} to "
             f"{pct(f['band95'][1], 1)}).",
             f"Rank {f['rank']} of {f['n_stocks']} stocks ({f['bucket']} of the cross-section by pure alpha). Of the forecast, "
             f"{pct(f['market_part'])} is the dynamic CAPM market component{beta_s} and {pct(f['stock_part'])} is pure "
             f"stock-specific alpha.",
             "Largest input contributions (percentage points of pure stock alpha; inputs are z-scores across stocks):"]
    for c in f["contributions"]:
        lines.append(f"- {c['label']}: {100 * c['contribution']:+.3f} pp" + (f" (formula {c['formula']})" if c["formula"] else ""))
    lines.append(f"- all other inputs together: {100 * f['other_contribution']:+.3f} pp")
    cal = f["calibration"]
    if cal:
        lines.append(f"Calibration (development cross-validation 2019-2023): stocks in the {f['bucket']} beat the "
                     f"median stock in the forecast direction {100 * cal['cv_beat_median_rate']:.1f}% of the time "
                     f"(average {cal['cv_mean_relative_bp']:+.1f} bp relative to the median).")
    if f["test"]:
        lines.append(f"Test period {f['test']['period'][0]} to {f['test']['period'][1]}: rank IC {f['test']['rank_ic']:.3f}, "
                     f"sign hit rate {100 * f['test']['hit_rate']:.1f}%.")
    tr = f["track_record"]
    lines.append(f"Forward-test record for this stock: {tr['settled']} settled forecasts" +
                 (f", sign hit rate {100 * tr['sign_hit_rate']:.0f}%, mean absolute error {pct(tr['mean_abs_error'])}"
                  if tr["settled"] else "") + ".")
    if f["model"]["in_sample"]:
        lines.append("Note: this date is inside the model's training period, so the forecast is in-sample.")
    lines.append(f"Highest confidence allowed by the forecast's position in the cross-section: {f['confidence_ceiling']}.")
    return "\n".join(lines)
