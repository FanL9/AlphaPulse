"""Forecast logging and forward test of the final model.

Every trading day, after the daily update (data_pipeline/live_update.py), the final model's 5-day forecast of
each stock is written to the `predictions` collection of the live store. Five trading days later the realised
return is filled in. Because a forecast is stored before its outcome exists, the collection is a genuine
out-of-sample test that keeps growing after the frozen 2024-2026 test set.

Rules
* Only the latest trading day is logged, and only when it lies after the model's training data. Past days are
  never back-filled, so every logged forecast was made before its outcome was known.
* A stock with no fresh price on the day (a forward-filled day in the calendar alignment) gets no forecast,
  because such rows were also left out of the training data.
* Each (model, stock, day) is logged once. The realised return has the definition of the training target:
  adjusted close five trading days later / adjusted close on the day - 1.
* The forecast itself comes from research/model_selection/serving.py, the same code that the final test used,
  so the 32 inputs (24 factors + 8 agent factors) are built exactly as in training.

Usage:
    python -m backend.forward_test --store <LIVE_STORE>        # log today's forecasts and settle old ones
"""
from __future__ import annotations

import argparse
import logging

import numpy as np
import pandas as pd

from backend import config as C
from factors import align_to_calendar, compute_features
from live_store import open_store, utcnow

log = logging.getLogger("forward_test")


# ----------------------------------------------------------------------------- model
def load_bundle() -> dict:
    from research.model_selection.serving import load_bundle as _load
    return _load(C.MODEL_FILE)


def model_id(meta: dict) -> str:
    """Identifies one trained model; a retrained model gets a new id and a new forward-test record."""
    return f"{meta['candidate']}@{meta['created'][:19]}"


def model_fn(bundle: dict):
    models = list(bundle["models"].values())
    return lambda X: np.mean([m.predict(X) for m in models], axis=0)


def sectors() -> pd.Series:
    return pd.read_csv(C.UNIVERSE_FILE).set_index("ticker").sector


# ----------------------------------------------------------------------------- forecasts
def window(store) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Factor panel of the stored price window (forward-filled days removed) and the price bars themselves."""
    prices = store.read("prices").drop(columns="source")
    feat = compute_features(prices, store.read("filing_scores"), store.read("filings"))
    return feat[~feat.was_missing].reset_index(drop=True), prices


def forecast_rows(store, bundle: dict, dates: list | None = None) -> pd.DataFrame:
    """Forecasts, bands and per-factor contributions for every stock on `dates` (default: the latest day).

    The contribution of an input is the change in the forecast when that input is set to 0, its cross-sectional
    mean (the value used for missing inputs). For the linear final model this is exactly coefficient x input.
    Pure stock alpha = sum of factor contributions; total 5-day forecast = alpha + beta_60d * spy_drift_5d.
    """
    from research.model_selection.serving import model_inputs, predict, predict_alpha
    feat, prices = window(store)
    dates = dates or [feat.date.max()]
    sec = sectors()
    filings = store.read("filings")
    live_xbrl = store.read("fundamentals") if hasattr(store, "read") else None
    out = predict(feat, prices, sec, dates, bundle, filings=filings, raw_xbrl=live_xbrl)
    meta, f = bundle["meta"], model_fn(bundle)
    X = model_inputs(feat, prices, sec, meta, out[["date", "ticker"]], filings=filings, raw_xbrl=live_xbrl)
    base = f(X)
    assert np.allclose(predict_alpha(bundle, X), out["alpha"]), "contribution inputs differ from the alpha inputs"
    cols = meta["columns"]
    for j, c in enumerate(cols):
        X0 = X.copy()
        X0[:, j] = 0.0
        out[f"c_{c}"] = base - f(X0)
    for j, c in enumerate(cols):                      # derived agent & institutional factors are stored on prediction rows
        if c.startswith(("agent_", "inst_")):
            out[c] = X[:, j]
    out["market_part"] = out["market_drift"]          # dynamic CAPM: beta_60d * spy_drift_5d
    close = feat.set_index(["date", "ticker"]).adjClose
    out["close"] = close.reindex(pd.MultiIndex.from_frame(out[["date", "ticker"]])).to_numpy()
    # Cross-sectional rank depends strictly on pure stock alpha, never on beta or market drift
    out["rank"] = out.groupby("date")["alpha"].rank(ascending=False, method="min").astype(int)
    out["n_stocks"] = out.groupby("date").ticker.transform("size")
    return out.assign(model_id=model_id(meta), horizon_days=C.HORIZON, logged_at=utcnow(),
                      realised_ret_5d=np.nan, realised_spy_5d=np.nan, outcome_date=pd.NaT, settled_at=pd.NaT)


def log_latest(store, bundle: dict) -> dict:
    meta = bundle["meta"]
    mid = model_id(meta)
    rows = forecast_rows(store, bundle)
    day = pd.Timestamp(rows.date.max())
    logged = store.read("predictions")
    done = set() if logged.empty else set(pd.to_datetime(logged.loc[logged.model_id == mid, "date"]))
    if day <= pd.Timestamp(meta["trained_on"][1]):
        status = "skipped (the latest day is inside the training data)"
    elif day in done:
        status = "already logged"
    else:
        status = f"logged {store.upsert('predictions', rows)} forecasts"
    return {"predictions_model": mid, "predictions_date": day, "predictions": status}


def settle(store) -> int:
    """Fill in the realised 5-day return of every open forecast whose outcome day is in the price data."""
    logged = store.read("predictions")
    if logged.empty:
        return 0
    open_rows = logged[logged.realised_ret_5d.isna()]
    if open_rows.empty:
        return 0
    px = align_to_calendar(store.read("prices").drop(columns="source")).pivot(
        index="date", columns="ticker", values="adjClose")
    cal = px.index
    done = []
    for day, g in open_rows.groupby(pd.to_datetime(open_rows.date).astype("datetime64[ns]")):
        i = cal.get_indexer([day])[0]
        if i < 0 or i + C.HORIZON >= len(cal):
            continue
        end = cal[i + C.HORIZON]
        r = px.loc[end] / px.loc[day] - 1
        done.append(g.assign(realised_ret_5d=g.ticker.map(r).astype(float).values,
                             realised_spy_5d=float(r.get(C.BENCHMARK, np.nan)), outcome_date=end,
                             settled_at=utcnow()))
    if not done:
        return 0
    return store.upsert("predictions", pd.concat(done, ignore_index=True))


def daily(store) -> dict:
    """Step 4 of the daily update: log the latest forecasts, settle earlier ones and rewrite the accuracy file."""
    if not C.MODEL_FILE.exists():
        return {"predictions": "skipped (no final model yet)"}
    out = log_latest(store, load_bundle())
    out["predictions_settled"] = settle(store)
    path = write_accuracy_file(store)
    out["accuracy_file"] = str(path) if path else None
    return out


# ----------------------------------------------------------------------------- evaluation
def daily_scores(settled: pd.DataFrame) -> pd.DataFrame:
    """Per forecast day: rank IC, hit rate, top-minus-bottom decile return and band coverage."""
    rows = []
    for day, g in settled.groupby("date"):
        g = g.dropna(subset=["realised_ret_5d"])
        if len(g) < 10:
            continue
        k = max(1, int(round(0.1 * len(g))))
        order = g.sort_values("pred_ret_5d")
        rows.append({
            "date": day, "outcome_date": g.outcome_date.max(), "n": len(g),
            "rank_ic": g.pred_ret_5d.rank().corr(g.realised_ret_5d.rank()),
            "hit_rate": float((np.sign(g.pred_ret_5d) == np.sign(g.realised_ret_5d)).mean()),
            "long_short_bp": 1e4 * (order.realised_ret_5d.iloc[-k:].mean() - order.realised_ret_5d.iloc[:k].mean()),
            "mean_forecast": g.pred_ret_5d.mean(), "mean_realised": g.realised_ret_5d.mean(),
            "spy_5d": g.realised_spy_5d.iloc[0],
            "coverage80": float(g.realised_ret_5d.between(g.lo80, g.hi80).mean()),
            "coverage95": float(g.realised_ret_5d.between(g.lo95, g.hi95).mean()),
        })
    return pd.DataFrame(rows)


def evaluation(store, mid: str | None = None) -> dict:
    logged = store.read("predictions")
    if logged.empty:
        return {"model_id": mid, "logged_days": 0, "settled_days": 0, "summary": None, "daily": []}
    mid = mid or logged.sort_values("logged_at").model_id.iloc[-1]
    mine = logged[logged.model_id == mid].copy()
    mine["date"] = pd.to_datetime(mine.date)
    scores = daily_scores(mine[mine.realised_ret_5d.notna()])
    summary = None
    if len(scores):
        ic = scores.rank_ic
        summary = {
            "days": int(len(scores)), "mean_rank_ic": float(ic.mean()),
            "ic_t_stat": float(ic.mean() / ic.std() * np.sqrt(len(ic))) if len(ic) > 2 and ic.std() > 0 else None,
            "share_ic_positive": float((ic > 0).mean()), "hit_rate": float(scores.hit_rate.mean()),
            "long_short_bp": float(scores.long_short_bp.mean()),
            "coverage80": float(scores.coverage80.mean()), "coverage95": float(scores.coverage95.mean()),
            "note": "Forecast windows overlap (a new 5-day forecast every day), so consecutive days are not "
                    "independent and the t-statistic overstates significance."}
    settled = mine[mine.realised_ret_5d.notna()]
    accuracy = _point_scores(settled) if len(settled) else None
    return {"model_id": mid, "first_day": mine.date.min(), "last_day": mine.date.max(),
            "logged_days": int(mine.date.nunique()), "settled_days": int(len(scores)), "accuracy": accuracy,
            "open_forecasts": int(mine.realised_ret_5d.isna().sum()), "summary": summary,
            "daily": scores.to_dict("records")}


# ----------------------------------------------------------------------------- accuracy of the forecast values
ACCURACY_NOTE = (
    "One row per model and forecast day (scored over its ~99 stocks), plus one ALL row per model that pools every "
    "settled stock-day. Returns are in percent. Point accuracy: MAE and RMSE of the forecast against the realised "
    "5-day return, compared with two naive forecasts that use no stock information: 0 for every stock, and the "
    "model's own average-stock forecast (its market drift). skill = 1 - error(model) / error(naive): above 0 means "
    "the model's numbers were closer than the naive ones. The realised return = market move + stock-specific move; "
    "the alpha columns score only the stock-specific part (forecast and outcome minus their means across the "
    "day's stocks), which is what the model is built to predict. Forecast windows overlap (a new 5-day forecast "
    "every day), so consecutive rows are not independent.")


def _point_scores(g: pd.DataFrame) -> dict:
    """Accuracy of the forecast values of a set of settled stock-days (see ACCURACY_NOTE)."""
    y, f = g.realised_ret_5d.to_numpy(float), g.pred_ret_5d.to_numpy(float)
    drift = g.market_part.to_numpy(float) if "market_part" in g and g.market_part.notna().all() else \
        np.full(len(g), np.nan)
    if np.isnan(drift).any():                        # older rows: the day's mean forecast is the average-stock forecast
        drift = g.groupby("date").pred_ret_5d.transform("mean").to_numpy(float)
    day = g.date.to_numpy()
    a_y = y - g.groupby("date").realised_ret_5d.transform("mean").to_numpy(float)
    a_f = f - g.groupby("date").pred_ret_5d.transform("mean").to_numpy(float)
    mae, rmse = np.mean(np.abs(y - f)), np.sqrt(np.mean((y - f) ** 2))
    mae0, rmse0 = np.mean(np.abs(y)), np.sqrt(np.mean(y ** 2))
    mae_d, rmse_d = np.mean(np.abs(y - drift)), np.sqrt(np.mean((y - drift) ** 2))
    sigma = g.sigma_5d.to_numpy(float) if "sigma_5d" in g else np.full(len(g), np.nan)
    z = (y - f) / sigma
    daily_ic = pd.DataFrame({"d": day, "f": f, "y": y}).groupby("d").apply(
        lambda h: h.f.rank().corr(h.y.rank()) if len(h) >= 10 else np.nan, include_groups=False)
    return {
        "n_stocks": int(len(g)),
        "mean_forecast_pct": 100 * f.mean(), "mean_realised_pct": 100 * y.mean(),
        "bias_pct": 100 * (f - y).mean(),
        "MAE_pct": 100 * mae, "RMSE_pct": 100 * rmse,
        "MAE_naive_zero_pct": 100 * mae0, "MAE_naive_drift_pct": 100 * mae_d,
        "MAE_skill_vs_zero": 1 - mae / mae0, "MAE_skill_vs_drift": 1 - mae / mae_d,
        "R2_vs_zero": 1 - rmse ** 2 / rmse0 ** 2, "R2_vs_drift": 1 - rmse ** 2 / rmse_d ** 2,
        "alpha_MAE_pct": 100 * np.mean(np.abs(a_y - a_f)), "alpha_MAE_naive_pct": 100 * np.mean(np.abs(a_y)),
        "alpha_R2": 1 - np.sum((a_y - a_f) ** 2) / np.sum(a_y ** 2),
        "alpha_corr": float(np.corrcoef(a_f, a_y)[0, 1]) if a_f.std() > 0 else np.nan,
        "rank_ic": float(daily_ic.mean()),
        "direction_hit": float(np.mean(np.sign(f) == np.sign(y))), "always_up_hit": float(np.mean(y > 0)),
        "alpha_direction_hit": float(np.mean(np.sign(a_f) == np.sign(a_y))),
        "coverage80": float(np.mean((y >= g.lo80) & (y <= g.hi80))),
        "coverage95": float(np.mean((y >= g.lo95) & (y <= g.hi95))),
        "mean_abs_error_in_sigmas": float(np.nanmean(np.abs(z))),
        "spy_5d_pct": 100 * float(g.realised_spy_5d.mean()),
    }


def accuracy_table(store) -> pd.DataFrame:
    """Accuracy of every settled forecast: one row per (model, forecast day) and one ALL row per model."""
    logged = store.read("predictions")
    if logged.empty or "realised_ret_5d" not in logged:
        return pd.DataFrame()
    s = logged[logged.realised_ret_5d.notna()].copy()
    if s.empty:
        return pd.DataFrame()
    s["date"] = pd.to_datetime(s.date)
    rows = []
    for mid, m in s.groupby("model_id", sort=False):
        for day, g in m.groupby("date"):
            rows.append({"model_id": mid, "forecast_date": day.date().isoformat(),
                         "outcome_date": pd.Timestamp(g.outcome_date.max()).date().isoformat(), **_point_scores(g)})
        rows.append({"model_id": mid, "forecast_date": "ALL", "outcome_date": f"{m.date.nunique()} days",
                     **_point_scores(m)})
    return pd.DataFrame(rows)


def accuracy_path(store):
    """Where the accuracy file is written: FORWARD_TEST_REPORT if set, else next to a folder store."""
    import os
    from pathlib import Path
    if os.getenv("FORWARD_TEST_REPORT"):
        return Path(os.environ["FORWARD_TEST_REPORT"])
    folder = getattr(store, "folder", None)
    return Path(folder) / "forward_test_accuracy.csv" if folder else None


def write_accuracy_file(store):
    """Rewrite the accuracy CSV from all settled forecasts (it is derived data, so it is rebuilt every day)."""
    path = accuracy_path(store)
    if path is None:
        return None
    table = accuracy_table(store)
    if table.empty:
        return None
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    table.round(5).to_csv(tmp, index=False)
    tmp.replace(path)
    return path


def progress(store, mid: str | None = None) -> dict:
    """Interim check of the forecasts that are still open: where each stands after k of its 5 trading days.

    A 5-day forecast is only judged at day 5 (`settle`). Before that, the realised return so far is compared with
    the share of the forecast due by then, forecast x k/5 (the straight path drawn on the chart), and with the
    bands shrunk to k days. Errors of a random walk grow with the square root of time, so the half-widths of the
    bands are scaled by sqrt(k/5). Nothing here is stored or used in the settled scores: interim results of one or
    two days are mostly noise.
    """
    logged = store.read("predictions")
    empty = {"model_id": mid, "as_of": None, "cohorts": [], "rows": []}
    if logged.empty:
        return empty
    mid = mid or logged.sort_values("logged_at").model_id.iloc[-1]
    open_rows = logged[(logged.model_id == mid) & logged.realised_ret_5d.isna()].copy()
    if open_rows.empty:
        return {**empty, "model_id": mid}
    open_rows["date"] = pd.to_datetime(open_rows.date).astype("datetime64[ns]")
    px = align_to_calendar(store.read("prices").drop(columns="source")).pivot(
        index="date", columns="ticker", values="adjClose")
    cal = px.index
    rows, cohorts = [], []
    for day, g in open_rows.groupby("date"):
        i = cal.get_indexer([day])[0]
        if i < 0:
            continue
        k = min(len(cal) - 1 - i, C.HORIZON)          # trading days elapsed since the forecast day
        now = cal[i + k]
        r = (px.loc[now] / px.loc[day] - 1).reindex(g.ticker).to_numpy(float)
        share = k / C.HORIZON
        due = g.pred_ret_5d.to_numpy(float) * share
        scale = np.sqrt(share)
        lo80 = due + (g.lo80.to_numpy(float) - g.pred_ret_5d.to_numpy(float)) * scale
        hi80 = due + (g.hi80.to_numpy(float) - g.pred_ret_5d.to_numpy(float)) * scale
        spy = float(px.loc[now, C.BENCHMARK] / px.loc[day, C.BENCHMARK] - 1) if C.BENCHMARK in px else np.nan
        d = pd.DataFrame({"date": day, "as_of": now, "day_k": k, "ticker": g.ticker.to_numpy(),
                          "pred_ret_5d": g.pred_ret_5d.to_numpy(float), "due_so_far": due,
                          "realised_so_far": r, "gap": r - due, "lo80_so_far": lo80, "hi80_so_far": hi80})
        d["in_band80"] = np.where(k > 0, (r >= lo80) & (r <= hi80), np.nan)
        moved = (k > 0) & (r != 0) & ~np.isnan(r)
        d["direction_ok"] = np.where(moved, np.sign(r) == np.sign(d.pred_ret_5d), np.nan)
        rows.append(d)
        ok_ = d.dropna(subset=["realised_so_far"])
        cohorts.append({
            "date": day, "as_of": now, "day_k": k, "settles_in": C.HORIZON - k, "n": int(len(ok_)),
            "mean_forecast": float(ok_.pred_ret_5d.mean()), "mean_due": float(ok_.due_so_far.mean()),
            "mean_realised": float(ok_.realised_so_far.mean()) if k else None, "spy_so_far": spy if k else None,
            "mean_abs_gap": float(ok_.gap.abs().mean()) if k else None,
            "direction_hit": float(d.direction_ok.dropna().mean()) if d.direction_ok.notna().any() else None,
            "in_band80": float(d.in_band80.dropna().mean()) if k else None,
            "rank_ic": float(ok_.pred_ret_5d.rank().corr(ok_.realised_so_far.rank())) if k and len(ok_) >= 10 else None,
        })
    if not rows:
        return {**empty, "model_id": mid}
    out = pd.concat(rows, ignore_index=True).sort_values(["date", "pred_ret_5d"], ascending=[False, False])
    return {"model_id": mid, "as_of": cal[-1], "horizon_days": C.HORIZON,
            "note": "Interim only: a forecast is scored at day 5. Over one or two days the realised path is mostly noise.",
            "cohorts": sorted(cohorts, key=lambda c: c["date"], reverse=True), "rows": out.to_dict("records")}


def main():
    p = argparse.ArgumentParser(description="Log the final model's forecasts and settle earlier ones.")
    p.add_argument("--store", default=C.LIVE_STORE)
    args = p.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    print(daily(open_store(args.store)))


if __name__ == "__main__":
    main()
