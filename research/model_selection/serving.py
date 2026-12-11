"""Predictions of the saved final model on new data (used by the daily update and the API).

The 24 benchmark factors come from data_pipeline/factors.py (identical to the training data);
the agent's frozen factors are computed with the factor language on the same price window
(research/factor_agent/features.py), so live inputs are built exactly like the training inputs.
The uncertainty band scales the stock's 60-day volatility by quantiles of the model's
out-of-fold residuals from the development period (see run.py final).
"""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from . import config as C

BAND_LEVELS = {"80": ("q10", "q90"), "95": ("q025", "q975")}
SPY_DRIFT_SPAN = 60
SPY_DRIFT_MIN_PERIODS = 20
SPY_DRIFT_CLIP = (-0.006, 0.006)   # [-60 bp, +60 bp] over 5 trading days
BETA_CLIP = (0.2, 2.5)
BETA_DEFAULT = 1.0


class ExcessReturnModel:
    """Sklearn-compatible wrapper trained on cross-sectionally demeaned excess returns plus calibrated market drift.

    Separating cross-sectional stock selection (alpha) from time-series market drift prevents noisy market-wide
    swings from dominating the training loss while preserving calibrated total-return levels at inference time.
    Kept for backwards compatibility when loading saved joblib bundles.
    """

    def __init__(self, estimator, market_drift: float = 0.0):
        self.estimator = estimator
        self.market_drift = float(market_drift)

    def predict_alpha(self, X: np.ndarray) -> np.ndarray:
        return np.asarray(self.estimator.predict(X), dtype=np.float64)

    def predict(self, X: np.ndarray) -> np.ndarray:
        return self.predict_alpha(X) + self.market_drift


def predict_alpha(bundle: dict, X: np.ndarray) -> np.ndarray:
    """Pure cross-sectional 5-day stock alpha (strips any constant model intercept / static market drift)."""
    X_arr = np.asarray(X, dtype=np.float32)
    X0 = np.zeros((1, X_arr.shape[1]), dtype=np.float32)
    parts = []
    for m in bundle["models"].values():
        if isinstance(m, ExcessReturnModel):
            a = np.asarray(m.predict_alpha(X_arr), dtype=np.float64)
            a0 = float(np.asarray(m.predict_alpha(X0), dtype=np.float64)[0])
        else:
            a = np.asarray(m.predict(X_arr), dtype=np.float64)
            a0 = float(np.asarray(m.predict(X0), dtype=np.float64)[0])
        parts.append(a - a0)
    return np.mean(parts, axis=0)


def compute_spy_drift_5d(
    prices: pd.DataFrame,
    dates: pd.Series | pd.DatetimeIndex | list,
    benchmark: str = "SPY",
) -> np.ndarray:
    """Point-in-time dynamic SPY 5-day expected drift: 5 * EWMA(span=60, min_periods=20) clipped to [-60, +60] bp."""
    req_dates = pd.to_datetime(pd.Series(dates)).dt.tz_localize(None).dt.normalize()
    if prices is None or prices.empty or "ticker" not in prices.columns or "adjClose" not in prices.columns:
        return np.zeros(len(req_dates), dtype=np.float64)

    spy = prices.loc[prices["ticker"] == benchmark, ["date", "adjClose"]].copy()
    if spy.empty:
        return np.zeros(len(req_dates), dtype=np.float64)

    spy["date"] = pd.to_datetime(spy["date"]).dt.tz_localize(None).dt.normalize()
    spy = spy.dropna(subset=["date", "adjClose"]).drop_duplicates("date", keep="last").sort_values("date")
    if len(spy) < SPY_DRIFT_MIN_PERIODS + 1:
        return np.zeros(len(req_dates), dtype=np.float64)

    ret_1d = spy.set_index("date")["adjClose"].astype(float).pct_change()
    ewm_daily = ret_1d.ewm(span=SPY_DRIFT_SPAN, min_periods=SPY_DRIFT_MIN_PERIODS).mean()
    drift_5d = (ewm_daily * 5.0).clip(SPY_DRIFT_CLIP[0], SPY_DRIFT_CLIP[1])

    # Strictly point-in-time: for each requested date t, use latest value on or before t (never look ahead)
    idx = drift_5d.index
    pos = idx.searchsorted(req_dates.to_numpy(), side="right") - 1
    out = np.zeros(len(req_dates), dtype=np.float64)
    valid = pos >= 0
    if valid.any():
        vals = drift_5d.to_numpy(dtype=np.float64)[pos[valid]]
        out[valid] = np.where(np.isfinite(vals), vals, 0.0)
    return out


def extract_beta_60d(
    feat: pd.DataFrame | None,
    rows: pd.DataFrame,
    prices: pd.DataFrame | None = None,
    benchmark: str = "SPY",
) -> np.ndarray:
    """Point-in-time 60-day stock market beta from `feat['beta_60d']` (fallback: rolling cov/var or 1.0), clipped to [0.2, 2.5]."""
    key_df = rows[["date", "ticker"]].copy()
    key_df["date"] = pd.to_datetime(key_df["date"]).dt.tz_localize(None).dt.normalize()
    beta = pd.Series(np.nan, index=key_df.index, dtype=np.float64)

    if feat is not None and not feat.empty and "beta_60d" in feat.columns:
        f = feat[["date", "ticker", "beta_60d"]].copy()
        f["date"] = pd.to_datetime(f["date"]).dt.tz_localize(None).dt.normalize()
        f = f.drop_duplicates(["date", "ticker"], keep="last").set_index(["date", "ticker"])["beta_60d"]
        mi = pd.MultiIndex.from_frame(key_df[["date", "ticker"]])
        beta = pd.Series(f.reindex(mi).to_numpy(dtype=np.float64), index=key_df.index)

    missing_mask = ~np.isfinite(beta.to_numpy())
    if missing_mask.any() and prices is not None and not prices.empty:
        px = prices[["date", "ticker", "adjClose"]].copy()
        px["date"] = pd.to_datetime(px["date"]).dt.tz_localize(None).dt.normalize()
        px = px.drop_duplicates(["date", "ticker"], keep="last")
        need_tickers = set(key_df.loc[missing_mask, "ticker"].unique()) | {benchmark}
        wide = px[px["ticker"].isin(need_tickers)].pivot(index="date", columns="ticker", values="adjClose").sort_index()
        if benchmark in wide.columns:
            rets = wide.pct_change(fill_method=None)
            spy_r = rets[benchmark]
            spy_var = spy_r.rolling(60, min_periods=20).var()
            for idx_i in key_df.index[missing_mask]:
                d_i, tk_i = key_df.at[idx_i, "date"], key_df.at[idx_i, "ticker"]
                if tk_i not in rets.columns:
                    continue
                sub_r = rets.loc[:d_i, tk_i]
                sub_s = spy_r.loc[:d_i]
                sub_v = spy_var.loc[:d_i]
                if len(sub_r) >= 21 and np.isfinite(sub_v.iloc[-1]) and sub_v.iloc[-1] > 1e-12:
                    cov_val = sub_r.tail(60).cov(sub_s.tail(60))
                    if np.isfinite(cov_val):
                        beta.at[idx_i] = float(cov_val / sub_v.iloc[-1])

    arr = beta.to_numpy(dtype=np.float64)
    arr = np.where(np.isfinite(arr), arr, BETA_DEFAULT)
    return np.clip(arr, BETA_CLIP[0], BETA_CLIP[1])


def apply_dynamic_capm(
    df: pd.DataFrame,
    feat: pd.DataFrame | None,
    prices: pd.DataFrame,
    benchmark: str = "SPY",
) -> pd.DataFrame:
    """Ensure a forecast DataFrame uses dynamic CAPM market_drift = beta_60d * spy_drift_5d while keeping alpha & rank fixed."""
    if df is None or df.empty:
        return df
    out = df.copy()
    out["date"] = pd.to_datetime(out["date"]).dt.tz_localize(None).dt.normalize()
    has_capm = (
        {"alpha", "beta_60d", "spy_drift_5d", "market_drift"}.issubset(out.columns)
        and out[["alpha", "beta_60d", "spy_drift_5d", "market_drift"]].notna().all().all()
    )
    if has_capm:
        out["market_part"] = out["market_drift"].astype(float)
        out["pred"] = out["pred_ret_5d"].astype(float)
        out["pred_rank_pct"] = out.groupby("date")["alpha"].rank(pct=True)
        out["rank"] = out.groupby("date")["alpha"].rank(ascending=False, method="min").astype(int)
        return out

    old_pred = out["pred_ret_5d"].astype(float).to_numpy()
    if "alpha" in out.columns and out["alpha"].notna().all():
        alpha = out["alpha"].astype(float).to_numpy()
    elif "market_part" in out.columns and out["market_part"].notna().all():
        alpha = old_pred - out["market_part"].astype(float).to_numpy()
    else:
        alpha = old_pred - out.groupby("date")["pred_ret_5d"].transform("mean").astype(float).to_numpy()

    spy_drift = compute_spy_drift_5d(prices, out["date"], benchmark=benchmark)
    beta = extract_beta_60d(feat, out[["date", "ticker"]], prices=prices, benchmark=benchmark)
    mkt_drift = beta * spy_drift
    new_pred = alpha + mkt_drift
    delta = new_pred - old_pred

    out["alpha"] = alpha
    out["beta_60d"] = beta
    out["spy_drift_5d"] = spy_drift
    out["market_drift"] = mkt_drift
    out["market_part"] = mkt_drift
    out["pred_ret_5d"] = new_pred
    out["pred"] = new_pred
    for col in ("lo80", "hi80", "lo95", "hi95"):
        if col in out.columns:
            out[col] = out[col].astype(float).to_numpy() + delta
    out["pred_rank_pct"] = out.groupby("date")["alpha"].rank(pct=True)
    out["rank"] = out.groupby("date")["alpha"].rank(ascending=False, method="min").astype(int)
    return out


@lru_cache(maxsize=1)
def load_bundle(path: str | Path = C.MODEL_DIR / "final_model.joblib") -> dict:
    return joblib.load(path)


def clear_bundle_cache() -> None:
    load_bundle.cache_clear()


def model_inputs(feat: pd.DataFrame, prices: pd.DataFrame, sectors: pd.Series, meta: dict,
                 rows: pd.DataFrame, filings: pd.DataFrame | None = None,
                 raw_xbrl: pd.DataFrame | None = None) -> np.ndarray:
    """Input matrix of the final model for the given (date, ticker) rows of `feat`.

    feat     output of factors.compute_features (stock rows of every day in the price window)
    prices   the daily bars of the window, SPY included (the same frame that produced `feat`)
    sectors  ticker -> GICS sector
    """
    X = rows.join(feat.set_index(["date", "ticker"]), on=["date", "ticker"])
    agent = meta.get("agent_formulas") or {}
    if agent:
        from research.factor_agent.dsl import FILING_FIELDS
        from research.factor_agent.features import build_fields, factor_columns
        # the training panel has no forward-filled days (factors.align_to_calendar flags them in was_missing)
        real = feat[~feat.was_missing] if "was_missing" in feat else feat
        panel = real[["ticker", "date"] + list(FILING_FIELDS)].assign(sector=lambda d: d.ticker.map(sectors))
        fields = build_fields(prices, panel, sorted(feat.ticker.unique()))
        X = pd.concat([X, factor_columns(agent, fields, rows).set_index(X.index)], axis=1)
    inst_cols = [c for c in meta["columns"] if c.startswith("inst_") and c not in X.columns]
    if inst_cols:
        from data_pipeline.alpha_factors import institutional_columns
        inst_df = institutional_columns(prices, sectors, rows, cols=inst_cols, filings=filings, raw_xbrl=raw_xbrl)
        X = pd.concat([X, inst_df.set_index(X.index)], axis=1)
    return X[meta["columns"]].astype(float).fillna(0.0).to_numpy(np.float32)


def predict(feat: pd.DataFrame, prices: pd.DataFrame, sectors: pd.Series, dates: list,
            bundle: dict | None = None, filings: pd.DataFrame | None = None,
            raw_xbrl: pd.DataFrame | None = None) -> pd.DataFrame:
    """5-day return forecast with dynamic CAPM market component (`beta_60d * spy_drift_5d`) and calibrated bands."""
    bundle = bundle or load_bundle()
    meta = bundle["meta"]
    feat = feat.assign(date=pd.to_datetime(feat.date).dt.tz_localize(None).dt.normalize())
    req_dates = pd.to_datetime(dates).tz_localize(None).normalize()
    rows = feat.loc[feat.date.isin(req_dates), ["date", "ticker"]].reset_index(drop=True)
    X = model_inputs(feat, prices, sectors, meta, rows, filings=filings, raw_xbrl=raw_xbrl)

    alpha = predict_alpha(bundle, X)
    spy_drift = compute_spy_drift_5d(prices, rows["date"])
    beta = extract_beta_60d(feat, rows, prices=prices)
    mkt_drift = beta * spy_drift
    pred = alpha + mkt_drift

    out = rows.assign(
        alpha=alpha,
        beta_60d=beta,
        spy_drift_5d=spy_drift,
        market_drift=mkt_drift,
        market_part=mkt_drift,
        pred=pred,
        pred_ret_5d=pred,
    )
    # Cross-sectional percentile & rank depend strictly on pure stock alpha, never on market beta/drift
    out["pred_rank_pct"] = out.groupby("date")["alpha"].rank(pct=True)
    vol = rows.join(feat.set_index(["date", "ticker"])["vol_60d"], on=["date", "ticker"]).vol_60d
    out["sigma_5d"] = (vol * np.sqrt(5)).to_numpy()
    band = meta.get("band", {})
    for level, (lo, hi) in BAND_LEVELS.items():
        if lo in band:
            out[f"lo{level}"] = out.pred_ret_5d + band[lo] * out.sigma_5d
            out[f"hi{level}"] = out.pred_ret_5d + band[hi] * out.sigma_5d
    out["model"] = meta["candidate"]
    return out
