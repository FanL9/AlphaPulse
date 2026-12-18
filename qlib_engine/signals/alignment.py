"""Unified offline/online signal alignment & dynamic CAPM impact auditor.

Existing AlphaPulse discrepancy identified during audit:
  - Offline (`test_predictions.parquet`): `raw_pred = alpha + static_intercept` (~+34 bps/5d for Ridge).
    Cross-sectional ranking equals pure alpha, while total-return magnitude carries a constant drift.
  - Online (`research/model_selection/serving.py: apply_dynamic_capm`):
    `pred_ret_5d = alpha + beta_60d * spy_drift_5d`, where
    `spy_drift_5d = clip(5 * EWMA(span=60, min_periods=20)(spy_ret_1d), -60bp, +60bp)` and
    `beta_60d = clip(rolling_cov(r_i, r_SPY, 60) / rolling_var(r_SPY, 60), 0.2, 2.5)`.
    Online ranking explicitly uses pure `alpha`, whereas total-return forecasts and bands shift
    by `beta_60d * spy_drift_5d`.

This module exposes `signal_mode` as an explicit, independent experiment variable:
  - `pure_alpha`:    cross-sectionally demeaned daily alpha (`raw_pred - daily_mean(raw_pred)`).
                     Recommended canonical ranking & portfolio optimization signal.
  - `raw_pred`:      exact unmodified offline model output (preserves static intercept).
  - `dynamic_capm`:  `pure_alpha + beta_60d * spy_drift_5d`, computed strictly Point-in-Time
                     using prices `<= signal_date` to measure the exact effect of dynamic CAPM
                     when used as a ranking/optimization score or total-return point estimate.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from qlib_engine import config as C

SIGNAL_MODES: tuple[str, ...] = ("pure_alpha", "raw_pred", "dynamic_capm")


def compute_point_in_time_spy_drift_5d(
    prices: pd.DataFrame,
    dates: pd.Series | pd.DatetimeIndex,
    benchmark: str = C.BENCHMARK_TICKER,
) -> pd.Series:
    """Strictly Point-in-Time SPY 5-day expected drift matching `serving.py`."""
    req = pd.to_datetime(pd.Series(dates)).dt.tz_localize(None).dt.normalize()
    spy = prices.loc[prices["ticker"].astype(str).str.upper() == benchmark.upper(), ["date", "adjClose"]].copy()
    if spy.empty:
        return pd.Series(0.0, index=req.index, dtype=np.float64)
    spy["date"] = pd.to_datetime(spy["date"]).dt.tz_localize(None).dt.normalize()
    spy = spy.dropna(subset=["date", "adjClose"]).drop_duplicates("date", keep="last").sort_values("date")
    ret_1d = spy.set_index("date")["adjClose"].astype(float).pct_change()
    ewm_daily = ret_1d.ewm(span=C.SPY_DRIFT_SPAN, min_periods=C.SPY_DRIFT_MIN_PERIODS).mean()
    drift_5d = (ewm_daily * 5.0).clip(C.SPY_DRIFT_CLIP[0], C.SPY_DRIFT_CLIP[1])

    idx = drift_5d.index
    pos = idx.searchsorted(req.to_numpy(), side="right") - 1
    vals = np.zeros(len(req), dtype=np.float64)
    valid = pos >= 0
    if valid.any():
        raw_vals = drift_5d.to_numpy(dtype=np.float64)[pos[valid]]
        vals[valid] = np.where(np.isfinite(raw_vals), raw_vals, 0.0)
    return pd.Series(vals, index=req.index, dtype=np.float64)


def compute_point_in_time_beta_60d(
    prices: pd.DataFrame,
    key_df: pd.DataFrame,
    benchmark: str = C.BENCHMARK_TICKER,
) -> pd.Series:
    """Strictly Point-in-Time rolling 60-day beta vs SPY matching `serving.py`."""
    px = prices[["date", "ticker", "adjClose"]].copy()
    px["date"] = pd.to_datetime(px["date"]).dt.tz_localize(None).dt.normalize()
    px["ticker"] = px["ticker"].astype(str).str.upper()
    px = px.drop_duplicates(["date", "ticker"], keep="last")

    wide = px.pivot(index="date", columns="ticker", values="adjClose").sort_index()
    if benchmark.upper() not in wide.columns:
        return pd.Series(C.BETA_DEFAULT, index=key_df.index, dtype=np.float64)

    rets = wide.pct_change(fill_method=None)
    spy_r = rets[benchmark.upper()]
    spy_var = spy_r.rolling(C.BETA_WINDOW, min_periods=C.BETA_MIN_PERIODS).var()
    cov_df = rets.rolling(C.BETA_WINDOW, min_periods=C.BETA_MIN_PERIODS).cov(spy_r)
    beta_wide = cov_df.div(spy_var.replace(0.0, np.nan), axis=0)

    stacked = beta_wide.stack().rename("beta_60d")
    stacked.index.names = ["date", "ticker"]
    mi = pd.MultiIndex.from_arrays(
        [
            pd.to_datetime(key_df["date"]).dt.tz_localize(None).dt.normalize(),
            key_df["ticker"].astype(str).str.upper(),
        ]
    )
    arr = stacked.reindex(mi).to_numpy(dtype=np.float64)
    arr = np.where(np.isfinite(arr), arr, C.BETA_DEFAULT)
    return pd.Series(np.clip(arr, C.BETA_CLIP[0], C.BETA_CLIP[1]), index=key_df.index, dtype=np.float64)


def apply_signal_mode(
    signal_panel: pd.DataFrame,
    signal_mode: str = "pure_alpha",
    prices: pd.DataFrame | None = None,
    prices_path: Path = C.RAW_PRICES_FILE,
    benchmark: str = C.BENCHMARK_TICKER,
) -> pd.DataFrame:
    """Enrich a signal panel with `pure_alpha`, `dynamic_capm`, and the selected `score` column.

    Returns a DataFrame with columns:
      `date`, `ticker`, `raw_pred`, `pure_alpha`, `beta_60d`, `spy_drift_5d`,
      `market_drift`, `dynamic_capm`, `score`, `y`.
    """
    if signal_mode not in SIGNAL_MODES:
        raise ValueError(f"Unsupported signal_mode '{signal_mode}'. Expected one of {SIGNAL_MODES}.")

    df = signal_panel.copy()
    df["date"] = pd.to_datetime(df["date"]).dt.tz_localize(None).dt.normalize()
    df["ticker"] = df["ticker"].astype(str).str.upper()

    # Pure cross-sectional alpha strips daily intercept / common drift
    daily_mean = df.groupby("date")["raw_pred"].transform("mean")
    df["pure_alpha"] = df["raw_pred"] - daily_mean

    px = prices if prices is not None else pd.read_parquet(prices_path, columns=["ticker", "date", "adjClose"])
    df["spy_drift_5d"] = compute_point_in_time_spy_drift_5d(px, df["date"], benchmark=benchmark).to_numpy()
    df["beta_60d"] = compute_point_in_time_beta_60d(px, df[["date", "ticker"]], benchmark=benchmark).to_numpy()
    df["market_drift"] = df["beta_60d"] * df["spy_drift_5d"]
    df["dynamic_capm"] = df["pure_alpha"] + df["market_drift"]

    if signal_mode == "pure_alpha":
        df["score"] = df["pure_alpha"]
    elif signal_mode == "raw_pred":
        df["score"] = df["raw_pred"]
    else:
        df["score"] = df["dynamic_capm"]
    return df


def to_qlib_score_series(aligned_df: pd.DataFrame, score_col: str = "score") -> pd.Series:
    """Convert aligned signal panel to Qlib `(datetime, instrument)` MultiIndex Series."""
    s = aligned_df.set_index(["date", "ticker"])[score_col].astype(np.float64)
    s.index.names = ["datetime", "instrument"]
    s.name = "score"
    return s.sort_index()


def _daily_rank_ic(df: pd.DataFrame, col: str) -> pd.Series:
    def _corr(g: pd.DataFrame) -> float:
        sub = g[[col, "y"]].dropna()
        if len(sub) < 10 or sub[col].nunique() < 2 or sub["y"].nunique() < 2:
            return np.nan
        return float(sub[col].corr(sub["y"], method="spearman"))

    return df.groupby("date", sort=True).apply(_corr, include_groups=False)


def audit_dynamic_capm_impact(
    signal_panel: pd.DataFrame,
    prices: pd.DataFrame | None = None,
    top_k: int = C.DEFAULT_TOP_K,
) -> dict[str, Any]:
    """Quantify exact offline vs. online impact of dynamic CAPM on ranking, point accuracy, and Top-K membership."""
    enriched = apply_signal_mode(signal_panel, signal_mode="pure_alpha", prices=prices)
    modes = ("raw_pred", "pure_alpha", "dynamic_capm")
    summary: dict[str, Any] = {}

    for mode in modes:
        ic_s = _daily_rank_ic(enriched, mode).dropna()
        err = enriched[mode] - enriched["y"]
        rmse = float(np.sqrt(np.mean(err ** 2)))
        mae = float(np.mean(np.abs(err)))
        mean_ic = float(ic_s.mean()) if len(ic_s) else 0.0
        ic_std = float(ic_s.std(ddof=1)) if len(ic_s) > 1 else 0.0
        icir = float(mean_ic / ic_std * np.sqrt(252.0 / 5.0)) if ic_std > 1e-12 else 0.0
        summary[mode] = {
            "mean_rank_ic": round(mean_ic, 6),
            "ic_std": round(ic_std, 6),
            "annualized_icir": round(icir, 4),
            "rmse_5d": round(rmse, 6),
            "mae_5d": round(mae, 6),
            "mean_pred_bps": round(float(enriched[mode].mean() * 1e4), 3),
            "std_pred_bps": round(float(enriched[mode].std() * 1e4), 3),
        }

    # Measure Top-K membership overlap between pure_alpha and dynamic_capm / raw_pred
    overlaps_capm = []
    overlaps_raw = []
    beta_diff_capm = []
    for _, g in enriched.groupby("date", sort=True):
        top_alpha = set(g.nlargest(top_k, "pure_alpha")["ticker"])
        top_raw = set(g.nlargest(top_k, "raw_pred")["ticker"])
        top_capm = set(g.nlargest(top_k, "dynamic_capm")["ticker"])
        overlaps_raw.append(len(top_alpha & top_raw) / max(top_k, 1))
        overlaps_capm.append(len(top_alpha & top_capm) / max(top_k, 1))
        b_alpha = float(g.loc[g["ticker"].isin(top_alpha), "beta_60d"].mean())
        b_capm = float(g.loc[g["ticker"].isin(top_capm), "beta_60d"].mean())
        beta_diff_capm.append(b_capm - b_alpha)

    return {
        "dates": int(enriched["date"].nunique()),
        "top_k": int(top_k),
        "metrics_by_mode": summary,
        "topk_overlap_raw_vs_pure_alpha": round(float(np.mean(overlaps_raw)), 4),
        "topk_overlap_dynamic_capm_vs_pure_alpha": round(float(np.mean(overlaps_capm)), 4),
        "mean_beta_shift_dynamic_capm_minus_alpha": round(float(np.mean(beta_diff_capm)), 4),
        "mean_abs_market_drift_bps": round(float(enriched["market_drift"].abs().mean() * 1e4), 3),
        "diagnosis": (
            "raw_pred and pure_alpha produce identical cross-sectional rankings (overlap=1.0) because "
            "the daily intercept is cross-sectionally constant. Adding dynamic CAPM (beta_60d * spy_drift_5d) "
            "directly into ranking shifts Top-K membership toward high/low-beta names depending on SPY trend; "
            "therefore AlphaPulse's unified contract keeps pure_alpha strictly for cross-sectional ranking/MVO "
            "while treating dynamic_capm as an explicit, toggleable experiment variable."
        ),
    }
