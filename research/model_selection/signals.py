"""Signal-combination models and feature-set construction for the Model Selection Agent (v2).

Combination models ("multi-factor models" in the classic quantitative sense) fit only on a fold's training
rows: every factor gets a weight from its daily Rank IC over the training dates, the weighted sum of the
z-scored factors is the composite signal, and a one-variable regression of the training target on the
composite gives the forecast's level and scale.

    equal          weight = sign of the training IC (each factor counts the same)
    ic_weighted    weight = mean training IC
    icir_weighted  weight = mean training IC / its standard deviation (rewards consistent factors)

Feature sets are built from the factor library with rules that only look at 2011-2018, the period before
every validation year, so choosing the factors does not use the validation years that score the models.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def daily_rank_ic(values: pd.DataFrame, target: pd.Series, dates: pd.Series) -> pd.DataFrame:
    """Daily cross-sectional Spearman correlation of every column with the target (dates x columns)."""
    d = values.copy()
    d["__y"] = target.values
    d["__date"] = dates.values
    r = d.groupby("__date").rank()
    r["__date"] = dates.values
    centered = r - r.groupby("__date").transform("mean")
    centered["__date"] = dates.values
    cy = centered.pop("__y")
    num = centered.drop(columns="__date").mul(cy, axis=0).groupby(dates.values).sum()
    den = np.sqrt((centered.drop(columns="__date") ** 2).groupby(dates.values).sum()
                  .mul((cy ** 2).groupby(dates.values).sum(), axis=0))
    return num / den.where(den > 0)


class Composite:
    """Weighted sum of factor z-scores with weights from the training window's daily Rank IC."""

    def __init__(self, scheme: str = "ic_weighted", daily_ic: pd.DataFrame | None = None, min_abs_t: float = 0.0):
        self.scheme, self.daily_ic, self.min_abs_t = scheme, daily_ic, min_abs_t

    def fit(self, X: np.ndarray, y: np.ndarray, train_dates: pd.DatetimeIndex):
        ic = self.daily_ic.reindex(train_dates).iloc[::5]               # non-overlapping 5-day periods
        mean, std = ic.mean().to_numpy(), ic.std().to_numpy()
        t = mean / np.where(std > 0, std, np.nan) * np.sqrt(ic.count().to_numpy())
        w = {"equal": np.sign(mean), "ic_weighted": mean, "icir_weighted": mean / np.where(std > 0, std, np.nan)}[self.scheme]
        w = np.where(np.abs(np.nan_to_num(t)) >= self.min_abs_t, np.nan_to_num(w), 0.0)
        self.weights_ = w
        s = X @ w
        b = np.cov(s, y)[0, 1] / s.var() if s.var() > 0 else 0.0
        self.coef_, self.intercept_ = b, y.mean() - b * s.mean()
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        return self.intercept_ + self.coef_ * (X @ self.weights_)


def decorrelate(report: pd.DataFrame, values: pd.DataFrame, score: str, max_corr: float = 0.8,
                sample: np.ndarray | None = None) -> list[str]:
    """Greedy pick in order of |score|: keep a factor only if |rank correlation| with every kept one is <= max_corr."""
    v = values if sample is None else values.loc[sample]
    ranks = v.rank(pct=True)
    kept = []
    for f in report.reindex(report[score].abs().sort_values(ascending=False).index).factor:
        if not kept:
            kept.append(f)
            continue
        c = ranks[kept].corrwith(ranks[f]).abs()
        if (c <= max_corr).all():
            kept.append(f)
    return kept
