"""Turn vendor bars into as-traded prices plus a total-return `adj_factor`, without rewriting older bars.

Convention (the same as the historical `yfinance_eod` rows):
  - `open/high/low/close` are as traded on the day; `adj_* = raw * adj_factor`.
  - A split multiplies the factor by the split ratio; a dividend multiplies it by 1 / (1 - dividend / previous close).
    The adjusted series is therefore a total-return series: each dividend counts once, through the factor,
    and is never also booked as cash.

Yahoo returns prices already divided by every later split, and `Adj Close` can lag the dividend event. The factor
is chained day by day from a trusted bar in the lake, so nothing before that bar changes.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

NOISE = 1e-5                # vendor rounding of Adj Close / Close on days without any event
REVISION_TOL = 2e-5         # a stored factor further off than this is corrected
BASIS_TOL = 0.02            # raw prices further apart than this are on different split bases
SUSPECT_MOVE = 0.30         # an adjusted one-day move this large is checked against the next session first


@dataclass
class Chain:
    """Expected lake values after `anchor`, or the reason why the vendor data cannot be trusted."""

    bars: pd.DataFrame = field(default_factory=pd.DataFrame)
    problem: str | None = None


def clean_vendor_frame(sub: pd.DataFrame) -> pd.DataFrame:
    """One ticker from `yf.download(auto_adjust=False, actions=True)` with tidy dates and event columns."""
    if sub is None or sub.empty or "Close" not in sub.columns:
        return pd.DataFrame()
    v = sub.copy()
    v.index = pd.to_datetime(v.index).tz_localize(None).normalize()
    v = v[~v.index.duplicated(keep="last")].sort_index()
    for c in ("Open", "High", "Low", "Close", "Adj Close", "Volume", "Dividends", "Stock Splits"):
        v[c] = pd.to_numeric(v[c], errors="coerce") if c in v.columns else np.nan
    v["Dividends"] = v["Dividends"].fillna(0.0).clip(lower=0.0)
    v["split"] = v["Stock Splits"].where(v["Stock Splits"] > 0, 1.0).fillna(1.0)
    v["later_splits"] = v["split"][::-1].cumprod()[::-1] / v["split"]       # splits strictly after each day
    return v[v["Close"] > 0]


def forward_chain(
    vendor: pd.DataFrame, anchor_date: pd.Timestamp, anchor_close: float, anchor_factor: float, volume_basis: float = 1.0
) -> Chain:
    """Expected as-traded bar and factor for every vendor day after `anchor_date`.

    `vendor` must reach the present, so that a split after the last wanted bar is known and undone.
    `volume_basis` is the product of splits already applied since the lake's split-adjusted volume basis.
    """
    if vendor.empty or anchor_date not in vendor.index:
        return Chain(problem="anchor day missing at vendor")
    a = vendor.loc[anchor_date]
    if abs(a["Close"] * a["later_splits"] / anchor_close - 1.0) > BASIS_TOL:
        return Chain(problem=f"vendor price basis does not match the lake on {anchor_date.date()}")

    v = vendor.loc[anchor_date:]
    prev_close = v["Close"].shift(1)
    observed = (v["Adj Close"] / v["Close"]).pipe(lambda r: r / r.shift(1))
    implied = 1.0 / (1.0 - v["Dividends"] / prev_close)
    step = observed.where(np.isfinite(observed) & (observed > 0) & ((observed - 1.0).abs() > NOISE), 1.0)
    # The event is known but Adj Close has not caught up: use the event itself, instead of (not on top of) the ratio
    lagging = (v["Dividends"] > 0) & np.isfinite(implied) & ((step - implied).abs() > 0.5 * (implied - 1.0))
    step = step.mask(lagging, implied)
    step.iloc[0] = 1.0
    splits = v["split"].where(v.index > anchor_date, 1.0).cumprod()

    k = v["later_splits"]
    out = pd.DataFrame(index=v.index)
    out["close"] = v["Close"] * k
    out["open"] = (v["Open"] * k).where(v["Open"] > 0, out["close"])
    out["high"] = pd.concat([v["High"] * k, out["open"], out["close"]], axis=1).max(axis=1)
    out["low"] = pd.concat([v["Low"] * k, out["open"], out["close"]], axis=1).min(axis=1)
    out["volume"] = v["Volume"].fillna(0.0).clip(lower=0.0) / k
    out["adj_volume"] = out["volume"] / (volume_basis * splits)
    out["div_cash"] = v["Dividends"] * k
    out["split_factor"] = v["split"]
    out["adj_factor"] = anchor_factor * step.cumprod() * splits
    for c in ("open", "high", "low", "close"):
        out[f"adj_{c}"] = out[c] * out["adj_factor"]
    out["total_return"] = out["adj_close"].pct_change()
    return Chain(bars=out.iloc[1:])


def needs_revision(stored: pd.Series, expected: pd.Series) -> str | None:
    """Why a stored forward bar must be corrected, or None. A recorded event is never removed again."""
    if stored["div_cash"] > expected["div_cash"] * 1.0001 + 1e-9 or (stored["split_factor"] != 1.0 and expected["split_factor"] == 1.0):
        return None
    if abs(stored["close"] / expected["close"] - 1.0) > BASIS_TOL:
        return "price_basis"
    if abs(stored["split_factor"] / expected["split_factor"] - 1.0) > 1e-9:
        return "split"
    if expected["div_cash"] > stored["div_cash"] * 1.0001 + 1e-9:
        return "dividend"
    if abs(stored["adj_factor"] / expected["adj_factor"] - 1.0) > REVISION_TOL:
        return "adjustment_factor"
    return None
