"""A library of published, widely used factors, computed point-in-time on wide (date x ticker) data.

Three groups:
  fundamental  value, quality, investment and earnings factors from the SEC XBRL company facts
               (Fama & French 1992/2015, Sloan 1996, Novy-Marx 2013, Cooper et al. 2008, Pontiff & Woodgate 2008)
  anomaly      price/volume anomalies from the asset-pricing literature: idiosyncratic volatility (Ang et al.
               2006), MAX (Bali et al. 2011), illiquidity (Amihud 2002), co-skewness (Harvey & Siddique 2000),
               downside beta (Ang, Chen & Xing 2006), seasonality (Heston & Sadka 2008), long-term reversal
               (De Bondt & Thaler 1985), industry momentum (Moskowitz & Grinblatt 1999), turnover, overnight
               and intraday returns
  alpha158     the 158 price/volume features of Microsoft Qlib's Alpha158 set (K-bar shape, price levels and
               rolling statistics over 5, 10, 20, 30 and 60 days)
Every factor on day t uses only data up to the close of day t (rolling windows look backwards; filings are
usable from the day after they were filed).
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from numpy.lib.stride_tricks import sliding_window_view

from .fundamentals import daily_panel, split_adjusted_shares

EPS = 1e-12
WINDOWS = (5, 10, 20, 30, 60)


# ----------------------------------------------------------------------------- helpers
def _roll(x: pd.DataFrame, d: int):
    return x.rolling(d, min_periods=d)


def _window_apply(x: pd.DataFrame, d: int, fn) -> pd.DataFrame:
    """fn over the last d rows of each column (numpy, fast), NaN for the first d-1 rows."""
    a = x.to_numpy(dtype=float)
    out = np.full(a.shape, np.nan)
    if len(a) >= d:
        w = sliding_window_view(a, d, axis=0)                     # (n-d+1, cols, d)
        out[d - 1:] = fn(w)
    return pd.DataFrame(out, index=x.index, columns=x.columns)


def _slope_stats(y: pd.DataFrame, d: int):
    """Rolling regression of y on time (0..d-1): slope, R-squared and the residual of the last point."""
    k = pd.Series(np.arange(len(y), dtype=float), index=y.index)
    sy, syy = _roll(y, d).sum(), _roll(y * y, d).sum()
    sky = _roll(y.mul(k, axis=0), d).sum()
    start = (k - d + 1)
    siy = sky.sub(sy.mul(start, axis=0))                           # sum of j * y_j, j = 0..d-1
    si, sii = d * (d - 1) / 2, (d - 1) * d * (2 * d - 1) / 6
    var_i = sii - si * si / d
    slope = (siy - si * sy / d) / var_i
    var_y = syy - sy * sy / d
    rsq = (slope * slope * var_i / var_y.where(var_y > EPS)).clip(0, 1)
    resid = y - (sy / d + slope * (d - 1) / 2)
    return slope, rsq, resid


def _sector_mean(x: pd.DataFrame, sectors: pd.Series) -> pd.DataFrame:
    return x.T.groupby(sectors.reindex(x.columns)).transform("mean").T


# ----------------------------------------------------------------------------- Alpha158
def alpha158(f: dict) -> dict[str, pd.DataFrame]:
    o, h, l, c, v = f["open"], f["high"], f["low"], f["close"], f["volume"]
    vwap = f["vwap"]
    out = {
        "KMID": (c - o) / o, "KLEN": (h - l) / o, "KMID2": (c - o) / (h - l + EPS),
        "KUP": (h - np.maximum(o, c)) / o, "KUP2": (h - np.maximum(o, c)) / (h - l + EPS),
        "KLOW": (np.minimum(o, c) - l) / o, "KLOW2": (np.minimum(o, c) - l) / (h - l + EPS),
        "KSFT": (2 * c - h - l) / o, "KSFT2": (2 * c - h - l) / (h - l + EPS),
        "OPEN0": o / c, "HIGH0": h / c, "LOW0": l / c, "VWAP0": vwap / c,
    }
    dc = c - c.shift(1)
    dv = v - v.shift(1)
    lv = np.log(v + 1)
    ret = c / c.shift(1)
    for d in WINDOWS:
        slope, rsq, resid = _slope_stats(c, d)
        mx, mn = _roll(h, d).max(), _roll(l, d).min()
        imax = _window_apply(h, d, lambda w: np.argmax(np.nan_to_num(w, nan=-np.inf), axis=-1)) + 1
        imin = _window_apply(l, d, lambda w: np.argmin(np.nan_to_num(w, nan=np.inf), axis=-1)) + 1
        out.update({
            f"ROC{d}": c.shift(d) / c, f"MA{d}": _roll(c, d).mean() / c, f"STD{d}": _roll(c, d).std() / c,
            f"BETA{d}": slope / c, f"RSQR{d}": rsq, f"RESI{d}": resid / c,
            f"MAX{d}": mx / c, f"MIN{d}": mn / c,
            f"QTLU{d}": _roll(c, d).quantile(0.8) / c, f"QTLD{d}": _roll(c, d).quantile(0.2) / c,
            f"RANK{d}": _roll(c, d).rank(pct=True), f"RSV{d}": (c - mn) / (mx - mn + EPS),
            f"IMAX{d}": imax / d, f"IMIN{d}": imin / d, f"IMXD{d}": (imax - imin) / d,
            f"CORR{d}": _roll(c, d).corr(lv, pairwise=False),
            f"CORD{d}": _roll(ret, d).corr(np.log(v / v.shift(1) + 1), pairwise=False),
            f"CNTP{d}": _roll((dc > 0).astype(float).where(dc.notna()), d).mean(),
            f"CNTN{d}": _roll((dc < 0).astype(float).where(dc.notna()), d).mean(),
            f"SUMP{d}": _roll(dc.clip(lower=0), d).sum() / (_roll(dc.abs(), d).sum() + EPS),
            f"SUMN{d}": _roll((-dc).clip(lower=0), d).sum() / (_roll(dc.abs(), d).sum() + EPS),
            f"VMA{d}": _roll(v, d).mean() / (v + EPS), f"VSTD{d}": _roll(v, d).std() / (v + EPS),
            f"WVMA{d}": _roll((ret - 1).abs() * v, d).std() / (_roll((ret - 1).abs() * v, d).mean() + EPS),
            f"VSUMP{d}": _roll(dv.clip(lower=0), d).sum() / (_roll(dv.abs(), d).sum() + EPS),
            f"VSUMN{d}": _roll((-dv).clip(lower=0), d).sum() / (_roll(dv.abs(), d).sum() + EPS),
        })
        out[f"CNTD{d}"] = out[f"CNTP{d}"] - out[f"CNTN{d}"]
        out[f"SUMD{d}"] = out[f"SUMP{d}"] - out[f"SUMN{d}"]
        out[f"VSUMD{d}"] = out[f"VSUMP{d}"] - out[f"VSUMN{d}"]
    return out


# ----------------------------------------------------------------------------- anomalies
def anomalies(f: dict, shares: pd.DataFrame | None) -> dict[str, pd.DataFrame]:
    r, m, c = f["returns"], f["mkt_ret"], f["close"]
    sectors = f["__sectors__"]
    out = {}
    for d in (20, 60):
        beta = _roll(r, d).cov(m, pairwise=False) / _roll(m, d).var()
        out[f"ivol_{d}"] = np.sqrt((_roll(r, d).var() - beta ** 2 * _roll(m, d).var()).clip(lower=0))
    out["max_ret_20"] = _roll(r, 20).max()
    out["min_ret_20"] = _roll(r, 20).min()
    out["max5_ret_20"] = _window_apply(r, 20, lambda w: np.sort(w, axis=-1)[..., -5:].mean(axis=-1))
    out["amihud_20"] = np.log(_roll(r.abs() / (f["dollar_volume"] + 1.0), 20).mean() * 1e9 + 1e-6)
    for d in (60, 120):
        rd, md = r - _roll(r, d).mean(), m - _roll(m, d).mean()
        out[f"coskew_{d}"] = _roll(rd * md * md, d).mean() / (_roll(r, d).std() * _roll(m, d).var())
    down = m.where(m < _roll(m, 120).mean())
    out["downside_beta_120"] = _roll(r.where(down.notna()), 120).cov(down, pairwise=False) / _roll(down, 120).var()
    out["beta_252"] = _roll(r, 252).cov(m, pairwise=False) / _roll(m, 252).var()
    out["skew_60"] = _roll(r, 60).skew()
    out["season_1y2y"] = ((c.shift(247) / c.shift(252) - 1) + (c.shift(499) / c.shift(504) - 1)) / 2
    out["ltr_1y_2y"] = c.shift(252) / c.shift(504) - 1
    for d in (20, 120):
        rd = c / c.shift(d) - 1
        out[f"ind_mom_{d}"] = _sector_mean(rd, sectors)
        out[f"ind_rel_ret_{d}"] = rd - out[f"ind_mom_{d}"]
    out["overnight_20"] = _roll(f["ret_overnight"], 20).sum()
    out["intraday_20"] = _roll(f["ret_intraday"], 20).sum()
    out["overnight_minus_intraday_20"] = out["overnight_20"] - out["intraday_20"]
    out["vol_of_vol_60"] = _roll(_roll(r.abs(), 5).mean(), 60).std() / (_roll(r.abs(), 60).mean() + EPS)
    if shares is not None:
        turn = f["volume"] / shares
        out["turnover_20"] = _roll(turn, 20).mean()
        out["turnover_ratio_5_60"] = _roll(turn, 5).mean() / (_roll(turn, 60).mean() + EPS)
    return out


# ----------------------------------------------------------------------------- fundamentals
def fundamentals(P: dict, mcap: pd.DataFrame, shares: pd.DataFrame) -> dict[str, pd.DataFrame]:
    g = lambda k: P[k]
    assets = g("assets").where(g("assets") > 0)
    equity = g("equity")
    has_cfo = g("cfo_ttm").notna()
    zero_if_missing = lambda k: g(k).where(g(k).notna(), 0.0).where(has_cfo)
    gross = g("gross_profit_ttm").fillna(g("revenue_ttm") - g("cost_of_revenue_ttm"))
    out = {
        "size": np.log(mcap),
        "earnings_yield": g("net_income_ttm") / mcap,
        "book_to_market": equity / mcap,
        "sales_yield": g("revenue_ttm") / mcap,
        "cash_flow_yield": g("cfo_ttm") / mcap,
        "free_cash_flow_yield": (g("cfo_ttm") - zero_if_missing("capex_ttm")) / mcap,
        "shareholder_yield": (zero_if_missing("dividends_ttm") + zero_if_missing("buybacks_ttm")) / mcap,
        "rd_to_market": zero_if_missing("rd_ttm") / mcap,
        "roe": g("net_income_ttm") / equity.where(equity > 0),
        "roa": g("net_income_ttm") / assets,
        "cash_roa": g("cfo_ttm") / assets,
        "gross_profitability": gross / assets,
        "operating_profitability": g("operating_income_ttm") / assets,
        "accruals": (g("net_income_ttm") - g("cfo_ttm")) / assets,
        "asset_growth": g("assets") / g("assets_lag4").where(g("assets_lag4") > 0) - 1,
        "sales_growth": g("revenue_ttm") / g("revenue_ttm_lag4").where(g("revenue_ttm_lag4") > 0) - 1,
        "earnings_change": (g("net_income_q") - g("net_income_q_lag4")) / mcap,
        "leverage": (g("assets") - equity) / assets,
        "cash_to_assets": g("cash") / assets,
        "net_share_issuance": np.log(shares / shares.shift(252)),
    }
    return out


CATEGORY = {"fundamental": fundamentals, "anomaly": anomalies, "alpha158": alpha158}


def compute(fields: dict, raw_fundamentals: pd.DataFrame | None, raw_close: pd.DataFrame,
            split: pd.DataFrame) -> tuple[dict[str, pd.DataFrame], dict[str, str]]:
    """All library factors as wide matrices on the calendar of `fields`, and each factor's group."""
    dates, tickers = fields["close"].index, list(fields["close"].columns)
    shares = None
    factors, group = {}, {}
    if raw_fundamentals is not None:
        P = daily_panel(raw_fundamentals, dates, tickers)
        shares = split_adjusted_shares(P["shares"], P["shares_asof"], split.reindex(index=dates, columns=tickers))
        mcap = shares * raw_close.reindex(index=dates, columns=tickers)
        for k, v in fundamentals(P, mcap, shares).items():
            factors[f"f_{k}"], group[f"f_{k}"] = v, "fundamental"
    for k, v in anomalies(fields, shares).items():
        factors[f"a_{k}"], group[f"a_{k}"] = v, "anomaly"
    for k, v in alpha158(fields).items():
        factors[f"q_{k}"], group[f"q_{k}"] = v, "alpha158"
    factors = {k: v.replace([np.inf, -np.inf], np.nan).astype(np.float32) for k, v in factors.items()}
    return factors, group
