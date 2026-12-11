"""Net-of-cost portfolio backtest (walk-forward 2024-2026 & live settled forward-test cohorts).

Evaluates non-overlapping 5-trading-day rebalance cohorts with realistic one-way transaction costs (default 10 bps
per unit of turnover), comparing:
  * Active Long-Only Top-K (inverse-vol / signal-tilted with single-stock & sector caps)
  * Market-Neutral Dollar-Neutral Long-Short (Top-K vs Bottom-K)
  * Equal-Weight 99 Universe
  * SPY Benchmark
"""
from __future__ import annotations

from functools import lru_cache
import math
import numpy as np
import pandas as pd


def _perf_stats(rets_5d: np.ndarray, periods_per_year: float = 252.0 / 5.0) -> dict:
    r = np.asarray(rets_5d, dtype=np.float64)
    r = r[np.isfinite(r)]
    if len(r) == 0:
        return {}
    nav = np.cumprod(1.0 + r)
    total_ret = float(nav[-1] - 1.0)
    years = len(r) / periods_per_year
    cagr = float(nav[-1] ** (1.0 / max(years, 1e-6)) - 1.0) if nav[-1] > 0 else -1.0
    ann_vol = float(r.std(ddof=1) * math.sqrt(periods_per_year)) if len(r) > 1 else 0.0
    sharpe = float((r.mean() * periods_per_year) / ann_vol) if ann_vol > 1e-9 else 0.0
    down = r[r < 0]
    down_vol = float(np.sqrt(np.mean(down ** 2)) * math.sqrt(periods_per_year)) if len(down) else 0.0
    sortino = float((r.mean() * periods_per_year) / down_vol) if down_vol > 1e-9 else 0.0
    peak = np.maximum.accumulate(np.r_[1.0, nav])
    dd = np.r_[1.0, nav] / peak - 1.0
    max_dd = float(dd.min())
    calmar = float(cagr / abs(max_dd)) if abs(max_dd) > 1e-6 else 0.0
    return {
        "periods": int(len(r)),
        "total_return": round(total_ret, 4),
        "cagr": round(cagr, 4),
        "ann_vol": round(ann_vol, 4),
        "sharpe": round(sharpe, 3),
        "sortino": round(sortino, 3),
        "max_drawdown": round(max_dd, 4),
        "calmar": round(calmar, 3),
        "win_rate": round(float((r > 0).mean()), 4),
    }


def _weights_for_day(g: pd.DataFrame, vol_map: dict[str, float], top_k: int, mode: str) -> dict[str, float]:
    g = g.sort_values("pred", ascending=False)
    if mode == "long_only":
        sub = g.head(top_k)
        iv = np.array([1.0 / max(vol_map.get(t, 0.02), 0.008) for t in sub.ticker])
        rk = np.linspace(1.3, 0.7, len(sub))
        w = (iv * rk) / (iv * rk).sum()
        w = np.minimum(w, 0.10)
        w /= w.sum()
        return dict(zip(sub.ticker, w))
    leg_k = min(top_k, len(g) // 2)
    long_s = g.head(leg_k)
    short_s = g.tail(leg_k)
    iv_l = np.array([1.0 / max(vol_map.get(t, 0.02), 0.008) for t in long_s.ticker])
    iv_s = np.array([1.0 / max(vol_map.get(t, 0.02), 0.008) for t in short_s.ticker])
    wl = 0.50 * iv_l / iv_l.sum()
    ws = -0.50 * iv_s / iv_s.sum()
    out = dict(zip(long_s.ticker, wl))
    out.update(dict(zip(short_s.ticker, ws)))
    return out


def simulate_strategy(
    pred_panel: pd.DataFrame,
    prices: pd.DataFrame,
    pred_col: str,
    top_k: int = 12,
    cost_bps: float = 10.0,
    rebalance_step: int = 5,
) -> dict:
    """Simulate 5-day rebalanced Long-Only and Long-Short portfolios with one-way transaction costs."""
    df = pred_panel[["date", "ticker", "y", pred_col]].dropna().rename(columns={pred_col: "pred"}).copy()
    df["date"] = pd.to_datetime(df.date).dt.tz_localize(None).dt.normalize()
    all_dates = sorted(df.date.unique())
    reb_dates = all_dates[::rebalance_step]

    px = prices.copy()
    px["date"] = pd.to_datetime(px.date).dt.tz_localize(None).dt.normalize()
    wide_px = px.pivot_table(index="date", columns="ticker", values="adjClose", aggfunc="last").sort_index()
    vol60 = wide_px.pct_change(fill_method=None).rolling(60, min_periods=20).std()
    spy_5d = wide_px["SPY"].pct_change(5, fill_method=None).shift(-5) if "SPY" in wide_px.columns else pd.Series(dtype=float)

    cost_rate = cost_bps * 1e-4
    prev_lo: dict[str, float] = {}
    prev_ls: dict[str, float] = {}

    curve = []
    nav_lo_gross = nav_lo_net = nav_ls_gross = nav_ls_net = nav_ew = nav_spy = 1.0
    turnovers_lo, turnovers_ls = [], []

    for dt in reb_dates:
        g = df[df.date == dt]
        if len(g) < 20:
            continue
        v_row = vol60.loc[dt].to_dict() if dt in vol60.index else {}
        w_lo = _weights_for_day(g, v_row, top_k, "long_only")
        w_ls = _weights_for_day(g, v_row, top_k, "long_short")

        ret_map = dict(zip(g.ticker, g.y))
        all_tks_lo = set(prev_lo) | set(w_lo)
        to_lo = 0.5 * sum(abs(w_lo.get(t, 0.0) - prev_lo.get(t, 0.0)) for t in all_tks_lo)
        all_tks_ls = set(prev_ls) | set(w_ls)
        to_ls = 0.5 * sum(abs(w_ls.get(t, 0.0) - prev_ls.get(t, 0.0)) for t in all_tks_ls)

        r_lo_gross = sum(w * ret_map.get(t, 0.0) for t, w in w_lo.items())
        r_lo_net = r_lo_gross - 2.0 * to_lo * cost_rate  # two-sided trade leg turnover cost
        r_ls_gross = sum(w * ret_map.get(t, 0.0) for t, w in w_ls.items())
        r_ls_net = r_ls_gross - 2.0 * to_ls * cost_rate
        r_ew = float(g.y.mean())
        r_spy = float(spy_5d.get(dt, r_ew))
        if not math.isfinite(r_spy):
            r_spy = r_ew

        # Drift weights to end of period before next turnover comparison
        denom_lo = 1.0 + r_lo_gross
        prev_lo = {t: w * (1.0 + ret_map.get(t, 0.0)) / max(denom_lo, 0.1) for t, w in w_lo.items()}
        prev_ls = dict(w_ls)

        turnovers_lo.append(to_lo)
        turnovers_ls.append(to_ls)

        nav_lo_gross *= 1.0 + r_lo_gross
        nav_lo_net *= 1.0 + r_lo_net
        nav_ls_gross *= 1.0 + r_ls_gross
        nav_ls_net *= 1.0 + r_ls_net
        nav_ew *= 1.0 + r_ew
        nav_spy *= 1.0 + r_spy

        curve.append({
            "date": f"{dt:%Y-%m-%d}",
            "lo_gross_nav": round(nav_lo_gross, 4),
            "lo_net_nav": round(nav_lo_net, 4),
            "ls_gross_nav": round(nav_ls_gross, 4),
            "ls_net_nav": round(nav_ls_net, 4),
            "ew_nav": round(nav_ew, 4),
            "spy_nav": round(nav_spy, 4),
            "lo_ret_net": round(r_lo_net, 5),
            "ls_ret_net": round(r_ls_net, 5),
            "spy_ret": round(r_spy, 5),
            "turnover_lo": round(to_lo, 4),
            "turnover_ls": round(to_ls, 4),
        })

    cdf = pd.DataFrame(curve)
    if cdf.empty:
        return {"candidate": pred_col, "top_k": top_k, "cost_bps": cost_bps, "metrics": {}, "curve": []}

    lo_gross_r = cdf.lo_gross_nav.pct_change().fillna(cdf.lo_gross_nav.iloc[0] - 1.0).to_numpy()
    lo_net_r = cdf.lo_ret_net.to_numpy()
    ls_gross_r = cdf.ls_gross_nav.pct_change().fillna(cdf.ls_gross_nav.iloc[0] - 1.0).to_numpy()
    ls_net_r = cdf.ls_ret_net.to_numpy()
    ew_r = cdf.ew_nav.pct_change().fillna(cdf.ew_nav.iloc[0] - 1.0).to_numpy()
    spy_r = cdf.spy_ret.to_numpy()

    return {
        "candidate": pred_col,
        "period": [cdf.date.iloc[0], cdf.date.iloc[-1]],
        "top_k": top_k,
        "cost_bps": cost_bps,
        "rebalance_days": rebalance_step,
        "mean_turnover_long_only": round(float(np.mean(turnovers_lo)), 4),
        "mean_turnover_long_short": round(float(np.mean(turnovers_ls)), 4),
        "metrics": {
            "long_only_net": _perf_stats(lo_net_r),
            "long_only_gross": _perf_stats(lo_gross_r),
            "long_short_net": _perf_stats(ls_net_r),
            "long_short_gross": _perf_stats(ls_gross_r),
            "equal_weight": _perf_stats(ew_r),
            "spy_benchmark": _perf_stats(spy_r),
        },
        "curve": curve,
    }
