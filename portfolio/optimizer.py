"""Cross-sectional multi-asset portfolio optimizer (99 S&P 500 stocks).

Supports:
  * `hrp`           Lopez de Prado (2016) Hierarchical Risk Parity tilted by cross-sectional alpha signal
                    (directly leverages Task 2a's correlation-distance hierarchical clustering).
  * `mean_variance` Ledoit-Wolf shrinkage covariance Mean-Variance Optimization (`scipy.optimize.minimize`)
                    subject to single-name and GICS sector concentration bounds.
  * `inv_vol`       Alpha-tilted inverse-volatility risk budgeting.

Modes:
  * `long_only`     Active top-K long portfolio (weights sum to `regime_exposure <= 1.0`, cash buffer in high stress).
  * `long_short`    Dollar-neutral market-neutral alpha book (long top-K +50%, short bottom-K -50%, scaled by regime).
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import leaves_list, linkage
from scipy.optimize import minimize
from scipy.spatial.distance import squareform
from sklearn.covariance import LedoitWolf

from portfolio.risk import market_regime


def _shrinkage_cov(returns: pd.DataFrame) -> np.ndarray:
    X = returns.fillna(0.0).to_numpy(dtype=np.float64)
    if len(X) < 20 or X.shape[1] < 2:
        v = np.nanvar(X, axis=0)
        v = np.where(np.isfinite(v) & (v > 1e-8), v, 1e-4)
        return np.diag(v)
    lw = LedoitWolf().fit(X)
    cov = lw.covariance_
    diag = np.diag(cov)
    if np.any(diag <= 1e-10):
        cov = cov + 1e-6 * np.eye(cov.shape[0])
    return cov


def _cluster_var(cov: np.ndarray, items: list[int]) -> float:
    sub = cov[np.ix_(items, items)]
    ivp = 1.0 / np.clip(np.diag(sub), 1e-8, None)
    ivp /= ivp.sum()
    return float(ivp @ sub @ ivp)


def _hrp_weights(cov: np.ndarray, alpha_score: np.ndarray) -> np.ndarray:
    """Hierarchical Risk Parity base weights combined with positive alpha-signal tilt."""
    n = cov.shape[0]
    if n == 1:
        return np.array([1.0])
    std = np.sqrt(np.clip(np.diag(cov), 1e-10, None))
    corr = np.clip(cov / np.outer(std, std), -1.0, 1.0)
    np.fill_diagonal(corr, 1.0)
    dist = np.sqrt(np.clip(0.5 * (1.0 - corr), 0.0, 1.0))
    np.fill_diagonal(dist, 0.0)
    link = linkage(squareform(dist, checks=False), method="ward")
    sort_ix = list(leaves_list(link))

    w = np.ones(n, dtype=np.float64)
    clusters = [sort_ix]
    while clusters:
        nxt = []
        for cl in clusters:
            if len(cl) <= 1:
                continue
            mid = len(cl) // 2
            left, right = cl[:mid], cl[mid:]
            vl, vr = _cluster_var(cov, left), _cluster_var(cov, right)
            alloc_l = 1.0 - vl / max(vl + vr, 1e-12)
            w[left] *= alloc_l
            w[right] *= 1.0 - alloc_l
            nxt.extend([left, right])
        clusters = nxt

    # Tilt HRP risk-parity weights gently by positive standardized signal strength
    tilt = np.clip(alpha_score, 0.2, 3.0)
    w = w * tilt
    return w / w.sum()


def _enforce_caps(w: np.ndarray, sectors: list[str], max_single: float, max_sector: float, target_sum: float) -> np.ndarray:
    """Iterative projection onto single-name and sector caps while preserving non-negativity and sum."""
    w = np.clip(w, 0.0, None)
    if w.sum() <= 0:
        w = np.ones_like(w)
    w = w / w.sum() * target_sum

    sec_arr = np.asarray(sectors)
    uniq_sec = np.unique(sec_arr)
    for _ in range(25):
        w = np.minimum(w, max_single)
        for s in uniq_sec:
            m = sec_arr == s
            s_sum = w[m].sum()
            if s_sum > max_sector + 1e-9:
                w[m] *= max_sector / s_sum
        cur = w.sum()
        if abs(cur - target_sum) < 1e-6:
            break
        room = (w < max_single - 1e-7)
        for s in uniq_sec:
            m = sec_arr == s
            if w[m].sum() >= max_sector - 1e-7:
                room[m] = False
        if not room.any():
            break
        w[room] += (target_sum - cur) * (w[room] + 1e-6) / (w[room] + 1e-6).sum()
    return w


def _mvo_leg(cov_5d: np.ndarray, alpha_5d: np.ndarray, sectors: list[str], max_single: float,
             max_sector: float, target_sum: float, risk_aversion: float = 12.0) -> np.ndarray:
    n = len(alpha_5d)
    w0 = np.full(n, target_sum / n)
    bounds = [(0.0, min(max_single, target_sum)) for _ in range(n)]
    sec_arr = np.asarray(sectors)
    cons = [{"type": "eq", "fun": lambda w: np.sum(w) - target_sum}]
    for s in np.unique(sec_arr):
        idx = np.where(sec_arr == s)[0]
        if len(idx) > 0:
            cons.append({"type": "ineq", "fun": lambda w, ix=idx: max_sector - np.sum(w[ix])})

    def obj(w):
        return float(-(w @ alpha_5d) + 0.5 * risk_aversion * (w @ cov_5d @ w))

    def jac(w):
        return -alpha_5d + risk_aversion * (cov_5d @ w)

    res = minimize(obj, w0, jac=jac, method="SLSQP", bounds=bounds, constraints=cons, options={"maxiter": 200, "ftol": 1e-9})
    w = res.x if res.success else w0
    return _enforce_caps(w, sectors, max_single, max_sector, target_sum)


def build_portfolio(
    forecasts: pd.DataFrame,
    prices: pd.DataFrame,
    universe_df: pd.DataFrame,
    method: str = "hrp",
    mode: str = "long_only",
    top_k: int = 15,
    capital: float = 100_000.0,
    max_single_weight: float = 0.08,
    max_sector_weight: float = 0.25,
    apply_regime_gate: bool = True,
    lookback_days: int = 120,
) -> dict:
    """Construct an institutional cross-sectional portfolio from the latest 5-day stock forecasts."""
    method = method if method in ("hrp", "mean_variance", "inv_vol") else "hrp"
    mode = mode if mode in ("long_only", "long_short") else "long_only"
    top_k = max(5, min(int(top_k), 30))

    fc = forecasts.copy()
    if "sector" not in fc.columns or "name" not in fc.columns:
        cols = [c for c in ["ticker", "name", "sector"] if c not in fc.columns]
        fc = fc.merge(universe_df[["ticker"] + cols], on="ticker", how="left")

    as_of = pd.Timestamp(fc.date.max()).normalize()
    if "alpha" in fc.columns and fc["alpha"].notna().all():
        fc["alpha_5d"] = fc["alpha"].astype(float)
    elif "market_part" in fc.columns and fc["market_part"].notna().all():
        fc["alpha_5d"] = fc["pred_ret_5d"].astype(float) - fc["market_part"].astype(float)
    else:
        fc["alpha_5d"] = fc["pred_ret_5d"].astype(float) - float(fc["pred_ret_5d"].mean())
    fc = fc.sort_values("alpha_5d", ascending=False).reset_index(drop=True)

    px = prices.copy()
    px["date"] = pd.to_datetime(px.date).dt.tz_localize(None).dt.normalize()
    px = px[px.date <= as_of]
    wide_px = px.pivot_table(index="date", columns="ticker", values="adjClose", aggfunc="last").sort_index()
    ret1 = wide_px.pct_change(fill_method=None).tail(lookback_days)

    reg = market_regime(px, as_of=as_of)
    gross_scale = float(reg["exposure_multiplier"]) if apply_regime_gate else 1.0

    def solve_leg(sub_df: pd.DataFrame, sign: float, leg_budget: float) -> pd.DataFrame:
        tks = sub_df.ticker.tolist()
        secs = sub_df.sector.fillna("Unknown").tolist()
        sub_ret = ret1.reindex(columns=tks).dropna(how="all")
        cov_1d = _shrinkage_cov(sub_ret)
        cov_5d = cov_1d * 5.0
        alpha_mag = (sign * sub_df.alpha_5d.to_numpy(dtype=np.float64)).clip(min=1e-5)
        score = (alpha_mag / alpha_mag.mean()).clip(0.3, 2.5)

        eff_single = min(max_single_weight, max(leg_budget / max(3, len(tks) // 2), max_single_weight))
        eff_sector = max_sector_weight * leg_budget / (1.0 if mode == "long_only" else 0.5)
        eff_sector = max(eff_sector, eff_single + 0.02)

        if method == "mean_variance":
            w = _mvo_leg(cov_5d, alpha_mag, secs, eff_single, eff_sector, leg_budget)
        elif method == "inv_vol":
            iv = score / np.sqrt(np.clip(np.diag(cov_5d), 1e-8, None))
            w = _enforce_caps(iv, secs, eff_single, eff_sector, leg_budget)
        else:
            w_hrp = _hrp_weights(cov_5d, score)
            w = _enforce_caps(w_hrp, secs, eff_single, eff_sector, leg_budget)

        return sub_df.assign(weight=sign * w, side="LONG" if sign > 0 else "SHORT")

    def _select_candidates(pool: pd.DataFrame, k: int, leg_budget: float) -> pd.DataFrame:
        eff_single = max(max_single_weight, leg_budget / max(k, 1))
        eff_sector = max_sector_weight * leg_budget / (1.0 if mode == "long_only" else 0.5)
        max_names_per_sec = max(2, int(np.ceil(eff_sector / max(eff_single * 0.75, 1e-4))))
        picked, counts = [], {}
        overflow = []
        for idx, row in pool.iterrows():
            sec = row.get("sector") or "Unknown"
            if counts.get(sec, 0) < max_names_per_sec:
                picked.append(idx)
                counts[sec] = counts.get(sec, 0) + 1
                if len(picked) == k:
                    break
            else:
                overflow.append(idx)
        if len(picked) < k:
            picked.extend(overflow[: k - len(picked)])
        return pool.loc[picked].copy()

    if mode == "long_only":
        long_df = solve_leg(_select_candidates(fc, top_k, gross_scale), +1.0, gross_scale)
        book = long_df
    else:
        leg_k = min(top_k, len(fc) // 2)
        long_pool = fc
        short_pool = fc.sort_values("alpha_5d", ascending=True)
        long_df = solve_leg(_select_candidates(long_pool, leg_k, 0.50 * gross_scale), +1.0, 0.50 * gross_scale)
        short_df = solve_leg(_select_candidates(short_pool, leg_k, 0.50 * gross_scale), -1.0, 0.50 * gross_scale)
        book = pd.concat([long_df, short_df], ignore_index=True)

    book = book[book.weight.abs() >= 1e-4].copy()
    tks_all = book.ticker.tolist()
    w_vec = book.weight.to_numpy(dtype=np.float64)

    # Portfolio ex-ante risk & tail metrics
    book_ret1 = ret1.reindex(columns=tks_all).fillna(0.0)
    cov_1d_book = _shrinkage_cov(book_ret1)
    port_var_1d = float(w_vec @ cov_1d_book @ w_vec)
    port_ann_vol = float(np.sqrt(max(port_var_1d, 0.0) * 252.0))
    port_sigma_5d = float(np.sqrt(max(port_var_1d, 0.0) * 5.0))

    # Marginal Contribution to Risk (MCTR) & % Risk Contribution
    if port_var_1d > 1e-12:
        mctr = (cov_1d_book @ w_vec) / np.sqrt(port_var_1d)
        rc = (w_vec * mctr) / np.sqrt(port_var_1d)
    else:
        rc = np.zeros_like(w_vec)

    # Historical simulated 5-day portfolio VaR95 & CVaR95
    hist_5d = wide_px.reindex(columns=tks_all).pct_change(5, fill_method=None).dropna(how="all").fillna(0.0).tail(252)
    if len(hist_5d) >= 30:
        port_5d_series = hist_5d.to_numpy() @ w_vec
        q05 = float(np.quantile(port_5d_series, 0.05))
        tail = port_5d_series[port_5d_series <= q05]
        var95_5d = abs(min(q05, -1.645 * port_sigma_5d * 0.75))
        cvar95_5d = abs(float(tail.mean())) if len(tail) else var95_5d * 1.25
    else:
        var95_5d = 1.645 * port_sigma_5d
        cvar95_5d = 2.063 * port_sigma_5d

    closes = book.close.to_numpy(dtype=np.float64) if "close" in book.columns else wide_px.iloc[-1].reindex(tks_all).to_numpy(dtype=np.float64)
    book["close"] = np.round(closes, 2)
    book["dollar_value"] = np.round(book.weight * capital, 2)
    book["shares"] = np.where(closes > 0, np.trunc(book.dollar_value / closes), 0).astype(int)
    book["risk_contrib_pct"] = np.round(rc, 4)

    exp_ret_5d = float(w_vec @ book.pred_ret_5d.to_numpy(dtype=np.float64))
    exp_alpha_5d = float(w_vec @ book.alpha_5d.to_numpy(dtype=np.float64))
    gross_exp = float(np.abs(w_vec).sum())
    net_exp = float(w_vec.sum())
    eff_n = float((gross_exp ** 2) / max(np.sum(w_vec ** 2), 1e-9))

    sec_table = (
        book.groupby("sector")
        .agg(
            net_weight=("weight", "sum"),
            gross_weight=("weight", lambda s: float(s.abs().sum())),
            n_positions=("ticker", "count"),
            risk_contrib=("risk_contrib_pct", "sum"),
        )
        .reset_index()
        .sort_values("gross_weight", ascending=False)
    )

    keep_cols = ["ticker", "name", "sector", "side", "weight", "dollar_value", "shares", "close",
                 "pred_ret_5d", "alpha_5d", "risk_contrib_pct"]
    keep_cols = [c for c in keep_cols if c in book.columns]

    return {
        "as_of": f"{as_of:%Y-%m-%d}",
        "method": method,
        "mode": mode,
        "top_k": top_k,
        "capital": capital,
        "apply_regime_gate": apply_regime_gate,
        "market_regime": reg,
        "summary": {
            "n_holdings": int(len(book)),
            "gross_exposure": round(gross_exp, 4),
            "net_exposure": round(net_exp, 4),
            "cash_buffer": round(max(0.0, 1.0 - gross_exp), 4),
            "expected_return_5d": round(exp_ret_5d, 5),
            "expected_alpha_5d": round(exp_alpha_5d, 5),
            "ex_ante_ann_vol": round(port_ann_vol, 4),
            "ex_ante_sigma_5d": round(port_sigma_5d, 4),
            "var95_5d_pct": round(var95_5d, 4),
            "cvar95_5d_pct": round(cvar95_5d, 4),
            "var95_5d_usd": round(var95_5d * capital, 2),
            "cvar95_5d_usd": round(cvar95_5d * capital, 2),
            "effective_n": round(eff_n, 2),
        },
        "sectors": sec_table.round(4).to_dict("records"),
        "holdings": book[keep_cols].sort_values("weight", ascending=False).round(5).to_dict("records"),
    }
