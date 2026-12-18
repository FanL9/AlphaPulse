"""Professional Deterministic Factor Evaluation Engine (Alphalens+ for Dynamic PIT Universes).

Computes full institutional factor tearsheets strictly within dynamic active PIT members:
1. Predictive power: IC, Rank IC, ICIR, win rate, rolling IC, Newey-West HAC t/p, Block Bootstrap CI,
   and multi-horizon IC decay across 1/5/10/20/60 trading days (T+1 open execution target).
2. Quantile & selection power: 10-decile returns & monotonicity, Top-K (12/15/20) excess & hit rate,
   Bottom-K, Long-Short spread, downside crash AUC, yearly/sector/regime breakdowns.
3. Risk & independence: Barra style exposures (beta/size/vol/mom) + 2D PIT sector neutralization
   (pre vs post metrics), coverage-parity bias check (core99 vs non_core99), correlation matrix,
   and conditional marginal incremental gain over an existing factor pool.
4. Economic value: turnover, 10bps commission + 5bps slippage per side, net Sharpe/MaxDD/IR,
   and 5-offset rebalance start-date robustness.
5. Statistical rigor: Purged Expanding Walk-Forward CV, Benjamini-Hochberg FDR, leakage audit,
   and 6-dimensional multi-objective score vector (J1..J6).
"""
from __future__ import annotations

import json
import math
import uuid
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import rankdata, spearmanr
from sklearn.linear_model import Ridge
from statsmodels.regression.linear_model import OLS
from statsmodels.stats.multitest import multipletests

from factor_platform import config as C
from factor_platform import dsl
from factor_platform.pit_panel import PITWidePanel
from factor_platform.registry import FactorRegistry, utc_now_iso

EPS = 1e-12


# ------------------------------------------------------------------ Fast Vectorized Primitives
def _row_ranks(arr: np.ndarray) -> np.ndarray:
    """Fast vectorized row-wise ranks with NaNs preserved (~15x faster than looping scipy.rankdata)."""
    a = np.asarray(arr, dtype=np.float64)
    finite = np.isfinite(a)
    cnt = finite.sum(axis=1)
    # Replace NaNs with +inf so they sort to the end; double argsort gives 0..k-1 ranks
    filled = np.where(finite, a, np.inf)
    order = np.argsort(filled, axis=1, kind="quicksort")
    ranks = np.empty_like(order, dtype=np.float64)
    rows = np.arange(a.shape[0])[:, None]
    ranks[rows, order] = np.arange(a.shape[1], dtype=np.float64)[None, :]
    ranks = np.where(finite & (cnt[:, None] >= 5), ranks, np.nan)
    return ranks


def row_pearson(a: np.ndarray, b: np.ndarray, min_valid: int = 10) -> np.ndarray:
    """Fast vectorized row-wise Pearson correlation across `(T, N)` arrays."""
    valid = np.isfinite(a) & np.isfinite(b)
    cnt = valid.sum(axis=1)
    a0 = np.where(valid, a, 0.0)
    b0 = np.where(valid, b, 0.0)
    denom_n = np.maximum(cnt, 1)
    ma = a0.sum(axis=1, keepdims=True) / denom_n[:, None]
    mb = b0.sum(axis=1, keepdims=True) / denom_n[:, None]
    da = np.where(valid, a0 - ma, 0.0)
    db = np.where(valid, b0 - mb, 0.0)
    cov = (da * db).sum(axis=1)
    va = (da * da).sum(axis=1)
    vb = (db * db).sum(axis=1)
    den = np.sqrt(va * vb)
    out = np.divide(cov, den, out=np.full(a.shape[0], np.nan, dtype=np.float64), where=(cnt >= min_valid) & (den > EPS))
    return out


def row_spearman(
    a: np.ndarray,
    b: np.ndarray,
    min_valid: int = 10,
    ra_pre: np.ndarray | None = None,
    rb_pre: np.ndarray | None = None,
) -> np.ndarray:
    """Fast vectorized row-wise Spearman Rank IC across `(T, N)` arrays."""
    if ra_pre is not None and rb_pre is not None:
        return row_pearson(ra_pre, rb_pre, min_valid=min_valid)
    valid = np.isfinite(a) & np.isfinite(b)
    ra = _row_ranks(np.where(valid, a, np.nan)) if ra_pre is None else np.where(valid, ra_pre, np.nan)
    rb = _row_ranks(np.where(valid, b, np.nan)) if rb_pre is None else np.where(valid, rb_pre, np.nan)
    return row_pearson(ra, rb, min_valid=min_valid)


def newey_west_mean_test(series: np.ndarray, maxlags: int = C.NW_MAXLAGS) -> tuple[float, float, float]:
    """Newey-West HAC t-statistic, two-sided p-value, and HAC standard error for mean != 0."""
    x = series[np.isfinite(series)]
    n = len(x)
    if n < 15 or np.std(x) < EPS:
        return 0.0, 1.0, float("nan")
    lags = min(max(1, int(maxlags)), max(1, n // 4))
    try:
        res = OLS(x, np.ones((n, 1))).fit(cov_type="HAC", cov_kwds={"maxlags": lags})
        tval = float(res.tvalues[0])
        pval = float(res.pvalues[0])
        se = float(res.bse[0])
        if not np.isfinite(tval) or not np.isfinite(pval):
            return 0.0, 1.0, float("nan")
        return tval, pval, se
    except Exception:
        se = float(np.std(x, ddof=1) / math.sqrt(n))
        return (float(np.mean(x) / se) if se > EPS else 0.0), 1.0, se


def block_bootstrap_ci(
    series: np.ndarray,
    block_len: int = C.BOOTSTRAP_BLOCK_LEN,
    n_draws: int = C.BOOTSTRAP_DRAWS,
    seed: int = C.SEED,
) -> tuple[float, float]:
    """Circular block bootstrap 95% confidence interval for autocorrelated IC series."""
    x = series[np.isfinite(series)]
    n = len(x)
    if n < 20:
        return float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    bl = min(max(2, block_len), n // 2)
    n_blocks = int(math.ceil(n / bl))
    starts = rng.integers(0, n, size=(n_draws, n_blocks))
    offsets = np.arange(bl)[None, None, :]
    idx = (starts[:, :, None] + offsets) % n
    samples = x[idx.reshape(n_draws, -1)[:, :n]]
    means = samples.mean(axis=1)
    lo, hi = np.quantile(means, [0.025, 0.975])
    return float(lo), float(hi)


def apply_bh_fdr(pvalues: list[float] | np.ndarray, alpha: float = C.FDR_ADMISSION_ALPHA) -> tuple[np.ndarray, np.ndarray]:
    """Benjamini-Hochberg FDR multiple-hypothesis adjustment returning (qvalues, rejected_bool)."""
    p = np.asarray(pvalues, dtype=np.float64)
    if len(p) == 0:
        return np.array([], dtype=np.float64), np.array([], dtype=bool)
    p_clean = np.where(np.isfinite(p), np.clip(p, 0.0, 1.0), 1.0)
    rej, q, _, _ = multipletests(p_clean, alpha=alpha, method="fdr_bh")
    return q.astype(np.float64), rej.astype(bool)


def barra_neutralize_panel(
    z_arr: np.ndarray,
    sector_codes: np.ndarray,
    n_sectors: int,
    style_arrays: list[np.ndarray],
) -> np.ndarray:
    """Cross-sectionally orthogonalize `(T, N)` standardized factor against 2D PIT sectors + style factors."""
    t_len, n_s = z_arr.shape
    out = np.full_like(z_arr, np.nan, dtype=np.float64)
    n_styles = len(style_arrays)
    eye_full = 1e-3 * np.eye(n_sectors + n_styles, dtype=np.float64)

    for t in range(t_len):
        y = z_arr[t]
        ok = np.isfinite(y)
        if ok.sum() < max(20, n_styles + 5):
            continue
        k = int(ok.sum())
        sec_idx = sector_codes[t, ok]
        S = np.zeros((k, n_sectors), dtype=np.float64)
        S[np.arange(k), sec_idx] = 1.0
        st_cols = []
        for sa in style_arrays:
            col = sa[t, ok]
            col = np.where(np.isfinite(col), col, 0.0)
            st_cols.append(col)
        X = np.column_stack([S] + st_cols) if st_cols else S
        # Keep only non-empty sector columns + style columns for numerical stability
        active_cols = (X.sum(axis=0) != 0) | (np.arange(X.shape[1]) >= n_sectors)
        Xr = X[:, active_cols]
        xtx = Xr.T @ Xr + 1e-3 * np.eye(Xr.shape[1])
        try:
            coef = np.linalg.solve(xtx, Xr.T @ y[ok])
        except np.linalg.LinAlgError:
            coef, *_ = np.linalg.lstsq(Xr, y[ok], rcond=None)
        res = y[ok] - Xr @ coef
        sd = res.std()
        out[t, ok] = res / sd if sd > 1e-8 else 0.0
    return out


# ------------------------------------------------------------------ Fast Top-K / Decile / Downside Economics
def _simulate_topk_period_returns(
    score_arr: np.ndarray,
    ret_arr: np.ndarray,
    k: int,
    rebalance_period: int,
    offset: int,
    one_way_cost_bps: float,
    sector_codes: np.ndarray | None = None,
    max_sector_weight: float = C.DEFAULT_MAX_SECTOR_WEIGHT,
    top: bool = True,
) -> dict[str, Any]:
    """Simulate realistic rebalanced equal-weight Top-K (or Bottom-K) portfolio on `(T, N)` slice."""
    t_len = score_arr.shape[0]
    rebal_indices = list(range(offset, t_len, rebalance_period))
    gross_rets: list[float] = []
    net_rets: list[float] = []
    bench_rets: list[float] = []
    turnovers: list[float] = []
    sector_conc: list[float] = []
    prev_w: dict[int, float] = {}

    cost_rate = one_way_cost_bps / 10_000.0
    max_per_sec = max(1, int(math.floor(max_sector_weight * k + 1e-9)))

    for t in rebal_indices:
        s = score_arr[t]
        r = ret_arr[t]
        ok = np.isfinite(s) & np.isfinite(r)
        idx = np.flatnonzero(ok)
        if len(idx) < max(k, 10):
            continue
        order = np.argsort(-s[idx] if top else s[idx])
        ranked = idx[order]

        picked: list[int] = []
        if sector_codes is not None and top:
            sec_cnt: dict[int, int] = {}
            for j in ranked:
                sc = int(sector_codes[t, j])
                if sec_cnt.get(sc, 0) < max_per_sec:
                    picked.append(int(j))
                    sec_cnt[sc] = sec_cnt.get(sc, 0) + 1
                    if len(picked) >= k:
                        break
            if sec_cnt and picked:
                sector_conc.append(max(sec_cnt.values()) / len(picked))
        else:
            picked = [int(j) for j in ranked[:k]]

        if not picked:
            continue
        w_val = min(C.DEFAULT_MAX_SINGLE_WEIGHT, 1.0 / len(picked))
        cur_w = {j: w_val for j in picked}
        # Remaining cash earns 0% when sector cap prevents full investment (NEVER re-normalize over cap!)
        all_keys = set(prev_w) | set(cur_w)
        one_way_to = 0.5 * sum(abs(cur_w.get(j, 0.0) - prev_w.get(j, 0.0)) for j in all_keys) if prev_w else 0.5 * sum(cur_w.values())
        g_ret = sum(w * float(r[j]) for j, w in cur_w.items())
        n_ret = g_ret - 2.0 * one_way_to * cost_rate
        b_ret = float(np.mean(r[idx]))

        gross_rets.append(g_ret)
        net_rets.append(n_ret)
        bench_rets.append(b_ret)
        turnovers.append(one_way_to)
        prev_w = cur_w

    if len(net_rets) < 5:
        return {
            "n_periods": len(net_rets),
            "gross_ann": 0.0,
            "net_ann": 0.0,
            "excess_ann": 0.0,
            "net_excess_ann": 0.0,
            "hit_rate": 0.5,
            "net_sharpe": 0.0,
            "net_ir": 0.0,
            "net_maxdd": 0.0,
            "turnover_mean": 1.0,
            "max_sector_share": 0.0,
        }

    periods_per_year = 252.0 / float(rebalance_period)
    g_arr = np.asarray(gross_rets, dtype=np.float64)
    n_arr = np.asarray(net_rets, dtype=np.float64)
    b_arr = np.asarray(bench_rets, dtype=np.float64)
    ex_g = g_arr - b_arr
    ex_n = n_arr - b_arr

    eq = np.cumprod(1.0 + np.clip(n_arr, -0.95, 2.0))
    peak = np.maximum.accumulate(eq)
    dd = eq / np.maximum(peak, EPS) - 1.0
    maxdd = float(dd.min())

    n_sd = float(np.std(n_arr, ddof=1))
    ex_sd = float(np.std(ex_n, ddof=1))
    return {
        "n_periods": len(net_rets),
        "gross_ann": float(np.mean(g_arr) * periods_per_year),
        "net_ann": float(np.mean(n_arr) * periods_per_year),
        "excess_ann": float(np.mean(ex_g) * periods_per_year),
        "net_excess_ann": float(np.mean(ex_n) * periods_per_year),
        "hit_rate": float(np.mean(ex_g > 0.0)),
        "net_hit_rate": float(np.mean(ex_n > 0.0)),
        "net_sharpe": float((np.mean(n_arr) / n_sd) * math.sqrt(periods_per_year)) if n_sd > EPS else 0.0,
        "net_ir": float((np.mean(ex_n) / ex_sd) * math.sqrt(periods_per_year)) if ex_sd > EPS else 0.0,
        "net_maxdd": maxdd,
        "turnover_mean": float(np.mean(turnovers)),
        "max_sector_share": float(np.mean(sector_conc)) if sector_conc else 0.0,
    }


def _decile_analysis(score_arr: np.ndarray, ret_arr: np.ndarray, horizon: int) -> dict[str, Any]:
    """10-decile mean annualized return, cumulative curve, monotonicity, and L-S spread."""
    n_q = 10
    q_rets = [[] for _ in range(n_q)]
    step = max(1, horizon)
    for t in range(0, score_arr.shape[0], step):
        s, r = score_arr[t], ret_arr[t]
        ok = np.isfinite(s) & np.isfinite(r)
        if ok.sum() < 20:
            continue
        sv, rv = s[ok], r[ok]
        pct = rankdata(sv, method="average") / (len(sv) + 1.0)
        bins = np.clip((pct * n_q).astype(int), 0, n_q - 1)
        for q in range(n_q):
            m = bins == q
            if m.any():
                q_rets[q].append(float(rv[m].mean()))
    ppy = 252.0 / float(step)
    means = [float(np.mean(qr) * ppy) if qr else 0.0 for qr in q_rets]
    if np.std(means) > EPS:
        mono = float(spearmanr(np.arange(n_q), means).statistic)
    else:
        mono = 0.0
    ls_ann = float(means[-1] - means[0])
    return {
        "decile_ann_returns": [round(m, 5) for m in means],
        "monotonicity": round(mono if np.isfinite(mono) else 0.0, 4),
        "ls_spread_ann": round(ls_ann, 5),
    }


def _downside_tail_auc(score_arr: np.ndarray, ret_arr: np.ndarray, horizon: int) -> float:
    """Average cross-sectional ROC-AUC for identifying left-tail bottom-10% crash stocks.

    Uses Mann-Whitney U equivalence via ranks: AUC(crash, -score). Returns `AUC - 0.5`
    (positive means higher factor score systematically avoids bottom-decile crashes).
    """
    aucs: list[float] = []
    step = max(1, horizon)
    for t in range(0, score_arr.shape[0], step):
        s, r = score_arr[t], ret_arr[t]
        ok = np.isfinite(s) & np.isfinite(r)
        if ok.sum() < 25:
            continue
        sv, rv = s[ok], r[ok]
        q10 = np.quantile(rv, 0.10)
        crash = rv <= q10
        n1 = int(crash.sum())
        n0 = len(rv) - n1
        if n1 < 2 or n0 < 5:
            continue
        # Higher `-sv` should predict `crash == True`
        ranks = rankdata(-sv, method="average")
        u = ranks[crash].sum() - n1 * (n1 + 1) / 2.0
        aucs.append(float(u / (n1 * n0)))
    return float(np.mean(aucs) - 0.5) if aucs else 0.0


# ------------------------------------------------------------------ Main Evaluation Engine
class FactorEvaluationEngine:
    """Comprehensive deterministic factor evaluator bound to a `PITWidePanel`."""

    def __init__(
        self,
        panel: PITWidePanel,
        registry: FactorRegistry | None = None,
        base_pool_matrices: dict[str, pd.DataFrame] | None = None,
        horizon: int = C.DEFAULT_HORIZON,
        top_k: int = C.CONTROL_TOP_K,
        one_way_cost_bps: float = C.TOTAL_ONE_WAY_COST_BPS,
    ):
        self.panel = panel
        self.registry = registry
        self.horizon = horizon
        self.top_k = top_k
        self.one_way_cost_bps = one_way_cost_bps
        self.base_pool_matrices: dict[str, pd.DataFrame] = base_pool_matrices or {}
        self._base_pool_z: dict[str, np.ndarray] = {}
        self._base_pool_ranks: dict[str, np.ndarray] = {}
        self._ret_ranks: dict[int, np.ndarray] = {}
        self._judge_cache: dict[tuple[str, str], dict[str, Any]] = {}
        self._fold_xy_cache: dict[tuple[str, int], list[dict[str, Any]]] = {}
        self._prepare_base_pool()

    def _prepare_base_pool(self) -> None:
        am = self.panel.active_mask
        for h in C.EVAL_HORIZONS:
            r_arr = self.panel.fwd_ret_exec[h].to_numpy(dtype=np.float64)
            self._ret_ranks[h] = _row_ranks(r_arr)
        for fid, mat in self.base_pool_matrices.items():
            z = dsl.cs_standardize_active(mat.reindex(index=self.panel.dates, columns=self.panel.securities), am)
            z_np = z.to_numpy(dtype=np.float32)
            self._base_pool_z[fid] = z_np
            self._base_pool_ranks[fid] = _row_ranks(z_np)

    def add_pool_member(self, factor_id: str, raw_mat: pd.DataFrame) -> None:
        am = self.panel.active_mask
        z = dsl.cs_standardize_active(raw_mat.reindex(index=self.panel.dates, columns=self.panel.securities), am)
        z_np = z.to_numpy(dtype=np.float32)
        self.base_pool_matrices[factor_id] = raw_mat
        self._base_pool_z[factor_id] = z_np
        self._base_pool_ranks[factor_id] = _row_ranks(z_np)
        self._judge_cache.clear()
        self._fold_xy_cache.clear()

    def _split_mask(self, split_tag: str) -> np.ndarray:
        if split_tag not in C.SPLIT_BOUNDS:
            raise ValueError(f"Unknown split_tag '{split_tag}', expected one of {list(C.SPLIT_BOUNDS)}")
        s_dt, e_dt = C.SPLIT_BOUNDS[split_tag]
        m = self.panel.dates >= pd.Timestamp(s_dt)
        if e_dt is not None:
            m &= self.panel.dates <= pd.Timestamp(e_dt)
        return np.asarray(m, dtype=bool)

    def _purged_cv_folds(self, horizon: int) -> list[tuple[int, np.ndarray, np.ndarray]]:
        """5 purged expanding CV folds strictly inside `2011-2021` (mining zone)."""
        dates = self.panel.dates
        purge = max(horizon, 5)
        folds: list[tuple[int, np.ndarray, np.ndarray]] = []
        inner_start = pd.Timestamp(C.INNER_MINING_START)
        for yr in C.INNER_CV_VAL_YEARS:
            va_start = pd.Timestamp(f"{yr}-01-01")
            va_end = pd.Timestamp(f"{yr}-12-31")
            va_idx = np.flatnonzero((dates >= va_start) & (dates <= va_end))
            if len(va_idx) < 20:
                continue
            tr_end_pos = max(0, int(va_idx[0]) - purge)
            tr_idx = np.flatnonzero((dates >= inner_start) & (np.arange(len(dates)) < tr_end_pos))
            if len(tr_idx) < 100:
                continue
            folds.append((yr, tr_idx, va_idx))
        return folds

    def _marginal_pool_synergy(
        self,
        cand_z_full: np.ndarray,
        direction: int,
        horizon: int,
        extra_pool_z: list[np.ndarray] | None = None,
    ) -> dict[str, Any]:
        """Compute AlphaGen-inspired conditional incremental value on top of existing pool via Purged CV Ridge.

        Also computes orthogonalized residual `cand_perp` daily against the pool so standalone style/pool
        redundancy is explicitly stripped before measuring stress-regime complementarity.
        """
        pool_list = list(self._base_pool_z.values())
        if extra_pool_z:
            pool_list.extend(extra_pool_z)

        folds = self._purged_cv_folds(horizon)
        ret_arr = self.panel.fwd_ret_exec[horizon].to_numpy(dtype=np.float64)
        am_arr = self.panel.active_mask.to_numpy(dtype=bool)
        cand_dir = cand_z_full.astype(np.float64) * float(direction)

        if not self._base_pool_z or not folds:
            return {
                "marginal_ic_gain": 0.0,
                "marginal_topk_net_gain": 0.0,
                "positive_gain_folds": 0,
                "n_folds": len(folds),
                "ortho_ic_high_vol": 0.0,
                "ortho_ic_low_vol": 0.0,
                "ortho_ic_bear": 0.0,
                "ortho_ic_bull": 0.0,
                "stress_pool_ic_gain": 0.0,
            }

        step = max(1, horizon)
        n_base = len(self._base_pool_z)
        base_list = list(self._base_pool_z.values())
        extra_list = list(extra_pool_z or [])
        n_pool = n_base + len(extra_list)
        pool_list = base_list + extra_list

        # Cache base-pool (X_tr, y_tr, t_tr, s_tr, va_t, va_s, X_va_base) ONCE per horizon!
        fcache_key = (f"base_{n_base}", horizon)
        if fcache_key not in self._fold_xy_cache:
            cached_folds = []
            for yr, tr_idx, va_idx in folds:
                tr_days = tr_idx[::step]
                xs, ys, d_ids, s_ids = [], [], [], []
                for t in tr_days:
                    r = ret_arr[t]
                    ok = am_arr[t] & np.isfinite(r)
                    if ok.sum() < 15:
                        continue
                    xs.append(np.column_stack([np.nan_to_num(p[t, ok], nan=0.0) for p in base_list]))
                    ys.append(r[ok] - np.mean(r[ok]))
                    d_ids.append(np.full(int(ok.sum()), t, dtype=np.int32))
                    s_ids.append(np.flatnonzero(ok).astype(np.int32))
                if not xs:
                    continue
                X_tr_b = np.vstack(xs).astype(np.float64)
                y_tr = np.concatenate(ys).astype(np.float64)
                tr_t = np.concatenate(d_ids)
                tr_s = np.concatenate(s_ids)

                v_xs, v_loc, v_t, v_s = [], [], [], []
                for loc_i, t in enumerate(va_idx):
                    ok = am_arr[t]
                    if ok.sum() < 10:
                        continue
                    v_xs.append(np.column_stack([np.nan_to_num(p[t, ok], nan=0.0) for p in base_list]))
                    v_loc.append(np.full(int(ok.sum()), loc_i, dtype=np.int32))
                    v_t.append(np.full(int(ok.sum()), t, dtype=np.int32))
                    v_s.append(np.flatnonzero(ok).astype(np.int32))
                X_va_b = np.vstack(v_xs).astype(np.float64) if v_xs else np.empty((0, n_base))
                va_loc = np.concatenate(v_loc) if v_loc else np.empty(0, dtype=np.int32)
                va_t = np.concatenate(v_t) if v_t else np.empty(0, dtype=np.int32)
                va_s = np.concatenate(v_s) if v_s else np.empty(0, dtype=np.int32)
                cached_folds.append(
                    {
                        "yr": yr, "va_idx": va_idx,
                        "X_tr_b": X_tr_b, "y_tr": y_tr, "tr_t": tr_t, "tr_s": tr_s,
                        "X_va_b": X_va_b, "va_loc": va_loc, "va_t": va_t, "va_s": va_s,
                    }
                )
            self._fold_xy_cache[fcache_key] = cached_folds

        fold_data = self._fold_xy_cache[fcache_key]
        alpha_reg = 5000.0
        n_sec = self.panel.active_mask.shape[1]

        def _fit_and_predict(fd: dict[str, Any], extra_cols_tr: list[np.ndarray], extra_cols_va: list[np.ndarray]) -> np.ndarray:
            X_tr = np.column_stack([fd["X_tr_b"]] + extra_cols_tr) if extra_cols_tr else fd["X_tr_b"]
            X_va = np.column_stack([fd["X_va_b"]] + extra_cols_va) if extra_cols_va else fd["X_va_b"]
            # Memory-efficient centered closed-form Ridge (avoids allocating full centered X_tr/X_va copies)
            n_tr = float(X_tr.shape[0])
            xm = X_tr.mean(axis=0)
            y_tr = fd["y_tr"]
            ym = float(y_tr.mean())
            xtx = (X_tr.T @ X_tr) - n_tr * np.outer(xm, xm) + alpha_reg * np.eye(X_tr.shape[1], dtype=np.float64)
            xty = (X_tr.T @ y_tr) - n_tr * xm * ym
            w = np.linalg.solve(xtx, xty)
            yhat = (X_va @ w) + (ym - float(xm @ w))
            pred = np.full((len(fd["va_idx"]), n_sec), np.nan, dtype=np.float64)
            pred[fd["va_loc"], fd["va_s"]] = yhat
            return pred

        cache_key = (f"pool_{n_pool}", f"h_{horizon}_k_{self.top_k}")
        if cache_key not in self._judge_cache:
            base_fold_ic, base_fold_topk, base_preds = [], [], {}
            for fd in fold_data:
                ex_tr = [np.nan_to_num(p[fd["tr_t"], fd["tr_s"]], nan=0.0) for p in extra_list]
                ex_va = [np.nan_to_num(p[fd["va_t"], fd["va_s"]], nan=0.0) for p in extra_list]
                p_va = _fit_and_predict(fd, ex_tr, ex_va)
                va_idx = fd["va_idx"]
                r_va = ret_arr[va_idx]
                ic_s = row_spearman(p_va, r_va, rb_pre=self._ret_ranks[horizon][va_idx])
                tk = _simulate_topk_period_returns(
                    p_va, r_va, k=self.top_k, rebalance_period=horizon, offset=0,
                    one_way_cost_bps=self.one_way_cost_bps, sector_codes=self.panel.sector_codes_2d[va_idx],
                )
                base_fold_ic.append(float(np.nanmean(ic_s)))
                base_fold_topk.append(float(tk["net_excess_ann"]))
                base_preds[fd["yr"]] = (va_idx, ic_s)
            self._judge_cache[cache_key] = {
                "fold_ic": np.asarray(base_fold_ic, dtype=np.float64),
                "fold_topk": np.asarray(base_fold_topk, dtype=np.float64),
                "preds": base_preds,
            }

        base_info = self._judge_cache[cache_key]
        with_fold_ic, with_fold_topk = [], []
        stress_deltas: list[float] = []
        hv_mask = self.panel.regime_high_vol.to_numpy(dtype=bool)
        bear_mask = self.panel.regime_bear.to_numpy(dtype=bool)

        for fd in fold_data:
            ex_tr = [np.nan_to_num(p[fd["tr_t"], fd["tr_s"]], nan=0.0) for p in extra_list] + [
                np.nan_to_num(cand_dir[fd["tr_t"], fd["tr_s"]], nan=0.0)
            ]
            ex_va = [np.nan_to_num(p[fd["va_t"], fd["va_s"]], nan=0.0) for p in extra_list] + [
                np.nan_to_num(cand_dir[fd["va_t"], fd["va_s"]], nan=0.0)
            ]
            p_va = _fit_and_predict(fd, ex_tr, ex_va)
            va_idx = fd["va_idx"]
            r_va = ret_arr[va_idx]
            ic_s = row_spearman(p_va, r_va, rb_pre=self._ret_ranks[horizon][va_idx])
            tk = _simulate_topk_period_returns(
                p_va, r_va, k=self.top_k, rebalance_period=horizon, offset=0,
                one_way_cost_bps=self.one_way_cost_bps, sector_codes=self.panel.sector_codes_2d[va_idx],
            )
            with_fold_ic.append(float(np.nanmean(ic_s)))
            with_fold_topk.append(float(tk["net_excess_ann"]))
            if fd["yr"] in base_info["preds"]:
                _, base_ic_s = base_info["preds"][fd["yr"]]
                stress = hv_mask[va_idx] | bear_mask[va_idx]
                if stress.sum() >= 10:
                    d_ic = float(np.nanmean(ic_s[stress]) - np.nanmean(base_ic_s[stress]))
                    if np.isfinite(d_ic):
                        stress_deltas.append(d_ic)

        ic_gain = np.asarray(with_fold_ic) - base_info["fold_ic"][: len(with_fold_ic)]
        tk_gain = np.asarray(with_fold_topk) - base_info["fold_topk"][: len(with_fold_topk)]

        # Fast orthogonalized candidate residual vs pool on subsampled inner window (every 10 days)
        inner_m = self._split_mask("inner_mining_cv")
        inner_idx = np.flatnonzero(inner_m)
        ortho_ic = np.full(len(inner_idx), np.nan, dtype=np.float64)
        p_cap = min(n_pool, 24)
        for loc_i in range(0, len(inner_idx), 10):
            t = inner_idx[loc_i]
            y = cand_dir[t]
            r = ret_arr[t]
            ok = am_arr[t] & np.isfinite(y) & np.isfinite(r)
            if ok.sum() < max(20, p_cap + 5):
                continue
            Xp = np.column_stack([np.nan_to_num(p[t, ok], nan=0.0) for p in pool_list[:p_cap]])
            xtx = Xp.T @ Xp + 1e-2 * np.eye(Xp.shape[1])
            coef = np.linalg.solve(xtx, Xp.T @ y[ok])
            res = y[ok] - Xp @ coef
            if np.std(res) > EPS:
                ortho_ic[loc_i] = float(spearmanr(res, r[ok]).statistic)

        hv_in = hv_mask[inner_idx]
        br_in = bear_mask[inner_idx]
        def _safe_mean(arr: np.ndarray) -> float:
            v = arr[np.isfinite(arr)]
            return float(v.mean()) if len(v) >= 5 else 0.0

        return {
            "marginal_ic_gain": float(np.mean(ic_gain)) if len(ic_gain) else 0.0,
            "marginal_topk_net_gain": float(np.mean(tk_gain)) if len(tk_gain) else 0.0,
            "positive_gain_folds": int((ic_gain > 0).sum()),
            "positive_topk_folds": int((tk_gain > 0).sum()),
            "n_folds": len(ic_gain),
            "fold_ic_gains": [round(float(x), 5) for x in ic_gain],
            "fold_topk_gains": [round(float(x), 5) for x in tk_gain],
            "ortho_ic_high_vol": _safe_mean(ortho_ic[hv_in]),
            "ortho_ic_low_vol": _safe_mean(ortho_ic[~hv_in]),
            "ortho_ic_bear": _safe_mean(ortho_ic[br_in]),
            "ortho_ic_bull": _safe_mean(ortho_ic[~br_in]),
            "stress_pool_ic_gain": float(np.mean(stress_deltas)) if stress_deltas else 0.0,
        }

    def max_library_correlation(
        self,
        z_arr: np.ndarray,
        split_mask: np.ndarray,
        extra_pool: dict[str, np.ndarray] | None = None,
        include_base: bool = True,
    ) -> tuple[float, str]:
        """Mean absolute daily Rank correlation against base library + optional extra pool (pre-ranked)."""
        idx = np.flatnonzero(split_mask)[::10]
        if len(idx) < 10:
            return 0.0, ""
        rc = _row_ranks(z_arr[idx])
        max_c = 0.0
        best_name = ""
        if include_base:
            for name, ref_r in self._base_pool_ranks.items():
                ic = row_pearson(rc, ref_r[idx])
                v = ic[np.isfinite(ic)]
                if len(v) >= 5:
                    mc = abs(float(v.mean()))
                    if mc > max_c:
                        max_c = mc
                        best_name = name
        if extra_pool:
            for name, ref_arr in extra_pool.items():
                ic = row_spearman(z_arr[idx], ref_arr[idx], ra_pre=rc)
                v = ic[np.isfinite(ic)]
                if len(v) >= 5:
                    mc = abs(float(v.mean()))
                    if mc > max_c:
                        max_c = mc
                        best_name = name
        return max_c, best_name

    def evaluate_factor(
        self,
        factor_id: str,
        raw_mat: pd.DataFrame,
        *,
        version: str = "1.0",
        split_tag: str = "inner_mining_cv",
        direction: int | None = None,
        compute_neutral: bool = True,
        compute_marginal: bool = True,
        compute_all_horizons: bool = True,
        fast_mining_mode: bool = False,
        extra_pool_z: list[np.ndarray] | None = None,
        extra_pool_dict: dict[str, np.ndarray] | None = None,
    ) -> dict[str, Any]:
        """Run full institutional evaluation tearsheet on `split_tag`."""
        am = self.panel.active_mask
        aligned = raw_mat.reindex(index=self.panel.dates, columns=self.panel.securities)

        # 0. Leakage & coverage-parity audit
        raw_np = aligned.to_numpy(dtype=np.float64)
        am_np = am.to_numpy(dtype=bool)
        finite_off_active = int(np.isfinite(raw_np)[~am_np].sum())
        z_df = dsl.cs_standardize_active(aligned, am)
        z_full = z_df.to_numpy(dtype=np.float64)

        sp_mask = self._split_mask(split_tag)
        sp_idx = np.flatnonzero(sp_mask)
        sp_dates = self.panel.dates[sp_idx]
        z_sp = z_full[sp_idx]
        am_sp = am_np[sp_idx]

        # Coverage parity: core99 vs non_core99
        fin_sp = np.isfinite(z_sp)
        cov_all = float(fin_sp[am_sp].mean()) if am_sp.any() else 0.0
        c99 = self.panel.core99_mask
        am_99, am_n99 = am_sp[:, c99], am_sp[:, ~c99]
        cov_99 = float(fin_sp[:, c99][am_99].mean()) if am_99.any() else 0.0
        cov_n99 = float(fin_sp[:, ~c99][am_n99].mean()) if am_n99.any() else cov_99
        cov_gap = abs(cov_99 - cov_n99)
        cov_bias_flag = bool(cov_gap > C.MAX_SUBGROUP_COVERAGE_GAP)

        # Fast-mining early exit when hard coverage/leakage gate is already guaranteed to reject
        if fast_mining_mode and (finite_off_active > 0 or cov_all < C.MIN_COVERAGE or cov_bias_flag):
            return {
                "eval_id": f"ev_{uuid.uuid4().hex[:12]}",
                "factor_id": factor_id,
                "version": version,
                "universe_id": self.panel.universe_id,
                "snapshot_id": self.panel.snapshot_id,
                "split_tag": split_tag,
                "primary_horizon": int(self.horizon),
                "effective_direction": 1,
                "ic_mean": 0.0,
                "rank_ic_mean": 0.0,
                "rank_ic_aligned": 0.0,
                "rank_icir": 0.0,
                "nw_tstat": 0.0,
                "nw_pvalue": 1.0,
                "fdr_qvalue": 1.0,
                "topk_excess_ann": 0.0,
                "topk_net_excess_ann": 0.0,
                "topk_hit_rate": 0.5,
                "bottomk_excess_ann": 0.0,
                "ls_spread_ann": 0.0,
                "decile_monotonicity": 0.0,
                "turnover_mean": 0.0,
                "net_sharpe": 0.0,
                "net_maxdd": 0.0,
                "downside_auc": 0.5,
                "coverage_all": round(cov_all, 4),
                "coverage_core99": round(cov_99, 4),
                "coverage_non99": round(cov_n99, 4),
                "coverage_gap": round(cov_gap, 4),
                "coverage_bias_flag": cov_bias_flag,
                "max_corr_library": 0.0,
                "max_corr_with": "",
                "marginal_ic_gain": 0.0,
                "marginal_topk_gain": 0.0,
                "j1_cross_ic": 0.0,
                "j2_topk_excess": 0.0,
                "j3_downside_avoid": 0.0,
                "j4_net_efficiency": 0.0,
                "j5_marginal_synergy": 0.0,
                "j6_regime_complement": 0.0,
                "leakage_passed": bool(finite_off_active == 0),
                "details_json": "{}",
                "evaluated_at": utc_now_iso(),
            }

        # 1. Multi-horizon IC decay (1/5/10/20/60d)
        horizons = C.EVAL_HORIZONS if compute_all_horizons else (self.horizon,)
        ic_decay: dict[str, dict[str, Any]] = {}
        primary_ric = np.array([], dtype=np.float64)
        primary_ic = np.array([], dtype=np.float64)

        z_sp_ranks = _row_ranks(z_sp)
        for h in horizons:
            r_exec = self.panel.fwd_ret_exec[h].to_numpy(dtype=np.float64)[sp_idx]
            p_ic = np.array([], dtype=np.float64) if fast_mining_mode else row_pearson(z_sp, r_exec)
            r_ic = row_spearman(z_sp, r_exec, ra_pre=z_sp_ranks, rb_pre=self._ret_ranks[h][sp_idx])
            valid_r = r_ic[np.isfinite(r_ic)]
            mean_ric = float(valid_r.mean()) if len(valid_r) else 0.0
            sd_ric = float(valid_r.std(ddof=1)) if len(valid_r) > 1 else 0.0
            ricir = (mean_ric / sd_ric) if sd_ric > EPS else 0.0
            nw_t, nw_p, nw_se = newey_west_mean_test(r_ic, maxlags=max(h, C.NW_MAXLAGS))
            ci_lo, ci_hi = (
                (float("nan"), float("nan"))
                if fast_mining_mode or h != self.horizon
                else block_bootstrap_ci(r_ic, block_len=max(h, C.BOOTSTRAP_BLOCK_LEN))
            )
            ic_decay[str(h)] = {
                "horizon": h,
                "ic_mean": round(float(np.nanmean(p_ic)) if len(p_ic) and np.isfinite(p_ic).any() else 0.0, 5),
                "rank_ic_mean": round(mean_ric, 5),
                "rank_ic_std": round(sd_ric, 5),
                "rank_icir": round(ricir, 4),
                "ic_win_rate": round(float((valid_r * np.sign(mean_ric if mean_ric != 0 else 1.0) > 0).mean()) if len(valid_r) else 0.5, 4),
                "nw_tstat": round(nw_t, 4),
                "nw_pvalue": round(nw_p, 6),
                "nw_se": round(nw_se, 6) if np.isfinite(nw_se) else None,
                "boot_ci_low": round(ci_lo, 5) if np.isfinite(ci_lo) else None,
                "boot_ci_high": round(ci_hi, 5) if np.isfinite(ci_hi) else None,
                "n_days": int(len(valid_r)),
            }
            if h == self.horizon:
                primary_ric = r_ic
                primary_ic = p_ic

        # Determine effective direction (+1 or -1)
        prim = ic_decay[str(self.horizon)]
        eff_dir = int(direction) if direction in (-1, 1) else (1 if prim["rank_ic_mean"] >= 0 else -1)
        z_dir = z_sp * float(eff_dir)
        ric_aligned = primary_ric * float(eff_dir)

        # Rolling IC series (skipped in fast_mining_mode)
        ric_s = pd.Series(ric_aligned, index=sp_dates)
        if fast_mining_mode:
            rolling_ic_series = []
        else:
            roll60 = ric_s.rolling(60, min_periods=20).mean()
            roll252 = ric_s.rolling(252, min_periods=60).mean()
            cum_ic = ric_s.fillna(0.0).cumsum()
            sample_idx = np.arange(0, len(sp_dates), 5)
            rolling_ic_series = [
                {
                    "date": sp_dates[i].strftime("%Y-%m-%d"),
                    "ic_60d": round(float(roll60.iloc[i]), 5) if np.isfinite(roll60.iloc[i]) else None,
                    "ic_252d": round(float(roll252.iloc[i]), 5) if np.isfinite(roll252.iloc[i]) else None,
                    "cum_ic": round(float(cum_ic.iloc[i]), 5),
                }
                for i in sample_idx
            ]

        # 2. Quantile, Top-K (12/15/20), Bottom-K, Downside Tail, and 5-offset Start-Date Robustness
        r_prim = self.panel.fwd_ret_exec[self.horizon].to_numpy(dtype=np.float64)[sp_idx]
        sec_sp = self.panel.sector_codes_2d[sp_idx]

        deciles = {"deciles": [], "ls_spread_ann": 0.0, "monotonicity": 0.0} if fast_mining_mode else _decile_analysis(z_dir, r_prim, self.horizon)
        downside_auc_excess = _downside_tail_auc(z_dir, r_prim, self.horizon)

        # Evaluate Top-K across all 5 rebalance start-date offsets for primary K (12)
        offset_runs = [
            _simulate_topk_period_returns(
                z_dir, r_prim, k=self.top_k, rebalance_period=self.horizon, offset=off,
                one_way_cost_bps=self.one_way_cost_bps, sector_codes=sec_sp, top=True,
            )
            for off in range(self.horizon)
        ]
        topk_ctrl = {
            "top_k": self.top_k,
            "gross_ann": round(float(np.mean([o["gross_ann"] for o in offset_runs])), 5),
            "net_ann": round(float(np.mean([o["net_ann"] for o in offset_runs])), 5),
            "excess_ann": round(float(np.mean([o["excess_ann"] for o in offset_runs])), 5),
            "net_excess_ann": round(float(np.mean([o["net_excess_ann"] for o in offset_runs])), 5),
            "hit_rate": round(float(np.mean([o["hit_rate"] for o in offset_runs])), 4),
            "net_sharpe": round(float(np.mean([o["net_sharpe"] for o in offset_runs])), 4),
            "net_ir": round(float(np.mean([o["net_ir"] for o in offset_runs])), 4),
            "net_maxdd": round(float(np.mean([o["net_maxdd"] for o in offset_runs])), 4),
            "turnover_mean": round(float(np.mean([o["turnover_mean"] for o in offset_runs])), 4),
            "max_sector_share": round(float(np.mean([o["max_sector_share"] for o in offset_runs])), 4),
            "start_date_sharpe_min": round(float(np.min([o["net_sharpe"] for o in offset_runs])), 4),
            "start_date_sharpe_max": round(float(np.max([o["net_sharpe"] for o in offset_runs])), 4),
            "start_date_sharpes": [round(float(o["net_sharpe"]), 4) for o in offset_runs],
        }
        # Expansion Top-K (15 and 20) — tearsheet only
        topk_expansions = {}
        if not fast_mining_mode:
            for ek in C.EXPANSION_TOP_KS:
                er = _simulate_topk_period_returns(
                    z_dir, r_prim, k=ek, rebalance_period=self.horizon, offset=0,
                    one_way_cost_bps=self.one_way_cost_bps, sector_codes=sec_sp, top=True,
                )
                topk_expansions[f"top_{ek}"] = {k_: round(float(v_), 5) if isinstance(v_, float) else v_ for k_, v_ in er.items()}

        bottomk = _simulate_topk_period_returns(
            z_dir, r_prim, k=self.top_k, rebalance_period=self.horizon, offset=0,
            one_way_cost_bps=self.one_way_cost_bps, sector_codes=None, top=False,
        )

        # Factor lag-1 cross-sectional autocorrelation (tearsheet only)
        if fast_mining_mode:
            autocorr_1d = 0.0
        else:
            ac1_arr = row_spearman(z_dir[1:], z_dir[:-1])
            autocorr_1d = float(np.nanmean(ac1_arr)) if np.isfinite(ac1_arr).any() else 0.0

        # Yearly IC (needed for J1_cross_ic cross-year SE!)
        yearly_ic: dict[str, float] = {}
        for yr, grp in ric_s.groupby(ric_s.index.year):
            v = grp.dropna()
            if len(v) >= 10:
                yearly_ic[str(int(yr))] = round(float(v.mean()), 5)

        if fast_mining_mode:
            regime_breakdown = {}
            sector_ic = {}
            style_exposures = {}
            style_arrays_sp = []
        else:
            hv_sp = self.panel.regime_high_vol.to_numpy(dtype=bool)[sp_idx]
            br_sp = self.panel.regime_bear.to_numpy(dtype=bool)[sp_idx]
            def _mean_cond(mask: np.ndarray) -> float:
                v = ric_aligned[mask]
                v = v[np.isfinite(v)]
                return round(float(v.mean()), 5) if len(v) >= 10 else 0.0

            regime_breakdown = {
                "high_vol_ic": _mean_cond(hv_sp),
                "low_vol_ic": _mean_cond(~hv_sp),
                "bear_ic": _mean_cond(br_sp),
                "bull_ic": _mean_cond(~br_sp),
            }

            sector_ic = {}
            z_sub5 = z_dir[::5]
            r_sub5 = r_prim[::5]
            s_sub5 = sec_sp[::5]
            for sc_idx, sc_name in enumerate(self.panel.sector_vocab):
                if sc_name == "UNKNOWN":
                    continue
                m_sec = s_sub5 == sc_idx
                ic_sec = row_spearman(np.where(m_sec, z_sub5, np.nan), np.where(m_sec, r_sub5, np.nan), min_valid=8)
                v_sec = ic_sec[np.isfinite(ic_sec)]
                if len(v_sec) >= 5:
                    sector_ic[sc_name] = round(float(v_sec.mean()), 5)

            # 3. Style Exposures & Barra Neutralization (Pre vs Post)
            style_exposures = {}
            style_arrays_sp = []
            for st_name, st_df in self.panel.style_factors.items():
                st_arr = st_df.to_numpy(dtype=np.float64)[sp_idx]
                style_arrays_sp.append(st_arr)
                sc = row_spearman(z_dir[::5], st_arr[::5])
                style_exposures[st_name] = round(float(np.nanmean(sc)) if np.isfinite(sc).any() else 0.0, 4)

        post_neutral = {}
        if compute_neutral:
            z_neut = barra_neutralize_panel(z_dir, sec_sp, len(self.panel.sector_vocab), style_arrays_sp)
            n_ric = row_spearman(z_neut, r_prim)
            nv = n_ric[np.isfinite(n_ric)]
            n_mean = float(nv.mean()) if len(nv) else 0.0
            n_sd = float(nv.std(ddof=1)) if len(nv) > 1 else 0.0
            n_tk = _simulate_topk_period_returns(
                z_neut, r_prim, k=self.top_k, rebalance_period=self.horizon, offset=0,
                one_way_cost_bps=self.one_way_cost_bps, sector_codes=sec_sp, top=True,
            )
            post_neutral = {
                "rank_ic_mean": round(n_mean, 5),
                "rank_icir": round((n_mean / n_sd) if n_sd > EPS else 0.0, 4),
                "topk_net_excess_ann": round(float(n_tk["net_excess_ann"]), 5),
                "topk_net_sharpe": round(float(n_tk["net_sharpe"]), 4),
                "ic_retention_ratio": round(n_mean / max(abs(prim["rank_ic_mean"]), 1e-4), 3),
            }

        # 4. Library Correlation & Conditional Marginal Pool Synergy
        max_corr, max_corr_with = self.max_library_correlation(z_full, sp_mask, extra_pool=extra_pool_dict)
        marginal = (
            self._marginal_pool_synergy(z_full, eff_dir, self.horizon, extra_pool_z=extra_pool_z)
            if compute_marginal
            else {
                "marginal_ic_gain": 0.0,
                "marginal_topk_net_gain": 0.0,
                "positive_gain_folds": 0,
                "n_folds": 0,
                "ortho_ic_high_vol": 0.0,
                "ortho_ic_low_vol": 0.0,
                "ortho_ic_bear": 0.0,
                "ortho_ic_bull": 0.0,
                "stress_pool_ic_gain": 0.0,
            }
        )

        # 5. Compute 6-Dimensional Multi-Objective Vector (all higher-is-better)
        yr_vals = np.array(list(yearly_ic.values()), dtype=np.float64)
        yr_se = float(np.std(yr_vals, ddof=1) / math.sqrt(len(yr_vals))) if len(yr_vals) > 1 else 0.0
        j1_cross_ic = float(abs(prim["rank_icir"]) - 2.0 * yr_se)
        j2_topk_excess = float(topk_ctrl["excess_ann"] * math.sqrt(max(topk_ctrl["hit_rate"], 0.05)))
        # Combine left-tail crash AUC + Bottom-K downside avoidance
        j3_downside_avoid = float(downside_auc_excess * 2.0 + max(0.0, -bottomk["excess_ann"]) * 0.5)
        j4_net_efficiency = float(topk_ctrl["net_sharpe"] - 0.15 * max(0.0, topk_ctrl["turnover_mean"] - 0.5))
        j5_marginal_synergy = float(marginal["marginal_ic_gain"] * 25.0 + marginal["marginal_topk_net_gain"] * 2.0)
        worst_ortho_regime = min(
            marginal["ortho_ic_high_vol"],
            marginal["ortho_ic_low_vol"],
            marginal["ortho_ic_bear"],
            marginal["ortho_ic_bull"],
        )
        j6_regime_complement = float(worst_ortho_regime * 10.0 + marginal["stress_pool_ic_gain"] * 25.0)

        # 6. Leakage Audit Summary
        ret1_sp = self.panel.fields["returns"].to_numpy(dtype=np.float64)[sp_idx]
        if len(sp_idx) >= 10:
            _same_day_arr = row_spearman(z_sp[::10], ret1_sp[::10])
            same_day_corr = float(np.nanmean(np.abs(_same_day_arr))) if np.isfinite(_same_day_arr).any() else 0.0
        else:
            same_day_corr = 0.0
        leakage_audit = {
            "finite_off_active_count": finite_off_active,
            "suspicious_ic_gt_025": bool(abs(prim["rank_ic_mean"]) > 0.25),
            "same_day_ret_abs_corr": round(same_day_corr, 4),
            "coverage_bias_flag": cov_bias_flag,
            "passed": bool(finite_off_active == 0 and abs(prim["rank_ic_mean"]) <= 0.25),
        }

        details = {
            "ic_decay": ic_decay,
            "rolling_ic_series": rolling_ic_series,
            "deciles": deciles,
            "topk_control": topk_ctrl,
            "topk_expansions": topk_expansions,
            "bottomk": {k_: round(float(v_), 5) if isinstance(v_, float) else v_ for k_, v_ in bottomk.items()},
            "autocorr_1d": round(autocorr_1d, 4),
            "yearly_ic": yearly_ic,
            "sector_ic": sector_ic,
            "regime_breakdown": regime_breakdown,
            "style_exposures": style_exposures,
            "post_neutral": post_neutral,
            "marginal": marginal,
            "leakage_audit": leakage_audit,
        }

        return {
            "eval_id": f"ev_{uuid.uuid4().hex[:12]}",
            "factor_id": factor_id,
            "version": version,
            "universe_id": self.panel.universe_id,
            "snapshot_id": self.panel.snapshot_id,
            "split_tag": split_tag,
            "primary_horizon": int(self.horizon),
            "effective_direction": int(eff_dir),
            "ic_mean": float(prim["ic_mean"]),
            "rank_ic_mean": float(prim["rank_ic_mean"]),
            "rank_ic_aligned": float(abs(prim["rank_ic_mean"])),
            "rank_icir": float(abs(prim["rank_icir"])),
            "nw_tstat": float(abs(prim["nw_tstat"])),
            "nw_pvalue": float(prim["nw_pvalue"]),
            "fdr_qvalue": float(prim["nw_pvalue"]),  # batch-updated by apply_bh_fdr
            "topk_excess_ann": float(topk_ctrl["excess_ann"]),
            "topk_net_excess_ann": float(topk_ctrl["net_excess_ann"]),
            "topk_hit_rate": float(topk_ctrl["hit_rate"]),
            "bottomk_excess_ann": float(bottomk["excess_ann"]),
            "ls_spread_ann": float(deciles["ls_spread_ann"]),
            "decile_monotonicity": float(deciles["monotonicity"]),
            "turnover_mean": float(topk_ctrl["turnover_mean"]),
            "net_sharpe": float(topk_ctrl["net_sharpe"]),
            "net_maxdd": float(topk_ctrl["net_maxdd"]),
            "downside_auc": round(float(downside_auc_excess + 0.5), 4),
            "coverage_all": round(cov_all, 4),
            "coverage_core99": round(cov_99, 4),
            "coverage_non99": round(cov_n99, 4),
            "coverage_gap": round(cov_gap, 4),
            "coverage_bias_flag": cov_bias_flag,
            "max_corr_library": round(float(max_corr), 4),
            "max_corr_with": max_corr_with,
            "marginal_ic_gain": round(float(marginal["marginal_ic_gain"]), 5),
            "marginal_topk_gain": round(float(marginal["marginal_topk_net_gain"]), 5),
            "j1_cross_ic": round(j1_cross_ic, 5),
            "j2_topk_excess": round(j2_topk_excess, 5),
            "j3_downside_avoid": round(j3_downside_avoid, 5),
            "j4_net_efficiency": round(j4_net_efficiency, 5),
            "j5_marginal_synergy": round(j5_marginal_synergy, 5),
            "j6_regime_complement": round(j6_regime_complement, 5),
            "leakage_passed": bool(leakage_audit["passed"]),
            "details_json": json.dumps(details, ensure_ascii=False),
            "evaluated_at": utc_now_iso(),
        }


def compute_correlation_matrix(
    panel: PITWidePanel,
    factor_mats: dict[str, pd.DataFrame],
    split_tag: str = "inner_mining_cv",
) -> tuple[list[str], np.ndarray]:
    """Fast cross-sectional mean Spearman correlation matrix across a set of factors."""
    s_dt, e_dt = C.SPLIT_BOUNDS[split_tag]
    m = panel.dates >= pd.Timestamp(s_dt)
    if e_dt is not None:
        m &= panel.dates <= pd.Timestamp(e_dt)
    idx = np.flatnonzero(m)[::10]  # every 10 trading days for fast O(F^2)
    fids = list(factor_mats.keys())
    n_f = len(fids)
    am = panel.active_mask
    z_sub = {}
    for fid in fids:
        z = dsl.cs_standardize_active(factor_mats[fid].reindex(index=panel.dates, columns=panel.securities), am)
        z_sub[fid] = z.to_numpy(dtype=np.float64)[idx]

    corr = np.eye(n_f, dtype=np.float64)
    for i in range(n_f):
        for j in range(i + 1, n_f):
            c_s = row_spearman(z_sub[fids[i]], z_sub[fids[j]])
            v = c_s[np.isfinite(c_s)]
            val = float(v.mean()) if len(v) >= 5 else 0.0
            corr[i, j] = corr[j, i] = round(val, 4)
    return fids, corr
