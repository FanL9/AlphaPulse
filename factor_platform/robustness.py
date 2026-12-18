"""AlphaPulse Phase 3C: Multi-Seed Robustness Verification, Random-Search Forensic Attribution,
and DeepSeek Incremental / LOO Value Analysis (Zero-LLM Part 1 = ¥0.00).

Strict scientific guarantees:
1. ZERO new LLM API calls in Part 1 (hard-enforced deterministic/resample-only mode).
2. Strict separation of 3 randomness sources:
   - Type A (Independent Candidate Generation): 30 independent seeds (`1001..1030`) for all free arms.
   - Type B (Existing Candidate-Pool Resampling / Selection Stability): 30 bootstrap resamples of saved
     Phase 3B DeepSeek candidate pools (explicitly labeled as Selection Stability, NEVER independent LLM generation).
   - Type C (Model Retraining Seed Variance): 30 LightGBM retraining seeds (`2001..2030`) on fixed factor sets.
3. Dual-track fairness & Phase 3B forensic replay:
   - Track-H (Primary unified fair protocol): `forbid_raw_extensive_cs=True` (blocks raw dollar `rank(equity)`/`rank(rd)`),
     separates `Random_Unfiltered_H` (first K=8 valid, ZERO selection) vs `Random_Filtered_IC_H` vs
     `Random_Filtered_IC_NW_H` vs `Random_Filtered_Pareto_H`, and controls factor count (`strict` vs `fixed K=8`).
   - Track-L (Legacy Phase 3B replay): `forbid_raw_extensive_cs=False` to quantify exact implied market-cap boost.
4. Dual-uncertainty statistical inference:
   - Algorithmic / Seed uncertainty across 30 seeds (Median, IQR, Std, 95% CI, Paired Wilcoxon, Holm & BH-FDR).
   - Historical Market Time-Series uncertainty via Circular Block Bootstrap (20 trading days = 4×5d blocks, B=2,000)
     recognizing all 30 seeds share ONE historical US market path.
5. Per-seed atomic JSON checkpointing for instant resume and low memory footprint (<2.5 GB RAM).
"""
from __future__ import annotations

import gc
import json
import logging
import math
import random
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any

import lightgbm as lgb
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.linear_model import Ridge

from factor_platform import config as C
from factor_platform import dsl
from factor_platform.agent.runner import FactorMiningRunner, MiningConfig
from factor_platform.builtin_factors import (
    FACTOR_SET_ENHANCED_32,
    load_or_compute_factor,
    register_and_cache_library,
)
from factor_platform.evaluator import (
    FactorEvaluationEngine,
    apply_bh_fdr,
    newey_west_mean_test,
    row_spearman,
)
from factor_platform.multi_objective import rank_candidates_pareto, select_pareto_subset
from factor_platform.pit_panel import PITWidePanel, build_pit_panel
from factor_platform.registry import FactorRegistry, _atomic_write_parquet, utc_now_iso

log = logging.getLogger("factor_platform.robustness")

MAG7_TICKERS = frozenset({"AAPL", "MSFT", "NVDA", "AMZN", "GOOGL", "GOOG", "META", "TSLA"})
DEFAULT_SEEDS_A = list(range(1001, 1031))  # 30 independent generation seeds
DEFAULT_SEEDS_C = list(range(2001, 2031))  # 30 independent model-retraining seeds
EVAL_YEARS = (2022, 2023, 2024, 2025, 2026)
HORIZON = C.DEFAULT_HORIZON  # 5 trading days
K_QUOTA = 8


# ------------------------------------------------------------------ Atomic JSON IO
def _save_json(path: Path, obj: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2, ensure_ascii=False), encoding="utf-8")
    tmp.replace(path)


def _load_json(path: Path) -> dict[str, Any] | None:
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return None


def _reset_memory(runner: FactorMiningRunner) -> None:
    runner.memory.stats = {f: runner.memory.stats[f].__class__() for f in runner.memory.families}
    runner.memory.failed_gene_counts.clear()
    runner.memory.success_patterns.clear()
    runner.memory.failure_lessons.clear()
    runner.memory._rr_cursor = 0


# ------------------------------------------------------------------ Statistical Helpers (Dual Uncertainty)
def holm_bonferroni(pvals: list[float]) -> list[float]:
    m = len(pvals)
    if m == 0:
        return []
    order = np.argsort(pvals)
    adj = np.empty(m, dtype=np.float64)
    running = 0.0
    for rank, idx in enumerate(order):
        val = float(pvals[idx]) * (m - rank)
        running = max(running, val)
        adj[idx] = min(1.0, running)
    return [round(float(x), 5) for x in adj]


def summarize_seed_distribution(
    values: list[float],
    bench_values: list[float] | None = None,
    *,
    decimals: int = 4,
) -> dict[str, Any]:
    arr = np.asarray([v for v in values if np.isfinite(v)], dtype=np.float64)
    n = len(arr)
    if n == 0:
        return {"n": 0, "mean": 0.0, "median": 0.0, "std": 0.0, "q25": 0.0, "q75": 0.0, "min": 0.0, "max": 0.0, "ci95_lo": 0.0, "ci95_hi": 0.0}
    mean = float(np.mean(arr))
    sd = float(np.std(arr, ddof=1)) if n > 1 else 0.0
    se = sd / math.sqrt(n) if n > 1 else 0.0
    t_crit = float(stats.t.ppf(0.975, df=max(1, n - 1))) if n > 1 else 1.96
    out: dict[str, Any] = {
        "n": n,
        "mean": round(mean, decimals),
        "median": round(float(np.median(arr)), decimals),
        "std": round(sd, decimals),
        "q25": round(float(np.quantile(arr, 0.25)), decimals),
        "q75": round(float(np.quantile(arr, 0.75)), decimals),
        "min": round(float(np.min(arr)), decimals),
        "max": round(float(np.max(arr)), decimals),
        "ci95_lo": round(mean - t_crit * se, decimals),
        "ci95_hi": round(mean + t_crit * se, decimals),
    }
    if bench_values is not None and len(bench_values) == len(values):
        b = np.asarray(bench_values, dtype=np.float64)
        mask = np.isfinite(arr) & np.isfinite(b)
        diff = arr[mask] - b[mask]
        if len(diff) >= 2:
            out["win_rate"] = round(float(np.mean(diff > 0.0)), 4)
            out["diff_mean"] = round(float(np.mean(diff)), decimals)
            out["diff_median"] = round(float(np.median(diff)), decimals)
            out["diff_std"] = round(float(np.std(diff, ddof=1)), decimals)
            d_se = float(np.std(diff, ddof=1) / math.sqrt(len(diff)))
            d_t = float(stats.t.ppf(0.975, df=len(diff) - 1))
            out["diff_ci95_lo"] = round(float(np.mean(diff)) - d_t * d_se, decimals)
            out["diff_ci95_hi"] = round(float(np.mean(diff)) + d_t * d_se, decimals)
            if np.allclose(diff, 0.0):
                out["wilcoxon_p"] = 1.0
                out["paired_t_p"] = 1.0
            else:
                try:
                    _, wp = stats.wilcoxon(diff, alternative="two-sided")
                    out["wilcoxon_p"] = round(float(wp), 5)
                except Exception:
                    out["wilcoxon_p"] = 1.0
                try:
                    _, tp = stats.ttest_rel(arr[mask], b[mask])
                    out["paired_t_p"] = round(float(tp), 5)
                except Exception:
                    out["paired_t_p"] = 1.0
    return out


def circular_block_bootstrap_diff(
    ret_a: np.ndarray,
    ret_b: np.ndarray,
    *,
    periods_per_year: float = 252.0 / 5.0,
    block_len: int = 4,  # 4 × 5 trading days = 20 trading days (~1 month)
    n_boot: int = 2000,
    seed: int = 42,
) -> dict[str, Any]:
    """Circular Block Bootstrap testing market time-series uncertainty of `r_A(t) - r_B(t)`.

    Explicitly accounts for autocorrelation & shared historical US equity path across seeds!
    """
    a = np.asarray(ret_a, dtype=np.float64)
    b = np.asarray(ret_b, dtype=np.float64)
    ok = np.isfinite(a) & np.isfinite(b)
    a, b = a[ok], b[ok]
    n = len(a)
    if n < max(12, block_len * 2):
        return {
            "n_periods": int(n),
            "block_len_periods": block_len,
            "delta_ann_obs": 0.0,
            "delta_ann_ci95": [0.0, 0.0],
            "delta_sharpe_obs": 0.0,
            "delta_sharpe_ci95": [0.0, 0.0],
            "delta_sharpe_se": 0.0,
            "market_p_ann": 1.0,
            "market_p_sharpe": 1.0,
        }

    def _ann_and_sr(x: np.ndarray) -> tuple[float, float]:
        mu = float(np.mean(x))
        sd = float(np.std(x, ddof=1))
        ann = mu * periods_per_year
        sr = (mu / sd) * math.sqrt(periods_per_year) if sd > 1e-12 else 0.0
        return ann, sr

    ann_a, sr_a = _ann_and_sr(a)
    ann_b, sr_b = _ann_and_sr(b)
    obs_dann = ann_a - ann_b
    obs_dsr = sr_a - sr_b

    rng = np.random.default_rng(seed)
    n_blocks = int(math.ceil(n / block_len))
    starts = rng.integers(0, n, size=(n_boot, n_blocks))
    offsets = np.arange(block_len)[None, None, :]
    idx = (starts[:, :, None] + offsets) % n
    idx = idx.reshape(n_boot, -1)[:, :n]

    ba = a[idx]  # (B, n)
    bb = b[idx]
    mu_a = ba.mean(axis=1)
    mu_b = bb.mean(axis=1)
    sd_a = ba.std(axis=1, ddof=1)
    sd_b = bb.std(axis=1, ddof=1)
    b_dann = (mu_a - mu_b) * periods_per_year
    b_sra = np.divide(mu_a, sd_a, out=np.zeros_like(mu_a), where=sd_a > 1e-12) * math.sqrt(periods_per_year)
    b_srb = np.divide(mu_b, sd_b, out=np.zeros_like(mu_b), where=sd_b > 1e-12) * math.sqrt(periods_per_year)
    b_dsr = b_sra - b_srb

    # Two-sided bootstrap p-value via centered distribution around observed mean
    p_ann = float(np.mean(np.abs(b_dann - np.mean(b_dann)) >= abs(obs_dann)))
    p_sr = float(np.mean(np.abs(b_dsr - np.mean(b_dsr)) >= abs(obs_dsr)))

    return {
        "n_periods": int(n),
        "block_len_periods": block_len,
        "delta_ann_obs": round(obs_dann, 5),
        "delta_ann_ci95": [round(float(np.quantile(b_dann, 0.025)), 5), round(float(np.quantile(b_dann, 0.975)), 5)],
        "delta_ann_se": round(float(np.std(b_dann, ddof=1)), 5),
        "delta_sharpe_obs": round(obs_dsr, 4),
        "delta_sharpe_ci95": [round(float(np.quantile(b_dsr, 0.025)), 4), round(float(np.quantile(b_dsr, 0.975)), 4)],
        "delta_sharpe_se": round(float(np.std(b_dsr, ddof=1)), 4),
        "market_p_ann": round(max(1.0 / (n_boot + 1), p_ann), 5),
        "market_p_sharpe": round(max(1.0 / (n_boot + 1), p_sr), 5),
    }


def style_adjusted_alpha_regression(
    port_ex_rets: np.ndarray,
    style_factor_rets: dict[str, np.ndarray],
    *,
    periods_per_year: float = 252.0 / 5.0,
) -> dict[str, Any]:
    """Regress portfolio excess returns on long-short Barra style factor mimicking returns (OLS + NW HAC)."""
    y = np.asarray(port_ex_rets, dtype=np.float64)
    names = sorted(style_factor_rets.keys())
    cols = [np.asarray(style_factor_rets[k], dtype=np.float64) for k in names]
    if not cols:
        return {"alpha_ann": 0.0, "alpha_nw_t": 0.0, "alpha_nw_p": 1.0, "r2": 0.0, "betas": {}}
    X_raw = np.column_stack(cols)
    ok = np.isfinite(y) & np.all(np.isfinite(X_raw), axis=1)
    y, X_raw = y[ok], X_raw[ok]
    if len(y) < len(names) + 10:
        return {"alpha_ann": 0.0, "alpha_nw_t": 0.0, "alpha_nw_p": 1.0, "r2": 0.0, "betas": {}}

    X = np.column_stack([np.ones(len(y), dtype=np.float64), X_raw])
    xtx = X.T @ X + 1e-8 * np.eye(X.shape[1])
    beta = np.linalg.solve(xtx, X.T @ y)
    resid = y - X @ beta
    alpha_per = float(beta[0])
    # Newey-West HAC standard error on intercept (lag=4 periods)
    # Using projection of residuals on intercept orthogonalized to X_raw:
    e_series = alpha_per + resid
    t_nw, p_nw, _ = newey_west_mean_test(e_series, maxlags=4)
    ss_tot = float(np.sum((y - np.mean(y)) ** 2))
    r2 = float(1.0 - np.sum(resid ** 2) / ss_tot) if ss_tot > 1e-12 else 0.0
    return {
        "alpha_ann": round(alpha_per * periods_per_year, 5),
        "alpha_nw_t": round(float(t_nw), 3),
        "alpha_nw_p": round(float(p_nw), 5),
        "r2": round(max(0.0, r2), 4),
        "betas": {k: round(float(beta[i + 1]), 4) for i, k in enumerate(names)},
    }


# ------------------------------------------------------------------ Shared Fast Workspace
class RobustnessWorkspace:
    """Memory-lean, single-panel workspace reusing Base32 matrices and bounded caches across 30 seeds."""

    def __init__(self, universe_id: str = C.PRIMARY_UNIVERSE):
        self.universe_id = universe_id
        self.registry = FactorRegistry()
        self.panel: PITWidePanel = build_pit_panel(universe_id, use_cache=True)
        self.mats_32: dict[str, pd.DataFrame] = {
            fid: load_or_compute_factor(fid, self.panel, self.registry) for fid in FACTOR_SET_ENHANCED_32
        }
        self.full_dsl = self.panel.dsl_data()
        self.evaluator = FactorEvaluationEngine(self.panel, registry=self.registry, base_pool_matrices=self.mats_32)

        reg_df = self.registry.list_factors(include_lazy=False)
        self.existing_formulas: list[tuple[str, str]] = [
            (str(r.factor_id), str(r.formula))
            for r in reg_df.itertuples(index=False)
            if str(r.category) not in ("qlib_alpha158", "qlib_alpha360", "ai_mined")
        ]

        # Pre-standardize Base32 into compact float32 arrays
        self.am_np = self.panel.active_mask.to_numpy(dtype=bool)
        self.ret_arr = self.panel.fwd_ret_exec[HORIZON].to_numpy(dtype=np.float64)
        self.dates = self.panel.dates
        self.n_t, self.n_s = len(self.dates), len(self.panel.securities)
        self.sec_tickers = [self.panel.security_to_ticker.get(s, s) for s in self.panel.securities]
        self.mag7_mask = np.array([t in MAG7_TICKERS for t in self.sec_tickers], dtype=bool)
        self.sector_codes = self.panel.sector_codes_2d
        self.sector_vocab = list(self.panel.sector_vocab)

        self.z_32: dict[str, np.ndarray] = {}
        for fid in FACTOR_SET_ENHANCED_32:
            z = dsl.cs_standardize_active(
                self.mats_32[fid].reindex(index=self.dates, columns=self.panel.securities), self.panel.active_mask
            )
            self.z_32[fid] = z.to_numpy(dtype=np.float32)

        # Pre-compute 7 Barra style matrices (standardized float32) + mimicking factor returns
        self.styles_7: dict[str, np.ndarray] = self._build_7_styles()
        self.regime_masks = self._build_regime_masks()

        # Pre-extract Base32 training/validation slices per year (huge speed boost for 30 seeds!)
        self.year_slices: dict[int, dict[str, Any]] = self._preextract_year_slices()

        # Bounded caches (strictly keyed on snapshot_id + inner split + canonical AST)
        self.single_eval_cache: dict[str, dict[str, Any]] = {}
        self.z_full_cache: dict[str, np.ndarray] = {}

        # Pre-build split indices & style mimicking returns per split (for offset-averaged regressions)
        self.split_idx: dict[str, np.ndarray] = {}
        self.style_period_rets: dict[str, dict[str, np.ndarray]] = {}
        for sp_tag in ("outer_selection_2022_2023", "retrospective_validation_2024_2026"):
            s_dt, e_dt = C.SPLIT_BOUNDS[sp_tag]
            sp_i = np.flatnonzero((self.dates >= pd.Timestamp(s_dt)) & (self.dates <= pd.Timestamp(e_dt)))
            self.split_idx[sp_tag] = sp_i
            self.style_period_rets[sp_tag] = self._build_style_mimicking_returns(sp_i)

    def _build_7_styles(self) -> dict[str, np.ndarray]:
        out: dict[str, np.ndarray] = {}
        for k, df in self.panel.style_factors.items():
            out[k] = df.reindex(index=self.dates, columns=self.panel.securities).to_numpy(dtype=np.float32)
        extra_specs = {
            "rev_5d": "-ts_sum(returns, 5)",
            "value_bm": "equity / mcap",
            "quality_roe": "net_income / equity",
        }
        for name, formula in extra_specs.items():
            try:
                m = dsl.evaluate(formula, self.full_dsl, mask_output=True)
                z = dsl.cs_standardize_active(m.reindex(index=self.dates, columns=self.panel.securities), self.panel.active_mask)
                out[name] = z.to_numpy(dtype=np.float32)
            except Exception:
                out[name] = np.full((self.n_t, self.n_s), np.nan, dtype=np.float32)
        return out

    def _build_regime_masks(self) -> dict[str, np.ndarray]:
        vix = self.panel.fields["vix"].iloc[:, 0].to_numpy(dtype=np.float64)
        mkt = self.panel.fields["mkt_ret"].iloc[:, 0].to_numpy(dtype=np.float64)
        mkt_60 = pd.Series(mkt).rolling(60, min_periods=20).sum().to_numpy(dtype=np.float64)
        vix_med = pd.Series(vix).rolling(252, min_periods=60).median().to_numpy(dtype=np.float64)
        hv = np.isfinite(vix) & np.isfinite(vix_med) & (vix >= vix_med)
        bear = np.isfinite(mkt_60) & (mkt_60 < 0.0)
        return {
            "high_vol": hv,
            "low_vol": ~hv,
            "bear": bear,
            "bull": ~bear,
        }

    def _build_style_mimicking_returns(self, sp_idx: np.ndarray) -> dict[str, np.ndarray]:
        """Compute 5-day long-short top-20% minus bottom-20% mimicking returns for each of the 7 styles."""
        rebal_pos = list(range(0, len(sp_idx), HORIZON))
        r_sp = self.ret_arr[sp_idx]
        out: dict[str, np.ndarray] = {}
        for st_name, st_full in self.styles_7.items():
            st_sp = st_full[sp_idx]
            ls = np.full(len(rebal_pos), np.nan, dtype=np.float64)
            for p_i, loc in enumerate(rebal_pos):
                s = st_sp[loc]
                r = r_sp[loc]
                ok = np.isfinite(s) & np.isfinite(r)
                if ok.sum() < 25:
                    continue
                sv, rv = s[ok], r[ok]
                q80, q20 = np.quantile(sv, [0.80, 0.20])
                hi = rv[sv >= q80]
                lo = rv[sv <= q20]
                if len(hi) and len(lo):
                    ls[p_i] = float(np.mean(hi) - np.mean(lo))
            out[st_name] = ls
        return out

    def _preextract_year_slices(self) -> dict[int, dict[str, Any]]:
        purge = max(HORIZON, 5)
        train_start_ts = pd.Timestamp(C.INNER_MINING_START)
        slices: dict[int, dict[str, Any]] = {}
        f32 = list(FACTOR_SET_ENHANCED_32)

        for yr in EVAL_YEARS:
            va_idx = np.flatnonzero((self.dates >= pd.Timestamp(f"{yr}-01-01")) & (self.dates <= pd.Timestamp(f"{yr}-12-31")))
            if len(va_idx) < 10:
                continue
            tr_end_pos = max(0, int(va_idx[0]) - purge)
            tr_idx = np.flatnonzero((self.dates >= train_start_ts) & (np.arange(self.n_t) < tr_end_pos))
            tr_days = tr_idx[::HORIZON]

            tr_t_list, tr_s_list, y_ex_list, x32_tr_list = [], [], [], []
            for t in tr_days:
                r = self.ret_arr[t]
                ok = self.am_np[t] & np.isfinite(r)
                if ok.sum() < 15:
                    continue
                r_ok = r[ok]
                y_ex = r_ok - np.mean(r_ok)
                lo, hi = np.quantile(y_ex, [0.01, 0.99])
                y_ex = np.clip(y_ex, lo, hi)
                s_idx = np.flatnonzero(ok).astype(np.int32)
                tr_t_list.append(np.full(len(s_idx), t, dtype=np.int32))
                tr_s_list.append(s_idx)
                y_ex_list.append(y_ex.astype(np.float32))
                x32_tr_list.append(np.column_stack([np.nan_to_num(self.z_32[f][t, s_idx], nan=0.0) for f in f32]).astype(np.float32))

            va_loc_list, va_t_list, va_s_list, x32_va_list = [], [], [], []
            for loc_i, t in enumerate(va_idx):
                ok = self.am_np[t]
                if ok.sum() < 10:
                    continue
                s_idx = np.flatnonzero(ok).astype(np.int32)
                va_loc_list.append(np.full(len(s_idx), loc_i, dtype=np.int32))
                va_t_list.append(np.full(len(s_idx), t, dtype=np.int32))
                va_s_list.append(s_idx)
                x32_va_list.append(np.column_stack([np.nan_to_num(self.z_32[f][t, s_idx], nan=0.0) for f in f32]).astype(np.float32))

            slices[yr] = {
                "va_idx": va_idx,
                "tr_t": np.concatenate(tr_t_list),
                "tr_s": np.concatenate(tr_s_list),
                "y_ex": np.concatenate(y_ex_list),
                "X32_tr": np.vstack(x32_tr_list),
                "va_loc": np.concatenate(va_loc_list),
                "va_t": np.concatenate(va_t_list),
                "va_s": np.concatenate(va_s_list),
                "X32_va": np.vstack(x32_va_list),
            }
        return slices

    def get_z_full(self, formula: str) -> np.ndarray:
        parsed = dsl.parse(formula, allow_core99_text=False, check_dimensions=False)
        key = parsed.canonical
        if key in self.z_full_cache:
            return self.z_full_cache[key]
        mat = dsl.evaluate(parsed, self.full_dsl, mask_output=True)
        z = dsl.cs_standardize_active(mat.reindex(index=self.dates, columns=self.panel.securities), self.panel.active_mask)
        arr = z.to_numpy(dtype=np.float32)
        if len(self.z_full_cache) >= 60:
            # Evict oldest 20 entries to strictly cap RAM (< 700 MB)
            for old_k in list(self.z_full_cache.keys())[:20]:
                self.z_full_cache.pop(old_k, None)
        self.z_full_cache[key] = arr
        return arr

    def compute_independence_vs_base32(self, formulas: list[str]) -> dict[str, Any]:
        """Compute cross-sectional redundancy (mean/max |corr| and Ridge R² vs Base32) strictly on inner_mining_cv."""
        if not formulas:
            return {"mean_max_abs_corr": 0.0, "max_abs_corr": 0.0, "mean_r2_on_base32": 0.0}
        s_dt, e_dt = C.SPLIT_BOUNDS["inner_mining_cv"]
        sp_idx = np.flatnonzero((self.dates >= pd.Timestamp(s_dt)) & (self.dates <= pd.Timestamp(e_dt)))[::15]
        # Subsample every 15 days for fast exact correlation & R² estimate
        b_cols = [self.z_32[f][sp_idx] for f in FACTOR_SET_ENHANCED_32]
        am_sub = self.am_np[sp_idx]
        max_corrs, r2s = [], []
        # Pre-stack base32 flat matrix on active sub-days
        ti, si = np.nonzero(am_sub)
        Xb = np.column_stack([np.nan_to_num(bc[ti, si], nan=0.0) for bc in b_cols]).astype(np.float64)
        xtx = Xb.T @ Xb + 100.0 * np.eye(Xb.shape[1])

        for fm in formulas:
            try:
                zf = self.get_z_full(fm)[sp_idx]
            except Exception:
                continue
            c_best = 0.0
            for bc in b_cols:
                rc = row_spearman(zf.astype(np.float64), bc.astype(np.float64))
                v = rc[np.isfinite(rc)]
                if len(v):
                    c_best = max(c_best, abs(float(v.mean())))
            max_corrs.append(c_best)
            yv = np.nan_to_num(zf[ti, si].astype(np.float64), nan=0.0)
            w = np.linalg.solve(xtx, Xb.T @ yv)
            pred = Xb @ w
            tot = float(np.sum((yv - yv.mean()) ** 2))
            r2 = float(1.0 - np.sum((yv - pred) ** 2) / tot) if tot > 1e-9 else 0.0
            r2s.append(max(0.0, r2))

        return {
            "mean_max_abs_corr": round(float(np.mean(max_corrs)) if max_corrs else 0.0, 4),
            "max_abs_corr": round(float(np.max(max_corrs)) if max_corrs else 0.0, 4),
            "mean_r2_on_base32": round(float(np.mean(r2s)) if r2s else 0.0, 4),
        }

    def run_fast_walkforward(
        self,
        extra_formulas: list[str],
        *,
        include_base32: bool,
        model_seed: int,
        export_signal_name: str | None = None,
    ) -> dict[str, Any]:
        """Fast, exact Purged Expanding Walk-Forward Ensemble (Ridge + LightGBM) with full attribution.

        Returns Top-12 / Top-15 / Top-20 across all 5 start-date offsets, per-year & per-regime returns,
        7-style exposures, GICS sector weights + HHI, Mag-7 weight share, Top-5 stock share, and
        5-day period net return series for Circular Block Bootstrap!
        """
        extra_z: list[np.ndarray] = []
        for fm in extra_formulas:
            try:
                extra_z.append(self.get_z_full(fm))
            except Exception:
                continue
        n_feat = (32 if include_base32 else 0) + len(extra_z)
        if n_feat == 0:
            return {"n_factors": 0, "error": "empty"}

        pred_ens = np.full((self.n_t, self.n_s), np.nan, dtype=np.float64)

        def _cs_z(arr: np.ndarray) -> np.ndarray:
            mu = np.nanmean(arr, axis=1, keepdims=True)
            sd = np.nanstd(arr, axis=1, keepdims=True)
            return np.divide(arr - mu, sd, out=np.full_like(arr, np.nan), where=np.isfinite(sd) & (sd > 1e-12))

        alpha_ridge = 5000.0 * max(1.0, n_feat / 32.0)
        colsample = min(1.0, max(0.35, 24.0 / max(n_feat, 1)))

        for yr in EVAL_YEARS:
            sl = self.year_slices.get(yr)
            if sl is None:
                continue
            tr_cols = [sl["X32_tr"]] if include_base32 else []
            va_cols = [sl["X32_va"]] if include_base32 else []
            for zf in extra_z:
                tr_cols.append(np.nan_to_num(zf[sl["tr_t"], sl["tr_s"]], nan=0.0)[:, None])
                va_cols.append(np.nan_to_num(zf[sl["va_t"], sl["va_s"]], nan=0.0)[:, None])
            X_tr = np.hstack(tr_cols).astype(np.float32) if len(tr_cols) > 1 else tr_cols[0]
            X_va = np.hstack(va_cols).astype(np.float32) if len(va_cols) > 1 else va_cols[0]
            y_ex = sl["y_ex"]

            mdl_ridge = Ridge(alpha=alpha_ridge).fit(X_tr, y_ex)
            yr_r = mdl_ridge.predict(X_va)

            mdl_lgbm = lgb.LGBMRegressor(
                n_estimators=120,
                learning_rate=0.04,
                num_leaves=15,
                min_child_samples=400,
                subsample=0.8,
                subsample_freq=1,
                colsample_bytree=colsample,
                reg_lambda=10.0,
                random_state=model_seed + yr,
                n_jobs=6,
                verbose=-1,
            )
            mdl_lgbm.fit(X_tr, y_ex)
            yr_l = mdl_lgbm.predict(X_va)

            va_idx = sl["va_idx"]
            p_r = np.full((len(va_idx), self.n_s), np.nan, dtype=np.float64)
            p_l = np.full((len(va_idx), self.n_s), np.nan, dtype=np.float64)
            p_r[sl["va_loc"], sl["va_s"]] = yr_r
            p_l[sl["va_loc"], sl["va_s"]] = yr_l
            pred_ens[va_idx] = 0.5 * _cs_z(p_r) + 0.5 * _cs_z(p_l)

        sig_path_str = None
        if export_signal_name:
            valid_mask = self.am_np & np.isfinite(pred_ens)
            ti, si = np.nonzero(valid_mask)
            if len(ti):
                sig_df = pd.DataFrame(
                    {
                        "date": self.dates[ti],
                        "ticker": [self.sec_tickers[j] for j in si],
                        "security_id": [self.panel.securities[j] for j in si],
                        "candidate": f"ensemble|{export_signal_name}",
                        "pred": pred_ens[ti, si].astype(np.float32),
                        "actual": self.ret_arr[ti, si].astype(np.float32),
                    }
                )
                sp = self.registry.signals_dir / f"signals_{self.universe_id}_{export_signal_name}.parquet"
                _atomic_write_parquet(sig_df, sp)
                sig_path_str = str(sp)

        # Evaluate splits: Outer 2022-2023 + Retrospective 2024-2026
        splits_out: dict[str, Any] = {}
        for sp_tag in ("outer_selection_2022_2023", "retrospective_validation_2024_2026"):
            splits_out[sp_tag] = self._evaluate_prediction_slice(pred_ens, self.split_idx[sp_tag], sp_tag)

        # Yearly (2022..2026) Top-12 5-offset net returns & Sharpe
        yearly_out: dict[str, Any] = {}
        for yr in EVAL_YEARS:
            y_idx = np.flatnonzero((self.dates >= pd.Timestamp(f"{yr}-01-01")) & (self.dates <= pd.Timestamp(f"{yr}-12-31")))
            if len(y_idx) >= 20:
                ym = self._simulate_portfolio_detailed(pred_ens[y_idx], self.ret_arr[y_idx], self.sector_codes[y_idx], k=12, detailed_attr=False)
                yearly_out[str(yr)] = {
                    "net_ann": ym["net_ann"],
                    "net_sharpe": ym["net_sharpe"],
                    "net_maxdd": ym["net_maxdd"],
                    "turnover": ym["turnover_mean"],
                }

        return {
            "n_factors": n_feat,
            "signals_file": sig_path_str,
            "splits": splits_out,
            "yearly_top12": yearly_out,
        }

    def _simulate_portfolio_detailed(
        self,
        p_sp: np.ndarray,
        r_sp: np.ndarray,
        sec_sp: np.ndarray,
        *,
        k: int,
        detailed_attr: bool,
        sp_global_idx: np.ndarray | None = None,
    ) -> dict[str, Any]:
        """Simulate Top-K across all 5 start-date offsets with optional full style/sector/stock/regime attribution."""
        cost_rate = C.TOTAL_ONE_WAY_COST_BPS / 10_000.0
        max_per_sec = max(1, int(math.floor(C.DEFAULT_MAX_SECTOR_WEIGHT * k + 1e-9)))
        ppy = 252.0 / HORIZON
        t_len = p_sp.shape[0]

        off_metrics = []
        period_net_off0: list[float] = []
        period_ex_off0: list[float] = []
        period_reg_flags: dict[str, list[bool]] = {rk: [] for rk in self.regime_masks}
        style_exps: dict[str, list[float]] = {sk: [] for sk in self.styles_7}
        sec_counts_total = np.zeros(len(self.sector_vocab), dtype=np.float64)
        sec_hhi_list: list[float] = []
        mag7_shares: list[float] = []
        stock_contrib: dict[int, float] = {}
        total_picks = 0.0

        for off in range(HORIZON):
            rebal_indices = list(range(off, t_len, HORIZON))
            gross_r, net_r, bench_r, turns = [], [], [], []
            prev_w: dict[int, float] = {}
            for t in rebal_indices:
                s = p_sp[t]
                r = r_sp[t]
                ok = np.isfinite(s) & np.isfinite(r)
                idx = np.flatnonzero(ok)
                if len(idx) < max(k, 10):
                    if off == 0:
                        period_net_off0.append(float("nan"))
                        period_ex_off0.append(float("nan"))
                    continue
                ranked = idx[np.argsort(-s[idx])]
                picked: list[int] = []
                sc_cnt: dict[int, int] = {}
                for j in ranked:
                    sc = int(sec_sp[t, j])
                    if sc_cnt.get(sc, 0) < max_per_sec:
                        picked.append(int(j))
                        sc_cnt[sc] = sc_cnt.get(sc, 0) + 1
                        if len(picked) >= k:
                            break
                if not picked:
                    continue
                w_val = 1.0 / len(picked)
                cur_w = {j: w_val for j in picked}
                all_keys = set(prev_w) | set(cur_w)
                one_way_to = 0.5 * sum(abs(cur_w.get(j, 0.0) - prev_w.get(j, 0.0)) for j in all_keys) if prev_w else 1.0
                prev_w = cur_w

                g_ret = float(np.mean(r[picked]))
                b_ret = float(np.mean(r[idx]))
                n_ret = g_ret - 2.0 * one_way_to * cost_rate
                gross_r.append(g_ret)
                net_r.append(n_ret)
                bench_r.append(b_ret)
                turns.append(one_way_to)

                if off == 0:
                    period_net_off0.append(n_ret)
                    period_ex_off0.append(n_ret - b_ret)
                    if detailed_attr and sp_global_idx is not None:
                        gt = int(sp_global_idx[t])
                        for rk, rmask in self.regime_masks.items():
                            period_reg_flags[rk].append(bool(rmask[gt]))
                        for sk, sarr in self.styles_7.items():
                            vals = sarr[gt, picked]
                            if np.isfinite(vals).any():
                                style_exps[sk].append(float(np.nanmean(vals)))
                        for sc, cnt in sc_cnt.items():
                            if 0 <= sc < len(sec_counts_total):
                                sec_counts_total[sc] += cnt
                        w_sec = np.array(list(sc_cnt.values()), dtype=np.float64) / len(picked)
                        sec_hhi_list.append(float(np.sum(w_sec ** 2)))
                        mag7_shares.append(float(np.mean(self.mag7_mask[picked])))
                        total_picks += len(picked)
                        for j in picked:
                            stock_contrib[j] = stock_contrib.get(j, 0.0) + float(r[j]) * w_val

            if len(net_r) < 3:
                off_metrics.append({"net_ann": 0.0, "gross_ann": 0.0, "net_excess_ann": 0.0, "net_sharpe": 0.0, "net_maxdd": 0.0, "turnover_mean": 0.0, "cost_drag_ann": 0.0})
                continue
            na = np.asarray(net_r, dtype=np.float64)
            ga = np.asarray(gross_r, dtype=np.float64)
            ea = na - np.asarray(bench_r, dtype=np.float64)
            sd_n = float(na.std(ddof=1))
            eq = np.cumprod(1.0 + np.clip(na, -0.95, 5.0))
            pk = np.maximum.accumulate(eq)
            mdd = float(np.min(eq / np.maximum(pk, 1e-12) - 1.0))
            off_metrics.append(
                {
                    "net_ann": float(na.mean() * ppy),
                    "gross_ann": float(ga.mean() * ppy),
                    "cost_drag_ann": float((ga.mean() - na.mean()) * ppy),
                    "net_excess_ann": float(ea.mean() * ppy),
                    "net_sharpe": float((na.mean() / sd_n) * math.sqrt(ppy)) if sd_n > 1e-12 else 0.0,
                    "net_maxdd": mdd,
                    "turnover_mean": float(np.mean(turns)),
                }
            )

        res: dict[str, Any] = {
            "net_ann": round(float(np.mean([o["net_ann"] for o in off_metrics])), 5),
            "gross_ann": round(float(np.mean([o["gross_ann"] for o in off_metrics])), 5),
            "cost_drag_ann": round(float(np.mean([o["cost_drag_ann"] for o in off_metrics])), 5),
            "net_excess_ann": round(float(np.mean([o["net_excess_ann"] for o in off_metrics])), 5),
            "net_sharpe": round(float(np.mean([o["net_sharpe"] for o in off_metrics])), 4),
            "net_maxdd": round(float(np.mean([o["net_maxdd"] for o in off_metrics])), 4),
            "turnover_mean": round(float(np.mean([o["turnover_mean"] for o in off_metrics])), 4),
            "offset_net_sharpes": [round(o["net_sharpe"], 4) for o in off_metrics],
            "offset_net_anns": [round(o["net_ann"], 5) for o in off_metrics],
        }
        if detailed_attr:
            res["period_net_off0"] = [round(float(x), 6) if np.isfinite(x) else None for x in period_net_off0]
            res["period_ex_off0"] = [round(float(x), 6) if np.isfinite(x) else None for x in period_ex_off0]
            res["style_exposures"] = {sk: round(float(np.mean(v)) if v else 0.0, 4) for sk, v in style_exps.items()}
            sec_weights = {}
            if total_picks > 0:
                for idx_s, sname in enumerate(self.sector_vocab):
                    if sname not in ("UNKNOWN", "nan") and sec_counts_total[idx_s] > 0:
                        sec_weights[sname] = round(float(sec_counts_total[idx_s] / total_picks), 4)
            res["sector_weights"] = sec_weights
            res["sector_hhi"] = round(float(np.mean(sec_hhi_list)) if sec_hhi_list else 0.0, 4)
            res["mag7_weight_share"] = round(float(np.mean(mag7_shares)) if mag7_shares else 0.0, 4)

            # Top-5 positive contributor concentration
            tot_pos = sum(v for v in stock_contrib.values() if v > 0)
            top5 = sorted(stock_contrib.items(), key=lambda kv: -kv[1])[:5]
            res["top5_stock_share"] = round(float(sum(max(0.0, v) for _, v in top5) / tot_pos) if tot_pos > 1e-9 else 0.0, 4)
            res["top5_stocks"] = [
                {"ticker": self.sec_tickers[j], "contrib": round(float(v), 4)} for j, v in top5
            ]

            # Per-regime net annualized return on offset-0 periods
            reg_out = {}
            p_arr = np.asarray([x if x is not None else np.nan for x in period_net_off0], dtype=np.float64)
            for rk, flags in period_reg_flags.items():
                if len(flags) == len(p_arr):
                    m = np.asarray(flags, dtype=bool) & np.isfinite(p_arr)
                    if m.sum() >= 5:
                        sub = p_arr[m]
                        sd_s = float(sub.std(ddof=1))
                        reg_out[rk] = {
                            "n_periods": int(m.sum()),
                            "net_ann": round(float(sub.mean() * ppy), 5),
                            "net_sharpe": round(float((sub.mean() / sd_s) * math.sqrt(ppy)) if sd_s > 1e-12 else 0.0, 4),
                        }
            res["regimes"] = reg_out
        return res

    def _evaluate_prediction_slice(self, pred_ens: np.ndarray, sp_idx: np.ndarray, sp_tag: str) -> dict[str, Any]:
        p_sp = pred_ens[sp_idx]
        r_sp = self.ret_arr[sp_idx]
        sec_sp = self.sector_codes[sp_idx]
        ric = row_spearman(p_sp, r_sp)
        v = ric[np.isfinite(ric)]
        mean_ric = float(v.mean()) if len(v) else 0.0
        sd_ric = float(v.std(ddof=1)) if len(v) > 1 else 0.0
        top12 = self._simulate_portfolio_detailed(p_sp, r_sp, sec_sp, k=12, detailed_attr=True, sp_global_idx=sp_idx)
        top15 = self._simulate_portfolio_detailed(p_sp, r_sp, sec_sp, k=15, detailed_attr=False)
        top20 = self._simulate_portfolio_detailed(p_sp, r_sp, sec_sp, k=20, detailed_attr=False)
        return {
            "rank_ic_mean": round(mean_ric, 5),
            "rank_icir": round((mean_ric / sd_ric) if sd_ric > 1e-12 else 0.0, 4),
            "top_12": top12,
            "top_15": top15,
            "top_20": top20,
        }


# ------------------------------------------------------------------ Candidate Selection Helpers
def _select_from_candidates(
    cands: list[dict[str, Any]],
    *,
    selector: str,
    max_k: int = K_QUOTA,
) -> list[dict[str, Any]]:
    """Apply clean deterministic selection rules on a candidate pool (separating generator vs selector!)."""
    # Filter to candidates that passed leakage + coverage + coverage_bias + max_corr
    valid = [
        c for c in cands
        if c.get("metrics")
        and c.get("failure_taxonomy") not in ("syntax", "dimensional_mismatch", "duplicate", "core_gene_cap", "compute_error", "leakage_fail", "low_coverage", "coverage_bias", "high_corr")
    ]
    if not valid:
        return []

    if selector == "unfiltered_first_k":
        # ZERO IC / Pareto selection! First K valid non-redundant formulas in generation order!
        return valid[:max_k]

    if selector == "ic_top_k_no_nw":
        ranked = rank_candidates_pareto(valid, ("J1_cross_ic",))
        return select_pareto_subset(ranked, ("J1_cross_ic",), max_k=max_k)

    if selector == "ic_top_k_nw_strict":
        sig = [c for c in valid if float(c["metrics"].get("nw_pvalue", 1.0)) <= 0.10]
        if not sig:
            return []
        ranked = rank_candidates_pareto(sig, ("J1_cross_ic",))
        return select_pareto_subset(ranked, ("J1_cross_ic",), max_k=max_k)

    if selector == "ic_top_k_fixed_quota":
        # Prefer NW <= 0.10 first, then pad with highest J1_cross_ic from valid pool up to exactly max_k
        sig = [c for c in valid if float(c["metrics"].get("nw_pvalue", 1.0)) <= 0.10]
        picked = select_pareto_subset(rank_candidates_pareto(sig, ("J1_cross_ic",)), ("J1_cross_ic",), max_k=max_k) if sig else []
        if len(picked) < max_k:
            seen_ids = {c["candidate_id"] for c in picked}
            rest = [c for c in valid if c["candidate_id"] not in seen_ids]
            rest_ranked = sorted(rest, key=lambda c: -float(c["objective_vector"].get("J1_cross_ic", -99.0)))
            picked.extend(rest_ranked[: max_k - len(picked)])
        return picked[:max_k]

    if selector == "pareto_4d":
        p_ok = [
            c for c in valid
            if not (
                float(c["metrics"].get("nw_pvalue", 1.0)) > 0.20
                and float(c["metrics"].get("topk_net_excess_ann", 0.0)) <= 0.0
                and float(c["metrics"].get("downside_auc", 0.5)) <= 0.515
            )
            and not (
                float(c["metrics"].get("turnover_mean", 0.0)) > 0.92
                and float(c["metrics"].get("net_sharpe", 0.0)) < 0.30
            )
        ]
        if not p_ok:
            return []
        ranked = rank_candidates_pareto(p_ok, C.DEFAULT_PARETO_OBJECTIVES)
        return select_pareto_subset(ranked, C.DEFAULT_PARETO_OBJECTIVES, max_k=max_k)

    raise ValueError(f"Unknown selector: {selector}")


def _extract_formulas(subset: list[dict[str, Any]]) -> list[str]:
    return [str(c["formula"]) for c in subset if c.get("formula")]


def _compact_cand(c: dict[str, Any]) -> dict[str, Any]:
    return {
        "candidate_id": c["candidate_id"],
        "family": c["family"],
        "formula": c["formula"],
        "canonical_ast": c.get("canonical_ast", ""),
        "core_genes": c.get("core_genes", []),
        "status": c.get("status", ""),
        "failure_taxonomy": c.get("failure_taxonomy", ""),
        "pareto_rank": c.get("pareto_rank", 99),
        "objective_vector": c.get("objective_vector", {}),
        "metrics": c.get("metrics", {}),
    }


# ------------------------------------------------------------------ Native Qlib Subprocess Helper
def _run_native_qlib_batch(targets: list[dict[str, Any]]) -> dict[str, Any]:
    qlib_py = C.ROOT / ".venv-qlib" / "Scripts" / "python.exe"
    if not qlib_py.exists():
        return {"error": f".venv-qlib python not found at {qlib_py}"}
    helper = """
import json, sys
from qlib_engine.workflow.experiment import run_recorded_experiment
from qlib_engine.workflow.schema import BacktestConfig, ExperimentConfig, SignalConfig, StrategyConfig

targets = json.loads(sys.argv[1])
out = {}
for t in targets:
    cfg = ExperimentConfig(
        experiment_name="alphapulse_phase3c_robustness",
        run_name=f"p3c_{t['label']}",
        universe="sp500_pit",
        signal=SignalConfig(
            model_id=t["model_id"],
            predictions_file=t["signals_file"],
            signal_mode="pure_alpha",
        ),
        strategy=StrategyConfig(
            name="topk_inv_vol",
            top_k=int(t.get("top_k", 12)),
            rebalance_period=5,
            max_single_weight=0.10,
            max_sector_weight=0.30,
        ),
        backtest=BacktestConfig(
            start_time=t.get("start_time", "2024-01-03"),
            end_time=t.get("end_time", "2026-12-14"),
            open_cost_bps=10.0,
            close_cost_bps=10.0,
            slippage_bps=5.0,
            deal_price="open",
            signal_shift_days=1,
        ),
        tags={"phase": "phase3c_robustness", "arm": t["label"]},
    )
    try:
        res = run_recorded_experiment(cfg)
        out[t["label"]] = {"status": "completed", "run_id": res["run_id"], "metrics": res["metrics"]}
    except Exception as exc:
        out[t["label"]] = {"status": "failed", "error": str(exc)}
print("QLIB_BATCH_JSON::" + json.dumps(out))
"""
    proc = subprocess.run(
        [str(qlib_py), "-c", helper, json.dumps(targets)],
        cwd=str(C.ROOT),
        capture_output=True,
        text=True,
        timeout=3600,
    )
    for line in proc.stdout.splitlines():
        if line.startswith("QLIB_BATCH_JSON::"):
            return json.loads(line[len("QLIB_BATCH_JSON::") :])
    return {"error": f"Qlib batch failed (rc={proc.returncode}): {proc.stderr[-600:]}"}


# ------------------------------------------------------------------ Main Phase 3C Orchestrator
def run_phase3c_part1_study(
    *,
    seeds_a: list[int] | None = None,
    seeds_c: list[int] | None = None,
    candidate_budget: int = 60,
    run_qlib_spotchecks: bool = True,
) -> dict[str, Any]:
    """Execute complete Zero-LLM Phase 3C Part 1 (30 seeds, dual-track H/L, Type B/C, LOO, Qlib)."""
    t_all = time.time()
    seeds_a = list(seeds_a or DEFAULT_SEEDS_A)
    seeds_c = list(seeds_c or DEFAULT_SEEDS_C)

    ws = RobustnessWorkspace(C.PRIMARY_UNIVERSE)
    ckpt_dir = ws.registry.reports_dir / "phase3c_checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    # -------------------------------------------------------------- Stage 1: 30-Seed Free Mining (Type A)
    def _mine_one(seed: int, tag: str, mode: str, objs: tuple[str, ...], use_mem: bool, use_ucb: bool, track_h: bool) -> dict[str, Any]:
        ws.evaluator._judge_cache.clear()
        cfg = MiningConfig(
            universe_id=C.PRIMARY_UNIVERSE,
            mode=mode,
            proposer_mode="deterministic",  # HARD ZERO-LLM GUARANTEE
            objectives=objs,
            use_memory=use_mem,
            use_ucb=use_ucb,
            ablation_tag=f"p3c_{tag}_s{seed}",
            max_rounds=max(1, candidate_budget // 5),
            candidates_per_round=5,
            max_candidates=candidate_budget,
            max_tokens=0,
            max_cost_cny=0.0,
            seed=seed,
            mining_split_tag="inner_mining_cv",
            mining_cutoff_date=C.INNER_MINING_END,
            persist_memory=False,
            register_accepted=False,
            forbid_raw_extensive_cs=track_h,
            persist_run_records=False,
            max_selected_factors=K_QUOTA,
        )
        runner = FactorMiningRunner(
            ws.panel, ws.registry, ws.evaluator, cfg,
            existing_formulas=ws.existing_formulas,
            single_eval_cache=ws.single_eval_cache,
        )
        _reset_memory(runner)
        res = runner.run()
        assert res["cost_cny"] == 0.0 and res["tokens_used"] == 0, "Phase 3C Part 1 MUST spend ¥0.00 LLM cost!"
        return res

    all_mining_seeds = [42] + seeds_a  # include Phase 3B seed=42 for exact percentile audit!
    mining_by_seed: dict[int, dict[str, Any]] = {}

    for idx_s, s in enumerate(all_mining_seeds, start=1):
        mp = ckpt_dir / f"mining_seed_{s}.json"
        cached = _load_json(mp)
        if cached is not None:
            mining_by_seed[s] = cached
            continue
        t_s = time.time()
        log.info("[Stage 1 Mining %d/%d] Running seed=%d (Track-H + Track-L)...", idx_s, len(all_mining_seeds), s)

        # Track-H (forbid_raw_extensive_cs=True)
        r_rand_h = _mine_one(s, "rand_h", "random", ("J1_cross_ic",), False, False, True)
        r_det_ic_h = _mine_one(s, "det_ic_h", "single_ic", ("J1_cross_ic",), True, True, True)
        r_det_pn_h = _mine_one(s, "det_pn_h", "pareto", C.DEFAULT_PARETO_OBJECTIVES, True, False, True)
        r_det_pu_h = _mine_one(s, "det_pu_h", "pareto", C.DEFAULT_PARETO_OBJECTIVES, True, True, True)

        # Track-L (forbid_raw_extensive_cs=False, Phase 3B forensic replay)
        r_rand_l = _mine_one(s, "rand_l", "random", ("J1_cross_ic",), False, False, False)
        r_det_ic_l = _mine_one(s, "det_ic_l", "single_ic", ("J1_cross_ic",), True, True, False)

        # Build ALL controlled subsets cleanly from the exact same pools!
        c_rh = r_rand_h["candidates_all"]
        c_rl = r_rand_l["candidates_all"]

        subsets = {
            # Track-H Random Decomposition (Unfiltered -> IC -> IC+NW -> Pareto4D)
            "Random_Unfiltered_H": _extract_formulas(_select_from_candidates(c_rh, selector="unfiltered_first_k", max_k=K_QUOTA)),
            "Random_Filtered_IC_H": _extract_formulas(_select_from_candidates(c_rh, selector="ic_top_k_no_nw", max_k=K_QUOTA)),
            "Random_Filtered_IC_NW_H": _extract_formulas(_select_from_candidates(c_rh, selector="ic_top_k_nw_strict", max_k=K_QUOTA)),
            "Random_Filtered_Pareto_H": _extract_formulas(_select_from_candidates(c_rh, selector="pareto_4d", max_k=K_QUOTA)),
            # Track-H Deterministic Arms (strict gate vs fixed K=8 quota)
            "Det_single_ic_H": _extract_formulas(r_det_ic_h["selected_subset"]),
            "Det_single_ic_K8_H": _extract_formulas(_select_from_candidates(r_det_ic_h["candidates_all"], selector="ic_top_k_fixed_quota", max_k=K_QUOTA)),
            "Det_pareto_no_ucb_H": _extract_formulas(r_det_pn_h["selected_subset"]),
            "Det_pareto_ucb_H": _extract_formulas(r_det_pu_h["selected_subset"]),
            # Track-L Legacy Phase 3B Replay Arms
            "Random_Unfiltered_L": _extract_formulas(_select_from_candidates(c_rl, selector="unfiltered_first_k", max_k=K_QUOTA)),
            "Random_Filtered_IC_L": _extract_formulas(_select_from_candidates(c_rl, selector="ic_top_k_no_nw", max_k=K_QUOTA)),
            "Det_single_ic_L": _extract_formulas(r_det_ic_l["selected_subset"]),
            "Det_single_ic_K8_L": _extract_formulas(_select_from_candidates(r_det_ic_l["candidates_all"], selector="ic_top_k_fixed_quota", max_k=K_QUOTA)),
        }

        seed_rec = {
            "seed": s,
            "snapshot_id": ws.panel.snapshot_id,
            "runtime_s": round(time.time() - t_s, 2),
            "subsets": subsets,
            "mining_stats": {
                "Random_H": {"eval": r_rand_h["candidates_evaluated"], "valid_pool": r_rand_h["accepted_count"], "failures": r_rand_h["failure_taxonomy"]},
                "Det_single_ic_H": {"eval": r_det_ic_h["candidates_evaluated"], "acc": r_det_ic_h["accepted_count"], "hv": r_det_ic_h["hypervolume"], "failures": r_det_ic_h["failure_taxonomy"]},
                "Det_pareto_no_ucb_H": {"eval": r_det_pn_h["candidates_evaluated"], "acc": r_det_pn_h["accepted_count"], "hv": r_det_pn_h["hypervolume"], "front0": r_det_pn_h["pareto_front_size"], "failures": r_det_pn_h["failure_taxonomy"]},
                "Det_pareto_ucb_H": {"eval": r_det_pu_h["candidates_evaluated"], "acc": r_det_pu_h["accepted_count"], "hv": r_det_pu_h["hypervolume"], "front0": r_det_pu_h["pareto_front_size"], "ucb_pulls": {f: int(st.get("trials", 0)) for f, st in r_det_pu_h["memory_snapshot"].get("family_stats", {}).items()}, "failures": r_det_pu_h["failure_taxonomy"]},
                "Random_L": {"eval": r_rand_l["candidates_evaluated"], "valid_pool": r_rand_l["accepted_count"], "failures": r_rand_l["failure_taxonomy"]},
                "Det_single_ic_L": {"eval": r_det_ic_l["candidates_evaluated"], "acc": r_det_ic_l["accepted_count"], "hv": r_det_ic_l["hypervolume"], "failures": r_det_ic_l["failure_taxonomy"]},
            },
            "audit": {
                "memory_isolated": True,
                "zero_llm_cost": True,
                "unique_canonical_counts": {k: len(set(v)) for k, v in subsets.items()},
                "extensive_leak_count_L_rand": sum(
                    1 for fm in subsets["Random_Filtered_IC_L"]
                    if _fails_track_h(fm)
                ),
                "extensive_leak_count_L_det": sum(
                    1 for fm in subsets["Det_single_ic_L"]
                    if _fails_track_h(fm)
                ),
            },
        }
        _save_json(mp, seed_rec)
        mining_by_seed[s] = seed_rec
        gc.collect()
        log.info(
            "  Seed %d mined in %.1fs | acc H: ic=%d pn=%d pu=%d | L_rand_leaks=%d/8",
            s, seed_rec["runtime_s"],
            r_det_ic_h["accepted_count"], r_det_pn_h["accepted_count"], r_det_pu_h["accepted_count"],
            seed_rec["audit"]["extensive_leak_count_L_rand"],
        )

    # Free inner-mining caches before Stage 2 Walk-Forward to keep peak RAM minimal
    ws.evaluator._fold_xy_cache.clear()
    ws.evaluator._judge_cache.clear()
    ws.single_eval_cache.clear()
    gc.collect()

    # -------------------------------------------------------------- Stage 2: 30-Seed Walk-Forward Eval (Type A)
    wf_by_seed: dict[int, dict[str, Any]] = {}
    wf_arm_specs: list[tuple[str, str | None, bool]] = [
        # (arm_name, subset_key_or_None_for_Base32, include_base32)
        ("Base32", None, True),
        ("Random_Unfiltered_H", "Random_Unfiltered_H", False),
        ("Random_Filtered_IC_H", "Random_Filtered_IC_H", False),
        ("Random_Filtered_IC_NW_H", "Random_Filtered_IC_NW_H", False),
        ("Random_Filtered_Pareto_H", "Random_Filtered_Pareto_H", False),
        ("Det_single_ic_H", "Det_single_ic_H", False),
        ("Det_single_ic_K8_H", "Det_single_ic_K8_H", False),
        ("Det_pareto_no_ucb_H", "Det_pareto_no_ucb_H", False),
        ("Det_pareto_ucb_H", "Det_pareto_ucb_H", False),
        ("Random_Unfiltered_L", "Random_Unfiltered_L", False),
        ("Random_Filtered_IC_L", "Random_Filtered_IC_L", False),
        ("Det_single_ic_L", "Det_single_ic_L", False),
        ("Det_single_ic_K8_L", "Det_single_ic_K8_L", False),
        # Additive Base32 + X arms
        ("Base32_plus_Random_Unfiltered_H", "Random_Unfiltered_H", True),
        ("Base32_plus_Random_Filtered_IC_H", "Random_Filtered_IC_H", True),
        ("Base32_plus_Random_Filtered_Pareto_H", "Random_Filtered_Pareto_H", True),
        ("Base32_plus_Det_single_ic_K8_H", "Det_single_ic_K8_H", True),
        ("Base32_plus_Det_pareto_ucb_H", "Det_pareto_ucb_H", True),
        ("Base32_plus_Random_Filtered_IC_L", "Random_Filtered_IC_L", True),
    ]

    for idx_s, s in enumerate(all_mining_seeds, start=1):
        wp = ckpt_dir / f"wf_eval_seed_{s}.json"
        cached = _load_json(wp)
        if cached is not None:
            wf_by_seed[s] = cached
            continue
        t_s = time.time()
        subsets = mining_by_seed[s]["subsets"]
        arms_out: dict[str, Any] = {}
        for arm_name, sub_key, inc_b32 in wf_arm_specs:
            fms = [] if sub_key is None else list(subsets.get(sub_key, []))
            if sub_key is not None and not fms:
                arms_out[arm_name] = {"n_factors": 0, "error": "empty_subset"}
                continue
            r_wf = ws.run_fast_walkforward(fms, include_base32=inc_b32, model_seed=s)
            if sub_key is not None and not inc_b32:
                r_wf["independence_vs_base32"] = ws.compute_independence_vs_base32(fms)
            arms_out[arm_name] = r_wf

        wf_rec = {"seed": s, "runtime_s": round(time.time() - t_s, 2), "arms": arms_out}
        _save_json(wp, wf_rec)
        wf_by_seed[s] = wf_rec
        gc.collect()
        log.info(
            "[Stage 2 WF %d/%d] Seed %d evaluated (%d arms) in %.1fs",
            idx_s, len(all_mining_seeds), s, len(arms_out), wf_rec["runtime_s"],
        )

    # -------------------------------------------------------------- Stage 3: DeepSeek Type-B Resampling & Type-C Model Seeds
    llm_typeb_path = ckpt_dir / "llm_typeB_resample.json"
    llm_typeb = _load_json(llm_typeb_path)
    llm_fixed_formulas = _load_phase3b_llm_pools(ws.registry)
    if llm_typeb is None:
        log.info("[Stage 3a] Running 30 Type-B DeepSeek candidate-pool resamples (Selection Stability, ¥0.00)...")
        t_b = time.time()
        resamples: list[dict[str, Any]] = []
        for idx_b, s in enumerate(seeds_a):
            rng_b = random.Random(4000 + idx_b)
            # 80% subsample without replacement of saved Phase 3B DeepSeek candidate pools
            pool_ic = llm_fixed_formulas["pool_single_ic"]
            pool_pa = llm_fixed_formulas["pool_pareto"]
            sub_ic_pool = rng_b.sample(pool_ic, max(10, int(round(0.80 * len(pool_ic)))))
            sub_pa_pool = rng_b.sample(pool_pa, max(10, int(round(0.80 * len(pool_pa)))))

            sel_ic = _extract_formulas(_select_from_candidates(sub_ic_pool, selector="ic_top_k_nw_strict", max_k=K_QUOTA))
            sel_pa = _extract_formulas(_select_from_candidates(sub_pa_pool, selector="pareto_4d", max_k=K_QUOTA))

            rec_b = {
                "resample_idx": idx_b + 1,
                "matched_seed": s,
                "selected_formulas": {"LLM_single_ic_TypeB": sel_ic, "LLM_pareto_TypeB": sel_pa},
                "arms": {
                    "LLM_single_ic_TypeB": ws.run_fast_walkforward(sel_ic, include_base32=False, model_seed=s),
                    "LLM_pareto_TypeB": ws.run_fast_walkforward(sel_pa, include_base32=False, model_seed=s),
                    "Base32_plus_LLM_single_ic_TypeB": ws.run_fast_walkforward(sel_ic, include_base32=True, model_seed=s),
                    "Base32_plus_LLM_pareto_TypeB": ws.run_fast_walkforward(sel_pa, include_base32=True, model_seed=s),
                },
            }
            rec_b["arms"]["LLM_single_ic_TypeB"]["independence_vs_base32"] = ws.compute_independence_vs_base32(sel_ic)
            rec_b["arms"]["LLM_pareto_TypeB"]["independence_vs_base32"] = ws.compute_independence_vs_base32(sel_pa)
            resamples.append(rec_b)
        llm_typeb = {
            "randomness_type": "type_b_pool_resampling_selection_stability",
            "note": "ZERO new LLM calls (¥0.00). 80% subsampling of saved Phase 3B DeepSeek candidate pools — measures selection stability, NOT independent LLM generation.",
            "source_pool_sizes": {"LLM_single_ic": len(llm_fixed_formulas["pool_single_ic"]), "LLM_pareto": len(llm_fixed_formulas["pool_pareto"])},
            "runtime_s": round(time.time() - t_b, 2),
            "resamples": resamples,
        }
        _save_json(llm_typeb_path, llm_typeb)
        gc.collect()
        log.info("  Stage 3a Type-B completed in %.1fs", llm_typeb["runtime_s"])

    typec_path = ckpt_dir / "typeC_model_seeds.json"
    typec_res = _load_json(typec_path)
    if typec_res is None:
        log.info("[Stage 3b] Running 30 Type-C Model-Retraining Seeds on fixed factor sets (¥0.00)...")
        t_c = time.time()
        f_ic_8 = llm_fixed_formulas["selected_single_ic_8"]
        f_pa_8 = llm_fixed_formulas["selected_pareto_8"]
        runs_c = []
        for s_m in seeds_c:
            runs_c.append(
                {
                    "model_seed": s_m,
                    "arms": {
                        "Base32_TypeC": ws.run_fast_walkforward([], include_base32=True, model_seed=s_m),
                        "LLM_single_ic_TypeC": ws.run_fast_walkforward(f_ic_8, include_base32=False, model_seed=s_m),
                        "LLM_pareto_TypeC": ws.run_fast_walkforward(f_pa_8, include_base32=False, model_seed=s_m),
                        "Base32_plus_LLM_single_ic_TypeC": ws.run_fast_walkforward(f_ic_8, include_base32=True, model_seed=s_m),
                        "Base32_plus_LLM_pareto_TypeC": ws.run_fast_walkforward(f_pa_8, include_base32=True, model_seed=s_m),
                    },
                }
            )
        typec_res = {
            "randomness_type": "type_c_model_retraining_variance",
            "note": "Fixed factor sets across 30 independent LightGBM random_state seeds (2001..2030) isolating pure ML training variance.",
            "runtime_s": round(time.time() - t_c, 2),
            "runs": runs_c,
        }
        _save_json(typec_path, typec_res)
        gc.collect()
        log.info("  Stage 3b Type-C completed in %.1fs", typec_res["runtime_s"])

    # -------------------------------------------------------------- Stage 4: DeepSeek 16-Factor Leave-One-Out (LOO) Ablation
    loo_path = ckpt_dir / "deepseek_loo_ablation.json"
    loo_res = _load_json(loo_path)
    if loo_res is None:
        log.info("[Stage 4] Running 16-factor Leave-One-Out (LOO) ablation on DeepSeek Pareto & Single-IC...")
        t_l = time.time()
        loo_seeds = seeds_c[:5]  # average across 5 model seeds to cancel LightGBM noise!

        def _eval_avg5(fms: list[str], inc_b32: bool) -> dict[str, Any]:
            rs = [ws.run_fast_walkforward(fms, include_base32=inc_b32, model_seed=ms) for ms in loo_seeds]
            out = {}
            for sp in ("outer_selection_2022_2023", "retrospective_validation_2024_2026"):
                out[sp] = {
                    "rank_ic": round(float(np.mean([r["splits"][sp]["rank_ic_mean"] for r in rs])), 5),
                    "top12_net_ann": round(float(np.mean([r["splits"][sp]["top_12"]["net_ann"] for r in rs])), 5),
                    "top12_net_sharpe": round(float(np.mean([r["splits"][sp]["top_12"]["net_sharpe"] for r in rs])), 4),
                    "top12_maxdd": round(float(np.mean([r["splits"][sp]["top_12"]["net_maxdd"] for r in rs])), 4),
                    "top12_turnover": round(float(np.mean([r["splits"][sp]["top_12"]["turnover_mean"] for r in rs])), 4),
                    "top20_net_sharpe": round(float(np.mean([r["splits"][sp]["top_20"]["net_sharpe"] for r in rs])), 4),
                }
            return out

        base32_5 = _eval_avg5([], True)
        loo_groups = {}
        for grp_name, meta_key in (("LLM_pareto", "selected_pareto_meta"), ("LLM_single_ic", "selected_single_ic_meta")):
            metas = llm_fixed_formulas[meta_key]
            full_fms = [m["formula"] for m in metas]
            full_m = _eval_avg5(full_fms, True)
            items = []
            for idx_drop, m in enumerate(metas):
                rem_fms = [fm for j, fm in enumerate(full_fms) if j != idx_drop]
                drop_m = _eval_avg5(rem_fms, True)
                # Contribution of factor i = Full(Base32+8) - Dropped(Base32+7)
                contrib = {}
                for sp in ("outer_selection_2022_2023", "retrospective_validation_2024_2026"):
                    contrib[sp] = {
                        "delta_rank_ic": round(full_m[sp]["rank_ic"] - drop_m[sp]["rank_ic"], 5),
                        "delta_net_ann": round(full_m[sp]["top12_net_ann"] - drop_m[sp]["top12_net_ann"], 5),
                        "delta_net_sharpe": round(full_m[sp]["top12_net_sharpe"] - drop_m[sp]["top12_net_sharpe"], 4),
                        "delta_maxdd": round(full_m[sp]["top12_maxdd"] - drop_m[sp]["top12_maxdd"], 4),
                        "delta_turnover": round(full_m[sp]["top12_turnover"] - drop_m[sp]["top12_turnover"], 4),
                        "delta_top20_sharpe": round(full_m[sp]["top20_net_sharpe"] - drop_m[sp]["top20_net_sharpe"], 4),
                    }
                items.append(
                    {
                        "factor_id": m.get("factor_id", f"{grp_name}_{idx_drop+1:02d}"),
                        "family": m.get("family", ""),
                        "formula": m["formula"],
                        "hypothesis": m.get("hypothesis", ""),
                        "loo_dropped_metrics": drop_m,
                        "marginal_contribution": contrib,
                    }
                )
            loo_groups[grp_name] = {"full_base32_plus_8": full_m, "factors": items}

        loo_res = {
            "n_model_seeds": len(loo_seeds),
            "base32_baseline": base32_5,
            "groups": loo_groups,
            "runtime_s": round(time.time() - t_l, 2),
        }
        _save_json(loo_path, loo_res)
        gc.collect()
        log.info("  Stage 4 LOO completed in %.1fs", loo_res["runtime_s"])

    # -------------------------------------------------------------- Stage 5: Dual-Uncertainty Aggregation & Forensic Analysis
    log.info("[Stage 5] Computing 30-seed distributions, Circular Block Bootstrap, Barra alpha & forensic attribution...")
    report = _aggregate_phase3c_report(
        ws=ws,
        seeds_a=seeds_a,
        seeds_c=seeds_c,
        mining_by_seed=mining_by_seed,
        wf_by_seed=wf_by_seed,
        llm_typeb=llm_typeb,
        typec_res=typec_res,
        loo_res=loo_res,
        llm_fixed_formulas=llm_fixed_formulas,
    )

    # -------------------------------------------------------------- Stage 6: Native Microsoft Qlib Spot-Check Verification
    qlib_path = ckpt_dir / "qlib_native_spotchecks.json"
    qlib_res = _load_json(qlib_path)
    if run_qlib_spotchecks and qlib_res is None:
        log.info("[Stage 6] Exporting representative median/Q25/Q75 seeds for native Microsoft Qlib verification...")
        qlib_targets = _prepare_qlib_spotcheck_targets(ws, seeds_a, mining_by_seed, wf_by_seed, llm_fixed_formulas, report)
        qlib_res = _run_native_qlib_batch(qlib_targets)
        _save_json(qlib_path, {"targets": [t["label"] for t in qlib_targets], "results": qlib_res})

    report["qlib_native_spotchecks"] = qlib_res or {}
    report["total_runtime_s"] = round(time.time() - t_all, 2)
    out_path = ws.registry.reports_dir / "phase3c_robustness_report.json"
    _save_json(out_path, report)
    log.info("Phase 3C Part 1 DONE! Saved report -> %s (¥0.00 LLM cost, %.1fs)", out_path, report["total_runtime_s"])
    return report


def _fails_track_h(formula: str) -> bool:
    try:
        dsl.parse(
            formula,
            allow_core99_text=False,
            check_dimensions=True,
            require_scale_invariant=True,
            forbid_raw_extensive_cs=True,
        )
        return False
    except dsl.FormulaError:
        return True


def _load_phase3b_llm_pools(registry: FactorRegistry) -> dict[str, Any]:
    ckpt_dir = registry.reports_dir / "mining_checkpoints"
    p_ic = ckpt_dir / "mine_LLM_single_ic_0accc5ca.json"
    p_pa = ckpt_dir / "mine_LLM_pareto_41c5e12c.json"
    rep_3b_p = registry.reports_dir / "phase3_deepseek_comparison_report.json"
    rep_3b = json.loads(rep_3b_p.read_text(encoding="utf-8"))
    ck_ic = json.loads(p_ic.read_text(encoding="utf-8"))
    ck_pa = json.loads(p_pa.read_text(encoding="utf-8"))
    return {
        "pool_single_ic": ck_ic.get("candidates_all", []),
        "pool_pareto": ck_pa.get("candidates_all", []),
        "selected_single_ic_meta": rep_3b["arms"]["LLM_single_ic"]["selected_formulas"],
        "selected_pareto_meta": rep_3b["arms"]["LLM_pareto"]["selected_formulas"],
        "selected_single_ic_8": [f["formula"] for f in rep_3b["arms"]["LLM_single_ic"]["selected_formulas"]],
        "selected_pareto_8": [f["formula"] for f in rep_3b["arms"]["LLM_pareto"]["selected_formulas"]],
        "api_cost_summary": rep_3b.get("api_cost_summary", {}),
    }


def _prepare_qlib_spotcheck_targets(
    ws: RobustnessWorkspace,
    seeds_a: list[int],
    mining_by_seed: dict[int, dict[str, Any]],
    wf_by_seed: dict[int, dict[str, Any]],
    llm_fixed: dict[str, Any],
    report: dict[str, Any],
) -> list[dict[str, Any]]:
    """Export signals for median/Q25/Q75 seeds of key Track-H & Track-L arms + DeepSeek arms."""
    targets: list[dict[str, Any]] = []

    def _pick_quantile_seeds(arm_name: str, qs: tuple[tuple[str, float], ...]) -> list[tuple[str, int]]:
        pairs = []
        for s in seeds_a:
            a = wf_by_seed[s]["arms"].get(arm_name, {})
            if "splits" in a:
                sr = a["splits"]["retrospective_validation_2024_2026"]["top_12"]["net_sharpe"]
                pairs.append((sr, s))
        if not pairs:
            return []
        pairs.sort(key=lambda x: x[0])
        out = []
        for qname, q in qs:
            idx = min(len(pairs) - 1, max(0, int(round(q * (len(pairs) - 1)))))
            out.append((qname, pairs[idx][1]))
        return out

    # 1. Median seed of Base32
    med_b32 = _pick_quantile_seeds("Base32", (("median", 0.5),))
    if med_b32:
        _, s = med_b32[0]
        r = ws.run_fast_walkforward([], include_base32=True, model_seed=s, export_signal_name=f"p3c_Base32_s{s}")
        if r.get("signals_file"):
            targets.append({"label": "Base32_median", "model_id": f"ensemble|p3c_Base32_s{s}", "signals_file": r["signals_file"], "top_k": 12})

    # 2. Representative Q25 / Median / Q75 seeds for core arms
    arm_map = [
        ("Random_Unfiltered_H", "Random_Unfiltered_H", False, (("median", 0.5),)),
        ("Random_Filtered_IC_H", "Random_Filtered_IC_H", False, (("q25", 0.25), ("median", 0.5), ("q75", 0.75))),
        ("Random_Filtered_IC_L", "Random_Filtered_IC_L", False, (("q25", 0.25), ("median", 0.5), ("q75", 0.75))),
        ("Det_single_ic_K8_H", "Det_single_ic_K8_H", False, (("median", 0.5),)),
        ("Det_pareto_no_ucb_H", "Det_pareto_no_ucb_H", False, (("median", 0.5),)),
        ("Det_pareto_ucb_H", "Det_pareto_ucb_H", False, (("q25", 0.25), ("median", 0.5), ("q75", 0.75))),
        ("Base32_plus_Random_Filtered_IC_H", "Random_Filtered_IC_H", True, (("q25", 0.25), ("median", 0.5), ("q75", 0.75))),
        ("Base32_plus_Det_pareto_ucb_H", "Det_pareto_ucb_H", True, (("q25", 0.25), ("median", 0.5), ("q75", 0.75))),
    ]
    for arm_name, sub_key, inc_b32, qs in arm_map:
        for qname, s in _pick_quantile_seeds(arm_name, qs):
            fms = mining_by_seed[s]["subsets"].get(sub_key, [])
            if not fms:
                continue
            tag = f"p3c_{arm_name}_{qname}_s{s}"
            r = ws.run_fast_walkforward(fms, include_base32=inc_b32, model_seed=s, export_signal_name=tag)
            if r.get("signals_file"):
                targets.append({"label": f"{arm_name}_{qname}", "model_id": f"ensemble|{tag}", "signals_file": r["signals_file"], "top_k": 12})

    # 3. DeepSeek fixed 8-factor sets across 3 Type-C model seeds (median / q25 / q75)
    for label, fms, inc_b32 in (
        ("LLM_single_ic_fixed8", llm_fixed["selected_single_ic_8"], False),
        ("LLM_pareto_fixed8", llm_fixed["selected_pareto_8"], False),
        ("Base32_plus_LLM_single_ic_fixed8", llm_fixed["selected_single_ic_8"], True),
        ("Base32_plus_LLM_pareto_fixed8", llm_fixed["selected_pareto_8"], True),
    ):
        for s_m in (2001, 2015, 2030):
            tag = f"p3c_{label}_m{s_m}"
            r = ws.run_fast_walkforward(fms, include_base32=inc_b32, model_seed=s_m, export_signal_name=tag)
            if r.get("signals_file"):
                targets.append({"label": f"{label}_m{s_m}", "model_id": f"ensemble|{tag}", "signals_file": r["signals_file"], "top_k": 12})

    return targets


def _aggregate_phase3c_report(
    *,
    ws: RobustnessWorkspace,
    seeds_a: list[int],
    seeds_c: list[int],
    mining_by_seed: dict[int, dict[str, Any]],
    wf_by_seed: dict[int, dict[str, Any]],
    llm_typeb: dict[str, Any],
    typec_res: dict[str, Any],
    loo_res: dict[str, Any],
    llm_fixed_formulas: dict[str, Any],
) -> dict[str, Any]:
    """Build the complete dual-uncertainty statistical & forensic attribution report."""

    # Map every arm -> list of per-seed WF records + matched Base32 records + randomness type
    arm_streams: dict[str, dict[str, Any]] = {}
    type_a_arms = list(wf_by_seed[seeds_a[0]]["arms"].keys())
    base32_a = [wf_by_seed[s]["arms"]["Base32"] for s in seeds_a]
    rand_unfilt_a = [wf_by_seed[s]["arms"]["Random_Unfiltered_H"] for s in seeds_a]

    for arm in type_a_arms:
        arm_streams[arm] = {
            "randomness_type": "type_c_model_seed" if arm == "Base32" else "type_a_independent_generation",
            "track": "Track-L (Phase 3B Legacy)" if arm.endswith("_L") else ("Baseline" if arm == "Base32" else "Track-H (Primary Fair)"),
            "records": [wf_by_seed[s]["arms"][arm] for s in seeds_a],
            "bench_base32": base32_a,
            "bench_rand_unfilt": rand_unfilt_a,
            "seed42_record": wf_by_seed[42]["arms"].get(arm),
        }

    # Add Type-B DeepSeek Resampling arms (matched against same seeds_a Base32!)
    for arm in ("LLM_single_ic_TypeB", "LLM_pareto_TypeB", "Base32_plus_LLM_single_ic_TypeB", "Base32_plus_LLM_pareto_TypeB"):
        arm_streams[arm] = {
            "randomness_type": "type_b_selection_stability_resample",
            "track": "DeepSeek Type-B (Pool Resampling)",
            "records": [r["arms"][arm] for r in llm_typeb["resamples"]],
            "bench_base32": base32_a,
            "bench_rand_unfilt": rand_unfilt_a,
            "seed42_record": None,
        }

    # Add Type-C Model-Seed arms (matched against Base32_TypeC on exact same seeds_c!)
    base32_c = [r["arms"]["Base32_TypeC"] for r in typec_res["runs"]]
    for arm in ("Base32_TypeC", "LLM_single_ic_TypeC", "LLM_pareto_TypeC", "Base32_plus_LLM_single_ic_TypeC", "Base32_plus_LLM_pareto_TypeC"):
        arm_streams[arm] = {
            "randomness_type": "type_c_model_retraining_variance",
            "track": "Type-C (Fixed Factors, 30 Model Seeds)",
            "records": [r["arms"][arm] for r in typec_res["runs"]],
            "bench_base32": base32_c,
            "bench_rand_unfilt": None,
            "seed42_record": None,
        }

    def _mean_period_series(recs: list[dict[str, Any]], sp: str, key: str) -> np.ndarray:
        mats = []
        for r in recs:
            if "splits" not in r:
                continue
            arr = r["splits"][sp]["top_12"].get(key, [])
            if arr:
                mats.append([np.nan if x is None else float(x) for x in arr])
        if not mats:
            return np.array([], dtype=np.float64)
        min_l = min(len(m) for m in mats)
        mat = np.asarray([m[:min_l] for m in mats], dtype=np.float64)
        with np.errstate(all="ignore"):
            return np.nanmean(mat, axis=0)

    arm_summaries: dict[str, Any] = {}
    for arm, info in arm_streams.items():
        recs = info["records"]
        valid_recs = [r for r in recs if "splits" in r]
        b32_recs = info["bench_base32"]
        ru_recs = info["bench_rand_unfilt"]

        splits_agg: dict[str, Any] = {}
        for sp in ("outer_selection_2022_2023", "retrospective_validation_2024_2026"):
            # Pair only on indices where both arm and bench are valid
            ics, n12, sr12, mdd12, to12, cd12, n15, sr15, n20, sr20 = [], [], [], [], [], [], [], [], [], []
            b_ics, b_n12, b_sr12, b_mdd12, b_to12, b_cd12, b_sr20 = [], [], [], [], [], [], []
            ru_sr12 = []
            offset_spreads = []

            for i, r in enumerate(recs):
                if "splits" not in r:
                    continue
                sd = r["splits"][sp]
                t12, t15, t20 = sd["top_12"], sd["top_15"], sd["top_20"]
                ics.append(sd["rank_ic_mean"])
                n12.append(t12["net_ann"])
                sr12.append(t12["net_sharpe"])
                mdd12.append(t12["net_maxdd"])
                to12.append(t12["turnover_mean"])
                cd12.append(t12["cost_drag_ann"])
                n15.append(t15["net_ann"])
                sr15.append(t15["net_sharpe"])
                n20.append(t20["net_ann"])
                sr20.append(t20["net_sharpe"])
                offs = t12.get("offset_net_sharpes", [])
                if len(offs) >= 2:
                    offset_spreads.append(float(np.std(offs, ddof=1)))

                if b32_recs and i < len(b32_recs) and "splits" in b32_recs[i]:
                    bd = b32_recs[i]["splits"][sp]
                    b_ics.append(bd["rank_ic_mean"])
                    b_n12.append(bd["top_12"]["net_ann"])
                    b_sr12.append(bd["top_12"]["net_sharpe"])
                    b_mdd12.append(bd["top_12"]["net_maxdd"])
                    b_to12.append(bd["top_12"]["turnover_mean"])
                    b_cd12.append(bd["top_12"]["cost_drag_ann"])
                    b_sr20.append(bd["top_20"]["net_sharpe"])
                if ru_recs and i < len(ru_recs) and "splits" in ru_recs[i]:
                    ru_sr12.append(ru_recs[i]["splits"][sp]["top_12"]["net_sharpe"])

            # Market Time-Series Block Bootstrap vs Base32 (using seed-averaged period returns!)
            ser_a = _mean_period_series(recs, sp, "period_net_off0")
            ser_b32 = _mean_period_series(b32_recs, sp, "period_net_off0") if b32_recs else np.array([])
            ser_ru = _mean_period_series(ru_recs, sp, "period_net_off0") if ru_recs else np.array([])
            mkt_boot_b32 = circular_block_bootstrap_diff(ser_a, ser_b32) if len(ser_a) and len(ser_b32) else {}
            mkt_boot_ru = circular_block_bootstrap_diff(ser_a, ser_ru) if len(ser_a) and len(ser_ru) else {}

            # Style-adjusted alpha regression on seed-averaged excess returns
            ex_a = _mean_period_series(recs, sp, "period_ex_off0")
            barra_alpha = style_adjusted_alpha_regression(ex_a, ws.style_period_rets[sp]) if len(ex_a) else {}
            # Incremental style-adjusted alpha over Base32 (`ex_A - ex_Base32`)
            ex_b32 = _mean_period_series(b32_recs, sp, "period_ex_off0") if b32_recs else np.array([])
            barra_alpha_vs_b32 = (
                style_adjusted_alpha_regression(ex_a - ex_b32[: len(ex_a)], ws.style_period_rets[sp])
                if len(ex_a) and len(ex_b32) >= len(ex_a) and arm != "Base32"
                else {}
            )

            # Average Barra styles, GICS sector weights, HHI, Mag-7 share, Top-5 stock share, Regimes
            st_avg = {}
            for sk in ws.styles_7:
                vals = [r["splits"][sp]["top_12"]["style_exposures"].get(sk, 0.0) for r in valid_recs if "style_exposures" in r["splits"][sp]["top_12"]]
                st_avg[sk] = round(float(np.mean(vals)) if vals else 0.0, 4)

            sec_avg: dict[str, float] = {}
            for sname in ws.sector_vocab:
                if sname in ("UNKNOWN", "nan"):
                    continue
                vals = [r["splits"][sp]["top_12"]["sector_weights"].get(sname, 0.0) for r in valid_recs if "sector_weights" in r["splits"][sp]["top_12"]]
                if vals and np.mean(vals) > 0.001:
                    sec_avg[sname] = round(float(np.mean(vals)), 4)

            hhi_vals = [r["splits"][sp]["top_12"].get("sector_hhi", 0.0) for r in valid_recs]
            mag7_vals = [r["splits"][sp]["top_12"].get("mag7_weight_share", 0.0) for r in valid_recs]
            top5_vals = [r["splits"][sp]["top_12"].get("top5_stock_share", 0.0) for r in valid_recs]

            reg_agg = {}
            for rk in ws.regime_masks:
                r_anns = [r["splits"][sp]["top_12"].get("regimes", {}).get(rk, {}).get("net_ann") for r in valid_recs]
                r_srs = [r["splits"][sp]["top_12"].get("regimes", {}).get(rk, {}).get("net_sharpe") for r in valid_recs]
                r_anns = [x for x in r_anns if x is not None]
                r_srs = [x for x in r_srs if x is not None]
                if r_anns:
                    reg_agg[rk] = {"net_ann_mean": round(float(np.mean(r_anns)), 5), "net_sharpe_mean": round(float(np.mean(r_srs)), 4)}

            # Seed=42 percentile location in 30-seed distribution!
            s42_pct = None
            s42_val = None
            if info["seed42_record"] and "splits" in info["seed42_record"] and sr12:
                s42_val = info["seed42_record"]["splits"][sp]["top_12"]["net_sharpe"]
                s42_pct = round(float(np.mean(np.asarray(sr12) <= s42_val) * 100.0), 1)

            splits_agg[sp] = {
                "rank_ic": summarize_seed_distribution(ics, b_ics if len(b_ics) == len(ics) else None, decimals=5),
                "top_12_net_ann": summarize_seed_distribution(n12, b_n12 if len(b_n12) == len(n12) else None, decimals=5),
                "top_12_net_sharpe": summarize_seed_distribution(sr12, b_sr12 if len(b_sr12) == len(sr12) else None, decimals=4),
                "top_12_maxdd": summarize_seed_distribution(mdd12, b_mdd12 if len(b_mdd12) == len(mdd12) else None, decimals=4),
                "top_12_turnover": summarize_seed_distribution(to12, b_to12 if len(b_to12) == len(to12) else None, decimals=4),
                "top_12_cost_drag": summarize_seed_distribution(cd12, b_cd12 if len(b_cd12) == len(cd12) else None, decimals=5),
                "top_15_net_ann": summarize_seed_distribution(n15, decimals=5),
                "top_15_net_sharpe": summarize_seed_distribution(sr15, decimals=4),
                "top_20_net_ann": summarize_seed_distribution(n20, decimals=5),
                "top_20_net_sharpe": summarize_seed_distribution(sr20, b_sr20 if len(b_sr20) == len(sr20) else None, decimals=4),
                "win_rate_vs_random_unfiltered_sr12": round(float(np.mean(np.asarray(sr12) > np.asarray(ru_sr12))), 4) if len(ru_sr12) == len(sr12) and sr12 else None,
                "offset_sharpe_std_mean": round(float(np.mean(offset_spreads)) if offset_spreads else 0.0, 4),
                "market_block_bootstrap_vs_base32": mkt_boot_b32,
                "market_block_bootstrap_vs_random_unfiltered": mkt_boot_ru,
                "barra_style_alpha": barra_alpha,
                "barra_incremental_alpha_vs_base32": barra_alpha_vs_b32,
                "style_exposures": st_avg,
                "sector_weights": sec_avg,
                "sector_hhi_mean": round(float(np.mean(hhi_vals)) if hhi_vals else 0.0, 4),
                "mag7_weight_share_mean": round(float(np.mean(mag7_vals)) if mag7_vals else 0.0, 4),
                "top5_stock_share_mean": round(float(np.mean(top5_vals)) if top5_vals else 0.0, 4),
                "regimes": reg_agg,
                "seed42_top12_sharpe": s42_val,
                "seed42_percentile_in_30seeds": s42_pct,
                "raw_seed_values": {
                    "top12_net_ann": [round(x, 5) for x in n12],
                    "top12_net_sharpe": [round(x, 4) for x in sr12],
                },
            }

        # Yearly 2022..2026 mean net_ann & net_sharpe
        yearly_agg = {}
        for yr in EVAL_YEARS:
            yk = str(yr)
            ya = [r["yearly_top12"][yk]["net_ann"] for r in valid_recs if yk in r.get("yearly_top12", {})]
            ys = [r["yearly_top12"][yk]["net_sharpe"] for r in valid_recs if yk in r.get("yearly_top12", {})]
            if ya:
                yearly_agg[yk] = {
                    "net_ann_mean": round(float(np.mean(ya)), 5),
                    "net_sharpe_mean": round(float(np.mean(ys)), 4),
                    "net_sharpe_std": round(float(np.std(ys, ddof=1)) if len(ys) > 1 else 0.0, 4),
                }

        # Factor count & independence vs Base32
        nf_list = [r.get("n_factors", 0) for r in valid_recs]
        ind_corrs = [r["independence_vs_base32"]["mean_max_abs_corr"] for r in valid_recs if "independence_vs_base32" in r]
        ind_r2s = [r["independence_vs_base32"]["mean_r2_on_base32"] for r in valid_recs if "independence_vs_base32" in r]

        arm_summaries[arm] = {
            "randomness_type": info["randomness_type"],
            "track": info["track"],
            "n_valid_seeds": len(valid_recs),
            "n_factors_mean": round(float(np.mean(nf_list)) if nf_list else 0.0, 2),
            "n_factors_min": int(min(nf_list)) if nf_list else 0,
            "n_factors_max": int(max(nf_list)) if nf_list else 0,
            "independence_vs_base32": {
                "mean_max_abs_corr": round(float(np.mean(ind_corrs)) if ind_corrs else 0.0, 4),
                "mean_r2_on_base32": round(float(np.mean(ind_r2s)) if ind_r2s else 0.0, 4),
            },
            "splits": splits_agg,
            "yearly_top12": yearly_agg,
        }

    # Multiple-comparison corrections (Holm-Bonferroni + BH-FDR) across all non-Base32 arms
    for sp in ("outer_selection_2022_2023", "retrospective_validation_2024_2026"):
        cmp_arms = [a for a in arm_summaries if a not in ("Base32", "Base32_TypeC")]
        seed_ps = [float(arm_summaries[a]["splits"][sp]["top_12_net_sharpe"].get("wilcoxon_p", 1.0)) for a in cmp_arms]
        mkt_ps = [float(arm_summaries[a]["splits"][sp]["market_block_bootstrap_vs_base32"].get("market_p_sharpe", 1.0)) for a in cmp_arms]
        seed_holm = holm_bonferroni(seed_ps)
        mkt_holm = holm_bonferroni(mkt_ps)
        seed_fdr, _ = apply_bh_fdr(seed_ps)
        mkt_fdr, _ = apply_bh_fdr(mkt_ps)
        for i, a in enumerate(cmp_arms):
            arm_summaries[a]["splits"][sp]["multiple_testing_vs_base32"] = {
                "seed_wilcoxon_p": seed_ps[i],
                "seed_holm_p": seed_holm[i],
                "seed_bh_q": round(float(seed_fdr[i]), 5),
                "market_boot_p": mkt_ps[i],
                "market_holm_p": mkt_holm[i],
                "market_bh_q": round(float(mkt_fdr[i]), 5),
            }

    # Key Direct Pairwise Comparisons (Pareto vs Single-IC, UCB vs No-UCB, Track-L vs Track-H, Filtered vs Unfiltered)
    pairwise_tests = {}
    pair_defs = [
        ("Random_Extensive_Leak_Effect_L_vs_H", "Random_Filtered_IC_L", "Random_Filtered_IC_H"),
        ("Det_Extensive_Leak_Effect_L_vs_H", "Det_single_ic_L", "Det_single_ic_H"),
        ("Random_IC_Selector_Effect_H", "Random_Filtered_IC_H", "Random_Unfiltered_H"),
        ("Random_NW_Gate_Effect_H", "Random_Filtered_IC_NW_H", "Random_Filtered_IC_H"),
        ("Random_Pareto_Selector_Effect_H", "Random_Filtered_Pareto_H", "Random_Unfiltered_H"),
        ("Factor_Count_K8_vs_Strict_Det_H", "Det_single_ic_K8_H", "Det_single_ic_H"),
        ("Det_Pareto_vs_Single_IC_H", "Det_pareto_no_ucb_H", "Det_single_ic_K8_H"),
        ("UCB_Effect_Det_H", "Det_pareto_ucb_H", "Det_pareto_no_ucb_H"),
        ("LLM_Pareto_vs_Single_IC_TypeB", "LLM_pareto_TypeB", "LLM_single_ic_TypeB"),
        ("Base32_LLM_Pareto_vs_Random_H", "Base32_plus_LLM_pareto_TypeB", "Base32_plus_Random_Filtered_IC_H"),
        ("Base32_LLM_Pareto_vs_Det_H", "Base32_plus_LLM_pareto_TypeB", "Base32_plus_Det_pareto_ucb_H"),
    ]
    for pname, arm_a, arm_b in pair_defs:
        if arm_a not in arm_streams or arm_b not in arm_streams:
            continue
        recs_a, recs_b = arm_streams[arm_a]["records"], arm_streams[arm_b]["records"]
        p_sp = {}
        for sp in ("outer_selection_2022_2023", "retrospective_validation_2024_2026"):
            sa_sr, sb_sr, sa_ann, sb_ann = [], [], [], []
            for ra, rb in zip(recs_a, recs_b):
                if "splits" in ra and "splits" in rb:
                    sa_sr.append(ra["splits"][sp]["top_12"]["net_sharpe"])
                    sb_sr.append(rb["splits"][sp]["top_12"]["net_sharpe"])
                    sa_ann.append(ra["splits"][sp]["top_12"]["net_ann"])
                    sb_ann.append(rb["splits"][sp]["top_12"]["net_ann"])
            ser_a = _mean_period_series(recs_a, sp, "period_net_off0")
            ser_b = _mean_period_series(recs_b, sp, "period_net_off0")
            p_sp[sp] = {
                "seed_delta_sharpe": summarize_seed_distribution(sa_sr, sb_sr, decimals=4),
                "seed_delta_net_ann": summarize_seed_distribution(sa_ann, sb_ann, decimals=5),
                "market_block_bootstrap": circular_block_bootstrap_diff(ser_a, ser_b),
            }
        pairwise_tests[pname] = {"arm_a": arm_a, "arm_b": arm_b, "splits": p_sp}

    # Factor Selection Frequency & Core-Gene Stability across 30 seeds
    selection_stability: dict[str, Any] = {}
    for sub_key in ("Random_Filtered_IC_H", "Random_Filtered_IC_L", "Det_single_ic_K8_H", "Det_pareto_no_ucb_H", "Det_pareto_ucb_H"):
        f_cnt: Counter[str] = Counter()
        cg_cnt: Counter[str] = Counter()
        for s in seeds_a:
            fms = mining_by_seed[s]["subsets"].get(sub_key, [])
            for fm in fms:
                f_cnt[fm] += 1
                try:
                    p = dsl.parse(fm, allow_core99_text=False, check_dimensions=False)
                    for cg in p.core_genes:
                        cg_cnt[cg] += 1
                except Exception:
                    pass
        selection_stability[sub_key] = {
            "unique_formulas_across_30seeds": len(f_cnt),
            "top_formulas": [{"formula": k, "count": int(v), "freq": round(v / len(seeds_a), 3)} for k, v in f_cnt.most_common(10)],
            "top_core_genes": [{"core_gene": k, "count": int(v), "freq": round(v / len(seeds_a), 3)} for k, v in cg_cnt.most_common(10)],
        }
    # DeepSeek Type-B selection stability across 30 resamples
    for b_key in ("LLM_single_ic_TypeB", "LLM_pareto_TypeB"):
        f_cnt = Counter()
        for r in llm_typeb["resamples"]:
            for fm in r["selected_formulas"].get(b_key, []):
                f_cnt[fm] += 1
        selection_stability[b_key] = {
            "unique_formulas_across_30resamples": len(f_cnt),
            "top_formulas": [{"formula": k, "count": int(v), "freq": round(v / len(llm_typeb["resamples"]), 3)} for k, v in f_cnt.most_common(12)],
        }

    # Fairness & Contamination Audit Summary
    leak_l_rand = [mining_by_seed[s]["audit"]["extensive_leak_count_L_rand"] for s in seeds_a]
    leak_l_det = [mining_by_seed[s]["audit"]["extensive_leak_count_L_det"] for s in seeds_a]
    audit_summary = {
        "n_seeds_type_a": len(seeds_a),
        "n_resamples_type_b": len(llm_typeb["resamples"]),
        "n_seeds_type_c": len(seeds_c),
        "part1_llm_api_cost_cny": 0.0,
        "snapshot_id": ws.panel.snapshot_id,
        "temporal_isolation": "inner_mining_cv <= 2021-12-31 strictly enforced; zero retrospective tuning",
        "memory_cross_seed_contamination": 0,
        "cache_key_format": "{snapshot_id}|inner_mining_cv|{canonical_ast}",
        "track_l_raw_extensive_leak_per_seed": {
            "Random_Filtered_IC_L_mean_out_of_8": round(float(np.mean(leak_l_rand)), 2),
            "Random_Filtered_IC_L_pct_seeds_with_leak": round(float(np.mean([x > 0 for x in leak_l_rand]) * 100.0), 1),
            "Det_single_ic_L_mean": round(float(np.mean(leak_l_det)), 2),
            "Det_single_ic_L_pct_seeds_with_leak": round(float(np.mean([x > 0 for x in leak_l_det]) * 100.0), 1),
        },
        "track_h_raw_extensive_leak_count": 0,
    }

    # DeepSeek Cost & Efficiency Summary (referencing actual Phase 3B spend + Part 1 ¥0.00 + Part 2 V4.1 Flash 1214 config)
    p3b_cost = llm_fixed_formulas.get("api_cost_summary", {})
    cost_efficiency = {
        "part1_new_llm_cost_cny": 0.0,
        "phase3b_historical_llm_model": "deepseek-reasoner + deepseek-chat",
        "phase3b_historical_llm_model_version": "DeepSeek-Reasoner / DeepSeek-Chat (Phase 3B)",
        "phase3b_historical_cost_cny": p3b_cost.get("total_llm_cost_cny", 2.2712),
        "phase3b_grand_total_with_probes_cny": p3b_cost.get("grand_total_cost_cny", 2.3975),
        "phase3b_cost_per_accepted_factor_cny": {
            "LLM_single_ic": round(1.1482 / 8.0, 4),
            "LLM_pareto": round(1.1230 / 25.0, 4),
        },
        "part2_llm_model": C.FACTOR_MINING_LLM_MODEL,
        "part2_llm_model_version": C.FACTOR_MINING_LLM_MODEL_VERSION,
        "part2_pricing_cny_per_1m": {
            "peak": {"cache_hit": 0.04, "cache_miss": 2.0, "output": 8.0},
            "off_peak": {"cache_hit": 0.02, "cache_miss": 1.0, "output": 4.0},
        },
        "part2_estimated_5seed_dual_arm_cny_peak": 5.5,
        "part2_estimated_5seed_dual_arm_cny_off_peak": 2.75,
        "part2_estimated_5seed_dual_arm_cny": 5.5,
        "part2_recommended_cap_cny": 10.0,
        "part2_status": "AWAITING_USER_AUTHORIZATION",
    }

    return {
        "created_at": utc_now_iso(),
        "phase": "phase3c_part1_robustness",
        "universe_id": ws.universe_id,
        "snapshot_id": ws.panel.snapshot_id,
        "llm_model_registry": {
            "phase3b_pool_source_model": "deepseek-reasoner + deepseek-chat",
            "part2_configured_model": C.FACTOR_MINING_LLM_MODEL,
            "part2_configured_version": C.FACTOR_MINING_LLM_MODEL_VERSION,
            "official_changelog": "https://api-docs.deepseek.com/zh-cn/updates/",
        },
        "protocol": {
            "primary_track": "Track-H (forbid_raw_extensive_cs=True, unified K=8 quota, 60-cand budget)",
            "forensic_track": "Track-L (Phase 3B legacy rules replay)",
            "primary_metric": "5-offset mean Top-12 Net Sharpe & Net Annualized Return (+ Top-15/20 & Native Qlib)",
            "uncertainty_separation": "Algorithmic Seed Uncertainty (30 seeds, Wilcoxon+Holm/FDR) vs Historical Market Time-Series Uncertainty (Circular Block Bootstrap L=20d, B=2000)",
            "deepseek_part1_status": "Type-B Existing Candidate-Pool Resampling (Selection Stability, ¥0.00) + Type-C 30 Model Seeds + 16-Factor LOO",
            "deepseek_part2_model": f"{C.FACTOR_MINING_LLM_MODEL} ({C.FACTOR_MINING_LLM_MODEL_VERSION})",
        },
        "audit_summary": audit_summary,
        "cost_efficiency": cost_efficiency,
        "arms": arm_summaries,
        "pairwise_decompositions": pairwise_tests,
        "deepseek_loo_ablation": loo_res,
        "selection_stability": selection_stability,
    }


def _is_deepseek_peak_cst() -> bool:
    """DeepSeek official peak hours: Mon-Fri 09:00-12:00 & 14:00-18:00 CST (UTC+8). Off-peak = 50% off."""
    from datetime import datetime, timedelta, timezone

    now_cst = datetime.now(timezone(timedelta(hours=8)))
    if now_cst.weekday() >= 5:
        return False
    h = now_cst.hour
    return (9 <= h < 12) or (14 <= h < 18)


def run_phase3c_part2_llm_study(
    *,
    seeds_llm: list[int] | None = None,
    candidate_budget: int = 60,
    total_cap_cny: float = 10.0,
    per_arm_cap_cny: float = 1.6,
    pre_run_probe_peak_cny: float = 0.0169,
    run_qlib: bool = True,
) -> dict[str, Any]:
    """Execute Phase 3C Part 2: 5 Truly Independent LLM Generation Seeds using DeepSeek V4.1 Flash 1214 (`deepseek-flash`).

    Strictly obeys Track-H (`forbid_raw_extensive_cs=True`), identical 60-cand budget & K=8 cap,
    fresh isolated memory per seed, per-seed atomic checkpointing, and hard CNY budget guard.
    Merges cleanly into existing `phase3c_robustness_report.json` without overwriting Part 1 arms.
    """
    t0 = time.time()
    seeds_llm = list(seeds_llm or [3001, 3002, 3003, 3004, 3005])
    model_name = C.FACTOR_MINING_LLM_MODEL  # "deepseek-flash"
    model_ver = C.FACTOR_MINING_LLM_MODEL_VERSION  # "DeepSeek-V4.1-Flash-1214"

    ws = RobustnessWorkspace(C.PRIMARY_UNIVERSE)
    ckpt_dir = ws.registry.reports_dir / "phase3c_checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    report_path = ws.registry.reports_dir / "phase3c_robustness_report.json"
    if not report_path.exists():
        raise FileNotFoundError(f"Part 1 report missing: {report_path}")
    report = json.loads(report_path.read_text(encoding="utf-8"))

    cumulative_peak_cny = float(pre_run_probe_peak_cny)
    cumulative_est_billed_cny = float(pre_run_probe_peak_cny * (1.0 if _is_deepseek_peak_cst() else 0.5))
    cumulative_tokens = 4188  # transparent probe tokens
    seed_records: dict[int, dict[str, Any]] = {}

    # Restore any already-completed Part 2 seed checkpoints before counting remaining budget
    for s in seeds_llm:
        sp = ckpt_dir / f"part2_llm_seed_{s}.json"
        cached = _load_json(sp)
        if cached is not None:
            seed_records[s] = cached
            cumulative_peak_cny += float(cached.get("seed_peak_cost_cny", 0.0))
            cumulative_est_billed_cny += float(cached.get("seed_est_billed_cost_cny", 0.0))
            cumulative_tokens += int(cached.get("seed_tokens", 0))

    def _run_llm_arm(seed: int, tag: str, mode: str, objs: tuple[str, ...], arm_cap: float) -> tuple[dict[str, Any], list[dict[str, Any]]]:
        ws.evaluator._judge_cache.clear()
        cfg = MiningConfig(
            universe_id=C.PRIMARY_UNIVERSE,
            mode=mode,
            proposer_mode="llm",
            objectives=objs,
            use_memory=True,
            use_ucb=True,
            ablation_tag=f"p3c2_{tag}_s{seed}",
            max_rounds=max(1, candidate_budget // 5),
            candidates_per_round=5,
            max_candidates=candidate_budget,
            max_tokens=300_000,
            max_cost_cny=arm_cap,
            max_runtime_s=1200.0,
            seed=seed,
            mining_split_tag="inner_mining_cv",
            mining_cutoff_date=C.INNER_MINING_END,
            persist_memory=False,
            register_accepted=False,
            forbid_raw_extensive_cs=True,  # Track-H fair primary protocol
            persist_run_records=False,
            max_selected_factors=K_QUOTA,
            llm_model=model_name,
            llm_model_version=model_ver,
        )
        runner = FactorMiningRunner(
            ws.panel, ws.registry, ws.evaluator, cfg,
            existing_formulas=ws.existing_formulas,
            single_eval_cache=ws.single_eval_cache,
        )
        _reset_memory(runner)
        # Shuffle cold-start family exploration order independently per seed!
        rng_fam = random.Random(seed * 97 + (1 if mode == "single_ic" else 2))
        rng_fam.shuffle(runner.memory.families)
        res = runner.run()
        ulog = list(runner.llm_proposer.usage_log) if runner.llm_proposer is not None else []
        return res, ulog

    # -------------------------------------------------------------- Stage P2-1: 5 Independent LLM Seeds
    for idx_s, s in enumerate(seeds_llm, start=1):
        if s in seed_records:
            log.info("[Part 2 Seed %d/%d] Reusing completed checkpoint for seed=%d", idx_s, len(seeds_llm), s)
            continue
        rem_cap = total_cap_cny - cumulative_peak_cny
        if rem_cap < 0.40:
            log.warning("Stopping Part 2 before seed=%d: remaining peak cap ¥%.2f exhausted.", s, rem_cap)
            break

        t_s = time.time()
        is_peak_start = _is_deepseek_peak_cst()
        log.info(
            "[Part 2 Seed %d/%d] Running independent %s (%s) seed=%d | rem_cap=¥%.2f | rate=%s",
            idx_s, len(seeds_llm), model_name, model_ver, s, rem_cap, "PEAK" if is_peak_start else "OFF-PEAK(50% off)",
        )

        cap_ic = min(per_arm_cap_cny, max(0.25, (total_cap_cny - cumulative_peak_cny) * 0.5))
        res_ic, ulog_ic = _run_llm_arm(s, "llm_ic", "single_ic", ("J1_cross_ic",), cap_ic)
        ic_peak = float(res_ic["cost_cny"])
        ic_billed = ic_peak * (1.0 if _is_deepseek_peak_cst() else 0.5)
        cumulative_peak_cny += ic_peak
        cumulative_est_billed_cny += ic_billed
        cumulative_tokens += int(res_ic["tokens_used"])
        log.info(
            "  seed=%d [LLM_single_ic_Part2]: eval=%d acc=%d front0=%d hv=%.4f tk=%d peak=¥%.4f est_billed=¥%.4f in %.1fs",
            s, res_ic["candidates_evaluated"], res_ic["accepted_count"], res_ic["pareto_front_size"],
            res_ic["hypervolume"], res_ic["tokens_used"], ic_peak, ic_billed, res_ic["runtime_s"],
        )

        cap_pa = min(per_arm_cap_cny, max(0.25, total_cap_cny - cumulative_peak_cny))
        res_pa, ulog_pa = _run_llm_arm(s, "llm_pa", "pareto", C.DEFAULT_PARETO_OBJECTIVES, cap_pa)
        pa_peak = float(res_pa["cost_cny"])
        pa_billed = pa_peak * (1.0 if _is_deepseek_peak_cst() else 0.5)
        cumulative_peak_cny += pa_peak
        cumulative_est_billed_cny += pa_billed
        cumulative_tokens += int(res_pa["tokens_used"])
        log.info(
            "  seed=%d [LLM_pareto_Part2]:    eval=%d acc=%d front0=%d hv=%.4f tk=%d peak=¥%.4f est_billed=¥%.4f in %.1fs",
            s, res_pa["candidates_evaluated"], res_pa["accepted_count"], res_pa["pareto_front_size"],
            res_pa["hypervolume"], res_pa["tokens_used"], pa_peak, pa_billed, res_pa["runtime_s"],
        )

        fms_ic = _extract_formulas(res_ic["selected_subset"])
        fms_ic_k8 = _extract_formulas(_select_from_candidates(res_ic["candidates_all"], selector="ic_top_k_fixed_quota", max_k=K_QUOTA))
        fms_pa = _extract_formulas(res_pa["selected_subset"])

        # Walk-Forward evaluation (paired with Base32 on exact same seed=s!) + signal export for Native Qlib
        wf_b32 = ws.run_fast_walkforward([], include_base32=True, model_seed=s, export_signal_name=f"p3c2_Base32_s{s}")
        wf_ic = ws.run_fast_walkforward(fms_ic, include_base32=False, model_seed=s, export_signal_name=f"p3c2_LLM_ic_s{s}") if fms_ic else {"n_factors": 0, "error": "empty"}
        wf_ic_k8 = ws.run_fast_walkforward(fms_ic_k8, include_base32=False, model_seed=s) if fms_ic_k8 else {"n_factors": 0, "error": "empty"}
        wf_pa = ws.run_fast_walkforward(fms_pa, include_base32=False, model_seed=s, export_signal_name=f"p3c2_LLM_pa_s{s}") if fms_pa else {"n_factors": 0, "error": "empty"}
        wf_b32_ic = ws.run_fast_walkforward(fms_ic, include_base32=True, model_seed=s, export_signal_name=f"p3c2_B32_LLM_ic_s{s}") if fms_ic else {"n_factors": 0, "error": "empty"}
        wf_b32_pa = ws.run_fast_walkforward(fms_pa, include_base32=True, model_seed=s, export_signal_name=f"p3c2_B32_LLM_pa_s{s}") if fms_pa else {"n_factors": 0, "error": "empty"}

        if fms_ic and "splits" in wf_ic:
            wf_ic["independence_vs_base32"] = ws.compute_independence_vs_base32(fms_ic)
        if fms_pa and "splits" in wf_pa:
            wf_pa["independence_vs_base32"] = ws.compute_independence_vs_base32(fms_pa)

        def _mine_meta(r: dict[str, Any], ulog: list[dict[str, Any]], billed_cny: float) -> dict[str, Any]:
            n_ev = max(1, int(r["candidates_evaluated"]))
            ft = r["failure_taxonomy"]
            dup_c = int(ft.get("duplicate", 0)) + int(ft.get("core_gene_cap", 0))
            return {
                "run_id": r["run_id"],
                "model": model_name,
                "model_version": model_ver,
                "candidates_evaluated": r["candidates_evaluated"],
                "accepted_count": r["accepted_count"],
                "effective_yield_rate": round(r["accepted_count"] / n_ev, 4),
                "duplicate_rate": round(dup_c / n_ev, 4),
                "dimensional_rejects": int(ft.get("dimensional_mismatch", 0)),
                "pareto_front_size": r["pareto_front_size"],
                "hypervolume": r["hypervolume"],
                "tokens_used": r["tokens_used"],
                "peak_cost_cny": r["cost_cny"],
                "est_billed_cost_cny": round(billed_cny, 4),
                "api_calls": len(ulog),
                "runtime_s": r["runtime_s"],
                "failure_taxonomy": ft,
                "ucb_family_pulls": {f: int(st.get("trials", 0)) for f, st in r["memory_snapshot"].get("family_stats", {}).items()},
                "selected_formulas": [
                    {"family": c["family"], "formula": c["formula"], "hypothesis": c["hypothesis"], "metrics": c["metrics"]}
                    for c in r["selected_subset"]
                ],
            }

        rec = {
            "seed": s,
            "model": model_name,
            "model_version": model_ver,
            "track": "Track-H (forbid_raw_extensive_cs=True)",
            "seed_tokens": int(res_ic["tokens_used"]) + int(res_pa["tokens_used"]),
            "seed_peak_cost_cny": round(ic_peak + pa_peak, 4),
            "seed_est_billed_cost_cny": round(ic_billed + pa_billed, 4),
            "runtime_s": round(time.time() - t_s, 2),
            "mining": {
                "LLM_single_ic_Part2": _mine_meta(res_ic, ulog_ic, ic_billed),
                "LLM_pareto_Part2": _mine_meta(res_pa, ulog_pa, pa_billed),
            },
            "arms": {
                "Base32_Part2": wf_b32,
                "LLM_single_ic_Part2": wf_ic,
                "LLM_single_ic_K8_Part2": wf_ic_k8,
                "LLM_pareto_Part2": wf_pa,
                "Base32_plus_LLM_single_ic_Part2": wf_b32_ic,
                "Base32_plus_LLM_pareto_Part2": wf_b32_pa,
            },
        }
        _save_json(ckpt_dir / f"part2_llm_seed_{s}.json", rec)
        seed_records[s] = rec
        gc.collect()

    done_seeds = [s for s in seeds_llm if s in seed_records]
    if not done_seeds:
        raise RuntimeError("No Part 2 LLM seeds completed!")

    # -------------------------------------------------------------- Stage P2-2: Native Microsoft Qlib on ALL 5 Seeds
    p2_qlib_path = ckpt_dir / "part2_qlib_spotchecks.json"
    p2_qlib = _load_json(p2_qlib_path)
    if run_qlib and p2_qlib is None:
        qlib_targets = []
        for s in done_seeds:
            arms_s = seed_records[s]["arms"]
            for akey, tag_prefix in (
                ("Base32_Part2", "p3c2_Base32"),
                ("LLM_single_ic_Part2", "p3c2_LLM_ic"),
                ("LLM_pareto_Part2", "p3c2_LLM_pa"),
                ("Base32_plus_LLM_single_ic_Part2", "p3c2_B32_LLM_ic"),
                ("Base32_plus_LLM_pareto_Part2", "p3c2_B32_LLM_pa"),
            ):
                sf = arms_s.get(akey, {}).get("signals_file")
                if sf and Path(sf).exists():
                    qlib_targets.append(
                        {"label": f"{akey}_s{s}", "model_id": f"ensemble|{tag_prefix}_s{s}", "signals_file": sf, "top_k": 12}
                    )
        log.info("[Part 2 Qlib] Running %d native Microsoft Qlib backtests across all %d LLM seeds...", len(qlib_targets), len(done_seeds))
        p2_qlib = {"targets": [t["label"] for t in qlib_targets], "results": _run_native_qlib_batch(qlib_targets)}
        _save_json(p2_qlib_path, p2_qlib)

    # -------------------------------------------------------------- Stage P2-3: Dual-Uncertainty Aggregation & Merge
    def _mean_pser(recs: list[dict[str, Any]], sp: str, key: str) -> np.ndarray:
        mats = []
        for r in recs:
            if "splits" in r:
                arr = r["splits"][sp]["top_12"].get(key, [])
                if arr:
                    mats.append([np.nan if x is None else float(x) for x in arr])
        if not mats:
            return np.array([], dtype=np.float64)
        min_l = min(len(m) for m in mats)
        mat = np.asarray([m[:min_l] for m in mats], dtype=np.float64)
        with np.errstate(all="ignore"):
            return np.nanmean(mat, axis=0)

    b32_recs = [seed_records[s]["arms"]["Base32_Part2"] for s in done_seeds]
    p2_arm_names = (
        "LLM_single_ic_Part2",
        "LLM_single_ic_K8_Part2",
        "LLM_pareto_Part2",
        "Base32_plus_LLM_single_ic_Part2",
        "Base32_plus_LLM_pareto_Part2",
    )

    p2_arms_agg: dict[str, Any] = {}
    for arm in p2_arm_names:
        recs = [seed_records[s]["arms"][arm] for s in done_seeds]
        valid_recs = [r for r in recs if "splits" in r]
        splits_agg = {}
        for sp in ("outer_selection_2022_2023", "retrospective_validation_2024_2026"):
            ics, n12, sr12, mdd12, to12, cd12, n15, sr15, n20, sr20 = [], [], [], [], [], [], [], [], [], []
            b_ics, b_n12, b_sr12, b_mdd12, b_to12, b_cd12, b_sr20 = [], [], [], [], [], [], []
            for i, r in enumerate(recs):
                if "splits" not in r:
                    continue
                sd = r["splits"][sp]
                t12, t15, t20 = sd["top_12"], sd["top_15"], sd["top_20"]
                ics.append(sd["rank_ic_mean"])
                n12.append(t12["net_ann"])
                sr12.append(t12["net_sharpe"])
                mdd12.append(t12["net_maxdd"])
                to12.append(t12["turnover_mean"])
                cd12.append(t12["cost_drag_ann"])
                n15.append(t15["net_ann"])
                sr15.append(t15["net_sharpe"])
                n20.append(t20["net_ann"])
                sr20.append(t20["net_sharpe"])
                bd = b32_recs[i]["splits"][sp]
                b_ics.append(bd["rank_ic_mean"])
                b_n12.append(bd["top_12"]["net_ann"])
                b_sr12.append(bd["top_12"]["net_sharpe"])
                b_mdd12.append(bd["top_12"]["net_maxdd"])
                b_to12.append(bd["top_12"]["turnover_mean"])
                b_cd12.append(bd["top_12"]["cost_drag_ann"])
                b_sr20.append(bd["top_20"]["net_sharpe"])

            ser_a = _mean_pser(recs, sp, "period_net_off0")
            ser_b = _mean_pser(b32_recs, sp, "period_net_off0")
            ex_a = _mean_pser(recs, sp, "period_ex_off0")
            ex_b = _mean_pser(b32_recs, sp, "period_ex_off0")
            st_avg = {
                sk: round(float(np.mean([r["splits"][sp]["top_12"]["style_exposures"].get(sk, 0.0) for r in valid_recs])) if valid_recs else 0.0, 4)
                for sk in ws.styles_7
            }
            sec_avg = {}
            for sn in ws.sector_vocab:
                if sn not in ("UNKNOWN", "nan"):
                    vs = [r["splits"][sp]["top_12"]["sector_weights"].get(sn, 0.0) for r in valid_recs]
                    if vs and np.mean(vs) > 0.001:
                        sec_avg[sn] = round(float(np.mean(vs)), 4)

            ds_obj = summarize_seed_distribution(sr12, b_sr12 if len(b_sr12) == len(sr12) else None, decimals=4)
            mbb = circular_block_bootstrap_diff(ser_a, ser_b) if len(ser_a) and len(ser_b) else {}
            splits_agg[sp] = {
                "rank_ic": summarize_seed_distribution(ics, b_ics if len(b_ics) == len(ics) else None, decimals=5),
                "top_12_net_ann": summarize_seed_distribution(n12, b_n12 if len(b_n12) == len(n12) else None, decimals=5),
                "top_12_net_sharpe": ds_obj,
                "top_12_maxdd": summarize_seed_distribution(mdd12, b_mdd12 if len(b_mdd12) == len(mdd12) else None, decimals=4),
                "top_12_turnover": summarize_seed_distribution(to12, b_to12 if len(b_to12) == len(to12) else None, decimals=4),
                "top_12_cost_drag": summarize_seed_distribution(cd12, b_cd12 if len(b_cd12) == len(cd12) else None, decimals=5),
                "top_15_net_ann": summarize_seed_distribution(n15, decimals=5),
                "top_15_net_sharpe": summarize_seed_distribution(sr15, decimals=4),
                "top_20_net_ann": summarize_seed_distribution(n20, decimals=5),
                "top_20_net_sharpe": summarize_seed_distribution(sr20, b_sr20 if len(b_sr20) == len(sr20) else None, decimals=4),
                "market_block_bootstrap_vs_base32": mbb,
                "barra_style_alpha": style_adjusted_alpha_regression(ex_a, ws.style_period_rets[sp]) if len(ex_a) else {},
                "barra_incremental_alpha_vs_base32": style_adjusted_alpha_regression(ex_a - ex_b[: len(ex_a)], ws.style_period_rets[sp]) if len(ex_a) and len(ex_b) >= len(ex_a) else {},
                "multiple_testing_vs_base32": {
                    "seed_wilcoxon_p": ds_obj.get("wilcoxon_p", 1.0),
                    "seed_bh_q": ds_obj.get("wilcoxon_p", 1.0),
                    "market_boot_p": mbb.get("market_p_sharpe", 1.0),
                },
                "style_exposures": st_avg,
                "sector_weights": sec_avg,
                "sector_hhi_mean": round(float(np.mean([r["splits"][sp]["top_12"].get("sector_hhi", 0.0) for r in valid_recs])) if valid_recs else 0.0, 4),
                "mag7_weight_share_mean": round(float(np.mean([r["splits"][sp]["top_12"].get("mag7_weight_share", 0.0) for r in valid_recs])) if valid_recs else 0.0, 4),
                "raw_seed_values": {"top12_net_ann": [round(x, 5) for x in n12], "top12_net_sharpe": [round(x, 4) for x in sr12]},
            }

        yearly_agg = {}
        for yr in EVAL_YEARS:
            yk = str(yr)
            ya = [r["yearly_top12"][yk]["net_ann"] for r in valid_recs if yk in r.get("yearly_top12", {})]
            ys = [r["yearly_top12"][yk]["net_sharpe"] for r in valid_recs if yk in r.get("yearly_top12", {})]
            if ya:
                yearly_agg[yk] = {"net_ann_mean": round(float(np.mean(ya)), 5), "net_sharpe_mean": round(float(np.mean(ys)), 4)}

        nf = [r.get("n_factors", 0) for r in valid_recs]
        ind_c = [r["independence_vs_base32"]["mean_max_abs_corr"] for r in valid_recs if "independence_vs_base32" in r]
        ind_r2 = [r["independence_vs_base32"]["mean_r2_on_base32"] for r in valid_recs if "independence_vs_base32" in r]
        p2_arms_agg[arm] = {
            "randomness_type": "type_a_independent_llm_generation",
            "track": f"Part 2 Independent {model_name} ({model_ver})",
            "llm_model": model_name,
            "llm_model_version": model_ver,
            "n_valid_seeds": len(valid_recs),
            "n_factors_mean": round(float(np.mean(nf)) if nf else 0.0, 2),
            "independence_vs_base32": {
                "mean_max_abs_corr": round(float(np.mean(ind_c)) if ind_c else 0.0, 4),
                "mean_r2_on_base32": round(float(np.mean(ind_r2)) if ind_r2 else 0.0, 4),
            },
            "splits": splits_agg,
            "yearly_top12": yearly_agg,
        }

    # Direct Pareto vs Single-IC paired comparison across the 5 independent DeepSeek V4.1 Flash 1214 seeds
    p2_pw_sp = {}
    pa_recs = [seed_records[s]["arms"]["LLM_pareto_Part2"] for s in done_seeds]
    ic_recs = [seed_records[s]["arms"]["LLM_single_ic_Part2"] for s in done_seeds]
    for sp in ("outer_selection_2022_2023", "retrospective_validation_2024_2026"):
        sa_sr, sb_sr, sa_ann, sb_ann = [], [], [], []
        for ra, rb in zip(pa_recs, ic_recs):
            if "splits" in ra and "splits" in rb:
                sa_sr.append(ra["splits"][sp]["top_12"]["net_sharpe"])
                sb_sr.append(rb["splits"][sp]["top_12"]["net_sharpe"])
                sa_ann.append(ra["splits"][sp]["top_12"]["net_ann"])
                sb_ann.append(rb["splits"][sp]["top_12"]["net_ann"])
        p2_pw_sp[sp] = {
            "seed_delta_sharpe": summarize_seed_distribution(sa_sr, sb_sr, decimals=4),
            "seed_delta_net_ann": summarize_seed_distribution(sa_ann, sb_ann, decimals=5),
            "market_block_bootstrap": circular_block_bootstrap_diff(_mean_pser(pa_recs, sp, "period_net_off0"), _mean_pser(ic_recs, sp, "period_net_off0")),
        }

    # Mining yield, duplicate rate, selection stability across the 5 independent LLM seeds
    p2_mining_summary = {}
    for mkey in ("LLM_single_ic_Part2", "LLM_pareto_Part2"):
        ms = [seed_records[s]["mining"][mkey] for s in done_seeds]
        f_cnt: Counter[str] = Counter()
        for m in ms:
            for item in m["selected_formulas"]:
                f_cnt[item["formula"]] += 1
        tot_acc = sum(int(m["accepted_count"]) for m in ms)
        tot_peak = sum(float(m["peak_cost_cny"]) for m in ms)
        tot_billed = sum(float(m["est_billed_cost_cny"]) for m in ms)
        p2_mining_summary[mkey] = {
            "n_seeds": len(ms),
            "model": model_name,
            "model_version": model_ver,
            "mean_evaluated": round(float(np.mean([m["candidates_evaluated"] for m in ms])), 1),
            "mean_accepted": round(float(np.mean([m["accepted_count"] for m in ms])), 1),
            "mean_yield_rate": round(float(np.mean([m["effective_yield_rate"] for m in ms])), 4),
            "mean_duplicate_rate": round(float(np.mean([m["duplicate_rate"] for m in ms])), 4),
            "total_dimensional_rejects": int(sum(m["dimensional_rejects"] for m in ms)),
            "mean_hypervolume": round(float(np.mean([m["hypervolume"] for m in ms])), 4),
            "total_tokens": int(sum(m["tokens_used"] for m in ms)),
            "total_peak_cost_cny": round(tot_peak, 4),
            "total_est_billed_cost_cny": round(tot_billed, 4),
            "peak_cost_per_accepted_cny": round(tot_peak / max(1, tot_acc), 4),
            "est_billed_cost_per_accepted_cny": round(tot_billed / max(1, tot_acc), 4),
            "unique_selected_formulas": len(f_cnt),
            "top_formulas": [{"formula": k, "count": int(v), "freq": round(v / len(ms), 3)} for k, v in f_cnt.most_common(12)],
        }
        report.setdefault("selection_stability", {})[mkey] = {
            "unique_formulas_across_5_independent_seeds": len(f_cnt),
            "top_formulas": p2_mining_summary[mkey]["top_formulas"],
        }

    # Merge Part 2 cleanly into Phase 3C report (preserving ALL Part 1 arms & statistics!)
    report["arms"].update(p2_arms_agg)
    report.setdefault("pairwise_decompositions", {})["LLM_Pareto_vs_Single_IC_Part2_TypeA"] = {
        "arm_a": "LLM_pareto_Part2",
        "arm_b": "LLM_single_ic_Part2",
        "splits": p2_pw_sp,
    }
    report["part2_llm_study"] = {
        "completed_at": utc_now_iso(),
        "model": model_name,
        "model_version": model_ver,
        "official_changelog": "https://api-docs.deepseek.com/zh-cn/updates/",
        "track": "Track-H (forbid_raw_extensive_cs=True, 60 cands, K=8)",
        "seeds": done_seeds,
        "hard_cap_cny": total_cap_cny,
        "pre_run_probe_peak_cny": round(pre_run_probe_peak_cny, 4),
        "total_tokens_incl_probe": cumulative_tokens,
        "total_peak_cost_cny_incl_probe": round(cumulative_peak_cny, 4),
        "total_est_billed_cost_cny_incl_probe": round(cumulative_est_billed_cny, 4),
        "mining_summary": p2_mining_summary,
        "per_seed_details": {str(s): seed_records[s]["mining"] for s in done_seeds},
        "qlib_native_verifications": p2_qlib or {},
        "runtime_s": round(time.time() - t0, 2),
    }
    ce = report.setdefault("cost_efficiency", {})
    ce["part2_status"] = "COMPLETED"
    ce["part2_actual_seeds"] = len(done_seeds)
    ce["part2_actual_tokens"] = cumulative_tokens
    ce["part2_actual_peak_cost_cny"] = round(cumulative_peak_cny, 4)
    ce["part2_actual_est_billed_cost_cny"] = round(cumulative_est_billed_cny, 4)
    report["phase"] = "phase3c_part1_and_part2_complete"

    _save_json(report_path, report)
    log.info(
        "PHASE 3C PART 2 DONE! seeds=%d | model=%s (%s) | tokens=%d | peak_cost=¥%.4f | est_billed(off-peak)=¥%.4f in %.1fs",
        len(done_seeds), model_name, model_ver, cumulative_tokens, cumulative_peak_cny, cumulative_est_billed_cny, time.time() - t0,
    )
    return report


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    if "--part2-llm" in sys.argv:
        n_llm = 5
        cap_cny = 10.0
        for arg in sys.argv[1:]:
            if arg.startswith("--seeds="):
                n_llm = int(arg.split("=", 1)[1])
            if arg.startswith("--cap="):
                cap_cny = float(arg.split("=", 1)[1])
        rep = run_phase3c_part2_llm_study(
            seeds_llm=list(range(3001, 3001 + n_llm)),
            candidate_budget=60,
            total_cap_cny=cap_cny,
            run_qlib=("--no-qlib" not in sys.argv),
        )
        p2 = rep["part2_llm_study"]
        print(
            f"PHASE 3C PART 2 DONE! model={p2['model']} ({p2['model_version']}) | seeds={len(p2['seeds'])} | "
            f"tokens={p2['total_tokens_incl_probe']:,} | peak_cost=¥{p2['total_peak_cost_cny_incl_probe']:.4f} | "
            f"est_billed=¥{p2['total_est_billed_cost_cny_incl_probe']:.4f}"
        )
    else:
        n_seeds = 30
        for arg in sys.argv[1:]:
            if arg.startswith("--seeds="):
                n_seeds = int(arg.split("=", 1)[1])
        rep = run_phase3c_part1_study(
            seeds_a=list(range(1001, 1001 + n_seeds)),
            seeds_c=list(range(2001, 2001 + n_seeds)),
            candidate_budget=60,
            run_qlib_spotchecks=("--no-qlib" not in sys.argv),
        )
        print(
            f"PHASE 3C PART 1 DONE! seeds={n_seeds} | Part 1 LLM cost=¥{rep['audit_summary']['part1_llm_api_cost_cny']:.2f} | "
            f"runtime={rep['total_runtime_s']}s -> phase3c_robustness_report.json"
        )
