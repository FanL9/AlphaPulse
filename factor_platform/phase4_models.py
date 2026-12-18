"""Phase 4 Step 2: Unified Walk-Forward Model Training (Ridge, LGBM Reg, LGBM Ranker, Ensemble).

Strict Research Integrity & Zero-Lookahead Protocol:
  1. Universe: Dynamic PIT S&P 500 (`sp500_pit`) from Phase 2 Lakehouse (including newly synced closed bars).
  2. Feature Sets (Zero Seed Cherry-Picking):
       - `base32`: Canonical 32 factors (`FACTOR_SET_ENHANCED_32`), trained across 5 pre-registered seeds (3001..3005)
         and equal-weight cross-sectionally averaged.
       - `base32_deepseek_pareto`: Reuses ALL 5 frozen Phase 3C Part 2 DeepSeek V4.1 Flash 1214 Pareto candidate
         groups (seeds 3001..3005, 8 factors per seed -> 39/40 unique formulas; ZERO selection of best seed by
         retrospective returns), each trained with 32 + 8 = 40 features and equal-weight cross-sectionally averaged.
  3. Models (Round 1):
       - `ridge`: L2 Ridge regression
       - `lgbm_reg`: LightGBM regression (L2 / Huber)
       - `lgbm_ranker`: LightGBM LambdaRank / RankXENDCG with daily cross-sectional 10-decile relevance grades
       - `ensemble`: Existing equal-weight standardized Ridge + LGBM_Reg ensemble
  4. Hyperparameter Tuning: Strictly on Development period (`2022-01-03 .. 2023-12-29`, Base32 only).
     ZERO tuning or peeking on `2024-01-02 .. 2026-12-14` retrospective validation or `> 2026-12-14` forward dates.
  5. Exports Qlib-compatible OOS signal Parquets (`2022-01-03 .. latest_closed_date`) for all 8 arms plus a
     cryptographically hashed manifest recording every factor, formula, hyperparameter, and freeze timestamp.

Usage (run inside `.venv`):
  D:\\DataMining\\.venv\\Scripts\\python.exe -m factor_platform.phase4_models
"""
from __future__ import annotations

import gc
import hashlib
import json
import logging
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge

from factor_platform import config as C
from factor_platform import dsl
from factor_platform.builtin_factors import FACTOR_SET_ENHANCED_32, _compute_non_dsl_builtins, load_or_compute_factor
from pit_data.catalog import LakehouseCatalog
from factor_platform.evaluator import _simulate_topk_period_returns, row_spearman
from factor_platform.pit_panel import PITWidePanel, build_pit_panel
from factor_platform.qlib_bridge import _extract_panel_rows, _predict_days
from factor_platform.registry import FactorRegistry, _atomic_write_parquet

log = logging.getLogger("factor_platform.phase4_models")

ROOT = C.ROOT
CKPT_P3C_DIR = ROOT / "data" / "lake" / "features" / "factor_platform" / "reports" / "phase3c_checkpoints"
MANIFEST_PATH = ROOT / "data" / "qlib" / "benchmarks" / "phase4_model_training_manifest.json"
SEEDS: tuple[int, ...] = (3001, 3002, 3003, 3004, 3005)
UNIVERSE_ID = "sp500_pit"
HORIZON = 5
PURGE_DAYS = 5
EVAL_YEARS: tuple[int, ...] = (2022, 2023, 2024, 2025, 2026)

# Pre-registered Dev-only (2022-2023) hyperparameter grids
RIDGE_GRID: list[dict[str, Any]] = [
    {"id": "ridge_a2500", "alpha_base": 2500.0},
    {"id": "ridge_a5000", "alpha_base": 5000.0},
    {"id": "ridge_a10000", "alpha_base": 10000.0},
]

LGBM_REG_GRID: list[dict[str, Any]] = [
    {
        "id": "lgbm_reg_l2_shallow",
        "objective": "regression",
        "n_estimators": 120,
        "learning_rate": 0.04,
        "num_leaves": 15,
        "min_child_samples": 400,
        "subsample": 0.8,
        "subsample_freq": 1,
        "reg_lambda": 10.0,
    },
    {
        "id": "lgbm_reg_l2_regularized",
        "objective": "regression",
        "n_estimators": 160,
        "learning_rate": 0.03,
        "num_leaves": 23,
        "min_child_samples": 500,
        "subsample": 0.8,
        "subsample_freq": 1,
        "reg_lambda": 25.0,
    },
    {
        "id": "lgbm_reg_huber_shallow",
        "objective": "huber",
        "n_estimators": 120,
        "learning_rate": 0.04,
        "num_leaves": 15,
        "min_child_samples": 400,
        "subsample": 0.8,
        "subsample_freq": 1,
        "reg_lambda": 15.0,
    },
]

LGBM_RANKER_GRID: list[dict[str, Any]] = [
    {
        "id": "lgbm_rank_lambda_ndcg12",
        "objective": "lambdarank",
        "n_bins": 10,
        "ndcg_eval_at": [12],
        "n_estimators": 120,
        "learning_rate": 0.04,
        "num_leaves": 15,
        "min_child_samples": 400,
        "subsample": 0.8,
        "subsample_freq": 1,
        "reg_lambda": 15.0,
    },
    {
        "id": "lgbm_rank_lambda_conservative",
        "objective": "lambdarank",
        "n_bins": 10,
        "ndcg_eval_at": [12],
        "n_estimators": 100,
        "learning_rate": 0.03,
        "num_leaves": 11,
        "min_child_samples": 500,
        "subsample": 0.8,
        "subsample_freq": 1,
        "reg_lambda": 25.0,
    },
    {
        "id": "lgbm_rank_xendcg_ndcg12",
        "objective": "rank_xendcg",
        "n_bins": 10,
        "ndcg_eval_at": [12],
        "n_estimators": 120,
        "learning_rate": 0.04,
        "num_leaves": 15,
        "min_child_samples": 400,
        "subsample": 0.8,
        "subsample_freq": 1,
        "reg_lambda": 15.0,
    },
]


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _sha256_json(obj: Any) -> str:
    raw = json.dumps(obj, sort_keys=True, ensure_ascii=False).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def _cs_z_np(arr: np.ndarray) -> np.ndarray:
    """Cross-sectional z-score per trading day (row-wise) ignoring NaNs."""
    out = np.full_like(arr, np.nan, dtype=np.float64)
    for t in range(arr.shape[0]):
        row = arr[t]
        ok = np.isfinite(row)
        if ok.sum() < 5:
            continue
        vals = row[ok]
        mu = float(np.mean(vals))
        sd = float(np.std(vals))
        if sd > 1e-12:
            out[t, ok] = (vals - mu) / sd
    return out


def extract_ranker_panel_rows(
    panel: PITWidePanel,
    z_mats: dict[str, np.ndarray],
    fids: list[str],
    day_indices: np.ndarray,
    ret_arr: np.ndarray,
    subsample_step: int = 5,
    n_bins: int = 10,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Extract strictly PIT daily grouped `(X, y_int_relevance, group_sizes)` for LightGBM Ranker.

    For each non-overlapping training day `t`, converts cross-sectional 5d forward returns
    into integer decile grades `0 .. (n_bins - 1)` where `n_bins - 1` is the top decile.
    """
    days = day_indices[::subsample_step]
    am = panel.active_mask.to_numpy(dtype=bool)
    xs: list[np.ndarray] = []
    ys: list[np.ndarray] = []
    groups: list[int] = []
    for t in days:
        r = ret_arr[t]
        ok = am[t] & np.isfinite(r)
        cnt = int(ok.sum())
        if cnt < 20:
            continue
        r_ok = r[ok]
        # Deterministic percentile rank -> integer relevance bins [0, n_bins - 1]
        order = np.argsort(r_ok, kind="mergesort")
        ranks = np.empty(cnt, dtype=np.float64)
        ranks[order] = np.arange(cnt, dtype=np.float64) / max(cnt, 1)
        rel = np.clip(np.floor(ranks * n_bins).astype(np.int32), 0, n_bins - 1)
        cols = [np.nan_to_num(z_mats[fid][t, ok], nan=0.0) for fid in fids]
        xs.append(np.column_stack(cols))
        ys.append(rel)
        groups.append(cnt)
    if not xs:
        return (
            np.empty((0, len(fids)), dtype=np.float32),
            np.empty(0, dtype=np.int32),
            np.empty(0, dtype=np.int32),
        )
    return (
        np.vstack(xs).astype(np.float32),
        np.concatenate(ys).astype(np.int32),
        np.asarray(groups, dtype=np.int32),
    )


def _load_frozen_deepseek_groups() -> dict[int, list[dict[str, Any]]]:
    """Load all 5 frozen Phase 3C Part 2 DeepSeek V4.1 Flash 1214 Pareto candidate groups (zero cherry-picking)."""
    groups: dict[int, list[dict[str, Any]]] = {}
    for s in SEEDS:
        p = CKPT_P3C_DIR / f"part2_llm_seed_{s}.json"
        if not p.exists():
            raise FileNotFoundError(f"Frozen Phase 3C Part 2 checkpoint missing: {p}")
        d = json.loads(p.read_text(encoding="utf-8"))
        mp = d["mining"]["LLM_pareto_Part2"]
        items: list[dict[str, Any]] = []
        for idx, sf in enumerate(mp["selected_formulas"]):
            items.append(
                {
                    "factor_id": f"ds_p3c2_s{s}_f{idx + 1:02d}",
                    "seed": s,
                    "run_id": mp["run_id"],
                    "model_version": mp.get("model_version", "DeepSeek-V4.1-Flash-1214"),
                    "family": sf.get("family", ""),
                    "formula": str(sf["formula"]),
                    "hypothesis": str(sf.get("hypothesis", "")),
                }
            )
        groups[s] = items
    return groups


def _fit_and_predict_single_model(
    *,
    model_family: str,
    params: dict[str, Any],
    panel: PITWidePanel,
    z_mats: dict[str, np.ndarray],
    fids: list[str],
    eval_years: tuple[int, ...],
    seed: int,
) -> np.ndarray:
    """Run purged expanding walk-forward fit & prediction for a single `(model_family, fids, seed)`."""
    dates = panel.dates
    n_t, n_s = len(dates), len(panel.securities)
    ret_arr = panel.fwd_ret_exec[HORIZON].to_numpy(dtype=np.float64)
    train_start_ts = pd.Timestamp(C.INNER_MINING_START)
    pred = np.full((n_t, n_s), np.nan, dtype=np.float64)

    for yr in eval_years:
        va_idx = np.flatnonzero((dates >= pd.Timestamp(f"{yr}-01-01")) & (dates <= pd.Timestamp(f"{yr}-12-31")))
        if len(va_idx) < 2:
            continue
        tr_end_pos = max(0, int(va_idx[0]) - PURGE_DAYS)
        tr_idx = np.flatnonzero((dates >= train_start_ts) & (np.arange(n_t) < tr_end_pos))
        if len(tr_idx) < 120:
            continue

        colsample = min(1.0, max(0.35, 24.0 / max(len(fids), 1)))

        if model_family == "ridge":
            X_tr, y_ex, _, _ = _extract_panel_rows(panel, z_mats, fids, tr_idx, ret_arr, subsample_step=HORIZON)
            if len(y_ex) < 500:
                continue
            alpha_val = float(params["alpha_base"]) * max(1.0, len(fids) / 32.0)
            mdl = Ridge(alpha=alpha_val).fit(X_tr, y_ex)
            pred[va_idx] = _predict_days(mdl, panel, z_mats, fids, va_idx)

        elif model_family == "lgbm_reg":
            X_tr, y_ex, _, _ = _extract_panel_rows(panel, z_mats, fids, tr_idx, ret_arr, subsample_step=HORIZON)
            if len(y_ex) < 500:
                continue
            mdl = lgb.LGBMRegressor(
                objective=params["objective"],
                n_estimators=int(params["n_estimators"]),
                learning_rate=float(params["learning_rate"]),
                num_leaves=int(params["num_leaves"]),
                min_child_samples=int(params["min_child_samples"]),
                subsample=float(params["subsample"]),
                subsample_freq=int(params["subsample_freq"]),
                colsample_bytree=colsample,
                reg_lambda=float(params["reg_lambda"]),
                random_state=seed + yr,
                n_jobs=4,
                verbose=-1,
            )
            mdl.fit(X_tr, y_ex)
            pred[va_idx] = _predict_days(mdl, panel, z_mats, fids, va_idx)

        elif model_family == "lgbm_ranker":
            X_tr, y_rel, groups = extract_ranker_panel_rows(
                panel, z_mats, fids, tr_idx, ret_arr, subsample_step=HORIZON, n_bins=int(params.get("n_bins", 10))
            )
            if len(y_rel) < 500 or len(groups) < 20:
                continue
            mdl = lgb.LGBMRanker(
                objective=params["objective"],
                n_estimators=int(params["n_estimators"]),
                learning_rate=float(params["learning_rate"]),
                num_leaves=int(params["num_leaves"]),
                min_child_samples=int(params["min_child_samples"]),
                subsample=float(params["subsample"]),
                subsample_freq=int(params["subsample_freq"]),
                colsample_bytree=colsample,
                reg_lambda=float(params["reg_lambda"]),
                label_gain=list(range(int(params.get("n_bins", 10)))),
                random_state=seed + yr,
                n_jobs=4,
                verbose=-1,
            )
            mdl.fit(X_tr, y_rel, group=groups)
            pred[va_idx] = _predict_days(mdl, panel, z_mats, fids, va_idx)

        else:
            raise ValueError(f"Unsupported model_family: {model_family}")

    return pred


def _score_dev_2022_2023(pred: np.ndarray, panel: PITWidePanel) -> dict[str, float]:
    """Evaluate a prediction matrix STRICTLY on 2022-2023 Dev across all 5 start-date offsets."""
    dates = panel.dates
    m = (dates >= pd.Timestamp("2022-01-03")) & (dates <= pd.Timestamp("2023-12-29"))
    idx = np.flatnonzero(m)
    p_sp = pred[idx]
    r_sp = panel.fwd_ret_exec[HORIZON].to_numpy(dtype=np.float64)[idx]
    sec_sp = panel.sector_codes_2d[idx]

    ric = row_spearman(p_sp, r_sp)
    v = ric[np.isfinite(ric)]
    mean_ic = float(v.mean()) if len(v) else 0.0
    offs = [
        _simulate_topk_period_returns(
            p_sp, r_sp, k=12, rebalance_period=HORIZON, offset=off,
            one_way_cost_bps=C.TOTAL_ONE_WAY_COST_BPS, sector_codes=sec_sp, top=True,
        )
        for off in range(HORIZON)
    ]
    return {
        "dev_rank_ic": round(mean_ic, 5),
        "dev_top12_net_sharpe_mean5": round(float(np.mean([o["net_sharpe"] for o in offs])), 4),
        "dev_top12_net_ann_mean5": round(float(np.mean([o["net_ann"] for o in offs])), 5),
        "dev_top12_turnover_mean5": round(float(np.mean([o["turnover_mean"] for o in offs])), 4),
    }


def _export_signal_parquet(
    *,
    panel: PITWidePanel,
    registry: FactorRegistry,
    model_id: str,
    set_key: str,
    pred_mat: np.ndarray,
) -> Path:
    """Export Qlib-compatible OOS signal Parquet `(date, ticker, security_id, candidate, pred, actual)`."""
    dates = panel.dates
    ret_arr = panel.fwd_ret_exec[HORIZON].to_numpy(dtype=np.float32)
    am_np = panel.active_mask.to_numpy(dtype=bool)
    # Include ALL active dates with finite predictions (even latest forward dates where future `actual` is NaN!)
    valid = am_np & np.isfinite(pred_mat)
    ti, si = np.nonzero(valid)
    sec_tickers = [panel.security_to_ticker.get(s, s) for s in panel.securities]
    cand = f"{model_id}|{set_key}"
    df = pd.DataFrame(
        {
            "date": dates[ti],
            "ticker": [sec_tickers[j] for j in si],
            "security_id": [panel.securities[j] for j in si],
            "candidate": cand,
            "pred": pred_mat[ti, si].astype(np.float32),
            "actual": ret_arr[ti, si].astype(np.float32),
        }
    )
    out_path = registry.signals_dir / f"signals_{panel.universe_id}_p42_{model_id}_{set_key}.parquet"
    _atomic_write_parquet(df, out_path)
    return out_path


def run_phase4_model_training() -> dict[str, Any]:
    t0 = time.time()
    registry = FactorRegistry()
    snap = LakehouseCatalog().get_snapshot("latest") or {}
    panel_end_date = str(snap.get("as_of_cutoff") or "2026-12-16")
    log.info("Building PITWidePanel for %s up to %s (latest Lakehouse snapshot)...", UNIVERSE_ID, panel_end_date)
    panel = build_pit_panel(UNIVERSE_ID, end_date=panel_end_date, market_cap_version="v1")
    log.info(
        "Panel ready: snapshot=%s | dates=%s..%s (%d days) | %d securities",
        panel.snapshot_id,
        panel.dates[0].strftime("%Y-%m-%d"),
        panel.dates[-1].strftime("%Y-%m-%d"),
        len(panel.dates),
        len(panel.securities),
    )

    # 1. Load & standardize canonical Base32 factors (recompute if cache stopped before panel.dates[-1])
    base32_ids = list(FACTOR_SET_ENHANCED_32)
    base32_specs: list[dict[str, Any]] = []
    am = panel.active_mask
    dsl_data = panel.dsl_data()
    non_dsl_mats: dict[str, pd.DataFrame] | None = None
    z_mats: dict[str, np.ndarray] = {}
    for fid in base32_ids:
        meta = registry.get_factor(fid) or {}
        base32_specs.append(
            {
                "factor_id": fid,
                "category": meta.get("category", "builtin"),
                "formula": meta.get("formula", fid),
            }
        )
        cached = registry.load_factor_value(panel.universe_id, panel.snapshot_id, fid)
        if cached is not None and len(cached.index) > 0 and pd.Timestamp(cached.index.max()) >= panel.dates[-1]:
            mat = cached.reindex(index=panel.dates, columns=panel.securities)
        else:
            if fid in {"pv_rsi_14", "pv_resid_ret_20d", "vl_idio_vol_20d"}:
                if non_dsl_mats is None:
                    non_dsl_mats = _compute_non_dsl_builtins(panel)
                mat = non_dsl_mats[fid]
            else:
                mat = dsl.evaluate(str(meta["formula"]), dsl_data, mask_output=True)
            registry.save_factor_value(panel.universe_id, panel.snapshot_id, fid, mat)
        z = dsl.cs_standardize_active(mat.reindex(index=panel.dates, columns=panel.securities), am)
        z_mats[fid] = z.to_numpy(dtype=np.float32)

    # 2. Load & compute ALL 5 frozen Phase 3C Part 2 DeepSeek Pareto groups (zero cherry-picking)
    ds_groups = _load_frozen_deepseek_groups()
    formula_cache: dict[str, np.ndarray] = {}
    for s, items in ds_groups.items():
        for item in items:
            fid = item["factor_id"]
            f_str = item["formula"]
            if f_str not in formula_cache:
                raw_mat = dsl.evaluate(f_str, dsl_data, mask_output=True)
                z = dsl.cs_standardize_active(raw_mat.reindex(index=panel.dates, columns=panel.securities), am)
                formula_cache[f_str] = z.to_numpy(dtype=np.float32)
            z_mats[fid] = formula_cache[f_str]
    log.info("Computed Base32 (%d) + DeepSeek Pareto 5-group formulas (%d unique).", len(base32_ids), len(formula_cache))

    # 3. Dev-Only Hyperparameter Selection (STRICTLY 2022-2023 on Base32, seed=3001; ZERO 2024-2026 peeking!)
    log.info("=== STAGE 1: Dev-Only Model Hyperparameter Selection (2022-2023, Base32 only) ===")
    dev_tuning: dict[str, Any] = {}
    selected_params: dict[str, dict[str, Any]] = {}

    for mf, grid in (
        ("ridge", RIDGE_GRID),
        ("lgbm_reg", LGBM_REG_GRID),
        ("lgbm_ranker", LGBM_RANKER_GRID),
    ):
        rows = []
        best_score = -1e9
        best_cfg = grid[0]
        for cand in grid:
            p_dev = _fit_and_predict_single_model(
                model_family=mf,
                params=cand,
                panel=panel,
                z_mats=z_mats,
                fids=base32_ids,
                eval_years=(2022, 2023),
                seed=SEEDS[0],
            )
            sc = _score_dev_2022_2023(p_dev, panel)
            rows.append({"id": cand["id"], "params": cand, **sc})
            if sc["dev_top12_net_sharpe_mean5"] > best_score:
                best_score = sc["dev_top12_net_sharpe_mean5"]
                best_cfg = cand
            log.info("  [Dev %s] %s -> Top12 NetSharpe=%.4f, RankIC=%.5f", mf, cand["id"], sc["dev_top12_net_sharpe_mean5"], sc["dev_rank_ic"])
        selected_params[mf] = best_cfg
        dev_tuning[mf] = {"selected_id": best_cfg["id"], "selected_params": best_cfg, "grid_results": rows}

    # Ensemble uses frozen 50/50 equal-weight standardized Ridge + LGBM_Reg (zero extra tuning)
    selected_params["ensemble"] = {
        "id": "ensemble_ridge50_lgbm50",
        "components": ["ridge", "lgbm_reg"],
        "weights": [0.5, 0.5],
        "normalization": "daily_cross_sectional_zscore",
    }
    dev_tuning["ensemble"] = {
        "selected_id": "ensemble_ridge50_lgbm50",
        "selected_params": selected_params["ensemble"],
        "note": "Fixed equal-weight standardized combination of Dev-selected Ridge + LGBM_Reg (matches Phase 3C protocol).",
    }

    # 4. Train ALL 4 models x 2 feature sets across ALL 5 pre-registered seeds (3001..3005)
    log.info("=== STAGE 2: Full Expanding Walk-Forward Training (2022..2026) across 8 Arms x 5 Seeds ===")
    n_t, n_s = len(panel.dates), len(panel.securities)
    exported_arms: dict[str, dict[str, Any]] = {}

    for feat_key in ("base32", "base32_deepseek_pareto"):
        acc_z: dict[str, np.ndarray] = {m: np.zeros((n_t, n_s), dtype=np.float64) for m in ("ridge", "lgbm_reg", "lgbm_ranker", "ensemble")}
        acc_cnt: dict[str, np.ndarray] = {m: np.zeros((n_t, n_s), dtype=np.int32) for m in ("ridge", "lgbm_reg", "lgbm_ranker", "ensemble")}

        for seed in SEEDS:
            fids = list(base32_ids) if feat_key == "base32" else list(base32_ids) + [x["factor_id"] for x in ds_groups[seed]]
            p_ridge = _fit_and_predict_single_model(
                model_family="ridge", params=selected_params["ridge"], panel=panel, z_mats=z_mats, fids=fids, eval_years=EVAL_YEARS, seed=seed
            )
            p_lgbm = _fit_and_predict_single_model(
                model_family="lgbm_reg", params=selected_params["lgbm_reg"], panel=panel, z_mats=z_mats, fids=fids, eval_years=EVAL_YEARS, seed=seed
            )
            p_rank = _fit_and_predict_single_model(
                model_family="lgbm_ranker", params=selected_params["lgbm_ranker"], panel=panel, z_mats=z_mats, fids=fids, eval_years=EVAL_YEARS, seed=seed
            )
            z_r = _cs_z_np(p_ridge)
            z_l = _cs_z_np(p_lgbm)
            z_k = _cs_z_np(p_rank)
            z_e = _cs_z_np(0.5 * z_r + 0.5 * z_l)

            for m_name, z_arr in (("ridge", z_r), ("lgbm_reg", z_l), ("lgbm_ranker", z_k), ("ensemble", z_e)):
                ok = np.isfinite(z_arr)
                acc_z[m_name][ok] += z_arr[ok]
                acc_cnt[m_name][ok] += 1

            log.info("  Trained %s | seed=%d (%d features) complete.", feat_key, seed, len(fids))
            gc.collect()

        for m_name in ("ridge", "lgbm_reg", "lgbm_ranker", "ensemble"):
            consensus = np.full((n_t, n_s), np.nan, dtype=np.float64)
            ok = acc_cnt[m_name] > 0
            consensus[ok] = acc_z[m_name][ok] / acc_cnt[m_name][ok]
            consensus = _cs_z_np(consensus)
            sig_path = _export_signal_parquet(
                panel=panel,
                registry=registry,
                model_id=m_name,
                set_key=feat_key,
                pred_mat=consensus,
            )
            arm_key = f"{m_name}__{feat_key}"
            valid_dates = panel.dates[np.any(np.isfinite(consensus), axis=1)]
            exported_arms[arm_key] = {
                "arm_key": arm_key,
                "model_family": m_name,
                "feature_set": feat_key,
                "candidate_id": f"{m_name}|{feat_key}",
                "signals_file": str(sig_path),
                "n_seeds_consensus": len(SEEDS),
                "seeds": list(SEEDS),
                "n_features_per_seed": 32 if feat_key == "base32" else 40,
                "first_signal_date": valid_dates[0].strftime("%Y-%m-%d") if len(valid_dates) else None,
                "last_signal_date": valid_dates[-1].strftime("%Y-%m-%d") if len(valid_dates) else None,
                "model_params": selected_params[m_name],
            }

    # 5. Build cryptographically hashed frozen training manifest
    ds_all_flat = [item for s in SEEDS for item in ds_groups[s]]
    ds_unique_formulas = sorted({item["formula"] for item in ds_all_flat})
    training_protocol = {
        "universe": UNIVERSE_ID,
        "lakehouse_snapshot_id": panel.snapshot_id,
        "panel_date_range": [panel.dates[0].strftime("%Y-%m-%d"), panel.dates[-1].strftime("%Y-%m-%d")],
        "walk_forward_scheme": "Expanding window annual refit (2011-01-03 start, 5-trading-day purge gap before each eval year 2022..2026)",
        "subsample_step_days": HORIZON,
        "prediction_horizon_days": HORIZON,
        "target_definition": "5-trading-day forward execution return (T+1 open -> T+6 open), cross-sectionally demeaned & 1%/99% winsorized (or 10-decile integer grades 0..9 for LGBMRanker)",
        "feature_preprocessing": "Daily cross-sectional standardization strictly on active sp500_pit members",
        "zero_cherry_picking_policy": (
            "Reuses ALL 5 pre-registered Phase 3C Part 2 DeepSeek V4.1 Flash 1214 Pareto candidate groups "
            "(seeds 3001..3005) with fixed 1/5 equal weight. Base32 likewise averages the exact same 5 model seeds. "
            "No seed is selected based on 2024-2026 retrospective returns."
        ),
        "dev_tuning_window": ["2022-01-03", "2023-12-29"],
        "retrospective_validation_window": ["2024-01-03", "2026-12-14"],
        "forward_cutoff_date": "2026-12-14",
        "seeds": list(SEEDS),
    }

    manifest: dict[str, Any] = {
        "generated_at": _now_iso(),
        "runtime_s": round(time.time() - t0, 2),
        "llm_budget_spent_cny": 0.0,
        "training_protocol": training_protocol,
        "dev_hyperparameter_tuning": dev_tuning,
        "frozen_factor_sets": {
            "base32": {
                "n_factors": len(base32_specs),
                "factors": base32_specs,
                "sha256": _sha256_json(base32_specs),
            },
            "base32_deepseek_pareto": {
                "base_n_factors": len(base32_specs),
                "deepseek_model": "deepseek-flash (DeepSeek-V4.1-Flash-1214)",
                "deepseek_source": "Phase 3C Part 2 frozen independent mining checkpoints (seeds 3001..3005)",
                "n_candidate_groups": len(SEEDS),
                "n_deepseek_per_group": 8,
                "n_unique_deepseek_formulas": len(ds_unique_formulas),
                "groups_by_seed": {str(s): ds_groups[s] for s in SEEDS},
                "unique_deepseek_formulas": ds_unique_formulas,
                "sha256": _sha256_json({"base32": base32_specs, "deepseek_groups": {str(s): ds_groups[s] for s in SEEDS}}),
            },
        },
        "arms": exported_arms,
    }
    manifest["manifest_sha256"] = _sha256_json(
        {
            "protocol": training_protocol,
            "selected_params": selected_params,
            "base32_sha": manifest["frozen_factor_sets"]["base32"]["sha256"],
            "deepseek_sha": manifest["frozen_factor_sets"]["base32_deepseek_pareto"]["sha256"],
        }
    )

    MANIFEST_PATH.parent.mkdir(parents=True, exist_ok=True)
    MANIFEST_PATH.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    log.info("Phase 4.2 model training complete in %.1fs -> %s", manifest["runtime_s"], MANIFEST_PATH)
    return manifest


def generate_original_p41_forward_signals() -> dict[str, Any]:
    """Generate 2026 signals (through latest closed session) for the EXACT original Phase 3C/4.1 Ensemble config.

    Original Phase 3C/4.1 Ensemble spec (matching `qlib_bridge.py`):
      - Ridge: alpha = 5000 * max(1, n_features / 32)
      - LightGBM: l2_shallow (n_estimators=120, lr=0.04, num_leaves=15, min_child_samples=400, reg_lambda=10.0)
      - Equal-weight daily cross-sectional z-score average across 5 pre-registered seeds (3001..3005).
    """
    t0 = time.time()
    registry = FactorRegistry()
    snap = LakehouseCatalog().get_snapshot("latest") or {}
    panel_end_date = str(snap.get("as_of_cutoff") or "2026-12-16")
    panel = build_pit_panel(UNIVERSE_ID, end_date=panel_end_date, market_cap_version="v1")

    base32_ids = list(FACTOR_SET_ENHANCED_32)
    am = panel.active_mask
    dsl_data = panel.dsl_data()
    non_dsl_mats: dict[str, pd.DataFrame] | None = None
    z_mats: dict[str, np.ndarray] = {}
    for fid in base32_ids:
        cached = registry.load_factor_value(panel.universe_id, panel.snapshot_id, fid)
        if cached is not None and len(cached.index) > 0 and pd.Timestamp(cached.index.max()) >= panel.dates[-1]:
            mat = cached.reindex(index=panel.dates, columns=panel.securities)
        else:
            if fid in {"pv_rsi_14", "pv_resid_ret_20d", "vl_idio_vol_20d"}:
                if non_dsl_mats is None:
                    non_dsl_mats = _compute_non_dsl_builtins(panel)
                mat = non_dsl_mats[fid]
            else:
                meta = registry.get_factor(fid) or {}
                mat = dsl.evaluate(str(meta["formula"]), dsl_data, mask_output=True)
            registry.save_factor_value(panel.universe_id, panel.snapshot_id, fid, mat)
        z_mats[fid] = dsl.cs_standardize_active(mat.reindex(index=panel.dates, columns=panel.securities), am).to_numpy(dtype=np.float32)

    ds_groups = _load_frozen_deepseek_groups()
    formula_cache: dict[str, np.ndarray] = {}
    for s, items in ds_groups.items():
        for item in items:
            fid = item["factor_id"]
            f_str = item["formula"]
            if f_str not in formula_cache:
                raw_mat = dsl.evaluate(f_str, dsl_data, mask_output=True)
                formula_cache[f_str] = dsl.cs_standardize_active(
                    raw_mat.reindex(index=panel.dates, columns=panel.securities), am
                ).to_numpy(dtype=np.float32)
            z_mats[fid] = formula_cache[f_str]

    orig_ridge_params = RIDGE_GRID[1]       # ridge_a5000
    orig_lgbm_params = LGBM_REG_GRID[0]     # lgbm_reg_l2_shallow (Phase 3C original!)
    n_t, n_s = len(panel.dates), len(panel.securities)

    outputs: dict[str, Any] = {}
    for feat_key, set_tag in (
        ("base32", "orig_p41_base32"),
        ("base32_deepseek_pareto", "orig_p41_deepseek_pareto"),
    ):
        acc_z = np.zeros((n_t, n_s), dtype=np.float64)
        acc_cnt = np.zeros((n_t, n_s), dtype=np.int32)
        for seed in SEEDS:
            fids = list(base32_ids) if feat_key == "base32" else list(base32_ids) + [x["factor_id"] for x in ds_groups[seed]]
            p_r = _fit_and_predict_single_model(
                model_family="ridge", params=orig_ridge_params, panel=panel, z_mats=z_mats, fids=fids, eval_years=(2026,), seed=seed
            )
            p_l = _fit_and_predict_single_model(
                model_family="lgbm_reg", params=orig_lgbm_params, panel=panel, z_mats=z_mats, fids=fids, eval_years=(2026,), seed=seed
            )
            z_e = _cs_z_np(0.5 * _cs_z_np(p_r) + 0.5 * _cs_z_np(p_l))
            ok = np.isfinite(z_e)
            acc_z[ok] += z_e[ok]
            acc_cnt[ok] += 1
            gc.collect()

        consensus = np.full((n_t, n_s), np.nan, dtype=np.float64)
        ok = acc_cnt > 0
        consensus[ok] = acc_z[ok] / acc_cnt[ok]
        consensus = _cs_z_np(consensus)
        sig_path = _export_signal_parquet(
            panel=panel,
            registry=registry,
            model_id="orig_ensemble",
            set_key=set_tag,
            pred_mat=consensus,
        )
        valid_dates = panel.dates[np.any(np.isfinite(consensus), axis=1)]
        outputs[set_tag] = {
            "candidate_id": f"orig_ensemble|{set_tag}",
            "signals_file": str(sig_path),
            "feature_set": feat_key,
            "model_params": {
                "id": "orig_p3c_ensemble_ridge50_lgbm_shallow50",
                "ridge": orig_ridge_params,
                "lgbm_reg": orig_lgbm_params,
                "weights": [0.5, 0.5],
            },
            "first_signal_date": valid_dates[0].strftime("%Y-%m-%d") if len(valid_dates) else None,
            "last_signal_date": valid_dates[-1].strftime("%Y-%m-%d") if len(valid_dates) else None,
            "generated_at_utc": _now_iso(),
        }

    out_path = ROOT / "data" / "qlib" / "benchmarks" / "phase4_orig_p41_signals_meta.json"
    res = {
        "generated_at_utc": _now_iso(),
        "runtime_s": round(time.time() - t0, 2),
        "snapshot_id": panel.snapshot_id,
        "panel_end_date": panel.dates[-1].strftime("%Y-%m-%d"),
        "signals": outputs,
    }
    out_path.write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")
    log.info("Original Phase 3C/4.1 2026 forward signals saved in %.1fs -> %s", res["runtime_s"], out_path)
    return res


def main() -> None:
    import argparse

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    parser = argparse.ArgumentParser()
    parser.add_argument("--orig-p41-only", action="store_true", help="Only refresh original Phase 3C/4.1 2026 forward signals.")
    args = parser.parse_args()
    if args.orig_p41_only:
        res = generate_original_p41_forward_signals()
        print(json.dumps(res, indent=2))
        return
    m = run_phase4_model_training()
    print(json.dumps({"runtime_s": m["runtime_s"], "manifest_sha256": m["manifest_sha256"], "selected": {k: v["selected_id"] for k, v in m["dev_hyperparameter_tuning"].items()}, "arms": list(m["arms"].keys())}, indent=2))


if __name__ == "__main__":
    main()
