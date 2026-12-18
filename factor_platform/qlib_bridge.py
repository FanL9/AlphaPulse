"""Bridge between Phase 3 Factor Platform and Phase 1 Microsoft Qlib Backtest Engine (:8001).

Provides:
1. Strict Purged Expanding Walk-Forward Model Training (Ridge + LightGBM + Ensemble) for ANY
   factor subset (A: 24, B: 32, C: Alpha158, D1: Single-IC, D2: Multi-Pareto, E: Random, F: Base+AI)
   on `sp500_pit` or `sector_top9_pit` across:
     - `inner_mining_cv` (2017-2021)
     - `outer_selection_2022_2023` (2022-2023)
     - `retrospective_validation_2024_2026` (2024-01-02 .. 2026-12-14)
2. Exports Qlib-compatible OOS signal Parquet `(date, ticker, candidate, pred, actual)` and
   submits native Qlib portfolio backtests (Top-12 cross-phase control + Top-15/20 expansion,
   10bps commission + 5bps slippage/side, T+1 open fill, hard 10% stock / 30% sector caps).
3. Also supports one-click single-factor signal export from Factor Lab -> Research Lab Qlib backtest.
"""
from __future__ import annotations

import json
import logging
import math
import time
from pathlib import Path
from typing import Any

import lightgbm as lgb
import numpy as np
import pandas as pd
import requests
from scipy.stats import spearmanr
from sklearn.linear_model import Ridge

from factor_platform import config as C
from factor_platform import dsl
from factor_platform.evaluator import _simulate_topk_period_returns, row_spearman
from factor_platform.pit_panel import PITWidePanel
from factor_platform.registry import FactorRegistry, _atomic_write_parquet

log = logging.getLogger("factor_platform.qlib_bridge")


def _extract_panel_rows(
    panel: PITWidePanel,
    z_mats: dict[str, np.ndarray],
    fids: list[str],
    day_indices: np.ndarray,
    ret_arr: np.ndarray,
    subsample_step: int = 1,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Extract clean `(X, y_excess, y_raw, date_idx_arr, sec_idx_arr)` strictly on active members."""
    days = day_indices[::subsample_step]
    am = panel.active_mask.to_numpy(dtype=bool)
    xs, ys_ex, ys_raw, d_ids, s_ids = [], [], [], [], []
    for t in days:
        r = ret_arr[t]
        ok = am[t] & np.isfinite(r)
        if ok.sum() < 15:
            continue
        r_ok = r[ok]
        y_ex = r_ok - np.mean(r_ok)
        # Winsorize excess target at 1%/99% per day
        lo, hi = np.quantile(y_ex, [0.01, 0.99])
        y_ex = np.clip(y_ex, lo, hi)
        cols = [np.nan_to_num(z_mats[fid][t, ok], nan=0.0) for fid in fids]
        xs.append(np.column_stack(cols))
        ys_ex.append(y_ex)
        ys_raw.append(r_ok)
        d_ids.append(np.full(int(ok.sum()), t, dtype=np.int32))
        s_ids.append(np.flatnonzero(ok).astype(np.int32))
    if not xs:
        empty_x = np.empty((0, len(fids)), dtype=np.float32)
        empty_f = np.empty(0, dtype=np.float32)
        empty_i = np.empty(0, dtype=np.int32)
        return empty_x, empty_f, empty_f, (empty_i, empty_i)  # type: ignore[return-value]
    return (
        np.vstack(xs).astype(np.float32),
        np.concatenate(ys_ex).astype(np.float32),
        np.concatenate(ys_raw).astype(np.float32),
        (np.concatenate(d_ids), np.concatenate(s_ids)),  # type: ignore[return-value]
    )


def _predict_days(
    model: Any,
    panel: PITWidePanel,
    z_mats: dict[str, np.ndarray],
    fids: list[str],
    day_indices: np.ndarray,
) -> np.ndarray:
    """Predict `(len(day_indices), N_sec)` wide matrix strictly on active members."""
    am = panel.active_mask.to_numpy(dtype=bool)
    n_s = len(panel.securities)
    pred = np.full((len(day_indices), n_s), np.nan, dtype=np.float64)
    xs, rows_pos, cols_pos = [], [], []
    for loc_i, t in enumerate(day_indices):
        ok = am[t]
        if ok.sum() < 10:
            continue
        cols = [np.nan_to_num(z_mats[fid][t, ok], nan=0.0) for fid in fids]
        xs.append(np.column_stack(cols))
        rows_pos.append(np.full(int(ok.sum()), loc_i, dtype=np.int32))
        cols_pos.append(np.flatnonzero(ok).astype(np.int32))
    if not xs:
        return pred
    X_all = np.vstack(xs).astype(np.float32)
    y_hat = model.predict(X_all)
    pred[np.concatenate(rows_pos), np.concatenate(cols_pos)] = y_hat
    return pred


def train_walkforward_factor_set(
    *,
    set_name: str,
    panel: PITWidePanel,
    factor_mats: dict[str, pd.DataFrame],
    registry: FactorRegistry,
    horizon: int = C.DEFAULT_HORIZON,
    eval_years: tuple[int, ...] = (2022, 2023, 2024, 2025, 2026),
    top_ks: tuple[int, ...] = (C.CONTROL_TOP_K, *C.EXPANSION_TOP_KS),
    seed: int = C.SEED,
) -> dict[str, Any]:
    """Train expanding-window Purged Walk-Forward Ridge, LightGBM, and Ensemble on `factor_mats`.

    Produces:
    - Exact per-split metrics (`outer_selection_2022_2023`, `retrospective_validation_2024_2026`)
      across Top-12 (control) and Top-15/20 (expansion) with 10bps commission + 5bps slippage/side.
    - Qlib-compatible OOS signal Parquet saved under `factor_signals/` for native Qlib backtesting!
    """
    t0 = time.time()
    fids = list(factor_mats.keys())
    am = panel.active_mask
    z_mats: dict[str, np.ndarray] = {}
    for fid in fids:
        z = dsl.cs_standardize_active(factor_mats[fid].reindex(index=panel.dates, columns=panel.securities), am)
        z_mats[fid] = z.to_numpy(dtype=np.float32)

    ret_arr = panel.fwd_ret_exec[horizon].to_numpy(dtype=np.float64)
    dates = panel.dates
    purge = max(horizon, 5)
    train_start_ts = pd.Timestamp(C.INNER_MINING_START)

    # Full-timeline prediction buffers for Ridge, LightGBM, and Ensemble
    n_t, n_s = len(dates), len(panel.securities)
    preds: dict[str, np.ndarray] = {
        "ridge": np.full((n_t, n_s), np.nan, dtype=np.float64),
        "lgbm": np.full((n_t, n_s), np.nan, dtype=np.float64),
        "ensemble": np.full((n_t, n_s), np.nan, dtype=np.float64),
    }

    for yr in eval_years:
        va_idx = np.flatnonzero((dates >= pd.Timestamp(f"{yr}-01-01")) & (dates <= pd.Timestamp(f"{yr}-12-31")))
        if len(va_idx) < 10:
            continue
        tr_end_pos = max(0, int(va_idx[0]) - purge)
        tr_idx = np.flatnonzero((dates >= train_start_ts) & (np.arange(n_t) < tr_end_pos))
        if len(tr_idx) < 120:
            continue

        # Subsample every 5 trading days (non-overlapping 5d horizon -> zero overlapping-label inflation & fast!)
        X_tr, y_ex, _, _ = _extract_panel_rows(panel, z_mats, fids, tr_idx, ret_arr, subsample_step=max(1, horizon))
        if len(y_ex) < 500:
            continue

        # 1. L2 Ridge (regularization scales smoothly with feature count for fair high-dim comparison e.g. Alpha158)
        alpha_ridge = 5000.0 * max(1.0, len(fids) / 32.0)
        mdl_ridge = Ridge(alpha=alpha_ridge).fit(X_tr, y_ex)
        p_ridge = _predict_days(mdl_ridge, panel, z_mats, fids, va_idx)

        # 2. Regularized Shallow LightGBM (conservative to prevent overfitting across 24..158 features)
        mdl_lgbm = lgb.LGBMRegressor(
            n_estimators=120,
            learning_rate=0.04,
            num_leaves=15,
            min_child_samples=400,
            subsample=0.8,
            subsample_freq=1,
            colsample_bytree=min(1.0, max(0.35, 24.0 / max(len(fids), 1))),
            reg_lambda=10.0,
            random_state=seed + yr,
            n_jobs=6,
            verbose=-1,
        )
        mdl_lgbm.fit(X_tr, y_ex)
        p_lgbm = _predict_days(mdl_lgbm, panel, z_mats, fids, va_idx)

        # 3. Cross-sectionally standardized equal-weight Ensemble (Ridge + LightGBM)
        def _cs_z_np(arr: np.ndarray) -> np.ndarray:
            mu = np.nanmean(arr, axis=1, keepdims=True)
            sd = np.nanstd(arr, axis=1, keepdims=True)
            return np.divide(arr - mu, sd, out=np.full_like(arr, np.nan), where=np.isfinite(sd) & (sd > 1e-12))

        p_ens = 0.5 * _cs_z_np(p_ridge) + 0.5 * _cs_z_np(p_lgbm)

        preds["ridge"][va_idx] = p_ridge
        preds["lgbm"][va_idx] = p_lgbm
        preds["ensemble"][va_idx] = p_ens

    # Export Qlib-compatible OOS signal Parquet (long format: date, ticker, candidate, pred, actual)
    sig_rows = []
    sec_tickers = [panel.security_to_ticker.get(s, s) for s in panel.securities]
    am_np = am.to_numpy(dtype=bool)
    for model_name, p_mat in preds.items():
        cand_id = f"{model_name}|{set_name}"
        valid_mask = am_np & np.isfinite(p_mat)
        ti, si = np.nonzero(valid_mask)
        if len(ti) == 0:
            continue
        sig_rows.append(
            pd.DataFrame(
                {
                    "date": dates[ti],
                    "ticker": [sec_tickers[j] for j in si],
                    "security_id": [panel.securities[j] for j in si],
                    "candidate": cand_id,
                    "pred": p_mat[ti, si].astype(np.float32),
                    "actual": ret_arr[ti, si].astype(np.float32),
                }
            )
        )
    sig_df = pd.concat(sig_rows, ignore_index=True) if sig_rows else pd.DataFrame()
    sig_path = registry.signals_dir / f"signals_{panel.universe_id}_{set_name}.parquet"
    if not sig_df.empty:
        _atomic_write_parquet(sig_df, sig_path)

    # Compute deterministic split metrics (outer 2022-2023 + retrospective 2024-2026) across Top-12/15/20
    split_metrics: dict[str, dict[str, Any]] = {}
    for sp_tag in ("outer_selection_2022_2023", "retrospective_validation_2024_2026"):
        s_dt, e_dt = C.SPLIT_BOUNDS[sp_tag]
        m = (dates >= pd.Timestamp(s_dt)) & (dates <= pd.Timestamp(e_dt))
        sp_idx = np.flatnonzero(m)
        if len(sp_idx) < 20:
            continue
        r_sp = ret_arr[sp_idx]
        sec_sp = panel.sector_codes_2d[sp_idx]
        split_metrics[sp_tag] = {}
        for model_name, p_mat in preds.items():
            p_sp = p_mat[sp_idx]
            ric = row_spearman(p_sp, r_sp)
            v = ric[np.isfinite(ric)]
            mean_ric = float(v.mean()) if len(v) else 0.0
            sd_ric = float(v.std(ddof=1)) if len(v) > 1 else 0.0
            k_res = {}
            for k in top_ks:
                # Average across all 5 start-date offsets for robustness
                offs = [
                    _simulate_topk_period_returns(
                        p_sp, r_sp, k=k, rebalance_period=horizon, offset=off,
                        one_way_cost_bps=C.TOTAL_ONE_WAY_COST_BPS, sector_codes=sec_sp, top=True,
                    )
                    for off in range(horizon)
                ]
                k_res[f"top_{k}"] = {
                    "net_ann": round(float(np.mean([o["net_ann"] for o in offs])), 5),
                    "net_excess_ann": round(float(np.mean([o["net_excess_ann"] for o in offs])), 5),
                    "hit_rate": round(float(np.mean([o["hit_rate"] for o in offs])), 4),
                    "net_sharpe": round(float(np.mean([o["net_sharpe"] for o in offs])), 4),
                    "net_ir": round(float(np.mean([o["net_ir"] for o in offs])), 4),
                    "net_maxdd": round(float(np.mean([o["net_maxdd"] for o in offs])), 4),
                    "turnover_mean": round(float(np.mean([o["turnover_mean"] for o in offs])), 4),
                }
            split_metrics[sp_tag][model_name] = {
                "rank_ic_mean": round(mean_ric, 5),
                "rank_icir": round((mean_ric / sd_ric) if sd_ric > 1e-12 else 0.0, 4),
                "n_days": int(len(v)),
                "portfolios": k_res,
            }

    return {
        "set_name": set_name,
        "universe_id": panel.universe_id,
        "snapshot_id": panel.snapshot_id,
        "n_factors": len(fids),
        "factors": fids,
        "signals_file": str(sig_path),
        "runtime_s": round(time.time() - t0, 2),
        "splits": split_metrics,
    }


def export_single_factor_signal(
    factor_id: str,
    raw_mat: pd.DataFrame,
    panel: PITWidePanel,
    registry: FactorRegistry,
    direction: int = 1,
    horizon: int = C.DEFAULT_HORIZON,
) -> tuple[Path, str]:
    """Export a single standardized factor as a Qlib-ready OOS signal Parquet for one-click Research Lab backtest."""
    am = panel.active_mask
    z = dsl.cs_standardize_active(raw_mat.reindex(index=panel.dates, columns=panel.securities), am) * float(direction)
    z_np = z.to_numpy(dtype=np.float32)
    ret_np = panel.fwd_ret_exec[horizon].to_numpy(dtype=np.float32)
    ok = am.to_numpy(dtype=bool) & np.isfinite(z_np)
    ti, si = np.nonzero(ok)
    sec_tickers = [panel.security_to_ticker.get(s, s) for s in panel.securities]
    cand_id = f"factor|{factor_id}"
    df = pd.DataFrame(
        {
            "date": panel.dates[ti],
            "ticker": [sec_tickers[j] for j in si],
            "security_id": [panel.securities[j] for j in si],
            "candidate": cand_id,
            "pred": z_np[ti, si],
            "actual": ret_np[ti, si],
        }
    )
    out_path = registry.signals_dir / f"single_{panel.universe_id}_{factor_id}.parquet"
    _atomic_write_parquet(df, out_path)
    return out_path, cand_id


def submit_to_qlib_backtest(
    *,
    model_id: str,
    predictions_file: str | Path,
    universe_id: str = C.PRIMARY_UNIVERSE,
    strategy: str = "topk_inv_vol",
    top_k: int = C.CONTROL_TOP_K,
    start_time: str = C.RETROSPECTIVE_START,
    end_time: str = C.RETROSPECTIVE_END,
    run_name: str | None = None,
    qlib_url: str = C.QLIB_ENGINE_URL,
    wait: bool = True,
    timeout_s: int = 90,
) -> dict[str, Any]:
    """Submit a factor/model signal to the running Phase 1 Qlib Engine microservice (`:8001`)."""
    # Map host path to Docker container path when calling Dockerized qlib-engine
    p_str = str(Path(predictions_file).resolve())
    root_str = str(C.ROOT.resolve())
    container_path = p_str
    if p_str.lower().startswith(root_str.lower()):
        rel = p_str[len(root_str) :].replace("\\", "/").lstrip("/")
        # Qlib container mounts D:\DataMining\data -> /app/data
        if qlib_url.startswith("http://qlib-engine") or _is_docker_qlib(qlib_url):
            container_path = f"/app/{rel}"

    payload = {
        "experiment_name": "alphapulse_phase3_factor_platform",
        "run_name": run_name or f"p3_{model_id.replace('|', '_')}_{universe_id}_k{top_k}",
        "universe": universe_id,
        "model_id": model_id,
        "predictions_file": container_path,
        "signal_mode": "pure_alpha",
        "strategy": strategy,
        "top_k": int(top_k),
        "rebalance_period": C.DEFAULT_REBALANCE_PERIOD,
        "max_single_weight": C.DEFAULT_MAX_SINGLE_WEIGHT,
        "max_sector_weight": C.DEFAULT_MAX_SECTOR_WEIGHT,
        "open_cost_bps": C.DEFAULT_FEE_BPS_PER_SIDE,
        "close_cost_bps": C.DEFAULT_FEE_BPS_PER_SIDE,
        "slippage_bps": C.DEFAULT_SLIPPAGE_BPS_PER_SIDE,
        "start_time": start_time,
        "end_time": end_time,
        "tags": {
            "phase": "phase3_factor_platform",
            "split_tag": "retrospective_validation_2024_2026" if start_time >= "2024-01-01" else "outer_selection_2022_2023",
        },
    }
    r = requests.post(f"{qlib_url}/internal/experiments/run", json=payload, timeout=15)
    r.raise_for_status()
    job = r.json()
    if not wait:
        return job
    job_id = job.get("job_id")
    deadline = time.time() + timeout_s
    while time.time() < deadline:
        st = requests.get(f"{qlib_url}/internal/jobs/{job_id}", timeout=10).json()
        if st.get("status") in ("completed", "failed"):
            return st
        time.sleep(1.5)
    return {"job_id": job_id, "status": "timeout"}


def _is_docker_qlib(qlib_url: str) -> bool:
    try:
        r = requests.get(f"{qlib_url}/health", timeout=2)
        if r.ok:
            data = r.json()
            qdir = str(data.get("provider_uri", ""))
            return qdir.startswith("/data/") or qdir.startswith("/app/")
    except Exception:
        pass
    return False
