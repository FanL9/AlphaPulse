"""Zero-Retrain Frozen Model Inference for the 3 Parallel Forward Shadow Strategies.

Strict Guarantees:
  1. One-time `--export-bundles` freezes the exact trained 2026 walk-forward model artifacts
     (trained strictly on 2011-01-03 .. 2025-12-24, 5 seeds 3001..3005) as immutable joblib files
     with SHA-256 digests recorded in `data/qlib/forward_shadow/frozen_models/frozen_models_registry.json`.
  2. Daily `--infer-only` NEVER calls `.fit()`, NEVER re-tunes hyperparameters, and NEVER invokes any LLM.
     It verifies bundle SHA-256 digests, computes PIT standardized features only for new closed trading days
     not yet present in each strategy's signal parquet, runs `.predict()`, and appends deduplicated rows.

Usage (run inside `.venv`):
  D:\\DataMining\\.venv\\Scripts\\python.exe -m factor_platform.phase4_frozen_inference --export-bundles
  D:\\DataMining\\.venv\\Scripts\\python.exe -m factor_platform.phase4_frozen_inference --infer-only
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import logging
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge

from factor_platform import config as C
from factor_platform import dsl
from factor_platform.builtin_factors import FACTOR_SET_ENHANCED_32, _compute_non_dsl_builtins
from factor_platform.phase4_models import (
    HORIZON,
    LGBM_REG_GRID,
    PURGE_DAYS,
    RIDGE_GRID,
    SEEDS,
    UNIVERSE_ID,
    _cs_z_np,
    _load_frozen_deepseek_groups,
)
from factor_platform.pit_panel import PITWidePanel, build_pit_panel
from factor_platform.qlib_bridge import _extract_panel_rows, _predict_days
from factor_platform.registry import FactorRegistry, _atomic_write_parquet
from pit_data.catalog import LakehouseCatalog

log = logging.getLogger("factor_platform.phase4_frozen_inference")

ET = ZoneInfo("America/New_York")
ROOT = C.ROOT
FROZEN_MODELS_DIR = ROOT / "data" / "qlib" / "forward_shadow" / "frozen_models"
REGISTRY_PATH = FROZEN_MODELS_DIR / "frozen_models_registry.json"
SIGNALS_DIR = ROOT / "data" / "lake" / "features" / "factor_platform" / "factor_signals"

STRATEGY_SPECS: dict[str, dict[str, Any]] = {
    "orig_base32": {
        "feature_set": "base32",
        "ridge_params": RIDGE_GRID[1],          # ridge_a5000
        "lgbm_params": LGBM_REG_GRID[0],        # lgbm_reg_l2_shallow (Phase 3C/4.1 original)
        "candidate_id": "orig_ensemble|orig_p41_base32",
        "signals_file": str(SIGNALS_DIR / "signals_sp500_pit_p42_orig_ensemble_orig_p41_base32.parquet"),
    },
    "orig_deepseek_pareto": {
        "feature_set": "base32_deepseek_pareto",
        "ridge_params": RIDGE_GRID[1],          # ridge_a5000
        "lgbm_params": LGBM_REG_GRID[0],        # lgbm_reg_l2_shallow (Phase 3C/4.1 original)
        "candidate_id": "orig_ensemble|orig_p41_deepseek_pareto",
        "signals_file": str(SIGNALS_DIR / "signals_sp500_pit_p42_orig_ensemble_orig_p41_deepseek_pareto.parquet"),
    },
    "challenger_ensemble_deepseek": {
        "feature_set": "base32_deepseek_pareto",
        "ridge_params": RIDGE_GRID[1],          # ridge_a5000
        "lgbm_params": LGBM_REG_GRID[1],        # lgbm_reg_l2_regularized (Phase 4.2 Dev-selected)
        "candidate_id": "ensemble|base32_deepseek_pareto",
        "signals_file": str(SIGNALS_DIR / "signals_sp500_pit_p42_ensemble_base32_deepseek_pareto.parquet"),
    },
}


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fp:
        for chunk in iter(lambda: fp.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _now_et_str() -> str:
    return datetime.now(timezone.utc).astimezone(ET).strftime("%Y-%m-%d %H:%M:%S %Z")


def _compute_z_matrices(panel: PITWidePanel, registry: FactorRegistry) -> tuple[dict[str, np.ndarray], dict[int, list[dict[str, Any]]]]:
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
        z_mats[fid] = dsl.cs_standardize_active(
            mat.reindex(index=panel.dates, columns=panel.securities), am
        ).to_numpy(dtype=np.float32)

    ds_groups = _load_frozen_deepseek_groups()
    f_cache: dict[str, np.ndarray] = {}
    for _, items in ds_groups.items():
        for item in items:
            fid = item["factor_id"]
            f_str = item["formula"]
            if f_str not in f_cache:
                raw_mat = dsl.evaluate(f_str, dsl_data, mask_output=True)
                f_cache[f_str] = dsl.cs_standardize_active(
                    raw_mat.reindex(index=panel.dates, columns=panel.securities), am
                ).to_numpy(dtype=np.float32)
            z_mats[fid] = f_cache[f_str]
    return z_mats, ds_groups


def export_frozen_model_bundles(force: bool = False) -> dict[str, Any]:
    """One-time freeze of trained 2026 walk-forward model bundles (trained strictly <= 2025-12-24)."""
    FROZEN_MODELS_DIR.mkdir(parents=True, exist_ok=True)
    if REGISTRY_PATH.exists() and not force:
        reg_doc = json.loads(REGISTRY_PATH.read_text(encoding="utf-8"))
        if all(Path(v["bundle_path"]).exists() for v in reg_doc.get("bundles", {}).values()):
            log.info("Frozen model bundles already exist (%s); refusing to retrain.", REGISTRY_PATH)
            return reg_doc

    t0 = time.time()
    registry = FactorRegistry()
    snap = LakehouseCatalog().get_snapshot("latest") or {}
    panel_end = str(snap.get("as_of_cutoff") or "2026-12-16")
    panel = build_pit_panel(UNIVERSE_ID, end_date=panel_end, market_cap_version="v1")
    z_mats, ds_groups = _compute_z_matrices(panel, registry)

    dates = panel.dates
    ret_arr = panel.fwd_ret_exec[HORIZON].to_numpy(dtype=np.float64)
    train_start_ts = pd.Timestamp(C.INNER_MINING_START)
    va_idx_2026 = np.flatnonzero(dates >= pd.Timestamp("2026-01-01"))
    tr_end_pos = max(0, int(va_idx_2026[0]) - PURGE_DAYS)
    tr_idx = np.flatnonzero((dates >= train_start_ts) & (np.arange(len(dates)) < tr_end_pos))
    train_cutoff_str = dates[tr_idx[-1]].strftime("%Y-%m-%d")

    base32_ids = list(FACTOR_SET_ENHANCED_32)
    bundles_meta: dict[str, Any] = {}

    for sid, spec in STRATEGY_SPECS.items():
        fk = spec["feature_set"]
        rp = spec["ridge_params"]
        lp = spec["lgbm_params"]
        seed_models: dict[int, dict[str, Any]] = {}

        for seed in SEEDS:
            fids = list(base32_ids) if fk == "base32" else list(base32_ids) + [x["factor_id"] for x in ds_groups[seed]]
            X_tr, y_ex, _, _ = _extract_panel_rows(panel, z_mats, fids, tr_idx, ret_arr, subsample_step=HORIZON)
            alpha_val = float(rp["alpha_base"]) * max(1.0, len(fids) / 32.0)
            mdl_r = Ridge(alpha=alpha_val).fit(X_tr, y_ex)
            colsample = min(1.0, max(0.35, 24.0 / max(len(fids), 1)))
            mdl_l = lgb.LGBMRegressor(
                objective=lp["objective"],
                n_estimators=int(lp["n_estimators"]),
                learning_rate=float(lp["learning_rate"]),
                num_leaves=int(lp["num_leaves"]),
                min_child_samples=int(lp["min_child_samples"]),
                subsample=float(lp["subsample"]),
                subsample_freq=int(lp["subsample_freq"]),
                colsample_bytree=colsample,
                reg_lambda=float(lp["reg_lambda"]),
                random_state=seed + 2026,
                n_jobs=4,
                verbose=-1,
            ).fit(X_tr, y_ex)
            seed_models[seed] = {"fids": fids, "ridge": mdl_r, "lgbm": mdl_l}
            gc.collect()

        bundle_path = FROZEN_MODELS_DIR / f"{sid}_bundle.joblib"
        joblib.dump(
            {
                "strategy_id": sid,
                "feature_set": fk,
                "train_start": train_start_ts.strftime("%Y-%m-%d"),
                "train_cutoff": train_cutoff_str,
                "ridge_params": rp,
                "lgbm_params": lp,
                "seeds": list(SEEDS),
                "seed_models": seed_models,
            },
            bundle_path,
            compress=3,
        )
        sha = _sha256_file(bundle_path)
        bundles_meta[sid] = {
            "strategy_id": sid,
            "feature_set": fk,
            "bundle_path": str(bundle_path),
            "bundle_sha256": sha,
            "candidate_id": spec["candidate_id"],
            "signals_file": spec["signals_file"],
            "train_cutoff": train_cutoff_str,
            "ridge_params": rp,
            "lgbm_params": lp,
            "frozen_at_et": _now_et_str(),
        }
        log.info("Exported frozen bundle %s (sha=%s) -> %s", sid, sha[:12], bundle_path)

    reg_doc = {
        "frozen_at_et": _now_et_str(),
        "retraining_forbidden": True,
        "llm_calls_forbidden": True,
        "runtime_s": round(time.time() - t0, 2),
        "train_cutoff": train_cutoff_str,
        "bundles": bundles_meta,
    }
    REGISTRY_PATH.write_text(json.dumps(reg_doc, indent=2, ensure_ascii=False), encoding="utf-8")
    return reg_doc


def infer_latest_closed_days() -> dict[str, Any]:
    """Zero-retrain daily inference using ONLY frozen joblib bundles on newly closed trading days."""
    if not REGISTRY_PATH.exists():
        raise FileNotFoundError(
            f"Frozen model registry missing ({REGISTRY_PATH}). Run `--export-bundles` once before daily inference."
        )
    reg_doc = json.loads(REGISTRY_PATH.read_text(encoding="utf-8"))
    bundles_meta = reg_doc["bundles"]

    # 1. Verify every frozen joblib bundle's SHA-256 BEFORE touching any data
    for sid, meta in bundles_meta.items():
        bp = Path(meta["bundle_path"])
        if not bp.exists():
            raise FileNotFoundError(f"Frozen bundle missing: {bp}")
        actual_sha = _sha256_file(bp)
        if actual_sha != meta["bundle_sha256"]:
            raise RuntimeError(f"Frozen bundle SHA mismatch for {sid}: expected {meta['bundle_sha256']}, got {actual_sha}")

    # 2. Check which strategies actually need new dates beyond their existing signal parquet
    snap = LakehouseCatalog().get_snapshot("latest") or {}
    latest_date_str = str(snap.get("as_of_cutoff") or "")
    if not latest_date_str:
        return {"status": "SKIPPED_NO_SNAPSHOT", "inferred_days": 0, "strategies": {}}
    latest_ts = pd.Timestamp(latest_date_str).normalize()

    needed_by_strat: dict[str, pd.Timestamp | None] = {}
    for sid, meta in bundles_meta.items():
        sp = Path(meta["signals_file"])
        if sp.exists():
            df_existing = pd.read_parquet(sp, columns=["date"])
            max_d = pd.to_datetime(df_existing["date"]).max().normalize() if not df_existing.empty else None
            if max_d is not None and max_d >= latest_ts:
                needed_by_strat[sid] = None
            else:
                needed_by_strat[sid] = max_d
        else:
            needed_by_strat[sid] = pd.Timestamp("2026-12-01")

    if all(v is None for v in needed_by_strat.values()):
        log.info("All 3 strategies already have signals through %s (0 retraining, 0 duplicate inference).", latest_date_str)
        return {
            "status": "DEDUP_UP_TO_DATE",
            "latest_closed_date": latest_date_str,
            "inferred_days": 0,
            "retrained": False,
            "llm_calls": 0,
            "strategies": {sid: {"new_dates": [], "status": "UP_TO_DATE"} for sid in bundles_meta},
        }

    # 3. Build PIT panel up to latest_date_str and run pure `.predict()` ONLY on new dates!
    t0 = time.time()
    registry = FactorRegistry()
    panel = build_pit_panel(UNIVERSE_ID, end_date=latest_date_str, market_cap_version="v1")
    z_mats, _ = _compute_z_matrices(panel, registry)
    dates = panel.dates
    sec_tickers = [panel.security_to_ticker.get(s, s) for s in panel.securities]
    am_np = panel.active_mask.to_numpy(dtype=bool)
    ret_arr = panel.fwd_ret_exec[HORIZON].to_numpy(dtype=np.float32)

    strat_results: dict[str, Any] = {}
    total_new_days = 0
    for sid, meta in bundles_meta.items():
        prev_max = needed_by_strat[sid]
        if prev_max is None:
            strat_results[sid] = {"new_dates": [], "status": "UP_TO_DATE"}
            continue
        new_idx = np.flatnonzero(dates > prev_max)
        if len(new_idx) == 0:
            strat_results[sid] = {"new_dates": [], "status": "UP_TO_DATE"}
            continue

        bundle = joblib.load(meta["bundle_path"])
        n_new, n_s = len(new_idx), len(panel.securities)
        acc_z = np.zeros((n_new, n_s), dtype=np.float64)
        acc_cnt = np.zeros((n_new, n_s), dtype=np.int32)

        for seed, sm in bundle["seed_models"].items():
            fids = sm["fids"]
            p_r = _predict_days(sm["ridge"], panel, z_mats, fids, new_idx)
            p_l = _predict_days(sm["lgbm"], panel, z_mats, fids, new_idx)
            z_e = _cs_z_np(0.5 * _cs_z_np(p_r) + 0.5 * _cs_z_np(p_l))
            ok = np.isfinite(z_e)
            acc_z[ok] += z_e[ok]
            acc_cnt[ok] += 1

        consensus = np.full((n_new, n_s), np.nan, dtype=np.float64)
        ok = acc_cnt > 0
        consensus[ok] = acc_z[ok] / acc_cnt[ok]
        consensus = _cs_z_np(consensus)

        # Build deduplicated append frame for new dates ONLY
        valid = am_np[new_idx] & np.isfinite(consensus)
        loc_t, si = np.nonzero(valid)
        abs_t = new_idx[loc_t]
        new_df = pd.DataFrame(
            {
                "date": dates[abs_t],
                "ticker": [sec_tickers[j] for j in si],
                "security_id": [panel.securities[j] for j in si],
                "candidate": meta["candidate_id"],
                "pred": consensus[loc_t, si].astype(np.float32),
                "actual": ret_arr[abs_t, si].astype(np.float32),
            }
        )
        sp = Path(meta["signals_file"])
        if sp.exists():
            old_df = pd.read_parquet(sp)
            merged = pd.concat([old_df, new_df], ignore_index=True)
            merged["date"] = pd.to_datetime(merged["date"]).dt.tz_localize(None).dt.normalize()
            merged = merged.drop_duplicates(["date", "ticker", "candidate"], keep="last").sort_values(["date", "ticker"]).reset_index(drop=True)
        else:
            merged = new_df
        _atomic_write_parquet(merged, sp)
        new_dates_list = [dates[i].strftime("%Y-%m-%d") for i in new_idx]
        total_new_days = max(total_new_days, len(new_dates_list))
        strat_results[sid] = {
            "new_dates": new_dates_list,
            "new_rows": int(len(new_df)),
            "status": "INFERRED_NO_RETRAIN",
            "bundle_sha256": meta["bundle_sha256"][:12],
        }
        gc.collect()

    return {
        "status": "INFERRED_OK",
        "latest_closed_date": latest_date_str,
        "inferred_days": total_new_days,
        "retrained": False,
        "llm_calls": 0,
        "runtime_s": round(time.time() - t0, 2),
        "strategies": strat_results,
    }


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    p = argparse.ArgumentParser(description="Zero-retrain frozen model bundles & daily inference.")
    p.add_argument("--export-bundles", action="store_true", help="One-time export of frozen 2026 joblib bundles.")
    p.add_argument("--force-export", action="store_true", help="Force overwrite frozen bundles.")
    p.add_argument("--infer-only", action="store_true", help="Run zero-retrain daily inference on new closed days.")
    args = p.parse_args()
    if args.export_bundles or args.force_export:
        res = export_frozen_model_bundles(force=args.force_export)
        print(json.dumps({k: v for k, v in res.items() if k != "bundles"}, indent=2))
        for sid, b in res["bundles"].items():
            print(f"  bundle {sid}: sha={b['bundle_sha256'][:12]} cutoff={b['train_cutoff']}")
    if args.infer_only or not (args.export_bundles or args.force_export):
        res = infer_latest_closed_days()
        print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
