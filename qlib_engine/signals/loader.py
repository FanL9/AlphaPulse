"""Load AlphaPulse out-of-sample model predictions into Qlib-compatible MultiIndex signals.

Every signal row is indexed by `(datetime, instrument)` where `datetime` is strictly the
**signal generation date** (`signal_date`, i.e., market close T when features are observed).
Execution in Qlib happens on the subsequent trading day (`trade_date = T+1` open) to guarantee
zero look-ahead leakage.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd

from qlib_engine import config as C

# Canonical metadata for the 8 acceptance benchmark models + baseline comparisons
MODEL_CATALOG: dict[str, dict[str, Any]] = {
    "ridge|benchmark": {
        "label": "Ridge Benchmark (24 factors)",
        "model_family": "ridge",
        "feature_set": "benchmark",
        "n_factors": 24,
        "kind": "model_signal",
        "description": "Walk-forward L2 Ridge regression on 24 point-in-time price/volume & SEC LM tone factors.",
    },
    "ridge|enhanced": {
        "label": "Ridge Enhanced (32 factors · Served v1)",
        "model_family": "ridge",
        "feature_set": "enhanced",
        "n_factors": 32,
        "kind": "model_signal",
        "description": "Served production model v1: Ridge on 24 benchmark + 8 Factor Research Agent DSL factors.",
    },
    "lgbm|benchmark": {
        "label": "LightGBM Benchmark (24 factors)",
        "model_family": "lgbm",
        "feature_set": "benchmark",
        "n_factors": 24,
        "kind": "model_signal",
        "description": "Walk-forward LightGBM regressor on the 24 benchmark factors.",
    },
    "lgbm|enhanced": {
        "label": "LightGBM Enhanced (32 factors)",
        "model_family": "lgbm",
        "feature_set": "enhanced",
        "n_factors": 32,
        "kind": "model_signal",
        "description": "Walk-forward LightGBM regressor on 24 benchmark + 8 Factor Research Agent DSL factors.",
    },
    "ensemble|benchmark": {
        "label": "Ensemble Benchmark (24 factors)",
        "model_family": "ensemble",
        "feature_set": "benchmark",
        "n_factors": 24,
        "kind": "model_signal",
        "description": "Equal-weight Ridge + LightGBM + MLP ensemble on the 24 benchmark factors.",
    },
    "ensemble|enhanced": {
        "label": "Ensemble Enhanced (32 factors)",
        "model_family": "ensemble",
        "feature_set": "enhanced",
        "n_factors": 32,
        "kind": "model_signal",
        "description": "Equal-weight Ridge + LightGBM + MLP ensemble on the 32 enhanced factors.",
    },
    "mlp|benchmark": {
        "label": "MLP Benchmark (24 factors)",
        "model_family": "mlp",
        "feature_set": "benchmark",
        "n_factors": 24,
        "kind": "model_signal",
        "description": "Walk-forward neural MLP on the 24 benchmark factors.",
    },
    "mlp|enhanced": {
        "label": "MLP Enhanced (32 factors)",
        "model_family": "mlp",
        "feature_set": "enhanced",
        "n_factors": 32,
        "kind": "model_signal",
        "description": "Walk-forward neural MLP on the 32 enhanced factors.",
    },
    "equal_weight": {
        "label": "Equal Weight (99 S&P 500 Leaders)",
        "model_family": "benchmark",
        "feature_set": "none",
        "n_factors": 0,
        "kind": "passive_benchmark",
        "description": "Periodic equal-weight rebalanced portfolio across all 99 active S&P 500 leaders.",
    },
    "spy": {
        "label": "SPY Benchmark (S&P 500 ETF)",
        "model_family": "benchmark",
        "feature_set": "none",
        "n_factors": 0,
        "kind": "passive_benchmark",
        "description": "Buy-and-hold SPDR S&P 500 ETF Trust (SPY) simulated inside Qlib.",
    },
}


def get_factor_lists() -> dict[str, list[str]]:
    """Return exact factor column lists for benchmark (24) and enhanced (32) feature sets."""
    meta_file = C.MODEL_DIR / "final_model.json"
    if meta_file.exists():
        meta = json.loads(meta_file.read_text(encoding="utf-8"))
        cols = list(meta.get("columns", []))
        bench = [c for c in cols if not c.startswith("agent_")]
        return {"benchmark": bench, "enhanced": cols, "none": []}
    return {"benchmark": [], "enhanced": [], "none": []}


def get_model_catalog(predictions_path: Path = C.TEST_PREDICTIONS_FILE) -> list[dict[str, Any]]:
    factor_lists = get_factor_lists()
    available_cols: set[str] = set()
    if predictions_path.exists():
        df = pd.read_parquet(predictions_path, columns=None)
        available_cols = set(df.columns) - {"fold", "date", "ticker", "y"}

    out = []
    for key, info in MODEL_CATALOG.items():
        if info["kind"] == "model_signal" and available_cols and key not in available_cols:
            continue
        fset = info["feature_set"]
        out.append(
            {
                "id": key,
                **info,
                "factors": factor_lists.get(fset, []),
            }
        )
    return out


def list_available_models(predictions_path: Path = C.TEST_PREDICTIONS_FILE) -> list[str]:
    return [m["id"] for m in get_model_catalog(predictions_path)]


def load_signal_panel(
    model_id: str,
    predictions_path: Path = C.TEST_PREDICTIONS_FILE,
    start_time: str | pd.Timestamp | None = None,
    end_time: str | pd.Timestamp | None = None,
) -> pd.DataFrame:
    """Load raw out-of-sample predictions with columns `['date', 'ticker', 'raw_pred', 'y']`.

    `date` is the strictly point-in-time signal date (market close T).
    """
    if not predictions_path.exists():
        raise FileNotFoundError(f"Predictions file not found: {predictions_path}")
    df = pd.read_parquet(predictions_path)
    # Support BOTH legacy wide format (columns=model_ids) and PIT Lakehouse long format (candidate, pred, actual)
    if "candidate" in df.columns and "pred" in df.columns:
        cand_aliases = [model_id]
        if model_id.startswith("lgbm|"):
            cand_aliases.append(model_id.replace("lgbm|", "lgb|", 1))
        elif model_id.startswith("lgb|"):
            cand_aliases.append(model_id.replace("lgb|", "lgbm|", 1))
        matched = next((c for c in cand_aliases if (df["candidate"] == c).any()), None)
        if matched is None:
            avail = sorted(df["candidate"].dropna().unique().tolist())
            raise KeyError(f"Model '{model_id}' not found in {predictions_path.name}. Available: {avail}")
        sub = df[df["candidate"] == matched].copy()
        y_col = "actual" if "actual" in sub.columns else ("y" if "y" in sub.columns else None)
        out = pd.DataFrame(
            {
                "date": pd.to_datetime(sub["date"]).dt.tz_localize(None).dt.normalize(),
                "ticker": sub["ticker"].astype(str).str.upper(),
                "raw_pred": sub["pred"].astype(float),
                "y": sub[y_col].astype(float) if y_col else float("nan"),
            }
        )
    else:
        col_match = model_id
        if col_match not in df.columns:
            alt = model_id.replace("lgb|", "lgbm|", 1) if model_id.startswith("lgb|") else model_id.replace("lgbm|", "lgb|", 1)
            if alt in df.columns:
                col_match = alt
            else:
                avail = sorted(set(df.columns) - {"fold", "date", "ticker", "y"})
                raise KeyError(f"Model '{model_id}' not found in {predictions_path.name}. Available: {avail}")
        out = df[["date", "ticker", col_match, "y"]].copy()
        out = out.rename(columns={col_match: "raw_pred"})
        out["date"] = pd.to_datetime(out["date"]).dt.tz_localize(None).dt.normalize()
        out["ticker"] = out["ticker"].astype(str).str.upper()
        out["raw_pred"] = out["raw_pred"].astype(float)
        out["y"] = out["y"].astype(float)

    if start_time is not None:
        out = out[out["date"] >= pd.Timestamp(start_time).tz_localize(None).normalize()]
    if end_time is not None:
        out = out[out["date"] <= pd.Timestamp(end_time).tz_localize(None).normalize()]

    out = out.dropna(subset=["raw_pred"]).sort_values(["date", "ticker"]).reset_index(drop=True)
    return out
