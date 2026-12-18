"""Signals of the forward control group: the frozen model bundles with complete, corrected market cap.

The three frozen strategies read the original market cap table, which has no value for the signal day when the daily
task runs. The control group uses the same model files, factors and trading rule; only market cap differs: corrected
share counts (version 2) computed for the signal day itself from the bar that was just stored. Predict only, no refit.

  D:\\DataMining\\.venv\\Scripts\\python.exe -m factor_platform.control_inference
"""
from __future__ import annotations

import json
import logging
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

from factor_platform import dsl
from factor_platform.builtin_factors import _compute_non_dsl_builtins
from factor_platform.market_cap_impact import formulas, predict, z_matrix
from factor_platform.phase4_frozen_inference import HORIZON, REGISTRY_PATH, ROOT, UNIVERSE_ID, _sha256_file
from factor_platform.pit_panel import build_pit_panel
from factor_platform.registry import FactorRegistry, _atomic_write_parquet
from pit_data.catalog import LakehouseCatalog
from pit_data.market_cap import build_pit_market_cap

log = logging.getLogger("factor_platform.control_inference")
CONTROL_DIR = ROOT / "data" / "qlib" / "forward_control"
SIGNALS_DIR = CONTROL_DIR / "signals"
CONFIG_PATH = CONTROL_DIR / "control_config.json"
FIRST_SIGNAL_DAY = "2026-12-17"
MIN_CAP_COVERAGE = 0.95


def load_config() -> dict[str, Any]:
    """The control definition, written once. It pins the same bundles as the frozen strategies."""
    bundles = json.loads(REGISTRY_PATH.read_text(encoding="utf-8"))["bundles"]
    if not CONFIG_PATH.exists():
        doc = {"created_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"), "only_difference": "market cap: version 2 share counts, available for the signal day",
               "first_signal_day": FIRST_SIGNAL_DAY, "pairs": {f"ctl_{sid}": {"frozen": sid, "bundle_sha256": b["bundle_sha256"], "feature_set": b["feature_set"]} for sid, b in bundles.items()}}
        CONTROL_DIR.mkdir(parents=True, exist_ok=True)
        CONFIG_PATH.write_text(json.dumps(doc, indent=2), encoding="utf-8")
    doc = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
    for cid, p in doc["pairs"].items():
        path = Path(bundles[p["frozen"]]["bundle_path"])
        if _sha256_file(path) != p["bundle_sha256"]:
            raise RuntimeError(f"{cid}: model file {path.name} is not the one this control group was defined with")
        p["bundle_path"] = str(path)
    return doc


def signal_path(cid: str) -> Path:
    return SIGNALS_DIR / f"{cid}.parquet"


def run() -> dict[str, Any]:
    cfg, cat = load_config(), LakehouseCatalog()
    last = pd.Timestamp(cat.query_df("SELECT MAX(trade_date) AS d FROM prices_daily")["d"].iloc[0]).normalize()
    stored = {cid: pd.read_parquet(signal_path(cid)) for cid in cfg["pairs"] if signal_path(cid).exists()}
    if len(stored) == len(cfg["pairs"]) and all(pd.to_datetime(d["date"]).max() >= last for d in stored.values()):
        return {"status": "DEDUP_UP_TO_DATE", "signal_day": str(last.date()), "new_days": []}

    now = datetime.now(timezone.utc)
    caps = build_pit_market_cap(cat.read_table("prices_daily"), cat.read_table("fundamentals_pit"), cat.read_table("security_master"), now, f"control_{now:%Y%m%d_%H%M%S}")
    panel = build_pit_panel(UNIVERSE_ID, end_date=str(last.date()), market_cap=caps)
    active = panel.active_mask.to_numpy(dtype=bool)
    cap = panel.fields["mcap"].to_numpy(dtype=float)
    data, special, registry = panel.dsl_data(), _compute_non_dsl_builtins(panel), FactorRegistry()
    z = {fid: dsl.cs_standardize_active(special[fid].reindex(index=panel.dates, columns=panel.securities), panel.active_mask).to_numpy(dtype=np.float32) if fid in special else z_matrix(panel, f, data)
         for fid, f in formulas(registry).items()}
    tickers, secs = np.array([panel.security_to_ticker.get(s, s) for s in panel.securities]), np.array(panel.securities)
    fwd = panel.fwd_ret_exec[HORIZON].to_numpy(dtype=np.float32)
    SIGNALS_DIR.mkdir(parents=True, exist_ok=True)
    new_days: set[str] = set()
    coverage = {}
    for cid, p in cfg["pairs"].items():
        old = stored.get(cid)
        after = pd.to_datetime(old["date"]).max() if old is not None else pd.Timestamp(cfg["first_signal_day"]) - pd.Timedelta(days=1)
        idx = np.flatnonzero(panel.dates > after)
        for i in idx:
            share = float(np.isfinite(cap[i])[active[i]].mean())
            coverage[str(panel.dates[i].date())] = round(share, 4)
            if share < MIN_CAP_COVERAGE:
                raise RuntimeError(f"market cap covers only {share:.1%} of the members on {panel.dates[i].date()}; no control signal written")
        pred = np.where(active[idx], predict(panel, z, joblib.load(p["bundle_path"]), idx), np.nan)
        ti, si = np.nonzero(np.isfinite(pred))
        frame = pd.DataFrame({"date": panel.dates[idx][ti], "ticker": tickers[si], "security_id": secs[si], "candidate": cid, "pred": pred[ti, si].astype(np.float32), "actual": fwd[idx][ti, si]})
        merged = frame if old is None else pd.concat([old, frame], ignore_index=True)
        if merged.duplicated(["date", "ticker"]).any():
            raise RuntimeError(f"{cid}: duplicate signal rows")
        _atomic_write_parquet(merged, signal_path(cid))
        new_days |= {str(d.date()) for d in panel.dates[idx]}
    return {"status": "INFERRED_OK", "signal_day": str(last.date()), "new_days": sorted(new_days), "market_cap_coverage": coverage, "retrained": False, "llm_calls": 0}


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    print(json.dumps(run(), indent=2))
