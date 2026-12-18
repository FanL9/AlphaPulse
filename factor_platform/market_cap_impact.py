"""What the corrected market cap (version 2) changes in factors and frozen signals. Nothing is retrained or republished.

  D:\\DataMining\\.venv\\Scripts\\python.exe -m factor_platform.market_cap_impact

1. Every registered factor whose formula reads `mcap`: version 1 against version 2 (coverage, ranks, Rank IC).
2. The three frozen model bundles on 2026 sessions. Two effects are kept apart:
   correction   version 2 against version 1 with its last sessions filled (same days, different share counts);
   timeliness   version 1 filled against version 1 as the daily task sees it. The cap table is rebuilt the morning after
                the signal, so the daily task has no market cap for the signal day and these factors count as neutral.

Writes `data/qlib/benchmarks/market_cap_impact.json` and the version 2 signals in `data/qlib/benchmarks/market_cap_v2_signals/`.
The strategies' own signal files are only read.
"""
from __future__ import annotations

import json
import logging
import re
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

from factor_platform import dsl
from factor_platform.builtin_factors import FACTOR_SET_ENHANCED_32, _compute_non_dsl_builtins
from factor_platform.phase4_frozen_inference import HORIZON, REGISTRY_PATH, ROOT, UNIVERSE_ID, _cs_z_np, _load_frozen_deepseek_groups, _predict_days
from factor_platform.pit_panel import PITWidePanel, build_pit_panel
from factor_platform.registry import FactorRegistry, _atomic_write_parquet
from pit_data.catalog import LakehouseCatalog

log = logging.getLogger("factor_platform.market_cap_impact")
OUT = ROOT / "data" / "qlib" / "benchmarks"
SIGNALS_OUT = OUT / "market_cap_v2_signals"
READS_MCAP = re.compile(r"\bmcap\b")
EVAL_START = "2022-01-03"


def formulas(registry: FactorRegistry) -> dict[str, str]:
    out = {fid: str((registry.get_factor(fid) or {}).get("formula", "")) for fid in FACTOR_SET_ENHANCED_32}
    for items in _load_frozen_deepseek_groups().values():
        out.update({x["factor_id"]: x["formula"] for x in items})
    return out


def z_matrix(panel: PITWidePanel, formula: str, data: dict) -> np.ndarray:
    raw = dsl.evaluate(formula, data, mask_output=True).reindex(index=panel.dates, columns=panel.securities)
    return dsl.cs_standardize_active(raw, panel.active_mask).to_numpy(dtype=np.float32)


def row_rank_corr(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    ok = np.isfinite(a) & np.isfinite(b)
    ra, rb = (pd.DataFrame(np.where(ok, x, np.nan)).rank(axis=1) for x in (a, b))
    return ra.corrwith(rb, axis=1).to_numpy()


def compare_factor(a: np.ndarray, b: np.ndarray, raw_a: np.ndarray, raw_b: np.ndarray, fwd: np.ndarray, active: np.ndarray) -> dict[str, Any]:
    """a, b are standardized values of versions 1 and 2; raw_* show coverage before missing values become 0."""
    cells = active & np.isfinite(a) & np.isfinite(b)
    ic_a, ic_b = (pd.Series(row_rank_corr(x, np.where(active, fwd, np.nan))) for x in (a, b))
    return {
        "coverage_v1": float(np.isfinite(raw_a)[active].mean()), "coverage_v2": float(np.isfinite(raw_b)[active].mean()),
        "cells_changed_over_0.1_sd": float((np.abs(a - b)[cells] > 0.1).mean()), "median_daily_rank_corr": float(np.nanmedian(row_rank_corr(a, b))),
        "min_daily_rank_corr": float(np.nanmin(row_rank_corr(a, b))), "rank_ic_v1": float(ic_a.mean()), "rank_ic_v2": float(ic_b.mean()),
    }


def predict(panel: PITWidePanel, z: dict[str, np.ndarray], bundle: dict, idx: np.ndarray) -> np.ndarray:
    """The frozen consensus, exactly as the daily inference computes it."""
    total, count = np.zeros((len(idx), len(panel.securities))), np.zeros((len(idx), len(panel.securities)))
    for sm in bundle["seed_models"].values():
        s = _cs_z_np(0.5 * _cs_z_np(_predict_days(sm["ridge"], panel, z, sm["fids"], idx)) + 0.5 * _cs_z_np(_predict_days(sm["lgbm"], panel, z, sm["fids"], idx)))
        ok = np.isfinite(s)
        total[ok] += s[ok]
        count[ok] += 1
    return _cs_z_np(np.where(count > 0, total / np.maximum(count, 1), np.nan))


def compare_signal(a: np.ndarray, b: np.ndarray, top: int = 10) -> dict[str, Any]:
    ranks = lambda x: np.argsort(-np.where(np.isfinite(x), x, -np.inf), axis=1)[:, :top]
    overlap = np.array([len(set(p) & set(q)) for p, q in zip(ranks(a), ranks(b))])
    c = row_rank_corr(a, b)
    return {"days": len(a), "max_abs_diff": float(np.nanmax(np.abs(a - b))), "median_rank_corr": float(np.nanmedian(c)), "min_rank_corr": float(np.nanmin(c)),
            f"mean_top{top}_overlap": float(overlap.mean()), f"days_top{top}_differs": int((overlap < top).sum())}


def run() -> dict[str, Any]:
    registry, end = FactorRegistry(), str(LakehouseCatalog().get_snapshot("latest")["as_of_cutoff"])
    forms = formulas(registry)
    affected = sorted(f for f, x in forms.items() if READS_MCAP.search(x))
    p1 = build_pit_panel(UNIVERSE_ID, end_date=end, market_cap_version="v1")
    p2 = build_pit_panel(UNIVERSE_ID, end_date=end, market_cap_version="v2")
    if not (p1.securities == p2.securities and p1.dates.equals(p2.dates)):
        raise RuntimeError("the two panels do not cover the same cells")
    active, fwd = p1.active_mask.to_numpy(dtype=bool), p1.fwd_ret_exec[HORIZON].to_numpy(dtype=np.float64)
    d1, d2 = p1.dsl_data(), p2.dsl_data()
    cap = d1["mcap"]
    last_cap = int(np.flatnonzero(cap.notna().any(axis=1))[-1])
    size = p1.raw_close.astype(float) * p1.split_factor.astype(float).cumprod()
    filled = cap.astype(float).copy()
    filled.iloc[last_cap + 1:] = (cap.iloc[last_cap] / size.iloc[last_cap] * size.iloc[last_cap + 1:]).to_numpy()
    d1f = {**d1, "mcap": filled.astype(np.float32)}
    missing_days = [str(d.date()) for d in p1.dates[last_cap + 1:]]
    special = _compute_non_dsl_builtins(p1)
    zs: dict[str, dict[str, np.ndarray]] = {"v1": {}, "v2": {}, "filled": {}}
    for fid, formula in forms.items():
        if fid in special:
            base = dsl.cs_standardize_active(special[fid].reindex(index=p1.dates, columns=p1.securities), p1.active_mask).to_numpy(dtype=np.float32)
        else:
            base = z_matrix(p1, formula, d1)
        zs["v1"][fid] = base
        zs["v2"][fid] = z_matrix(p2, formula, d2) if fid in affected else base
        zs["filled"][fid] = z_matrix(p1, formula, d1f) if fid in affected else base
    window = p1.dates >= pd.Timestamp(EVAL_START)
    factor_rows = {}
    for fid in affected:
        raw = [dsl.evaluate(forms[fid], d, mask_output=True).reindex(index=p1.dates, columns=p1.securities).to_numpy(dtype=float)[window] for d in (d1, d2)]
        factor_rows[fid] = {"formula": forms[fid], "set": "base32" if fid in FACTOR_SET_ENHANCED_32 else "deepseek", **compare_factor(zs["v1"][fid][window], zs["v2"][fid][window], *raw, fwd[window], active[window])}
    # Market cap readers outside the frozen sets
    other = {}
    for fid in ("fv_size", "fv_book_to_market", "fv_earnings_yield", "fv_sales_yield", "fv_cfo_yield", "fv_fcf_yield", "fv_shareholder_yield", "qg_earnings_surprise"):
        if fid in factor_rows:
            continue
        formula = str((registry.get_factor(fid) or {}).get("formula", ""))
        if formula:
            raw = [dsl.evaluate(formula, d, mask_output=True).reindex(index=p1.dates, columns=p1.securities).to_numpy(dtype=float)[window] for d in (d1, d2)]
            other[fid] = {"formula": formula, "set": "not in a frozen strategy", **compare_factor(z_matrix(p1, formula, d1)[window], z_matrix(p2, formula, d2)[window], *raw, fwd[window], active[window])}

    idx = np.flatnonzero(p1.dates >= pd.Timestamp("2026-01-02"))
    meta = json.loads(REGISTRY_PATH.read_text(encoding="utf-8"))["bundles"]
    SIGNALS_OUT.mkdir(parents=True, exist_ok=True)
    tickers = np.array([p1.security_to_ticker.get(s, s) for s in p1.securities])
    signals = {}
    for sid, m in meta.items():
        bundle = joblib.load(m["bundle_path"])
        used = sorted({f for sm in bundle["seed_models"].values() for f in sm["fids"]} & set(affected))
        out = {k: np.where(active[idx], predict(p1, zs[k], bundle, idx), np.nan) for k in ("v1", "v2", "filled")}
        stored = pd.read_parquet(m["signals_file"])
        stored["date"] = pd.to_datetime(stored["date"])
        stored = stored[stored["candidate"] == m["candidate_id"]].pivot(index="date", columns="security_id", values="pred").reindex(index=p1.dates[idx], columns=p1.securities).to_numpy(dtype=float)
        have = np.isfinite(stored).any(axis=1)
        ti, si = np.nonzero(np.isfinite(out["v2"]))
        frame = pd.DataFrame({"date": p1.dates[idx][ti], "ticker": tickers[si], "security_id": np.array(p1.securities)[si], "candidate": m["candidate_id"], "pred": out["v2"][ti, si], "actual": fwd[idx][ti, si]})
        path = SIGNALS_OUT / f"{sid}.parquet"
        _atomic_write_parquet(frame, path)
        order = lambda x: [str(t) for t in tickers[np.argsort(-np.where(np.isfinite(x), x, -np.inf))[:10]]]
        gap = pd.DataFrame(np.abs(out["v1"] - stored), index=p1.dates[idx], columns=tickers).stack()
        signals[sid] = {"market_cap_factors_used": used, "correction_v2_vs_v1_filled": compare_signal(out["v2"], out["filled"]),
                        "timeliness_v1_filled_vs_as_run": {"sessions_without_cap": missing_days, **compare_signal(out["filled"][-len(missing_days):], out["v1"][-len(missing_days):])} if missing_days else None,
                        "v1_rerun_vs_stored": {**compare_signal(out["v1"][have], stored[have]), "median_abs_diff": float(gap.median()), "share_over_0.05_sd": float((gap > 0.05).mean()),
                                               "names_with_largest_gap": gap.groupby(level=1).max().nlargest(12).round(3).to_dict(), "share_over_0.05_by_month": (gap > 0.05).groupby(gap.index.get_level_values(0).strftime("%Y-%m")).mean().round(4).to_dict(),
                                               "latest_day_largest": gap.loc[p1.dates[idx[-1]]].nlargest(8).round(3).to_dict() if have[-1] else None},
                        "latest_signal_day": {"date": str(p1.dates[idx[-1]].date()), "stored_top10": order(stored[-1]) if have[-1] else None, **{f"{n}_top10": order(out[k][-1]) for k, n in (("v1", "v1_as_run"), ("filled", "v1_filled"), ("v2", "v2"))}},
                        "v2_signals_file": str(path)}
        log.info("%s done", sid)
    report = {"window": [EVAL_START, end], "panels": {"v1": p1.snapshot_id, "v2": p2.snapshot_id}, "retrained": False, "llm_calls": 0,
              "market_cap_rows_on_last_day": {"v1": int(d1["mcap"].iloc[-1].notna().sum()), "v2": int(d2["mcap"].iloc[-1].notna().sum())},
              "factors": {**factor_rows, **other}, "signals": signals}
    (OUT / "market_cap_impact.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    return report


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    print(json.dumps(run(), indent=2, ensure_ascii=False))
