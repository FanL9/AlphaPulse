"""Phase 5: paired native-Qlib comparison, Base32 vs Base32 + SEC earnings events (run in `.venv-qlib`).

Inputs: signals exported by `python -m factor_platform.phase5_event_study` (`.venv`) and its manifest.

Protocol (identical for both arms; only the feature set differs):
  * Universe `sp500_pit`, Ridge model, same (date, security) prediction cells.
  * Frozen Phase 4 low-turnover strategy (`qlib_engine/configs/phase4_low_turnover_frozen.yaml`, selected on
    2022-2023 Base32 only): rank buffer hold<=30 / buy<=10 / max 2 drops / 2.5% drift band, Top-12 InvVol.
  * 5-day rebalance, 5 start-date offsets (0..4), T close signal -> T+1 open fill,
    10 bp commission per side + 5 bp slippage per side, 10% single / 30% sector caps, $1M.
  * Windows: Dev 2022-01-04..2023-12-29 and retrospective 2024-01-03..2026-12-14. Both were seen in
    earlier phases, so every number here is a retrospective validation, not a forward test.
  * Paired deltas (earnings - base32) per offset, with the exact identity dNet = dGross + cost savings.
  * The offset-0 retrospective runs are also recorded to MLflow (Research Lab experiment history).

Usage:
  D:\\DataMining\\.venv-qlib\\Scripts\\python.exe -m qlib_engine.benchmarks.run_phase5_event_comparison
  ... --no-resume        recompute all runs
  ... --no-mlflow        skip recording the two representative runs
"""
from __future__ import annotations

import argparse
import json
import logging
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from qlib_engine import config as C
from qlib_engine.backtest.runner import _load_qlib_price_matrices, _resolve_universe_provider, ensure_qlib_initialized
from qlib_engine.benchmarks.run_low_turnover_study import (
    FROZEN_YAML_PATH,
    LIVE_BUNDLE_PATH,
    OFFSETS,
    UNIVERSE_ID,
    _MemoizedUniverseProvider,
    _atomic_write_json,
    _load_sid_to_code_map,
    _safe_wilcoxon_p,
    _sha256_file,
)
from qlib_engine.benchmarks.run_phase4_model_and_forward import (
    _load_arm_signal_panel,
    _load_frozen_strategy_cfg,
    _paired_offset_contrast,
    _run_qlib_arm_offset,
    _summarize_5_offsets,
)
from qlib_engine.workflow.schema import BacktestConfig, ExperimentConfig, SignalConfig

log = logging.getLogger("qlib_engine.benchmarks.phase5_events")

ROOT = Path(__file__).resolve().parents[2]
BENCH_DIR = C.BENCHMARKS_DIR
TRAINING_MANIFEST = BENCH_DIR / "phase5_event_training_manifest.json"
CKPT_PATH = BENCH_DIR / "phase5_event_comparison_ckpt.json"
REPORT_PATH = BENCH_DIR / "phase5_event_comparison_report.json"
YAML_DIR = ROOT / "qlib_engine" / "configs" / "experiments"
# Immutable artifacts of the frozen forward strategies / live model (the daily ledger itself keeps updating)
FROZEN_FORWARD_ARTIFACTS = [
    FROZEN_YAML_PATH,
    LIVE_BUNDLE_PATH,
    BENCH_DIR / "phase4_model_training_manifest.json",
]

WINDOWS: dict[str, tuple[str, str]] = {
    "dev_2022_2023": ("2022-01-04", "2023-12-29"),
    "retro_2024_2026": ("2024-01-03", "2026-12-14"),
}
ARM_ORDER = ["base32", "base32_earnings"]


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _load_ckpt(resume: bool) -> dict[str, Any]:
    if resume and CKPT_PATH.exists():
        try:
            return json.loads(CKPT_PATH.read_text(encoding="utf-8"))
        except Exception:
            pass
    return {"runs": {}}


def _experiment_cfg(arm: str, meta: dict[str, Any], offset: int, window: tuple[str, str], snapshot_id: str | None) -> ExperimentConfig:
    sc = _load_frozen_strategy_cfg().model_copy(deep=True)
    sc.rebalance_offset = int(offset)
    return ExperimentConfig(
        experiment_name="alphapulse_phase5_events",
        run_name=f"p5_retro_{arm}_o{offset}",
        description=f"Phase 5 earnings-event comparison: {meta['label']} (offset {offset}, retrospective)",
        universe=UNIVERSE_ID,
        data_snapshot_id=snapshot_id,
        signal=SignalConfig(
            model_id=meta["candidate_id"],
            predictions_file=meta["signals_file"],
            signal_mode="pure_alpha",
            model_version="phase5_ridge",
        ),
        strategy=sc,
        backtest=BacktestConfig(
            start_time=window[0],
            end_time=window[1],
            account=1_000_000.0,
            benchmark="SPY",
            deal_price="open",
            open_cost_bps=10.0,
            close_cost_bps=10.0,
            slippage_bps=5.0,
            signal_shift_days=1,
        ),
        tags={"phase": "phase5_earnings_events", "arm": arm, "offset": str(offset), "validation": "retrospective"},
    )


def run(resume: bool = True, record_mlflow: bool = True) -> dict[str, Any]:
    t_all = time.time()
    if not TRAINING_MANIFEST.exists():
        raise FileNotFoundError(f"Run `python -m factor_platform.phase5_event_study` first ({TRAINING_MANIFEST} missing)")
    manifest = json.loads(TRAINING_MANIFEST.read_text(encoding="utf-8"))
    arms_meta = {k: dict(v, model_family="ridge", feature_set=k) for k, v in manifest["arms"].items()}
    snapshot_id = manifest["protocol"]["lakehouse_snapshot_id"]
    guard_before = {str(p): _sha256_file(p) for p in FROZEN_FORWARD_ARTIFACTS}

    uri = ensure_qlib_initialized()
    uni = _MemoizedUniverseProvider(_resolve_universe_provider(ExperimentConfig(universe=UNIVERSE_ID), uri))
    tickers = sorted(set(uni.sector_map().keys()) | {"SPY"})
    matrices = _load_qlib_price_matrices(tickers, WINDOWS["dev_2022_2023"][0], WINDOWS["retro_2024_2026"][1])
    sid_to_code = _load_sid_to_code_map()
    panels = {arm: _load_arm_signal_panel(arms_meta[arm], sid_to_code) for arm in ARM_ORDER}
    # Same-sample guard: both arms must cover exactly the same (date, ticker) cells
    keys = {arm: set(zip(p["date"], p["ticker"])) for arm, p in panels.items()}
    same_cells = keys["base32"] == keys["base32_earnings"]
    if not same_cells:
        raise RuntimeError("Signal panels of the two arms do not cover identical (date, ticker) cells")

    strat = _load_frozen_strategy_cfg()
    ckpt = _load_ckpt(resume)
    runs = ckpt["runs"]
    for split, window in WINDOWS.items():
        for arm in ARM_ORDER:
            for off in OFFSETS:
                k = f"{split}|{arm}|o{off}"
                if k in runs:
                    continue
                runs[k] = _run_qlib_arm_offset(
                    arm_key=arm,
                    arm_meta=arms_meta[arm],
                    offset=off,
                    strat_template=strat,
                    start_time=window[0],
                    end_time=window[1],
                    split_tag=f"p5_{split}",
                    snapshot_id=snapshot_id,
                    sig_panel=panels[arm],
                    matrices=matrices,
                    uni_provider=uni,
                    keep_nav=(off == 0 and split == "retro_2024_2026"),
                )
                ckpt["updated_at"] = _now_iso()
                _atomic_write_json(CKPT_PATH, ckpt)
                m = runs[k]["metrics"]
                log.info("%s: CAGR %.2f%% Sharpe %.3f Turn %.0f%%", k, m["cagr"] * 100, m["sharpe"], m["annualized_turnover"] * 100)

    sections: dict[str, Any] = {}
    for split in WINDOWS:
        groups = {arm: {"label": arms_meta[arm]["label"], **_summarize_5_offsets(runs, split, arm)} for arm in ARM_ORDER}
        paired = _paired_offset_contrast(
            runs, split_tag=split, lhs_arm="base32_earnings", rhs_arm="base32", label="Earnings events increment (Base32+Earn - Base32)"
        )
        deltas = [paired["per_offset"][str(o)]["delta_cagr"] for o in OFFSETS if str(o) in paired["per_offset"]]
        paired["wilcoxon_p_cagr_5_offsets"] = _safe_wilcoxon_p(deltas)
        paired["note"] = "5 offsets share the same signal, so they are not independent samples; treat the p-value as descriptive."
        sections[split] = {"groups": groups, "paired": paired}

    # YAML + MLflow for the representative offset-0 retrospective runs
    YAML_DIR.mkdir(parents=True, exist_ok=True)
    yamls: dict[str, str] = {}
    mlflow_runs: dict[str, Any] = ckpt.get("mlflow_runs", {})
    for arm in ARM_ORDER:
        cfg = _experiment_cfg(arm, arms_meta[arm], 0, WINDOWS["retro_2024_2026"], snapshot_id)
        yp = YAML_DIR / f"phase5_{arm}_retro_o0.yaml"
        yp.write_text(
            "# AlphaPulse Phase 5 representative run (offset 0, retrospective 2024-01-03..2026-12-14)\n"
            "# Reproduce: D:\\DataMining\\.venv-qlib\\Scripts\\python.exe -m qlib_engine.benchmarks.run_low_turnover_study "
            f"--run-yaml {yp}\n\n" + cfg.to_yaml_str(),
            encoding="utf-8",
        )
        yamls[arm] = str(yp)
        if record_mlflow and arm not in mlflow_runs:
            try:
                from qlib_engine.workflow.experiment import run_recorded_experiment

                res = run_recorded_experiment(cfg)
                batch = runs[f"retro_2024_2026|{arm}|o0"]["metrics"]
                rec_m = res.get("metrics", {}) or {}
                mlflow_runs[arm] = {
                    "run_id": res.get("run_id"),
                    "experiment": cfg.experiment_name,
                    "run_name": cfg.run_name,
                    "cagr_recorded": rec_m.get("cagr"),
                    "cagr_batch": batch["cagr"],
                    "matches_batch": rec_m.get("cagr") is not None and abs(float(rec_m["cagr"]) - batch["cagr"]) < 1e-6,
                }
            except Exception as exc:  # recording is a convenience; the study itself does not depend on it
                mlflow_runs[arm] = {"error": str(exc)[:300]}
    ckpt["mlflow_runs"] = mlflow_runs
    _atomic_write_json(CKPT_PATH, ckpt)

    nav = {arm: runs[f"retro_2024_2026|{arm}|o0"].get("nav_curve") for arm in ARM_ORDER}
    guard_after = {str(p): _sha256_file(p) for p in FROZEN_FORWARD_ARTIFACTS}
    report = {
        "generated_at": _now_iso(),
        "runtime_s": round(time.time() - t_all, 1),
        "llm_budget_spent_cny": 0.0,
        "label": "retrospective validation (2022-2026 already observed in Phases 1-4; not a forward test)",
        "protocol": {
            "universe": UNIVERSE_ID,
            "lakehouse_snapshot_id": snapshot_id,
            "model": manifest["protocol"]["model"],
            "strategy": strat.model_dump(),
            "frozen_strategy_yaml": str(FROZEN_YAML_PATH),
            "offsets": OFFSETS,
            "windows": WINDOWS,
            "costs": {"commission_bps_per_side": 10.0, "slippage_bps_per_side": 5.0},
            "execution": "T close signal -> T+1 open fill",
            "same_cells_verified": same_cells,
            "n_signal_cells": len(keys["base32"]),
        },
        "earnings_feature_spec_sha256": manifest["earnings"]["feature_spec_sha256"],
        "signal_diagnostics": manifest["signal_diagnostics"],
        "sections": sections,
        "nav_curves_retro_o0": nav,
        "reproduce": {
            "signals": "D:\\DataMining\\.venv\\Scripts\\python.exe -m factor_platform.phase5_event_study",
            "backtests": "D:\\DataMining\\.venv-qlib\\Scripts\\python.exe -m qlib_engine.benchmarks.run_phase5_event_comparison",
            "tests": "D:\\DataMining\\.venv\\Scripts\\python.exe -m pytest tests\\factor_platform\\test_phase5_events.py -v",
            "single_runs": yamls,
        },
        "mlflow_runs": mlflow_runs,
        "frozen_forward_untouched": guard_before == guard_after,
    }
    _atomic_write_json(REPORT_PATH, report)
    log.info("Phase 5 comparison report -> %s (%.1fs)", REPORT_PATH, report["runtime_s"])
    return report


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    ap = argparse.ArgumentParser(description="AlphaPulse Phase 5 paired Qlib comparison (Base32 vs Base32 + earnings events)")
    ap.add_argument("--no-resume", action="store_true")
    ap.add_argument("--no-mlflow", action="store_true")
    a = ap.parse_args()
    rep = run(resume=not a.no_resume, record_mlflow=not a.no_mlflow)
    for split, sec in rep["sections"].items():
        print(f"\n== {split} ==")
        for arm, g in sec["groups"].items():
            s = g["offset_5_summary"]
            print(
                f"  {g['label']:40s} NetCAGR {s['cagr']['median']*100:6.2f}% [{s['cagr']['min']*100:6.2f},{s['cagr']['max']*100:6.2f}]"
                f"  Sharpe {s['sharpe']['median']:.3f}  MDD {s['max_drawdown']['median']*100:6.2f}%  Turn {s['annualized_turnover']['median']*100:5.1f}%"
            )
        p = sec["paired"]
        o = p["offset_5_summary"]
        print(
            f"  delta: NetCAGR {o['delta_cagr']['median']*100:+.2f}pp (gross {o['delta_gross_cagr']['median']*100:+.2f}, cost {o['cost_savings_cagr']['median']*100:+.2f})"
            f"  Sharpe {o['delta_sharpe']['median']:+.3f}  wins {p['win_counts']}"
        )


if __name__ == "__main__":
    main()
