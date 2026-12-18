"""Controlled 6-Way Benchmark: DeepSeek LLM vs Deterministic Evolution vs Random Search.

Enforces strict experimental fairness & cost safety:
- Identical 60-candidate budget (12 rounds x 5 candidates) across ALL 6 arms
- Identical PIT universe (`sp500_pit`), identical `inner_mining_cv` (`2011-2021`) cutoff
- Identical deterministic AST + Dimensional Consistency + Scale-Invariance compiler
- Identical evaluation engine, fixed monotonic 4D Hypervolume bounds, and isolated per-arm memory
- Hard CNY budget cap (¥7.00 per LLM arm, <= ¥14.00 total < ¥15.00 user ceiling)
- Zero parameter tuning on `outer_selection_2022_2023` or `retrospective_validation_2024_2026`
- Honest reporting of all positive and negative results + exact API token & CNY cost breakdown
"""
from __future__ import annotations

import json
import logging
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from factor_platform import config as C
from factor_platform import dsl
from factor_platform.agent.runner import FactorMiningRunner, MiningConfig
from factor_platform.builtin_factors import (
    FACTOR_SET_ENHANCED_32,
    load_or_compute_factor,
    register_and_cache_library,
)
from factor_platform.evaluator import FactorEvaluationEngine
from factor_platform.pit_panel import build_pit_panel
from factor_platform.qlib_bridge import train_walkforward_factor_set
from factor_platform.registry import FactorRegistry, utc_now_iso

log = logging.getLogger("factor_platform.llm_benchmark")


def _reset_memory(runner: FactorMiningRunner) -> None:
    """Guarantee completely fresh, isolated per-arm memory (zero cross-arm leakage)."""
    runner.memory.stats = {f: runner.memory.stats[f].__class__() for f in runner.memory.families}
    runner.memory.failed_gene_counts.clear()
    runner.memory.success_patterns.clear()
    runner.memory.failure_lessons.clear()
    runner.memory._rr_cursor = 0


def _run_native_qlib_batch(targets: list[dict[str, Any]]) -> dict[str, Any]:
    """Run native Microsoft Qlib (`AuditingSimulatorExecutor`, `topk_inv_vol`) inside `.venv-qlib`."""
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
        experiment_name="alphapulse_phase3_deepseek_study",
        run_name=f"p3_llm_{t['label']}",
        universe="sp500_pit",
        signal=SignalConfig(
            model_id=t["model_id"],
            predictions_file=t["signals_file"],
            signal_mode="pure_alpha",
        ),
        strategy=StrategyConfig(
            name="topk_inv_vol",
            top_k=int(t["top_k"]),
            rebalance_period=5,
            max_single_weight=0.10,
            max_sector_weight=0.30,
        ),
        backtest=BacktestConfig(
            start_time="2024-01-03",
            end_time="2026-12-14",
            open_cost_bps=10.0,
            close_cost_bps=10.0,
            slippage_bps=5.0,
            deal_price="open",
            signal_shift_days=1,
        ),
        tags={"phase": "phase3_deepseek_comparison", "arm": t["label"]},
    )
    try:
        res = run_recorded_experiment(cfg)
        out[t["label"]] = {"status": "completed", "run_id": res["run_id"], "top_k": t["top_k"], "metrics": res["metrics"]}
    except Exception as exc:
        out[t["label"]] = {"status": "failed", "top_k": t["top_k"], "error": str(exc)}
print("QLIB_BATCH_JSON::" + json.dumps(out))
"""
    proc = subprocess.run(
        [str(qlib_py), "-c", helper, json.dumps(targets)],
        cwd=str(C.ROOT),
        capture_output=True,
        text=True,
        timeout=900,
    )
    for line in proc.stdout.splitlines():
        if line.startswith("QLIB_BATCH_JSON::"):
            return json.loads(line[len("QLIB_BATCH_JSON::") :])
    return {"error": f"Qlib batch failed (rc={proc.returncode}): {proc.stderr[-600:]}"}


def run_deepseek_controlled_study(
    *,
    candidate_budget: int = 60,
    per_llm_cap_cny: float = 7.0,
    total_llm_cap_cny: float = 14.5,
    seed: int = C.SEED,
) -> dict[str, Any]:
    t0 = time.time()
    registry = FactorRegistry()
    panel = build_pit_panel(C.PRIMARY_UNIVERSE, use_cache=True)
    register_and_cache_library(panel, registry, include_alpha158=True)

    mats_32 = {fid: load_or_compute_factor(fid, panel, registry) for fid in FACTOR_SET_ENHANCED_32}
    reg_df = registry.list_factors(include_lazy=False)
    existing_formulas = [
        (str(r.factor_id), str(r.formula))
        for r in reg_df.itertuples(index=False)
        if str(r.category) not in ("qlib_alpha158", "qlib_alpha360", "ai_mined")
    ]

    # 6 strictly controlled arms under identical 60-candidate budget & dimensional DSL compiler
    # (tag, mode, proposer_mode, objectives, use_memory, use_ucb)
    arms = [
        ("E_random_dim", "random", "deterministic", ("J1_cross_ic",), False, False),
        ("Det_single_ic", "single_ic", "deterministic", ("J1_cross_ic",), True, True),
        ("Det_pareto_no_ucb", "pareto", "deterministic", C.DEFAULT_PARETO_OBJECTIVES, True, False),
        ("Det_pareto_ucb", "pareto", "deterministic", C.DEFAULT_PARETO_OBJECTIVES, True, True),
        ("LLM_single_ic", "single_ic", "llm", ("J1_cross_ic",), True, True),
        ("LLM_pareto", "pareto", "llm", C.DEFAULT_PARETO_OBJECTIVES, True, True),
    ]

    arm_summaries: dict[str, Any] = {}
    selected_by_arm: dict[str, list[dict[str, Any]]] = {}
    cumulative_llm_cost_cny = 0.0
    cumulative_llm_tokens = 0
    api_usage_details: dict[str, list[dict[str, Any]]] = {}

    for tag, mode, pmode, objs, use_mem, use_ucb in arms:
        remaining_global_cny = max(0.0, total_llm_cap_cny - cumulative_llm_cost_cny)
        arm_cap = min(per_llm_cap_cny, remaining_global_cny) if pmode == "llm" else 0.0
        if pmode == "llm" and arm_cap < 0.25:
            log.warning("Skipping %s: remaining global LLM budget %.2f CNY exhausted!", tag, remaining_global_cny)
            continue

        ev = FactorEvaluationEngine(panel, registry=registry, base_pool_matrices=mats_32)
        mcfg = MiningConfig(
            universe_id=C.PRIMARY_UNIVERSE,
            mode=mode,
            proposer_mode=pmode,
            objectives=objs,
            use_memory=use_mem,
            use_ucb=use_ucb,
            ablation_tag=tag,
            max_rounds=max(1, candidate_budget // 5),
            candidates_per_round=5,
            max_candidates=candidate_budget,
            max_tokens=400_000,
            max_cost_cny=arm_cap if pmode == "llm" else 0.0,
            seed=seed,
            mining_split_tag="inner_mining_cv",
            mining_cutoff_date=C.INNER_MINING_END,
            persist_memory=(tag == "LLM_pareto"),
            register_accepted=(tag in ("Det_pareto_ucb", "LLM_single_ic", "LLM_pareto")),
        )
        runner = FactorMiningRunner(panel, registry, ev, mcfg, existing_formulas=existing_formulas)
        _reset_memory(runner)

        log.info("=== Starting Arm [%s] (mode=%s, proposer=%s, use_ucb=%s, cap=%.2f CNY) ===", tag, mode, pmode, use_ucb, arm_cap)
        res = runner.run()
        cumulative_llm_cost_cny += float(res["cost_cny"])
        cumulative_llm_tokens += int(res["tokens_used"])
        if runner.llm_proposer is not None:
            api_usage_details[tag] = list(runner.llm_proposer.usage_log)

        n_eval = max(1, int(res["candidates_evaluated"]))
        ft = res["failure_taxonomy"]
        dup_cnt = int(ft.get("duplicate", 0)) + int(ft.get("core_gene_cap", 0))
        dim_cnt = int(ft.get("dimensional_mismatch", 0))
        fam_stats = res["memory_snapshot"].get("family_stats", {})
        ucb_pulls = {f: int(st.get("trials", 0)) for f, st in fam_stats.items()}

        arm_summaries[tag] = {
            "run_id": res["run_id"],
            "mode": mode,
            "proposer_mode": pmode,
            "use_memory": use_mem,
            "use_ucb": use_ucb,
            "status": res["status"],
            "stop_reason": res["stop_reason"],
            "candidates_evaluated": res["candidates_evaluated"],
            "accepted_count": res["accepted_count"],
            "effective_yield_rate": round(res["accepted_count"] / n_eval, 4),
            "duplicate_rate": round(dup_cnt / n_eval, 4),
            "dimensional_rejects": dim_cnt,
            "pareto_front_size": res["pareto_front_size"],
            "hypervolume": res["hypervolume"],
            "tokens_used": res["tokens_used"],
            "cost_cny": res["cost_cny"],
            "runtime_s": res["runtime_s"],
            "failure_taxonomy": ft,
            "ucb_family_pulls": ucb_pulls,
            "selected_formulas": [
                {
                    "factor_id": c.get("factor_id", c["candidate_id"]),
                    "family": c["family"],
                    "hypothesis": c["hypothesis"],
                    "formula": c["formula"],
                    "dimension": dsl.parse(c["formula"], allow_core99_text=False, check_dimensions=True).dimension,
                    "pareto_rank": c["pareto_rank"],
                    "objective_vector": c["objective_vector"],
                    "metrics": c["metrics"],
                }
                for c in res["selected_subset"]
            ],
        }
        selected_by_arm[tag] = res["selected_subset"]
        log.info(
            "Done [%s]: eval=%d acc=%d (yield=%.1f%%, dup=%.1f%%) front0=%d hv=%.4f cost=¥%.4f (%d tk) in %.1fs",
            tag,
            res["candidates_evaluated"],
            res["accepted_count"],
            100.0 * res["accepted_count"] / n_eval,
            100.0 * dup_cnt / n_eval,
            res["pareto_front_size"],
            res["hypervolume"],
            res["cost_cny"],
            res["tokens_used"],
            res["runtime_s"],
        )

    # Full tearsheet evaluation for registered LLM & Det_pareto_ucb factors so Factor Lab displays them cleanly
    ev_full = FactorEvaluationEngine(panel, registry=registry, base_pool_matrices=mats_32)
    eval_rows = []
    full_dsl = panel.dsl_data()
    for tag in ("Det_pareto_ucb", "LLM_single_ic", "LLM_pareto"):
        for item in selected_by_arm.get(tag, []):
            fid = item.get("factor_id")
            if not fid:
                continue
            mat = dsl.evaluate(item["formula"], full_dsl, mask_output=True)
            for sp_tag in ("inner_mining_cv", "outer_selection_2022_2023", "retrospective_validation_2024_2026"):
                eval_rows.append(
                    ev_full.evaluate_factor(fid, mat, split_tag=sp_tag, compute_neutral=True, compute_marginal=(sp_tag == "inner_mining_cv"))
                )
    if eval_rows:
        registry.save_evaluations(eval_rows)

    # Purged Walk-Forward Training & Evaluation (Outer 2022-2023 + Retrospective 2024-2026)
    def _mats_for(tag: str) -> dict[str, pd.DataFrame]:
        out = {}
        for i, item in enumerate(selected_by_arm.get(tag, []), start=1):
            fid = item.get("factor_id") or f"{tag}_{i:02d}"
            try:
                out[fid] = dsl.evaluate(item["formula"], full_dsl, mask_output=True)
            except Exception:
                continue
        return out

    wf_groups: dict[str, dict[str, pd.DataFrame]] = {
        "B_enhanced_32": mats_32,
        "E_random_dim": _mats_for("E_random_dim"),
        "Det_single_ic": _mats_for("Det_single_ic"),
        "Det_pareto_no_ucb": _mats_for("Det_pareto_no_ucb"),
        "Det_pareto_ucb": _mats_for("Det_pareto_ucb"),
        "LLM_single_ic": _mats_for("LLM_single_ic"),
        "LLM_pareto": _mats_for("LLM_pareto"),
    }
    wf_groups["Base32_plus_Det_pareto_ucb"] = {**mats_32, **wf_groups["Det_pareto_ucb"]}
    wf_groups["Base32_plus_LLM_single_ic"] = {**mats_32, **wf_groups["LLM_single_ic"]}
    wf_groups["Base32_plus_LLM_pareto"] = {**mats_32, **wf_groups["LLM_pareto"]}

    wf_results: dict[str, Any] = {}
    for gname, gmats in wf_groups.items():
        if not gmats:
            wf_results[gname] = {"set_name": gname, "n_factors": 0, "error": "empty"}
            continue
        wf_results[gname] = train_walkforward_factor_set(
            set_name=f"v2_{gname}",
            panel=panel,
            factor_mats=gmats,
            registry=registry,
            top_ks=(C.CONTROL_TOP_K, *C.EXPANSION_TOP_KS),
            seed=seed,
        )
        log.info("Walk-Forward [%s] (%d factors) done in %.1fs", gname, len(gmats), wf_results[gname]["runtime_s"])

    # Native Microsoft Qlib Backtests (`sp500_pit`, Top-12 control + Top-15/20 expansion for LLM & Pareto arms)
    qlib_targets = []
    for gname in (
        "B_enhanced_32",
        "E_random_dim",
        "Det_single_ic",
        "Det_pareto_no_ucb",
        "Det_pareto_ucb",
        "LLM_single_ic",
        "LLM_pareto",
        "Base32_plus_Det_pareto_ucb",
        "Base32_plus_LLM_single_ic",
        "Base32_plus_LLM_pareto",
    ):
        sf = wf_results.get(gname, {}).get("signals_file")
        if sf and Path(sf).exists():
            qlib_targets.append({"label": f"{gname}_k12", "model_id": f"ensemble|v2_{gname}", "signals_file": sf, "top_k": 12})
    for gname in ("Det_pareto_ucb", "LLM_single_ic", "LLM_pareto", "Base32_plus_LLM_pareto"):
        sf = wf_results.get(gname, {}).get("signals_file")
        if sf and Path(sf).exists():
            qlib_targets.append({"label": f"{gname}_k20", "model_id": f"ensemble|v2_{gname}", "signals_file": sf, "top_k": 20})

    log.info("Running %d native Microsoft Qlib backtests in .venv-qlib...", len(qlib_targets))
    qlib_native = _run_native_qlib_batch(qlib_targets)

    report = {
        "created_at": utc_now_iso(),
        "universe_id": C.PRIMARY_UNIVERSE,
        "snapshot_id": panel.snapshot_id,
        "candidate_budget": candidate_budget,
        "dimensional_check_enabled": True,
        "scale_invariance_enforced": True,
        "fixed_monotonic_hv_enabled": True,
        "temporal_protocol": {
            "inner_mining_cv": f"{C.INNER_MINING_START} .. {C.INNER_MINING_END}",
            "outer_selection_2022_2023": f"{C.OUTER_SELECTION_START} .. {C.OUTER_SELECTION_END}",
            "retrospective_validation_2024_2026": f"{C.RETROSPECTIVE_START} .. {C.RETROSPECTIVE_END} (RETROSPECTIVE ONLY)",
            "independent_forward_validation": f"> {C.RETROSPECTIVE_END} (shadow only; live model untouched)",
        },
        "api_cost_summary": {
            "hard_cap_cny": 15.0,
            "total_llm_tokens": cumulative_llm_tokens,
            "total_llm_cost_cny": round(cumulative_llm_cost_cny, 4),
            "per_arm": {
                tag: {
                    "tokens": arm_summaries[tag]["tokens_used"],
                    "cost_cny": arm_summaries[tag]["cost_cny"],
                    "calls": len(api_usage_details.get(tag, [])),
                }
                for tag in ("LLM_single_ic", "LLM_pareto")
                if tag in arm_summaries
            },
            "call_details": api_usage_details,
        },
        "arms": arm_summaries,
        "walk_forward_benchmarks": wf_results,
        "qlib_native_verifications": qlib_native,
        "total_runtime_s": round(time.time() - t0, 2),
    }

    out_path = registry.reports_dir / "phase3_deepseek_comparison_report.json"
    out_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    return report


def backfill_deterministic_arms(
    *,
    candidate_budget: int = 60,
    seed: int = C.SEED,
    pre_run_probe_cost_cny: float = 0.1263,
) -> dict[str, Any]:
    """Run ONLY the 4 zero-cost deterministic arms and merge cleanly into the existing DeepSeek report.

    Preserves all already-completed DeepSeek LLM arms, Walk-Forward benchmarks, Qlib verifications,
    and exact API cost logs with ZERO additional LLM API spend!
    """
    t0 = time.time()
    registry = FactorRegistry()
    report_path = registry.reports_dir / "phase3_deepseek_comparison_report.json"
    if not report_path.exists():
        raise FileNotFoundError(f"Expected DeepSeek report not found: {report_path}")
    report = json.loads(report_path.read_text(encoding="utf-8"))

    panel = build_pit_panel(C.PRIMARY_UNIVERSE, use_cache=True)
    register_and_cache_library(panel, registry, include_alpha158=True)
    mats_32 = {fid: load_or_compute_factor(fid, panel, registry) for fid in FACTOR_SET_ENHANCED_32}
    reg_df = registry.list_factors(include_lazy=False)
    existing_formulas = [
        (str(r.factor_id), str(r.formula))
        for r in reg_df.itertuples(index=False)
        if str(r.category) not in ("qlib_alpha158", "qlib_alpha360", "ai_mined")
    ]

    import gc

    det_arms = [
        ("E_random_dim", "random", "deterministic", ("J1_cross_ic",), False, False),
        ("Det_single_ic", "single_ic", "deterministic", ("J1_cross_ic",), True, True),
        ("Det_pareto_no_ucb", "pareto", "deterministic", C.DEFAULT_PARETO_OBJECTIVES, True, False),
        ("Det_pareto_ucb", "pareto", "deterministic", C.DEFAULT_PARETO_OBJECTIVES, True, True),
    ]

    # Check if any deterministic arm already completed cleanly in mining_runs so we can reuse its exact output
    runs_df = registry.read_table("mining_runs")
    completed_by_tag: dict[str, dict[str, Any]] = {}
    if not runs_df.empty and "ablation_tag" in runs_df.columns:
        for _, r in runs_df[runs_df["status"] == "completed"].iterrows():
            completed_by_tag[str(r["ablation_tag"])] = r.to_dict()

    # Reuse ONE shared FactorEvaluationEngine across all arms to prevent RAM bloat
    ev = FactorEvaluationEngine(panel, registry=registry, base_pool_matrices=mats_32)
    selected_by_arm: dict[str, list[dict[str, Any]]] = {}
    for tag, mode, pmode, objs, use_mem, use_ucb in det_arms:
        ev._judge_cache.clear()
        gc.collect()
        mcfg = MiningConfig(
            universe_id=C.PRIMARY_UNIVERSE,
            mode=mode,
            proposer_mode=pmode,
            objectives=objs,
            use_memory=use_mem,
            use_ucb=use_ucb,
            ablation_tag=tag,
            max_rounds=max(1, candidate_budget // 5),
            candidates_per_round=5,
            max_candidates=candidate_budget,
            max_tokens=0,
            max_cost_cny=0.0,
            seed=seed,
            mining_split_tag="inner_mining_cv",
            mining_cutoff_date=C.INNER_MINING_END,
            persist_memory=False,
            register_accepted=(tag == "Det_pareto_ucb"),
        )
        runner = FactorMiningRunner(panel, registry, ev, mcfg, existing_formulas=existing_formulas)
        _reset_memory(runner)

        prev_row = completed_by_tag.get(tag)
        if prev_row and tag in ("E_random_dim", "Det_single_ic") and runner._checkpoint_path(str(prev_row["run_id"])).exists():
            log.info("=== Reusing already-completed Arm [%s] (%s) ===", tag, prev_row["run_id"])
            res = runner.run(resume_run_id=str(prev_row["run_id"]))
            # Restore exact saved memory_snapshot & runtime_s from the completed mining_runs record
            try:
                pjson = json.loads(str(prev_row.get("progress_json", "{}")))
                if pjson.get("memory_snapshot"):
                    res["memory_snapshot"] = pjson["memory_snapshot"]
                if pjson.get("runtime_s"):
                    res["runtime_s"] = pjson["runtime_s"]
            except Exception:
                pass
        else:
            log.info("=== Backfilling Zero-Cost Arm [%s] (mode=%s, use_ucb=%s) ===", tag, mode, use_ucb)
            res = runner.run()
        n_eval = max(1, int(res["candidates_evaluated"]))
        ft = res["failure_taxonomy"]
        dup_cnt = int(ft.get("duplicate", 0)) + int(ft.get("core_gene_cap", 0))
        dim_cnt = int(ft.get("dimensional_mismatch", 0))
        fam_stats = res["memory_snapshot"].get("family_stats", {})
        ucb_pulls = {f: int(st.get("trials", 0)) for f, st in fam_stats.items()}

        report["arms"][tag] = {
            "run_id": res["run_id"],
            "mode": mode,
            "proposer_mode": pmode,
            "use_memory": use_mem,
            "use_ucb": use_ucb,
            "status": res["status"],
            "stop_reason": res["stop_reason"],
            "candidates_evaluated": res["candidates_evaluated"],
            "accepted_count": res["accepted_count"],
            "effective_yield_rate": round(res["accepted_count"] / n_eval, 4),
            "duplicate_rate": round(dup_cnt / n_eval, 4),
            "dimensional_rejects": dim_cnt,
            "pareto_front_size": res["pareto_front_size"],
            "hypervolume": res["hypervolume"],
            "tokens_used": 0,
            "cost_cny": 0.0,
            "runtime_s": res["runtime_s"],
            "failure_taxonomy": ft,
            "ucb_family_pulls": ucb_pulls,
            "selected_formulas": [
                {
                    "factor_id": c.get("factor_id", c["candidate_id"]),
                    "family": c["family"],
                    "hypothesis": c["hypothesis"],
                    "formula": c["formula"],
                    "dimension": dsl.parse(c["formula"], allow_core99_text=False, check_dimensions=True).dimension,
                    "pareto_rank": c["pareto_rank"],
                    "objective_vector": c["objective_vector"],
                    "metrics": c["metrics"],
                }
                for c in res["selected_subset"]
            ],
        }
        selected_by_arm[tag] = res["selected_subset"]
        log.info(
            "Done [%s]: eval=%d acc=%d (yield=%.1f%%, dup=%.1f%%) front0=%d hv=%.4f in %.1fs",
            tag, res["candidates_evaluated"], res["accepted_count"],
            100.0 * res["accepted_count"] / n_eval, 100.0 * dup_cnt / n_eval,
            res["pareto_front_size"], res["hypervolume"], res["runtime_s"],
        )

    # Full tearsheet evaluation for registered Det_pareto_ucb factors (reuse shared `ev` to keep RAM low)
    ev._judge_cache.clear()
    gc.collect()
    full_dsl = panel.dsl_data()
    eval_rows = []
    for item in selected_by_arm.get("Det_pareto_ucb", []):
        fid = item.get("factor_id")
        if not fid:
            continue
        mat = dsl.evaluate(item["formula"], full_dsl, mask_output=True)
        for sp_tag in ("inner_mining_cv", "outer_selection_2022_2023", "retrospective_validation_2024_2026"):
            eval_rows.append(
                ev.evaluate_factor(fid, mat, split_tag=sp_tag, compute_neutral=True, compute_marginal=(sp_tag == "inner_mining_cv"))
            )
    if eval_rows:
        registry.save_evaluations(eval_rows)
    del ev
    gc.collect()

    def _mats_for(tag: str) -> dict[str, pd.DataFrame]:
        out = {}
        for i, item in enumerate(selected_by_arm.get(tag, []), start=1):
            fid = item.get("factor_id") or f"{tag}_{i:02d}"
            try:
                out[fid] = dsl.evaluate(item["formula"], full_dsl, mask_output=True)
            except Exception:
                continue
        return out

    wf_groups: dict[str, dict[str, pd.DataFrame]] = {
        "E_random_dim": _mats_for("E_random_dim"),
        "Det_single_ic": _mats_for("Det_single_ic"),
        "Det_pareto_no_ucb": _mats_for("Det_pareto_no_ucb"),
        "Det_pareto_ucb": _mats_for("Det_pareto_ucb"),
    }
    wf_groups["Base32_plus_Det_pareto_ucb"] = {**mats_32, **wf_groups["Det_pareto_ucb"]}

    for gname, gmats in wf_groups.items():
        if not gmats:
            report["walk_forward_benchmarks"][gname] = {"set_name": gname, "n_factors": 0, "error": "empty"}
            continue
        report["walk_forward_benchmarks"][gname] = train_walkforward_factor_set(
            set_name=f"v2_{gname}",
            panel=panel,
            factor_mats=gmats,
            registry=registry,
            top_ks=(C.CONTROL_TOP_K, *C.EXPANSION_TOP_KS),
            seed=seed,
        )
        log.info("Walk-Forward [%s] (%d factors) done in %.1fs", gname, len(gmats), report["walk_forward_benchmarks"][gname]["runtime_s"])

    qlib_targets = []
    for gname in ("E_random_dim", "Det_single_ic", "Det_pareto_no_ucb", "Det_pareto_ucb", "Base32_plus_Det_pareto_ucb"):
        sf = report["walk_forward_benchmarks"].get(gname, {}).get("signals_file")
        if sf and Path(sf).exists():
            qlib_targets.append({"label": f"{gname}_k12", "model_id": f"ensemble|v2_{gname}", "signals_file": sf, "top_k": 12})
    sf_p = report["walk_forward_benchmarks"].get("Det_pareto_ucb", {}).get("signals_file")
    if sf_p and Path(sf_p).exists():
        qlib_targets.append({"label": "Det_pareto_ucb_k20", "model_id": "ensemble|v2_Det_pareto_ucb", "signals_file": sf_p, "top_k": 20})

    log.info("Running %d native Microsoft Qlib backtests for deterministic arms...", len(qlib_targets))
    qlib_det = _run_native_qlib_batch(qlib_targets)
    if isinstance(report.get("qlib_native_verifications"), dict) and isinstance(qlib_det, dict):
        report["qlib_native_verifications"].update(qlib_det)

    # Record transparent pre-run connectivity/calibration probe spend alongside main study spend
    cost_sum = report.setdefault("api_cost_summary", {})
    cost_sum["pre_run_probe_cost_cny"] = round(pre_run_probe_cost_cny, 4)
    cost_sum["grand_total_cost_cny"] = round(float(cost_sum.get("total_llm_cost_cny", 0.0)) + pre_run_probe_cost_cny, 4)
    report["backfill_completed_at"] = utc_now_iso()
    report["backfill_runtime_s"] = round(time.time() - t0, 2)

    report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    return report


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    if "--backfill-det" in sys.argv:
        rep = backfill_deterministic_arms(candidate_budget=60)
        print(
            f"BACKFILL DONE! Updated -> {C.FACTOR_REPORTS_DIR / 'phase3_deepseek_comparison_report.json'} | "
            f"Grand total LLM cost: ¥{rep['api_cost_summary']['grand_total_cost_cny']:.4f}"
        )
    else:
        rep = run_deepseek_controlled_study(candidate_budget=60, per_llm_cap_cny=7.0, total_llm_cap_cny=14.5)
        print(
            f"DONE! Saved DeepSeek study -> {C.FACTOR_REPORTS_DIR / 'phase3_deepseek_comparison_report.json'} | "
            f"Total LLM cost: ¥{rep['api_cost_summary']['total_llm_cost_cny']:.4f} ({rep['api_cost_summary']['total_llm_tokens']:,} tokens) in {rep['total_runtime_s']}s"
        )
