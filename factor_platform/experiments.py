"""Fair Benchmark (A-G) & Controlled Ablation Experiment Suite for Phase 3.

Implements strict nested temporal validation:
- `inner_mining_cv` (2011-2021): ONLY data visible to factor mining, ablation search & BH-FDR screening
- `outer_selection_2022_2023` (2022-2023): Untouched during mining; used ONCE to verify bear-market resilience
- `retrospective_validation_2024_2026` (2024-01-02 .. 2026-12-14): Explicitly labeled retrospective validation
  (NOT a virgin holdout because 2024-2026 H2 was already observed in Phases 1-2!)
- `independent_forward_validation` (> 2026-12-14): Post-freeze shadow ledger only; never auto-replaces live model

Runs completely deterministically with ZERO LLM API calls (0 CNY / 0 USD).
"""
from __future__ import annotations

import json
import logging
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from factor_platform import config as C
from factor_platform import dsl
from factor_platform.agent.runner import FactorMiningRunner, MiningConfig
from factor_platform.builtin_factors import (
    FACTOR_SET_BENCHMARK_24,
    FACTOR_SET_ENHANCED_32,
    alpha158_specs,
    load_or_compute_factor,
    register_and_cache_library,
)
from factor_platform.evaluator import FactorEvaluationEngine, apply_bh_fdr, compute_correlation_matrix
from factor_platform.lifecycle import FactorLifecycleManager
from factor_platform.pit_panel import PITWidePanel, build_pit_panel
from factor_platform.qlib_bridge import submit_to_qlib_backtest, train_walkforward_factor_set
from factor_platform.registry import FactorRegistry, utc_now_iso

log = logging.getLogger("factor_platform.experiments")


def evaluate_full_library(
    panel: PITWidePanel,
    registry: FactorRegistry,
    split_tag: str = "inner_mining_cv",
    include_alpha158: bool = True,
    max_workers: int = 4,
) -> dict[str, Any]:
    """Evaluate all non-lazy library factors on `split_tag`, apply BH-FDR, save tearsheets & correlation matrix."""
    t0 = time.time()
    reg_df = registry.list_factors(include_lazy=False)
    if reg_df.empty:
        register_and_cache_library(panel, registry, include_alpha158=include_alpha158)
        reg_df = registry.list_factors(include_lazy=False)

    # Prepare base 32 pool matrices for marginal synergy & redundancy checks
    base_mats: dict[str, pd.DataFrame] = {}
    for fid in FACTOR_SET_ENHANCED_32:
        try:
            base_mats[fid] = load_or_compute_factor(fid, panel, registry)
        except Exception:
            pass

    ev = FactorEvaluationEngine(panel, registry=registry, base_pool_matrices=base_mats)
    rows_to_eval = reg_df.to_dict(orient="records")
    if not include_alpha158:
        rows_to_eval = [r for r in rows_to_eval if r["category"] != "qlib_alpha158"]

    # Evaluate non-Alpha158 factors with full Barra neutralization + marginal synergy;
    # for Alpha158 (158 features), compute full IC decay, deciles, Top-K, NW-HAC, coverage parity, and fast style corr
    eval_results: list[dict[str, Any]] = []
    loaded_for_corr: dict[str, pd.DataFrame] = {}

    def _eval_one(r: dict[str, Any]) -> tuple[dict[str, Any] | None, str, pd.DataFrame | None]:
        fid = str(r["factor_id"])
        cat = str(r["category"])
        try:
            mat = load_or_compute_factor(fid, panel, registry)
        except Exception as exc:
            log.warning("Skipping %s: %s", fid, exc)
            return None, fid, None
        is_a158 = cat == "qlib_alpha158"
        res = ev.evaluate_factor(
            fid,
            mat,
            version=str(r.get("version", "1.0")),
            split_tag=split_tag,
            direction=None,
            compute_neutral=not is_a158,
            compute_marginal=(not is_a158) and (fid not in base_mats),
            compute_all_horizons=True,
        )
        return res, fid, (None if is_a158 else mat)

    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        for idx, (res, fid, mat) in enumerate(pool.map(_eval_one, rows_to_eval)):
            if res is not None:
                eval_results.append(res)
                if mat is not None:
                    loaded_for_corr[fid] = mat
            if (idx + 1) % 40 == 0:
                log.info("Evaluated %d/%d library factors (%.1fs)", idx + 1, len(rows_to_eval), time.time() - t0)

    # Batch Benjamini-Hochberg FDR correction across all evaluated factors
    if eval_results:
        pvals = [r["nw_pvalue"] for r in eval_results]
        qvals, _ = apply_bh_fdr(pvals, alpha=C.FDR_ADMISSION_ALPHA)
        for r, qv in zip(eval_results, qvals):
            r["fdr_qvalue"] = round(float(qv), 6)
        registry.save_evaluations(eval_results)

    # Save pairwise correlation matrix for core non-Alpha158 factors (for Factor Lab heatmap)
    corr_saved = 0
    if loaded_for_corr:
        fids, cmat = compute_correlation_matrix(panel, loaded_for_corr, split_tag=split_tag)
        corr_rows = []
        now = utc_now_iso()
        for i in range(len(fids)):
            for j in range(i, len(fids)):
                corr_rows.append(
                    {
                        "universe_id": panel.universe_id,
                        "snapshot_id": panel.snapshot_id,
                        "split_tag": split_tag,
                        "factor_a": fids[i],
                        "factor_b": fids[j],
                        "rank_corr": float(cmat[i, j]),
                        "ast_similarity": 1.0 if i == j else 0.0,
                        "core_gene_overlap": 1.0 if i == j else 0.0,
                        "computed_at": now,
                    }
                )
        registry.save_correlations(corr_rows)
        corr_saved = len(corr_rows)

    # Run lifecycle health audit on core monitored factors (base 32)
    lm = FactorLifecycleManager(registry)
    health_summary = lm.run_health_audit(panel, base_mats, apply_transitions=False)
    for fid, mat in list(base_mats.items())[:8]:
        lm.log_forward_shadow_snapshot(fid, mat, panel)

    # Coverage-parity audit specifically highlighting filing_sentiment (core99 vs non_core99)
    cov_audit = [
        {
            "factor_id": r["factor_id"],
            "coverage_all": r["coverage_all"],
            "coverage_core99": r["coverage_core99"],
            "coverage_non99": r["coverage_non99"],
            "coverage_gap": r["coverage_gap"],
            "coverage_bias_flag": r["coverage_bias_flag"],
        }
        for r in eval_results
        if r["factor_id"].startswith("fs_") or r["coverage_bias_flag"]
    ]

    return {
        "universe_id": panel.universe_id,
        "snapshot_id": panel.snapshot_id,
        "split_tag": split_tag,
        "evaluated_count": len(eval_results),
        "fdr_significant_q10": sum(r["fdr_qvalue"] <= 0.10 for r in eval_results),
        "coverage_bias_flagged": sum(r["coverage_bias_flag"] for r in eval_results),
        "coverage_audit": cov_audit,
        "corr_pairs_saved": corr_saved,
        "health_summary": {k: health_summary[k] for k in ("total_checked", "healthy", "warn", "critical")},
        "runtime_s": round(time.time() - t0, 2),
    }


def run_ablation_and_benchmark_suite(
    *,
    candidate_budget: int = 60,
    run_qlib_backtests: bool = True,
    seed: int = C.SEED,
) -> dict[str, Any]:
    """Run full Phase 3 deterministic acceptance & ablation experiments on sp500_pit + sector_top9_pit.

    Strict Fairness & Anti-Overfitting Guarantees:
    1. All 5 search variants (`E_random`, `D1_single_ic`, `D2a_pareto_bare`, `D2b_pareto_mem`,
       `D2_pareto_full`) use the EXACT SAME candidate budget (`candidate_budget=60`), same seed base,
       same AST DSL grammar, and strictly see ONLY `inner_mining_cv` (`2011-2021`).
    2. Each ablation run uses an isolated temporary research memory namespace so runs NEVER leak
       memory across ablations or across temporal windows.
    3. Groups A-G are trained via identical Purged Expanding Walk-Forward Ridge + LightGBM + Ensemble
       and evaluated across `outer_selection_2022_2023` and `retrospective_validation_2024_2026`
       with Top-12 (control) + Top-15/20 (expansion) and 10bps fee + 5bps slippage per side.
    """
    t0 = time.time()
    registry = FactorRegistry()
    panel_sp = build_pit_panel(C.PRIMARY_UNIVERSE, use_cache=True)

    # 1. Ensure library & Alpha158 are registered, cached, and evaluated on inner_mining_cv
    reg_info = register_and_cache_library(panel_sp, registry, include_alpha158=True)
    lib_eval = evaluate_full_library(panel_sp, registry, split_tag="inner_mining_cv", include_alpha158=True)

    # Load base 24, base 32, and Alpha158 matrices on sp500_pit
    mats_24 = {fid: load_or_compute_factor(fid, panel_sp, registry) for fid in FACTOR_SET_BENCHMARK_24}
    mats_32 = {fid: load_or_compute_factor(fid, panel_sp, registry) for fid in FACTOR_SET_ENHANCED_32}
    a158_ids = [sp.factor_id for sp in alpha158_specs()]
    mats_a158 = {fid: load_or_compute_factor(fid, panel_sp, registry) for fid in a158_ids}

    # Existing DSL formulas for originality dedup
    reg_df = registry.list_factors(include_lazy=False)
    existing_formulas = [
        (str(r.factor_id), str(r.formula))
        for r in reg_df.itertuples(index=False)
        if str(r.category) not in ("qlib_alpha158", "qlib_alpha360", "ai_mined")
    ]

    # 2. Controlled 5-Way Ablation Mining Study (STRICTLY on `inner_mining_cv` 2011-2021!)
    ablation_specs = [
        ("E_random", "random", ("J1_cross_ic",), False, False),
        ("D1_single_ic", "single_ic", ("J1_cross_ic",), True, True),
        ("D2a_pareto_bare", "pareto", C.DEFAULT_PARETO_OBJECTIVES, False, False),
        ("D2b_pareto_mem", "pareto", C.DEFAULT_PARETO_OBJECTIVES, True, False),
        ("D2_pareto_full", "pareto", C.DEFAULT_PARETO_OBJECTIVES, True, True),
    ]

    ablation_results: dict[str, dict[str, Any]] = {}
    mined_formulas: dict[str, list[dict[str, Any]]] = {}

    for tag, mode, objs, use_mem, use_ucb in ablation_specs:
        # Clean isolated memory per ablation tag via fresh evaluator + non-polluting split tag per ablation
        ev_mine = FactorEvaluationEngine(panel_sp, registry=registry, base_pool_matrices=mats_32)
        mcfg = MiningConfig(
            universe_id=C.PRIMARY_UNIVERSE,
            mode=mode,
            proposer_mode="deterministic",
            objectives=objs,
            use_memory=use_mem,
            use_ucb=use_ucb,
            ablation_tag=tag,
            max_rounds=max(1, candidate_budget // 5),
            candidates_per_round=5,
            max_candidates=candidate_budget,
            seed=seed,
            mining_split_tag="inner_mining_cv",
            mining_cutoff_date=C.INNER_MINING_END,
            persist_memory=(tag == "D2_pareto_full"),  # persist canonical memory for Factor Lab display
            register_accepted=(tag in ("D1_single_ic", "D2_pareto_full", "E_random")),
        )
        # Ensure fresh memory isolation for fair ablation
        runner = FactorMiningRunner(
            panel_sp, registry, ev_mine, mcfg, existing_formulas=existing_formulas
        )
        runner.memory.stats = {f: runner.memory.stats[f].__class__() for f in runner.memory.families}
        runner.memory.failed_gene_counts.clear()
        runner.memory.success_patterns.clear()
        runner.memory.failure_lessons.clear()

        res = runner.run()
        ablation_results[tag] = res
        mined_formulas[tag] = res["selected_subset"]
        log.info(
            "Ablation %-18s: evaluated=%d accepted=%d front0=%d hv=%.4f (%.1fs)",
            tag, res["candidates_evaluated"], res["accepted_count"], res["pareto_front_size"], res["hypervolume"], res["runtime_s"],
        )

    # Helper to compute full-timeline matrices for a mined formula subset on ANY PIT panel
    def _eval_subset_mats(panel: PITWidePanel, subset: list[dict[str, Any]], prefix: str) -> dict[str, pd.DataFrame]:
        d_all = panel.dsl_data()
        out = {}
        for i, item in enumerate(subset, start=1):
            fid = item.get("factor_id") or f"{prefix}_{i:02d}"
            try:
                out[fid] = dsl.evaluate(item["formula"], d_all, mask_output=True)
            except Exception:
                continue
        return out

    # Evaluate selected mined factors fully (with Barra neutralization + full IC decay) for Factor Lab tearsheets
    ev_full = FactorEvaluationEngine(panel_sp, registry=registry, base_pool_matrices=mats_32)
    mined_eval_rows = []
    for tag in ("D1_single_ic", "D2_pareto_full", "E_random"):
        for item in mined_formulas[tag]:
            fid = item.get("factor_id")
            if not fid:
                continue
            mat = dsl.evaluate(item["formula"], panel_sp.dsl_data(), mask_output=True)
            for sp_tag in ("inner_mining_cv", "outer_selection_2022_2023", "retrospective_validation_2024_2026"):
                mined_eval_rows.append(
                    ev_full.evaluate_factor(fid, mat, split_tag=sp_tag, compute_neutral=True, compute_marginal=(sp_tag == "inner_mining_cv"))
                )
    if mined_eval_rows:
        registry.save_evaluations(mined_eval_rows)

    # 3. Fair 7-Group Walk-Forward Comparative Benchmarks on sp500_pit (Primary)
    def _run_universe_benchmarks(panel: PITWidePanel, include_ablations: bool) -> dict[str, Any]:
        m24 = {fid: load_or_compute_factor(fid, panel, registry) for fid in FACTOR_SET_BENCHMARK_24}
        m32 = {fid: load_or_compute_factor(fid, panel, registry) for fid in FACTOR_SET_ENHANCED_32}
        ma158 = {fid: load_or_compute_factor(fid, panel, registry) for fid in a158_ids}

        groups: dict[str, dict[str, pd.DataFrame]] = {
            "A_base_24": m24,
            "B_enhanced_32": m32,
            "C_qlib_alpha158": ma158,
            "D1_single_ic": _eval_subset_mats(panel, mined_formulas["D1_single_ic"], "d1"),
            "D2_pareto_full": _eval_subset_mats(panel, mined_formulas["D2_pareto_full"], "d2"),
            "E_random": _eval_subset_mats(panel, mined_formulas["E_random"], "er"),
        }
        groups["F1_base32_plus_single_ic"] = {**m32, **groups["D1_single_ic"]}
        groups["F2_base32_plus_pareto"] = {**m32, **groups["D2_pareto_full"]}

        if include_ablations:
            m_bare = _eval_subset_mats(panel, mined_formulas["D2a_pareto_bare"], "d2a")
            m_mem = _eval_subset_mats(panel, mined_formulas["D2b_pareto_mem"], "d2b")
            groups["G1_base32_plus_pareto_bare"] = {**m32, **m_bare}
            groups["G2_base32_plus_pareto_mem"] = {**m32, **m_mem}
            groups["G3_base32_plus_random"] = {**m32, **groups["E_random"]}

        bench_out = {}
        for gname, gmats in groups.items():
            if not gmats:
                bench_out[gname] = {"set_name": gname, "n_factors": 0, "error": "empty_factor_set"}
                continue
            bench_out[gname] = train_walkforward_factor_set(
                set_name=gname,
                panel=panel,
                factor_mats=gmats,
                registry=registry,
                top_ks=(C.CONTROL_TOP_K, *C.EXPANSION_TOP_KS),
                seed=seed,
            )
            log.info("Benchmark [%s] %s (%d factors) done in %.1fs", panel.universe_id, gname, len(gmats), bench_out[gname]["runtime_s"])
        return bench_out

    sp500_benchmarks = _run_universe_benchmarks(panel_sp, include_ablations=True)

    # 4. Supplementary Universe Replication: sector_top9_pit
    panel_s9 = build_pit_panel(C.SECONDARY_UNIVERSE, use_cache=True)
    register_and_cache_library(panel_s9, registry, include_alpha158=True)
    sector_top9_benchmarks = _run_universe_benchmarks(panel_s9, include_ablations=False)

    # 5. Native Qlib Engine (:8001) Backtest Verification on sp500_pit (Top-12 control + Top-15/20 expansion)
    qlib_verifications: dict[str, Any] = {}
    if run_qlib_backtests:
        qlib_targets = [
            ("A_base_24", "ensemble|A_base_24", 12),
            ("B_enhanced_32", "ensemble|B_enhanced_32", 12),
            ("C_qlib_alpha158", "ensemble|C_qlib_alpha158", 12),
            ("D1_single_ic", "ensemble|D1_single_ic", 12),
            ("D2_pareto_full", "ensemble|D2_pareto_full", 12),
            ("E_random", "ensemble|E_random", 12),
            ("F1_base32_plus_single_ic", "ensemble|F1_base32_plus_single_ic", 12),
            ("F2_base32_plus_pareto", "ensemble|F2_base32_plus_pareto", 12),
            ("F2_base32_plus_pareto_k15", "ensemble|F2_base32_plus_pareto", 15),
            ("F2_base32_plus_pareto_k20", "ensemble|F2_base32_plus_pareto", 20),
        ]
        for label, model_id, tk in qlib_targets:
            base_key = model_id.split("|", 1)[1]
            sig_file = sp500_benchmarks.get(base_key, {}).get("signals_file")
            if not sig_file or not Path(sig_file).exists():
                continue
            try:
                job = submit_to_qlib_backtest(
                    model_id=model_id,
                    predictions_file=sig_file,
                    universe_id=C.PRIMARY_UNIVERSE,
                    strategy="topk_inv_vol",
                    top_k=tk,
                    start_time="2024-01-03",
                    end_time=C.RETROSPECTIVE_END,
                    run_name=f"p3_{label}",
                )
                qlib_verifications[label] = {
                    "status": job.get("status"),
                    "run_id": job.get("run_id") or (job.get("result", {}).get("run_id") if isinstance(job.get("result"), dict) else None),
                    "top_k": tk,
                    "metrics": job.get("metrics") or (job.get("result", {}).get("metrics") if isinstance(job.get("result"), dict) else None),
                    "error": job.get("error"),
                }
            except Exception as exc:
                qlib_verifications[label] = {"status": "unavailable", "error": str(exc)}

    report = {
        "created_at": utc_now_iso(),
        "proposer_mode": "deterministic_zero_llm",
        "llm_api_cost_cny": 0.0,
        "temporal_protocol": {
            "warmup": f"{C.WARMUP_START} .. {C.WARMUP_END}",
            "inner_mining_cv": f"{C.INNER_MINING_START} .. {C.INNER_MINING_END}",
            "outer_selection_2022_2023": f"{C.OUTER_SELECTION_START} .. {C.OUTER_SELECTION_END}",
            "retrospective_validation_2024_2026": f"{C.RETROSPECTIVE_START} .. {C.RETROSPECTIVE_END} (EXPLICITLY RETROSPECTIVE - H2 2026 seen in Phases 1-2)",
            "independent_forward_validation": f"> {C.RETROSPECTIVE_END} (shadow ledger only; live model NOT replaced)",
        },
        "candidate_budget": candidate_budget,
        "library_registration": reg_info,
        "library_evaluation_inner": lib_eval,
        "ablations": {
            tag: {
                "run_id": r["run_id"],
                "mode": r["mode"],
                "objectives": r["objectives"],
                "candidates_evaluated": r["candidates_evaluated"],
                "accepted_count": r["accepted_count"],
                "pareto_front_size": r["pareto_front_size"],
                "hypervolume": r["hypervolume"],
                "failure_taxonomy": r["failure_taxonomy"],
                "selected_count": len(r["selected_subset"]),
                "selected_formulas": [
                    {
                        "factor_id": c.get("factor_id", c["candidate_id"]),
                        "family": c["family"],
                        "formula": c["formula"],
                        "pareto_rank": c["pareto_rank"],
                        "objective_vector": c["objective_vector"],
                        "metrics": c["metrics"],
                    }
                    for c in r["selected_subset"]
                ],
                "runtime_s": r["runtime_s"],
            }
            for tag, r in ablation_results.items()
        },
        "sp500_pit_benchmarks": sp500_benchmarks,
        "sector_top9_pit_benchmarks": sector_top9_benchmarks,
        "qlib_native_verifications": qlib_verifications,
        "total_runtime_s": round(time.time() - t0, 2),
    }

    out_path = registry.reports_dir / "phase3_experiment_report.json"
    out_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    return report


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    rep = run_ablation_and_benchmark_suite(candidate_budget=60, run_qlib_backtests=True)
    print(f"Saved Phase 3 report -> {C.FACTOR_REPORTS_DIR / 'phase3_experiment_report.json'} in {rep['total_runtime_s']}s")
