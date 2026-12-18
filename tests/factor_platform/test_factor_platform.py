"""Comprehensive Automated Test Suite for Phase 3 AI Factor Research Platform.

Verifies:
1. AST DSL safety, zero-lookahead enforcement, Core-Gene deduplication & core99-text blocking
2. Dynamic active-universe masking & 2D PIT sector neutralization
3. Future-data perturbation invariance (strict zero leakage)
4. Temporal isolation of Agent Research Memory across split boundaries
5. Coverage-parity bias audit (core99 vs non_core99)
6. Statistical engines (Newey-West HAC, Block Bootstrap, Benjamini-Hochberg FDR, Barra neutralization)
7. Pareto multi-objective non-dominated sorting, crowding distance & hypervolume monotonicity
8. Deterministic mining pause/resume checkpointing & zero-LLM reproducibility
9. Factor lifecycle state machine & audit trail preservation
10. FastAPI `/api/factors/*` routes & paid-LLM safety gate
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from factor_platform import config as C
from factor_platform import dsl
from factor_platform.agent.memory import ResearchMemoryManager
from factor_platform.agent.runner import FactorMiningRunner, MiningConfig
from factor_platform.evaluator import (
    FactorEvaluationEngine,
    apply_bh_fdr,
    barra_neutralize_panel,
    block_bootstrap_ci,
    newey_west_mean_test,
    row_spearman,
)
from factor_platform.lifecycle import FactorLifecycleManager
from factor_platform.multi_objective import (
    compute_hypervolume,
    crowding_distance,
    fast_non_dominated_sort,
    rank_candidates_pareto,
    select_pareto_subset,
)
from factor_platform.pit_panel import PITWidePanel, build_pit_panel
from factor_platform.registry import FactorRegistry


# ------------------------------------------------------------------ 1. AST Safety & Core-Gene Dedup
def test_dsl_security_and_lookahead_blocking():
    unsafe_cases = [
        "__import__('os').system('echo pwn')",
        "close.shift(-1)",
        "delay(close, -5)",
        "delay(close, 0)",
        "delta(close, -1)",
        "ts_mean(close, 1)",
        "ts_mean(close, 500)",
        "eval('close')",
        "lambda x: x",
        "1 + 2",
        "ts_mean(close, d=5)",
    ]
    for expr in unsafe_cases:
        with pytest.raises(dsl.FormulaError):
            dsl.parse(expr, allow_core99_text=False)

    # core99_text_subset fields blocked when allow_core99_text=False
    with pytest.raises(dsl.FormulaError):
        dsl.parse("sector_neutral(lm_net_tone)", allow_core99_text=False)

    # Allowed when explicitly requested (e.g., for bias auditing)
    p_text = dsl.parse("sector_neutral(lm_net_tone)", allow_core99_text=True)
    assert p_text.uses_core99_text is True


def test_core_gene_catches_v5_structural_clustering():
    f1 = "sector_neutral(rank(cfo / assets) * rank(-ts_sum(ret_overnight, 5)))"
    f2 = "sector_neutral(rank(cfo / assets) * rank(1 / mcap))"
    p1 = dsl.parse(f1, allow_core99_text=False)
    p2 = dsl.parse(f2, allow_core99_text=False)
    assert "ratio:cfo/assets" in p1.core_genes
    assert "ratio:cfo/assets" in p2.core_genes
    # Subtree Jaccard alone was low (< 0.35), yet Core-Gene overlap cleanly detects shared kernel!
    assert dsl.subtree_similarity(p1, p2) < 0.35
    assert dsl.core_gene_overlap(p1, p2) >= 0.50


# ------------------------------------------------------------------ 2. Dynamic Mask & 2D PIT Sectors
def test_active_mask_and_2d_pit_sector_neutralization():
    dates = pd.date_range("2020-01-01", periods=5, freq="B")
    secs = ["S0", "S1", "S2", "S3"]
    # Stock S3 is INACTIVE (delisted/non-member) with extreme outlier 1e6; must NOT pollute ranks or means!
    x = pd.DataFrame(
        [
            [10.0, 20.0, 100.0, 1e6],
            [10.0, 20.0, 100.0, 1e6],
            [10.0, 20.0, 100.0, 1e6],
            [10.0, 20.0, 100.0, 1e6],
            [10.0, 20.0, 100.0, 1e6],
        ],
        index=dates,
        columns=secs,
    )
    active_mask = pd.DataFrame(
        [[True, True, True, False]] * 5,
        index=dates,
        columns=secs,
    )
    # 2D sector matrix: S2 switches from Tech (day 0-1) to CommServices (day 2-4)!
    sectors_2d = pd.DataFrame(
        [
            ["Tech", "Tech", "Tech", "Tech"],
            ["Tech", "Tech", "Tech", "Tech"],
            ["Tech", "Tech", "Comm", "Comm"],
            ["Tech", "Tech", "Comm", "Comm"],
            ["Tech", "Tech", "Comm", "Comm"],
        ],
        index=dates,
        columns=secs,
    )
    data = {
        "close": x,
        dsl.ACTIVE_MASK_KEY: active_mask,
        dsl.SECTORS_2D_KEY: sectors_2d,
    }
    sn = dsl.evaluate("sector_neutral(close)", data, mask_output=True)
    # Inactive S3 must be strictly NaN everywhere
    assert sn["S3"].isna().all()
    # On day 0: Tech has {10, 20, 100} -> mean = 43.3333 -> S0 = -33.3333
    assert np.isclose(sn.iloc[0]["S0"], 10.0 - 130.0 / 3.0, atol=1e-3)
    # On day 2: S2 switched to Comm -> Tech has {10, 20} (mean=15 -> S0=-5), Comm has {100} (mean=100 -> S2=0)
    assert np.isclose(sn.iloc[2]["S0"], -5.0, atol=1e-4)
    assert np.isclose(sn.iloc[2]["S2"], 0.0, atol=1e-4)

    rk = dsl.evaluate("rank(close)", data, mask_output=True)
    assert rk["S3"].isna().all()
    assert np.isclose(rk.iloc[0]["S2"], 1.0, atol=1e-4)  # S2 is highest among active members despite S3=1e6!


# ------------------------------------------------------------------ 3. Future Perturbation Invariance
def test_future_data_perturbation_invariance():
    panel = build_pit_panel(C.PRIMARY_UNIVERSE, use_cache=True)
    formula = "sector_neutral(rank(cfo / assets) - rank(ts_std(returns, 60)))"
    cutoff = pd.Timestamp(C.INNER_MINING_END)

    val_orig = dsl.evaluate(formula, panel.dsl_data(), mask_output=True)
    hist_orig = val_orig.loc[val_orig.index <= cutoff].to_numpy(dtype=np.float64)

    # Severely corrupt ALL fields strictly after 2021-12-31
    corrupted = {}
    for k, v in panel.dsl_data().items():
        if isinstance(v, pd.DataFrame) and k not in (dsl.ACTIVE_MASK_KEY, dsl.SECTORS_2D_KEY):
            c = v.copy()
            c.loc[c.index > cutoff] = c.loc[c.index > cutoff] * 999.0 + 12345.0
            corrupted[k] = c
        else:
            corrupted[k] = v

    val_pert = dsl.evaluate(formula, corrupted, mask_output=True)
    hist_pert = val_pert.loc[val_pert.index <= cutoff].to_numpy(dtype=np.float64)

    # Every historical value <= 2021-12-31 must be byte-for-byte / float-exact identical!
    np.testing.assert_allclose(
        np.nan_to_num(hist_orig, nan=-9999.0),
        np.nan_to_num(hist_pert, nan=-9999.0),
        rtol=0.0,
        atol=1e-6,
    )


# ------------------------------------------------------------------ 4. Temporal Isolation of Research Memory
def test_research_memory_temporal_isolation(tmp_path: Path):
    reg = FactorRegistry(root=tmp_path)
    reg.add_memory(
        universe_id="sp500_pit", split_tag="inner_mining_cv", max_data_date="2021-12-31",
        family="downside_tail_risk", pattern_type="success_mechanism", core_genes=["g1"],
        summary="Inner lesson 2021", evidence_ids=["c1"],
    )
    reg.add_memory(
        universe_id="sp500_pit", split_tag="outer_selection_2022_2023", max_data_date="2023-12-29",
        family="downside_tail_risk", pattern_type="failure_antipattern", core_genes=["g2"],
        summary="Outer lesson 2023 (MUST NOT LEAK)", evidence_ids=["c2"],
    )
    reg.add_memory(
        universe_id="sp500_pit", split_tag="retrospective_validation_2024_2026", max_data_date="2026-12-14",
        family="downside_tail_risk", pattern_type="failure_antipattern", core_genes=["g3"],
        summary="Retro lesson 2026 (MUST NOT LEAK)", evidence_ids=["c3"],
    )

    inner_mem = reg.query_memory("sp500_pit", cutoff_date="2021-12-31")
    assert len(inner_mem) == 1
    assert inner_mem.iloc[0]["summary"] == "Inner lesson 2021"

    # Mining runner must hard-reject any mining_cutoff_date > INNER_MINING_END
    panel = build_pit_panel(C.PRIMARY_UNIVERSE, use_cache=True)
    ev = FactorEvaluationEngine(panel, registry=reg)
    with pytest.raises(ValueError, match="Temporal violation"):
        FactorMiningRunner(
            panel, reg, ev, MiningConfig(mining_cutoff_date="2023-12-29", max_candidates=5)
        )


# ------------------------------------------------------------------ 5. Coverage-Parity Bias Detection
def test_coverage_parity_detects_core99_text_bias(tmp_path: Path):
    panel = build_pit_panel(C.PRIMARY_UNIVERSE, use_cache=True)
    reg = FactorRegistry(root=tmp_path)
    ev = FactorEvaluationEngine(panel, registry=reg)

    lm_res = ev.evaluate_factor(
        "fs_lm_net_tone",
        panel.fields["lm_net_tone"],
        split_tag="inner_mining_cv",
        compute_neutral=False,
        compute_marginal=False,
        compute_all_horizons=False,
    )
    assert lm_res["coverage_core99"] > 0.90
    assert lm_res["coverage_non99"] < 0.05
    assert lm_res["coverage_gap"] > 0.85
    assert lm_res["coverage_bias_flag"] is True

    px_res = ev.evaluate_factor(
        "pv_ret_1d",
        panel.fields["returns"],
        split_tag="inner_mining_cv",
        compute_neutral=False,
        compute_marginal=False,
        compute_all_horizons=False,
    )
    assert px_res["coverage_gap"] < 0.05
    assert px_res["coverage_bias_flag"] is False


# ------------------------------------------------------------------ 6. Statistical Primitives & Barra Neutralization
def test_statistical_rigor_and_barra_neutralization():
    rng = np.random.default_rng(42)
    # Strong persistent signal vs pure noise
    sig = 0.03 + 0.04 * rng.standard_normal(500)
    noise = 0.04 * rng.standard_normal(500)
    t_sig, p_sig, _ = newey_west_mean_test(sig, maxlags=5)
    t_noi, p_noi, _ = newey_west_mean_test(noise, maxlags=5)
    assert t_sig > 5.0 and p_sig < 1e-4
    assert p_noi > 0.05

    lo, hi = block_bootstrap_ci(sig, block_len=10, n_draws=200, seed=42)
    assert lo > 0.015 and hi > lo

    pvals = np.array([0.0001, 0.002, 0.04, 0.30, 0.70, 0.90])
    qvals, rej = apply_bh_fdr(pvals, alpha=0.10)
    assert np.all(qvals >= pvals - 1e-12)
    assert bool(rej[0]) is True and bool(rej[-1]) is False

    # Barra neutralization should drive correlation with size/beta styles to ~0
    t_len, n_s = 30, 120
    sec_codes = rng.integers(0, 5, size=(t_len, n_s))
    beta = rng.standard_normal((t_len, n_s))
    size = rng.standard_normal((t_len, n_s))
    raw_f = 0.7 * beta - 0.5 * size + 0.3 * rng.standard_normal((t_len, n_s))
    neut = barra_neutralize_panel(raw_f, sec_codes, n_sectors=5, style_arrays=[beta, size])
    c_before = abs(float(np.nanmean(row_spearman(raw_f, beta))))
    c_after = abs(float(np.nanmean(row_spearman(neut, beta))))
    assert c_before > 0.50
    assert c_after < 0.08


# ------------------------------------------------------------------ 7. Pareto Multi-Objective Sorting & Hypervolume
def test_pareto_non_dominated_sorting_and_hypervolume():
    # A=(1,0), B=(0.7,0.7), C=(0,1) form Front 0; D=(0.3,0.3) is dominated by B -> Front 1
    cands = [
        {"candidate_id": "A", "objective_vector": {"J2_topk_excess": 1.0, "J4_net_efficiency": 0.0}},
        {"candidate_id": "B", "objective_vector": {"J2_topk_excess": 0.7, "J4_net_efficiency": 0.7}},
        {"candidate_id": "C", "objective_vector": {"J2_topk_excess": 0.0, "J4_net_efficiency": 1.0}},
        {"candidate_id": "D", "objective_vector": {"J2_topk_excess": 0.3, "J4_net_efficiency": 0.3}},
    ]
    ranked = rank_candidates_pareto(cands, objectives=("J2_topk_excess", "J4_net_efficiency"))
    rmap = {c["candidate_id"]: c for c in ranked}
    assert rmap["A"]["pareto_rank"] == 0
    assert rmap["B"]["pareto_rank"] == 0
    assert rmap["C"]["pareto_rank"] == 0
    assert rmap["D"]["pareto_rank"] == 1
    assert rmap["A"]["crowding_distance"] == 9999.0  # boundary specialist preserved!

    # Hypervolume increases monotonically when adding an undominated superior point
    m1 = np.array([[0.5, 0.2], [0.2, 0.5]])
    m2 = np.array([[0.5, 0.2], [0.2, 0.5], [0.6, 0.6]])
    hv1 = compute_hypervolume(m1, ref_point=np.zeros(2), upper_point=np.ones(2))
    hv2 = compute_hypervolume(m2, ref_point=np.zeros(2), upper_point=np.ones(2))
    assert hv2 > hv1

    sub = select_pareto_subset(cands, objectives=("J2_topk_excess", "J4_net_efficiency"), max_k=2)
    assert len(sub) == 2
    assert all(c["pareto_rank"] == 0 for c in sub)


# ------------------------------------------------------------------ 8. Pause/Resume Checkpointing & Zero-LLM Reproducibility
def test_deterministic_mining_pause_resume_and_zero_cost(tmp_path: Path):
    panel = build_pit_panel(C.PRIMARY_UNIVERSE, use_cache=True)
    reg = FactorRegistry(root=tmp_path)
    ev = FactorEvaluationEngine(panel, registry=reg)

    # Pause immediately after round 1
    cfg = MiningConfig(
        mode="pareto", proposer_mode="deterministic", ablation_tag="test_ckpt",
        max_rounds=2, candidates_per_round=2, max_candidates=4, seed=123,
        persist_memory=True, register_accepted=False,
    )
    runner = FactorMiningRunner(panel, reg, ev, cfg)

    def _pause_after_r1(prog: dict):
        if prog["round"] >= 1:
            runner.request_pause()

    runner.progress_cb = _pause_after_r1
    res1 = runner.run()
    assert res1["status"] == "paused"
    assert res1["candidates_evaluated"] == 2
    assert res1["tokens_used"] == 0 and res1["cost_cny"] == 0.0

    # Resume same run_id and complete round 2
    runner2 = FactorMiningRunner(panel, reg, ev, cfg)
    res2 = runner2.run(resume_run_id=res1["run_id"])
    assert res2["status"] == "completed"
    assert res2["candidates_evaluated"] == 4
    assert res2["tokens_used"] == 0 and res2["cost_cny"] == 0.0


# ------------------------------------------------------------------ 9. Lifecycle State Machine
def test_lifecycle_state_machine_and_audit_trail(tmp_path: Path):
    reg = FactorRegistry(root=tmp_path)
    reg.register_factor(
        factor_id="test_fac_1", name="Test Factor", category="custom",
        formula="sector_neutral(returns)", economic_logic="Unit test",
        data_sources=["prices_daily"], lifecycle_state="Candidate",
    )
    lm = FactorLifecycleManager(reg)
    lm.transition("test_fac_1", "Evaluating", reason="Entered screening")
    lm.transition("test_fac_1", "Validated", reason="Passed BH-FDR")
    lm.transition("test_fac_1", "Monitoring", reason="Shadow monitoring")
    lm.transition("test_fac_1", "Degraded", reason="Rolling IC decayed 65%")
    lm.transition("test_fac_1", "Retired", reason="Persistent 504d sign flip")

    cur = reg.get_factor("test_fac_1")
    assert cur is not None and cur["lifecycle_state"] == "Retired"
    evts = reg.read_table("factor_lifecycle_events")
    assert len(evts) == 5
    assert list(evts["to_state"]) == ["Evaluating", "Validated", "Monitoring", "Degraded", "Retired"]


# ------------------------------------------------------------------ 10. FastAPI Factor Lab Routes & Paid-LLM Lock
def test_fastapi_factor_routes_and_llm_guard():
    from fastapi.testclient import TestClient
    from backend.main import app

    client = TestClient(app)
    r_ov = client.get("/api/factors/overview")
    assert r_ov.status_code == 200
    assert "temporal_governance" in r_ov.json()

    r_gr = client.get("/api/factors/grammar")
    assert r_gr.status_code == 200
    assert "pit_full_fields" in r_gr.json()

    r_exp = client.get("/api/factors/experiments/report")
    assert r_exp.status_code == 200
    assert "available" in r_exp.json()

    r_rob = client.get("/api/factors/robustness/report")
    assert r_rob.status_code == 200
    assert "available" in r_rob.json()

    r_corr = client.get("/api/factors/correlations?max_factors=10")
    assert r_corr.status_code == 200
    assert "matrix" in r_corr.json()

    # Unsafe custom formula must return 400
    r_bad = client.post("/api/factors/custom/evaluate", json={"formula": "delay(close, -1)"})
    assert r_bad.status_code == 400

    # Paid LLM mining must be blocked with 403 unless ALLOW_PAID_LLM_MINING=1
    r_llm = client.post("/api/factors/mining/start", json={"mode": "pareto", "proposer_mode": "llm"})
    assert r_llm.status_code == 403


# ------------------------------------------------------------------ 11. Dimensional Consistency & Scale Invariance
def test_dimensional_consistency_blocks_mixed_units_and_raw_scale():
    from factor_platform.builtin_factors import BUILTIN_DSL_SPECS
    from factor_platform.agent.memory import RESEARCH_FAMILIES

    # All built-in formulas and research family templates must pass dimensional & scale-invariance checks
    for sp in BUILTIN_DSL_SPECS:
        p = dsl.parse(sp.formula, allow_core99_text=True, check_dimensions=True, require_scale_invariant=True)
        assert p.dimension not in dsl.EXTENSIVE_SCALE_UNITS
    for fam, info in RESEARCH_FAMILIES.items():
        for tmpl in info["templates"]:
            p = dsl.parse(tmpl, allow_core99_text=False, check_dimensions=True, require_scale_invariant=True)
            assert p.dimension not in dsl.EXTENSIVE_SCALE_UNITS

    # Invalid unit mixing & unscaled dollar/price outputs must be deterministically rejected
    invalid = [
        "delta((high + vix), 2) - low",
        "close - assets",
        "returns + volume",
        "cfo + mcap",
        "rank(high + vix)",
        "(sector_neutral(ts_ema(rd, 10)) * mcap)",
        "ts_max(net_income_q_lag4, 40)",
    ]
    for bad in invalid:
        with pytest.raises(dsl.FormulaError):
            dsl.parse(bad, allow_core99_text=False, check_dimensions=True, require_scale_invariant=True)


# ------------------------------------------------------------------ 12. Fixed 4D Hypervolume & UCB1 Scheduling
def test_fixed_ucb_and_4d_hypervolume_monotonicity(tmp_path: Path):
    import random
    from factor_platform.agent.runner import HV_OBJECTIVE_BOUNDS

    objs = C.DEFAULT_PARETO_OBJECTIVES
    ref = np.array([HV_OBJECTIVE_BOUNDS[o][0] for o in objs], dtype=np.float64)
    up = np.array([HV_OBJECTIVE_BOUNDS[o][1] for o in objs], dtype=np.float64)

    # Even with slightly negative J5, fixed nadir floor keeps 4D HV strictly positive & monotonic!
    m1 = np.array([[0.05, 0.03, 0.80, -0.02]])
    m2 = np.array([[0.05, 0.03, 0.80, -0.02], [0.12, 0.08, 1.10, 0.05]])
    hv1 = compute_hypervolume(m1, ref_point=ref, upper_point=up)
    hv2 = compute_hypervolume(m2, ref_point=ref, upper_point=up)
    assert hv1 > 0.01
    assert hv2 > hv1

    # UCB1 concentrates pulls on high-reward family vs uniform round-robin
    reg = FactorRegistry(root=tmp_path)
    mem_ucb = ResearchMemoryManager(reg, "sp500_pit", "inner_mining_cv", "2021-12-31", use_memory=True, use_ucb=True)
    rng = random.Random(42)
    pulls: dict[str, int] = {}
    for step in range(24):
        fam = mem_ucb.select_family(rng)
        pulls[fam] = pulls.get(fam, 0) + 1
        rew = 0.80 if fam == "downside_tail_risk" else 0.01
        mem_ucb.record_outcome(
            family=fam, candidate_id=f"c_{step}", formula="sector_neutral(rank(cfo / assets))",
            core_genes=["ratio:cfo/assets"], accepted=(rew > 0.5), reward=rew, persist=False,
        )
    assert pulls["downside_tail_risk"] > max(v for k, v in pulls.items() if k != "downside_tail_risk")


# ------------------------------------------------------------------ 13. DeepSeek Cost Accounting & Mock LLM Repair
def test_deepseek_cost_accounting_and_mock_llm_proposer():
    from factor_platform.agent.runner import LLMProposerAdapter, _estimate_deepseek_cost_cny

    tk, cost = _estimate_deepseek_cost_cny(
        "deepseek-reasoner",
        {"prompt_tokens": 2000, "prompt_cache_hit_tokens": 1000, "prompt_cache_miss_tokens": 1000, "completion_tokens": 1000},
    )
    assert tk == 3000
    # 1000*0.5 + 1000*4.0 + 1000*16.0 = 20500 / 1e6 = 0.0205 CNY
    assert np.isclose(cost, 0.0205, atol=1e-6)

    class _MockResp:
        def __init__(self, text: str):
            self.content = text
            self.usage_metadata = {"prompt_tokens": 1000, "completion_tokens": 500}

    class _MockLLM:
        def __init__(self):
            self.calls = 0

        def invoke(self, _prompt: str):
            self.calls += 1
            if self.calls == 1:
                # 1 valid + 1 dimensionally invalid (triggers repair!)
                return _MockResp(
                    json.dumps(
                        {
                            "candidates": [
                                {"hypothesis": "Cash quality", "formula": "sector_neutral(rank(cfo / assets))"},
                                {"hypothesis": "Bad mix", "formula": "high + vix"},
                            ]
                        }
                    )
                )
            return _MockResp(
                json.dumps(
                    {
                        "candidates": [
                            {"hypothesis": "Repaired VIX vol", "formula": "-sector_neutral(rank(ts_std(returns, 60))) * (vix / ts_mean(vix, 60))"}
                        ]
                    }
                )
            )

    adapter = LLMProposerAdapter(llm_client=_MockLLM())
    assert adapter.deep_model == "deepseek-flash"
    assert adapter.fast_model == "deepseek-flash"
    assert adapter.model_version == "DeepSeek-V4.1-Flash-1214"
    tk_f, cost_f = _estimate_deepseek_cost_cny(
        "deepseek-flash",
        {"prompt_tokens": 2000, "prompt_cache_hit_tokens": 1000, "prompt_cache_miss_tokens": 1000, "completion_tokens": 1000},
    )
    assert tk_f == 3000
    # 1000*0.04 + 1000*2.0 + 1000*8.0 = 10040 / 1e6 = 0.01004 CNY
    assert np.isclose(cost_f, 0.01004, atol=1e-6)
    props, tot_tk, tot_cost, repairs = adapter.propose(
        family="regime_conditioned", n_candidates=2, memory_summary={}, objectives=C.DEFAULT_PARETO_OBJECTIVES,
    )
    assert len(props) == 2
    assert repairs == 1
    assert tot_tk == 3000 and tot_cost > 0


# ------------------------------------------------------------------ 14. Deterministic Zero-Cost Cap Regression Guard
def test_deterministic_runner_ignores_zero_cost_cap(tmp_path: Path):
    panel = build_pit_panel(C.PRIMARY_UNIVERSE, use_cache=True)
    reg = FactorRegistry(root=tmp_path)
    ev = FactorEvaluationEngine(panel, registry=reg)
    cfg = MiningConfig(
        universe_id=C.PRIMARY_UNIVERSE,
        mode="pareto",
        proposer_mode="deterministic",
        use_memory=True,
        use_ucb=True,
        max_rounds=1,
        candidates_per_round=2,
        max_candidates=2,
        max_cost_cny=0.0,
        mining_split_tag="inner_mining_cv",
        mining_cutoff_date=C.INNER_MINING_END,
        persist_memory=False,
        register_accepted=False,
    )
    runner = FactorMiningRunner(panel, reg, ev, cfg)
    res = runner.run()
    assert res["status"] == "completed"
    assert res["candidates_evaluated"] == 2
    assert res["cost_cny"] == 0.0


# ------------------------------------------------------------------ 15. Phase 3C Track-H Extensive Scale Guard
def test_track_h_extensive_scale_leak_guard():
    from factor_platform.agent.memory import RESEARCH_FAMILIES

    # All research family templates must pass Track-H
    for fam, info in RESEARCH_FAMILIES.items():
        for tmpl in info["templates"]:
            p = dsl.parse(
                tmpl,
                allow_core99_text=False,
                check_dimensions=True,
                require_scale_invariant=True,
                forbid_raw_extensive_cs=True,
            )
            assert p.dimension not in dsl.EXTENSIVE_SCALE_UNITS

    # Raw dollar/extensive fields wrapped in cross-sectional rank/cs_zscore/sector_neutral must be blocked in Track-H
    leaks = [
        "rank(sector_neutral(equity))",
        "rank(decay_linear(rd, 252))",
        "rank(cs_demean(debt))",
        "sector_neutral(ts_sum(cs_zscore(dividends), 3))",
        "rank(log(mcap))",
    ]
    for f in leaks:
        # Allowed in Track-L (for forensic Phase 3B replay)
        dsl.parse(f, allow_core99_text=False, check_dimensions=True, require_scale_invariant=True, forbid_raw_extensive_cs=False)
        # Blocked in Track-H
        with pytest.raises(dsl.FormulaError):
            dsl.parse(f, allow_core99_text=False, check_dimensions=True, require_scale_invariant=True, forbid_raw_extensive_cs=True)

    # Properly scale-normalized ratios pass Track-H
    ok = [
        "sector_neutral(rank(ts_mean(rd / assets, 120)))",
        "sector_neutral(rank(equity / assets) + rank(net_income / mcap))",
        "-sector_neutral(rank(decay_linear(volume / shares, 60)))",
    ]
    for f in ok:
        dsl.parse(f, allow_core99_text=False, check_dimensions=True, require_scale_invariant=True, forbid_raw_extensive_cs=True)


# ------------------------------------------------------------------ 16. Phase 3C Dual-Uncertainty & Selector Separation
def test_phase3c_dual_uncertainty_and_selector_decomposition():
    from factor_platform.robustness import (
        _select_from_candidates,
        circular_block_bootstrap_diff,
        holm_bonferroni,
        summarize_seed_distribution,
    )

    # Selector separation: unfiltered takes arrival order, IC selector sorts by J1
    cands = [
        {"candidate_id": "c1", "formula": "f1", "failure_taxonomy": "", "objective_vector": {"J1_cross_ic": 0.01, "J2_topk_excess": 0.0, "J3_downside_avoid": 0.0, "J4_net_efficiency": 0.2, "J5_marginal_synergy": 0.0}, "metrics": {"nw_pvalue": 0.50, "topk_net_excess_ann": -0.01, "downside_auc": 0.50, "turnover_mean": 0.3, "net_sharpe": 0.2}},
        {"candidate_id": "c2", "formula": "f2", "failure_taxonomy": "", "objective_vector": {"J1_cross_ic": 0.15, "J2_topk_excess": 0.06, "J3_downside_avoid": 0.04, "J4_net_efficiency": 1.1, "J5_marginal_synergy": 0.05}, "metrics": {"nw_pvalue": 0.01, "topk_net_excess_ann": 0.04, "downside_auc": 0.54, "turnover_mean": 0.2, "net_sharpe": 1.1}},
        {"candidate_id": "c3", "formula": "f3", "failure_taxonomy": "low_coverage", "objective_vector": {"J1_cross_ic": 0.99}, "metrics": {"nw_pvalue": 0.001}},
    ]
    assert [c["candidate_id"] for c in _select_from_candidates(cands, selector="unfiltered_first_k", max_k=1)] == ["c1"]
    assert [c["candidate_id"] for c in _select_from_candidates(cands, selector="ic_top_k_no_nw", max_k=1)] == ["c2"]
    assert [c["candidate_id"] for c in _select_from_candidates(cands, selector="ic_top_k_nw_strict", max_k=2)] == ["c2"]
    assert [c["candidate_id"] for c in _select_from_candidates(cands, selector="pareto_4d", max_k=2)] == ["c2"]

    # Circular Block Bootstrap & Holm-Bonferroni
    rng = np.random.default_rng(7)
    base = rng.normal(0.002, 0.02, 160)
    better = base + 0.006
    bb = circular_block_bootstrap_diff(better, base, block_len=4, n_boot=500, seed=7)
    assert bb["delta_ann_obs"] > 0.20
    assert bb["market_p_ann"] < 0.05
    adj = holm_bonferroni([0.005, 0.03, 0.40])
    assert adj == [0.015, 0.06, 0.4]
    sd = summarize_seed_distribution([0.8, 0.9, 1.0, 1.1], [0.5, 0.6, 0.7, 0.8])
    assert sd["win_rate"] == 1.0 and sd["diff_mean"] == pytest.approx(0.3, abs=1e-4)



