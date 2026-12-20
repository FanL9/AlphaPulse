"""FastAPI routes (/api/factors/*) powering the AlphaPulse Phase 3 Factor Lab."""
from __future__ import annotations

import json
import logging
import os
import threading
import uuid
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Callable

import numpy as np
import pandas as pd
from fastapi import APIRouter, HTTPException, Query
from pydantic import BaseModel, Field

from factor_platform import config as C
from factor_platform import dsl
from factor_platform.agent.runner import FactorMiningRunner, MiningConfig
from factor_platform.builtin_factors import (
    FACTOR_SET_ENHANCED_32,
    load_or_compute_factor,
    materialize_alpha360,
    register_and_cache_library,
)
from factor_platform.evaluator import FactorEvaluationEngine, compute_correlation_matrix
from factor_platform.lifecycle import FactorLifecycleManager
from factor_platform.pit_panel import PITWidePanel, build_pit_panel
from factor_platform.qlib_bridge import export_single_factor_signal, submit_to_qlib_backtest
from factor_platform.registry import FactorRegistry, utc_now_iso
from ops.http_guard import safe_id
from ops.jobs import JobCancelled, NotEnoughMemory, queue, track

router = APIRouter(prefix="/api/factors", tags=["Factor Lab (AI Factor Research Platform)"])

_PANEL_CACHE: dict[str, PITWidePanel] = {}
_PANEL_LOCK = threading.Lock()
log = logging.getLogger("backend.factors")
MINING_GB = 3.0
_MINING_EXEC = ThreadPoolExecutor(max_workers=2, thread_name_prefix="factor-miner")
_ACTIVE_RUNNERS: dict[str, FactorMiningRunner] = {}
_RUNNER_LOCK = threading.Lock()


def _registry() -> FactorRegistry:
    return FactorRegistry()


def _get_panel(universe_id: str = C.PRIMARY_UNIVERSE) -> PITWidePanel:
    with _PANEL_LOCK:
        if universe_id not in _PANEL_CACHE:
            _PANEL_CACHE[universe_id] = build_pit_panel(universe_id, use_cache=True)
        return _PANEL_CACHE[universe_id]


def _safe_json(val: Any) -> Any:
    if isinstance(val, dict):
        return {k: _safe_json(v) for k, v in val.items()}
    if isinstance(val, list):
        return [_safe_json(v) for v in val]
    if isinstance(val, (np.integer,)):
        return int(val)
    if isinstance(val, (np.floating,)):
        return None if (np.isnan(val) or np.isinf(val)) else float(val)
    if isinstance(val, (np.bool_,)):
        return bool(val)
    if isinstance(val, float) and (np.isnan(val) or np.isinf(val)):
        return None
    if isinstance(val, pd.Timestamp):
        return val.isoformat()
    return val


# ------------------------------------------------------------------ Request Models
class CustomFormulaRequest(BaseModel):
    model_config = {"populate_by_name": True}
    formula: str = Field(..., min_length=2, max_length=600)
    name: str = Field("Custom Factor", min_length=1, max_length=120)
    economic_logic: str = Field("User-defined DSL hypothesis.", max_length=500)
    universe_id: str = Field(C.PRIMARY_UNIVERSE)
    split_tag: str = Field("inner_mining_cv")
    save_to_library: bool = Field(False, alias="register", description="If true, persist valid factor into Unified Factor Library")
    allow_core99_text: bool = Field(False, description="Explicitly allow core99_text_subset fields (flagged for bias)")


class CompareFactorsRequest(BaseModel):
    factor_ids: list[str] = Field(..., min_length=2, max_length=10)
    universe_id: str = Field(C.PRIMARY_UNIVERSE)
    split_tag: str = Field("inner_mining_cv")


class StartMiningRequest(BaseModel):
    universe_id: str = Field(C.PRIMARY_UNIVERSE)
    mode: str = Field("pareto", pattern="^(pareto|single_ic|random)$")
    proposer_mode: str = Field("deterministic", pattern="^(deterministic|llm)$")
    objectives: list[str] = Field(default_factory=lambda: list(C.DEFAULT_PARETO_OBJECTIVES))
    use_memory: bool = True
    use_ucb: bool = True
    ablation_tag: str = Field("custom_run", pattern=r"^[A-Za-z0-9_-]{1,40}$")
    max_rounds: int = Field(6, ge=1, le=30)
    candidates_per_round: int = Field(5, ge=1, le=10)
    max_candidates: int = Field(30, ge=5, le=150)
    top_k: int = Field(C.CONTROL_TOP_K, ge=5, le=50)
    seed: int = Field(C.SEED)


class LifecycleTransitionRequest(BaseModel):
    to_state: str = Field(..., pattern="^(Candidate|Evaluating|Validated|Monitoring|Degraded|Retired)$")
    reason: str = Field("Manual transition from Factor Lab", max_length=300)


class Alpha360MaterializeRequest(BaseModel):
    universe_id: str = Field(C.PRIMARY_UNIVERSE)
    subset: list[str] | None = Field(None, description="Optional list of q360_* IDs; defaults to first 12 if omitted")


class QlibHandoffRequest(BaseModel):
    universe_id: str = Field(C.PRIMARY_UNIVERSE)
    strategy: str = Field("topk_inv_vol")
    top_k: int = Field(C.CONTROL_TOP_K, ge=5, le=50)
    start_time: str = Field("2024-01-03")
    end_time: str = Field(C.RETROSPECTIVE_END)
    direction: int | None = None


# ------------------------------------------------------------------ Overview & Library Endpoints
@router.get("/overview")
def factors_overview(universe_id: str = Query(C.PRIMARY_UNIVERSE)) -> dict[str, Any]:
    reg = _registry()
    df = reg.read_table("factor_registry")
    ev_df = reg.get_evaluations(universe_id=universe_id, split_tag="inner_mining_cv")
    runs_df = reg.read_table("mining_runs")
    mem_df = reg.read_table("research_memory")
    health_path = reg.reports_dir / f"health_report_{universe_id}.json"
    health = json.loads(health_path.read_text(encoding="utf-8")) if health_path.exists() else {}

    by_cat = df["category"].value_counts().to_dict() if not df.empty else {}
    by_state = df["lifecycle_state"].value_counts().to_dict() if not df.empty else {}
    by_scope = df["coverage_scope"].value_counts().to_dict() if not df.empty else {}

    return _safe_json(
        {
            "universe_id": universe_id,
            "total_registered": int(len(df)),
            "active_non_lazy": int((~df["is_lazy"].fillna(False)).sum()) if not df.empty else 0,
            "alpha360_lazy_count": int(df["is_lazy"].fillna(False).sum()) if not df.empty else 0,
            "evaluated_inner_count": int(len(ev_df)),
            "fdr_significant_count": int((ev_df["fdr_qvalue"] <= C.FDR_ADMISSION_ALPHA).sum()) if not ev_df.empty else 0,
            "coverage_bias_flagged": int(ev_df["coverage_bias_flag"].fillna(False).sum()) if not ev_df.empty else 0,
            "by_category": by_cat,
            "by_lifecycle_state": by_state,
            "by_coverage_scope": by_scope,
            "mining_runs_count": int(len(runs_df)),
            "research_memory_count": int(len(mem_df)),
            "health_summary": {
                "total_checked": health.get("total_checked", 0),
                "healthy": health.get("healthy", 0),
                "warn": health.get("warn", 0),
                "critical": health.get("critical", 0),
            },
            "objectives_meta": C.OBJECTIVE_META,
            "default_pareto_objectives": list(C.DEFAULT_PARETO_OBJECTIVES),
            "temporal_governance": {
                "inner_mining_cv": f"{C.INNER_MINING_START} .. {C.INNER_MINING_END}",
                "outer_selection_2022_2023": f"{C.OUTER_SELECTION_START} .. {C.OUTER_SELECTION_END}",
                "retrospective_validation_2024_2026": f"{C.RETROSPECTIVE_START} .. {C.RETROSPECTIVE_END}",
                "independent_forward_validation": f"> {C.RETROSPECTIVE_END} (shadow only; live model isolated)",
            },
        }
    )


def _list_factor_library_impl(
    *,
    universe_id: str = C.PRIMARY_UNIVERSE,
    split_tag: str = "inner_mining_cv",
    category: str | None = None,
    lifecycle_state: str | None = None,
    coverage_scope: str | None = None,
    search: str | None = None,
    include_lazy: bool = False,
    sort_by: str = "j2_topk_excess",
    limit: int = 250,
) -> dict[str, Any]:
    reg = _registry()
    df = reg.list_factors(
        category=category,
        lifecycle_state=lifecycle_state,
        coverage_scope=coverage_scope,
        search=search,
        include_lazy=include_lazy,
    )
    if df.empty:
        return {"items": [], "total": 0}

    ev_df = reg.get_evaluations(universe_id=universe_id, split_tag=split_tag)
    if not ev_df.empty:
        keep_cols = [
            "factor_id", "version", "rank_ic_mean", "rank_ic_aligned", "rank_icir",
            "nw_tstat", "nw_pvalue", "fdr_qvalue", "topk_excess_ann", "topk_net_excess_ann",
            "topk_hit_rate", "ls_spread_ann", "decile_monotonicity", "turnover_mean",
            "net_sharpe", "net_maxdd", "downside_auc", "coverage_all", "coverage_core99",
            "coverage_non99", "coverage_gap", "coverage_bias_flag", "max_corr_library",
            "marginal_ic_gain", "marginal_topk_gain", "j1_cross_ic", "j2_topk_excess",
            "j3_downside_avoid", "j4_net_efficiency", "j5_marginal_synergy", "j6_regime_complement",
            "leakage_passed", "effective_direction",
        ]
        ev_slim = ev_df[[c for c in keep_cols if c in ev_df.columns]].drop_duplicates(["factor_id", "version"], keep="last")
        merged = df.merge(ev_slim, on=["factor_id", "version"], how="left")
    else:
        merged = df

    if sort_by in merged.columns:
        asc = sort_by in ("fdr_qvalue", "nw_pvalue", "turnover_mean", "coverage_gap")
        merged = merged.sort_values(sort_by, ascending=asc, na_position="last")
    else:
        merged = merged.sort_values("factor_id")

    total = len(merged)
    items = merged.head(limit).to_dict(orient="records")
    return _safe_json({"items": items, "total": total, "universe_id": universe_id, "split_tag": split_tag})


@router.get("/library")
def list_factor_library(
    universe_id: str = Query(C.PRIMARY_UNIVERSE),
    split_tag: str = Query("inner_mining_cv"),
    category: str | None = Query(None),
    lifecycle_state: str | None = Query(None),
    coverage_scope: str | None = Query(None),
    search: str | None = Query(None),
    include_lazy: bool = Query(False),
    sort_by: str = Query("j2_topk_excess"),
    limit: int = Query(250, ge=1, le=600),
) -> dict[str, Any]:
    return _list_factor_library_impl(
        universe_id=universe_id,
        split_tag=split_tag,
        category=category,
        lifecycle_state=lifecycle_state,
        coverage_scope=coverage_scope,
        search=search,
        include_lazy=include_lazy,
        sort_by=sort_by,
        limit=limit,
    )


@router.get("/leaderboard")
def factor_leaderboard(
    universe_id: str = Query(C.PRIMARY_UNIVERSE),
    split_tag: str = Query("inner_mining_cv"),
    objective: str = Query("j2_topk_excess"),
    exclude_biased: bool = Query(True),
    top_n: int = Query(30, ge=5, le=150),
) -> dict[str, Any]:
    data = _list_factor_library_impl(
        universe_id=universe_id,
        split_tag=split_tag,
        include_lazy=False,
        sort_by=objective,
        limit=400,
    )
    items = data["items"]
    if exclude_biased:
        items = [x for x in items if not x.get("coverage_bias_flag")]
    items = [x for x in items if x.get("rank_ic_aligned") is not None][:top_n]
    return _safe_json({"universe_id": universe_id, "split_tag": split_tag, "objective": objective, "items": items})


@router.get("/experiments/report")
def get_experiments_report() -> dict[str, Any]:
    reg = _registry()
    p = reg.reports_dir / "phase3_experiment_report.json"
    if not p.exists():
        return {"available": False, "message": "Phase 3 benchmark & ablation suite has not completed yet."}
    return _safe_json({"available": True, "report": json.loads(p.read_text(encoding="utf-8"))})


@router.get("/robustness/report")
def get_robustness_report() -> dict[str, Any]:
    """Serve Phase 3C 30-seed robustness, random-search forensic attribution, and DeepSeek LOO report."""
    reg = _registry()
    p = reg.reports_dir / "phase3c_robustness_report.json"
    ckpt_dir = reg.reports_dir / "phase3c_checkpoints"
    if not p.exists():
        mined = len(list(ckpt_dir.glob("mining_seed_*.json"))) if ckpt_dir.exists() else 0
        wfed = len(list(ckpt_dir.glob("wf_eval_seed_*.json"))) if ckpt_dir.exists() else 0
        return _safe_json(
            {
                "available": False,
                "message": f"Phase 3C 30-seed robustness suite in progress (mined={mined}/31, wf={wfed}/31).",
                "progress": {"mined_seeds": mined, "wf_seeds": wfed, "target_seeds": 31},
            }
        )
    return _safe_json({"available": True, "report": json.loads(p.read_text(encoding="utf-8"))})


@router.get("/{factor_id}/report")
def get_factor_report(
    factor_id: str,
    universe_id: str = Query(C.PRIMARY_UNIVERSE),
    split_tag: str = Query("inner_mining_cv"),
    recompute: bool = Query(False),
) -> dict[str, Any]:
    reg = _registry()
    meta = reg.get_factor(factor_id)
    if meta is None:
        raise HTTPException(status_code=404, detail=f"Factor '{factor_id}' not found in registry")

    ev_df = reg.get_evaluations(universe_id=universe_id, split_tag=split_tag, factor_id=factor_id)
    if not ev_df.empty and not recompute:
        ev_row = ev_df.iloc[-1].to_dict()
    else:
        panel = _get_panel(universe_id)
        mat = load_or_compute_factor(factor_id, panel, reg, version=str(meta.get("version", "1.0")))
        base_mats = {}
        for fid in FACTOR_SET_ENHANCED_32[:16]:
            try:
                base_mats[fid] = load_or_compute_factor(fid, panel, reg)
            except Exception:
                pass
        engine = FactorEvaluationEngine(panel, registry=reg, base_pool_matrices=base_mats)
        ev_row = engine.evaluate_factor(
            factor_id,
            mat,
            version=str(meta.get("version", "1.0")),
            split_tag=split_tag,
            compute_neutral=True,
            compute_marginal=True,
            compute_all_horizons=True,
        )
        reg.save_evaluations([ev_row])

    details = json.loads(ev_row["details_json"]) if isinstance(ev_row.get("details_json"), str) else {}
    ev_clean = {k: v for k, v in ev_row.items() if k != "details_json"}

    # Lifecycle events for this factor
    evt_df = reg.read_table("factor_lifecycle_events")
    events = (
        evt_df[evt_df["factor_id"] == factor_id].sort_values("created_at", ascending=False).to_dict(orient="records")
        if not evt_df.empty
        else []
    )

    return _safe_json(
        {
            "meta": meta,
            "evaluation": ev_clean,
            "details": details,
            "lifecycle_events": events,
            "dsl_grammar_info": {
                "coverage_scope": meta.get("coverage_scope"),
                "core_genes": json.loads(meta["core_genes_json"]) if isinstance(meta.get("core_genes_json"), str) else [],
            },
        }
    )


@router.get("/correlations")
def get_correlation_heatmap(
    universe_id: str = Query(C.PRIMARY_UNIVERSE),
    split_tag: str = Query("inner_mining_cv"),
    max_factors: int = Query(28, ge=5, le=60),
    category: str | None = Query(None),
) -> dict[str, Any]:
    reg = _registry()
    corr_df = reg.read_table("factor_correlations")
    if not corr_df.empty:
        sub = corr_df[(corr_df["universe_id"] == universe_id) & (corr_df["split_tag"] == split_tag)]
    else:
        sub = pd.DataFrame()

    # Pick top factors by |Rank IC| or category filter
    lib = _list_factor_library_impl(
        universe_id=universe_id, split_tag=split_tag, category=category, sort_by="rank_icir", limit=120
    )["items"]
    chosen = [x["factor_id"] for x in lib if not x.get("coverage_bias_flag")][:max_factors]

    if sub.empty or len(chosen) < 2:
        panel = _get_panel(universe_id)
        mats = {fid: load_or_compute_factor(fid, panel, reg) for fid in chosen[:20]}
        fids, cmat = compute_correlation_matrix(panel, mats, split_tag=split_tag)
        return _safe_json({"factors": fids, "matrix": cmat.tolist(), "universe_id": universe_id, "split_tag": split_tag})

    # Filter precomputed pairs to chosen set (keep those present)
    present = set(sub["factor_a"]).union(set(sub["factor_b"]))
    fids = [f for f in chosen if f in present]
    if len(fids) < 2:
        fids = sorted(present)[:max_factors]
    idx_map = {f: i for i, f in enumerate(fids)}
    n = len(fids)
    mat = np.eye(n, dtype=np.float64)
    for row in sub.itertuples(index=False):
        a, b = str(row.factor_a), str(row.factor_b)
        if a in idx_map and b in idx_map:
            i, j = idx_map[a], idx_map[b]
            mat[i, j] = mat[j, i] = float(row.rank_corr)
    return _safe_json({"factors": fids, "matrix": np.round(mat, 4).tolist(), "universe_id": universe_id, "split_tag": split_tag})


@router.post("/compare")
def compare_factors(req: CompareFactorsRequest) -> dict[str, Any]:
    reg = _registry()
    panel = _get_panel(req.universe_id)
    reports = []
    mats = {}
    for fid in req.factor_ids:
        rep = get_factor_report(fid, universe_id=req.universe_id, split_tag=req.split_tag, recompute=False)
        reports.append(rep)
        mats[fid] = load_or_compute_factor(fid, panel, reg)
    fids, cmat = compute_correlation_matrix(panel, mats, split_tag=req.split_tag)
    return _safe_json(
        {
            "universe_id": req.universe_id,
            "split_tag": req.split_tag,
            "factors": reports,
            "correlation": {"factors": fids, "matrix": cmat.tolist()},
        }
    )


# ------------------------------------------------------------------ Custom Formula Editor & Alpha360 On-Demand
@router.post("/custom/evaluate")
def evaluate_custom_formula(req: CustomFormulaRequest) -> dict[str, Any]:
    reg = _registry()
    try:
        parsed = dsl.parse(
            req.formula,
            allowed_fields=dsl.ALL_FIELDS if req.allow_core99_text else dsl.PIT_FULL_FIELDS,
            allow_core99_text=req.allow_core99_text,
            check_dimensions=True,
            require_scale_invariant=True,
        )
    except dsl.FormulaError as exc:
        raise HTTPException(status_code=400, detail=f"Formula AST validation failed: {exc}") from None

    panel = _get_panel(req.universe_id)
    # Check duplication against library
    reg_df = reg.list_factors(include_lazy=False)
    existing = [(str(r.factor_id), str(r.formula)) for r in reg_df.itertuples(index=False) if str(r.category) not in ("qlib_alpha158", "qlib_alpha360")]
    is_dup, dup_reason, max_sim = reg.check_duplicate(parsed.formula, existing)

    mat = dsl.evaluate(parsed, panel.dsl_data(), mask_output=True)
    base_mats = {fid: load_or_compute_factor(fid, panel, reg) for fid in FACTOR_SET_ENHANCED_32[:16]}
    engine = FactorEvaluationEngine(panel, registry=reg, base_pool_matrices=base_mats)
    fid = f"custom_{uuid.uuid4().hex[:8]}"
    ev = engine.evaluate_factor(fid, mat, split_tag=req.split_tag, compute_neutral=True, compute_marginal=True)

    registered = False
    if req.save_to_library:
        reg.register_factor(
            factor_id=fid,
            name=req.name,
            category="custom",
            formula=parsed.formula,
            economic_logic=req.economic_logic,
            data_sources=["pit_lakehouse_custom"],
            coverage_scope="core99_text_subset" if parsed.uses_core99_text else "sp500_pit_full",
            generation_mode="custom",
            direction=int(ev["effective_direction"]),
            lifecycle_state="Candidate",
        )
        reg.save_factor_value(panel.universe_id, panel.snapshot_id, fid, mat)
        reg.save_evaluations([ev])
        registered = True

    details = json.loads(ev["details_json"])
    ev_clean = {k: v for k, v in ev.items() if k != "details_json"}
    return _safe_json(
        {
            "factor_id": fid,
            "registered": registered,
            "parsed": {
                "formula": parsed.formula,
                "canonical": parsed.canonical,
                "n_nodes": parsed.n_nodes,
                "depth": parsed.depth,
                "max_window": parsed.max_window,
                "fields": sorted(parsed.fields),
                "core_genes": sorted(parsed.core_genes),
                "uses_core99_text": parsed.uses_core99_text,
            },
            "duplicate_check": {"is_duplicate": is_dup, "reason": dup_reason, "max_subtree_similarity": round(max_sim, 3)},
            "evaluation": ev_clean,
            "details": details,
        }
    )


@router.get("/grammar")
def get_dsl_grammar() -> dict[str, Any]:
    return {
        "pit_full_fields": dsl.PIT_FULL_FIELDS,
        "core99_text_fields": dsl.FILING_TEXT_FIELDS,
        "ts_ops": {k: {"n_series": v[0], "min_window": v[1], "desc": v[2]} for k, v in dsl.TS_OPS.items()},
        "cs_ops": dsl.CS_OPS,
        "ew_ops": {**dsl.EW_OPS, **dsl.EW2_OPS},
        "limits": {"max_nodes": C.MAX_AST_NODES, "max_depth": C.MAX_AST_DEPTH, "max_window": C.MAX_WINDOW},
    }


@router.post("/alpha360/materialize")
def materialize_alpha360_endpoint(req: Alpha360MaterializeRequest) -> dict[str, Any]:
    reg = _registry()
    panel = _get_panel(req.universe_id)
    subset = req.subset or [f"q360_CLOSE{lag}" for lag in range(6)] + [f"q360_VOLUME{lag}" for lag in range(6)]
    mats = materialize_alpha360(panel, registry=reg, subset=subset, save_cache=True)
    return {"universe_id": req.universe_id, "materialized_count": len(mats), "factor_ids": sorted(mats.keys())}


# ------------------------------------------------------------------ AI Mining Job Control & Memory
@router.get("/mining/runs")
def list_mining_runs() -> dict[str, Any]:
    reg = _registry()
    df = reg.read_table("mining_runs")
    if df.empty:
        return {"runs": []}
    df = df.sort_values("started_at", ascending=False)
    out = []
    for r in df.to_dict(orient="records"):
        for jk in ("objectives_json", "budget_json", "progress_json", "pareto_front_json"):
            if isinstance(r.get(jk), str):
                try:
                    r[jk.replace("_json", "")] = json.loads(r[jk])
                except Exception:
                    r[jk.replace("_json", "")] = None
            r.pop(jk, None)
        out.append(r)
    return _safe_json({"runs": out})


@router.get("/mining/runs/{run_id}")
def get_mining_run_detail(run_id: str) -> dict[str, Any]:
    reg = _registry()
    runs_df = reg.read_table("mining_runs")
    if runs_df.empty or not (runs_df["run_id"] == run_id).any():
        raise HTTPException(status_code=404, detail=f"Mining run '{run_id}' not found")
    r = runs_df[runs_df["run_id"] == run_id].iloc[-1].to_dict()
    for jk in ("objectives_json", "budget_json", "progress_json", "pareto_front_json"):
        if isinstance(r.get(jk), str):
            r[jk.replace("_json", "")] = json.loads(r[jk])
        r.pop(jk, None)

    c_df = reg.read_table("mining_candidates")
    cands = []
    if not c_df.empty:
        sub = c_df[c_df["run_id"] == run_id].sort_values("round_idx")
        for cr in sub.to_dict(orient="records"):
            for jk in ("objective_vector_json", "metrics_json"):
                if isinstance(cr.get(jk), str):
                    cr[jk.replace("_json", "")] = json.loads(cr[jk])
                cr.pop(jk, None)
            cands.append(cr)

    fail_counts: dict[str, int] = {}
    for c in cands:
        if c.get("status") != "accepted":
            ft = c.get("failure_taxonomy") or "other"
            fail_counts[ft] = fail_counts.get(ft, 0) + 1

    return _safe_json({"run": r, "candidates": cands, "failure_taxonomy": fail_counts})


def _submit_mining(run_id: str, label: str, work: Callable[[], None]) -> None:
    job_id = queue("factor_mining", label, need_gb=MINING_GB, link="#/factors")

    def _job() -> None:
        try:
            with track("factor_mining", label, need_gb=MINING_GB, job_id=job_id):
                work()
        except (JobCancelled, NotEnoughMemory) as exc:
            log.warning("mining run %s not started: %s", run_id, exc)
        except Exception:
            log.exception("mining run %s failed", run_id)

    _MINING_EXEC.submit(_job)


@router.post("/mining/start")
def start_mining_run(req: StartMiningRequest) -> dict[str, Any]:
    if req.proposer_mode == "llm" and os.getenv("ALLOW_PAID_LLM_MINING", "0") != "1":
        raise HTTPException(
            status_code=403,
            detail="Paid LLM mining is locked until explicitly authorized (set ALLOW_PAID_LLM_MINING=1). Use proposer_mode='deterministic' for zero-cost Pareto search.",
        )
    bad_objs = [o for o in req.objectives if o not in C.ALL_OBJECTIVES]
    if bad_objs:
        raise HTTPException(status_code=400, detail=f"Unknown objectives: {bad_objs}")

    reg = _registry()
    run_id = f"mine_{req.ablation_tag}_{uuid.uuid4().hex[:8]}"
    mcfg = MiningConfig(
        universe_id=req.universe_id,
        mode=req.mode,
        proposer_mode=req.proposer_mode,
        objectives=tuple(req.objectives),
        use_memory=req.use_memory,
        use_ucb=req.use_ucb,
        ablation_tag=req.ablation_tag,
        max_rounds=req.max_rounds,
        candidates_per_round=req.candidates_per_round,
        max_candidates=req.max_candidates,
        top_k=req.top_k,
        seed=req.seed,
    )

    def _mine() -> None:
        panel = _get_panel(req.universe_id)
        try:
            base_mats = {fid: load_or_compute_factor(fid, panel, reg) for fid in FACTOR_SET_ENHANCED_32}
            ev = FactorEvaluationEngine(panel, registry=reg, base_pool_matrices=base_mats, top_k=req.top_k)
            reg_df = reg.list_factors(include_lazy=False)
            existing = [
                (str(r.factor_id), str(r.formula))
                for r in reg_df.itertuples(index=False)
                if str(r.category) not in ("qlib_alpha158", "qlib_alpha360")
            ]
            runner = FactorMiningRunner(panel, reg, ev, mcfg, existing_formulas=existing)
            with _RUNNER_LOCK:
                _ACTIVE_RUNNERS[run_id] = runner
            runner.run(resume_run_id=run_id)
        finally:
            with _RUNNER_LOCK:
                _ACTIVE_RUNNERS.pop(run_id, None)

    _submit_mining(run_id, f"Factor mining ({req.mode}, {req.max_candidates} candidates)", _mine)
    return {"run_id": run_id, "status": "queued", "mode": req.mode, "proposer_mode": req.proposer_mode, "objectives": req.objectives}


@router.post("/mining/runs/{run_id}/pause")
def pause_mining_run(run_id: str) -> dict[str, Any]:
    with _RUNNER_LOCK:
        runner = _ACTIVE_RUNNERS.get(run_id)
    if runner is None:
        raise HTTPException(status_code=404, detail=f"No active running mining job '{run_id}'")
    runner.request_pause()
    return {"run_id": run_id, "status": "pause_requested"}


@router.post("/mining/runs/{run_id}/resume")
def resume_mining_run(run_id: str) -> dict[str, Any]:
    reg = _registry()
    ckpt_p = reg.reports_dir / "mining_checkpoints" / f"{run_id}.json"
    if not safe_id(run_id) or not ckpt_p.exists():
        raise HTTPException(status_code=404, detail=f"Checkpoint for '{run_id}' not found")
    ckpt = json.loads(ckpt_p.read_text(encoding="utf-8"))
    cfg_dict = ckpt.get("config", {})
    cfg_dict["objectives"] = tuple(cfg_dict.get("objectives", C.DEFAULT_PARETO_OBJECTIVES))
    mcfg = MiningConfig(**cfg_dict)

    def _mine() -> None:
        panel = _get_panel(mcfg.universe_id)
        try:
            base_mats = {fid: load_or_compute_factor(fid, panel, reg) for fid in FACTOR_SET_ENHANCED_32}
            ev = FactorEvaluationEngine(panel, registry=reg, base_pool_matrices=base_mats, top_k=mcfg.top_k)
            runner = FactorMiningRunner(panel, reg, ev, mcfg)
            with _RUNNER_LOCK:
                _ACTIVE_RUNNERS[run_id] = runner
            runner.run(resume_run_id=run_id)
        finally:
            with _RUNNER_LOCK:
                _ACTIVE_RUNNERS.pop(run_id, None)

    _submit_mining(run_id, f"Factor mining resumed ({run_id})", _mine)
    return {"run_id": run_id, "status": "resuming"}


@router.get("/memory")
def get_research_memory(
    universe_id: str = Query(C.PRIMARY_UNIVERSE),
    cutoff_date: str = Query(C.INNER_MINING_END),
    limit: int = Query(80, ge=1, le=300),
) -> dict[str, Any]:
    reg = _registry()
    df = reg.query_memory(universe_id=universe_id, cutoff_date=cutoff_date)
    if df.empty:
        return {"items": [], "cutoff_date": cutoff_date}
    df = df.sort_values("created_at", ascending=False).head(limit)
    return _safe_json({"items": df.to_dict(orient="records"), "cutoff_date": cutoff_date, "total": len(df)})


# ------------------------------------------------------------------ Lifecycle Health & Experiments Report
@router.get("/lifecycle/health")
def get_lifecycle_health(universe_id: str = Query(C.PRIMARY_UNIVERSE)) -> dict[str, Any]:
    reg = _registry()
    hp = reg.reports_dir / f"health_report_{universe_id}.json"
    health = json.loads(hp.read_text(encoding="utf-8")) if hp.exists() else {"factors": [], "total_checked": 0}
    evt_df = reg.read_table("factor_lifecycle_events")
    events = evt_df.sort_values("created_at", ascending=False).head(50).to_dict(orient="records") if not evt_df.empty else []
    shadow_df = reg.read_table("forward_shadow_log")
    shadow = shadow_df.sort_values("logged_at", ascending=False).head(30).to_dict(orient="records") if not shadow_df.empty else []
    return _safe_json({"health_report": health, "recent_events": events, "forward_shadow_log": shadow})


@router.post("/lifecycle/{factor_id}/transition")
def transition_factor_state(factor_id: str, req: LifecycleTransitionRequest) -> dict[str, Any]:
    reg = _registry()
    lm = FactorLifecycleManager(reg)
    try:
        evt = lm.transition(factor_id, req.to_state, trigger_type="manual_ui", reason=req.reason, force=True)
        return _safe_json(evt)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from None


@router.post("/{factor_id}/handoff-qlib")
def handoff_factor_to_qlib(factor_id: str, req: QlibHandoffRequest) -> dict[str, Any]:
    """One-click submit any library/mined/custom factor to Phase 1 Qlib Research Lab for full backtest."""
    reg = _registry()
    meta = reg.get_factor(factor_id)
    if meta is None:
        raise HTTPException(status_code=404, detail=f"Factor '{factor_id}' not found")
    panel = _get_panel(req.universe_id)
    mat = load_or_compute_factor(factor_id, panel, reg)
    eff_dir = req.direction if req.direction in (-1, 1) else int(meta.get("direction", 1) or 1)
    sig_path, cand_id = export_single_factor_signal(factor_id, mat, panel, reg, direction=eff_dir)
    try:
        job = submit_to_qlib_backtest(
            model_id=cand_id,
            predictions_file=sig_path,
            universe_id=req.universe_id,
            strategy=req.strategy,
            top_k=req.top_k,
            start_time=req.start_time,
            end_time=req.end_time,
            run_name=f"factor_{factor_id}_{req.universe_id}_k{req.top_k}",
            wait=False,
        )
        return _safe_json({"status": "submitted", "factor_id": factor_id, "model_id": cand_id, "signals_file": str(sig_path), "qlib_job": job})
    except Exception as exc:
        raise HTTPException(status_code=503, detail=f"Qlib engine unreachable: {exc}") from None
