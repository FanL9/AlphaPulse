"""FastAPI routes (/api/research/*) exposing the isolated Microsoft Qlib engine to AlphaPulse UI & agents."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from fastapi import APIRouter, Body, HTTPException, Query
from pydantic import BaseModel, Field

from backend.research_client import call_qlib
from backend.research_trail import AGENT_EVAL, build_trail
from factor_platform.earnings_compare import SecurityNotFound, compare_earnings
from pit_data.store import PITDataStore

router = APIRouter(prefix="/api/research", tags=["Research Lab (Qlib)"])
_ROOT = Path(__file__).resolve().parents[1]
_LOW_TURNOVER_REPORT = _ROOT / "data" / "qlib" / "benchmarks" / "phase4_low_turnover_report.json"
_MODEL_COMPARE_REPORT = _ROOT / "data" / "qlib" / "benchmarks" / "phase4_model_comparison_report.json"
_FORWARD_SHADOW_REPORT = _ROOT / "data" / "qlib" / "benchmarks" / "phase4_forward_shadow.json"
_EVENT_TRAINING_MANIFEST = _ROOT / "data" / "qlib" / "benchmarks" / "phase5_event_training_manifest.json"
_ATTRIBUTION_REPORTS = {m: _ROOT / "data" / "qlib" / "benchmarks" / f"phase7_attribution_{m}.json" for m in ("live", "replay", "control")}
_EVENT_COMPARISON_REPORT = _ROOT / "data" / "qlib" / "benchmarks" / "phase5_event_comparison_report.json"


def _read_forward_shadow() -> dict[str, Any]:
    data = json.loads(_FORWARD_SHADOW_REPORT.read_text(encoding="utf-8"))
    scheduler = data.get("scheduler_status", {})
    runs_path = _ROOT / "data" / "qlib" / "forward_shadow" / "scheduler_runs.jsonl"
    if runs_path.exists():
        for line in reversed(runs_path.read_text(encoding="utf-8").splitlines()):
            try:
                scheduler["last_run"] = json.loads(line)
            except json.JSONDecodeError:
                continue
            break
    data["scheduler_status"] = scheduler
    return data


class DataSyncRequest(BaseModel):
    force_full: bool = False


class RunExperimentRequest(BaseModel):
    experiment_name: str = "alphapulse_qlib_us"
    run_name: str | None = None
    description: str = ""
    yaml_config: str | None = Field(None, description="Optional raw YAML config; overrides structured fields if provided.")
    universe: str = Field("sp500_leaders99", description="PIT Universe ID: sp500_leaders99 | fixed_99 | sector_top9_pit | sp500_pit | custom_*")
    data_snapshot_id: str | None = Field(None, description="Optional pinned PIT Lakehouse snapshot_id")
    pit_mode: str = Field("latest_as_of", description="Bi-temporal SEC mode: latest_as_of | first_reported")
    model_id: str = "ridge|enhanced"
    signal_mode: str = "pure_alpha"
    strategy: str = "topk_inv_vol"
    top_k: int = Field(12, ge=1, le=500)
    n_drop: int = Field(4, ge=1, le=200)
    hold_rank_buffer: int = Field(24, ge=1, le=500)
    buy_rank_threshold: int = Field(12, ge=1, le=500)
    max_drop_per_rebalance: int = Field(3, ge=1, le=200)
    weight_drift_band: float = Field(0.025, ge=0.0, le=0.50)
    base_weighting: str = "topk_inv_vol"
    rebalance_period: int = Field(5, ge=1, le=63)
    rebalance_offset: int = Field(0, ge=0, le=62)
    max_single_weight: float = Field(0.10, gt=0.0, le=1.0)
    max_sector_weight: float = Field(0.30, gt=0.0, le=1.0)
    target_exposure: float = Field(1.0, gt=0.0, le=1.0)
    fill_from_next_rank: bool = False
    account: float = Field(1_000_000.0, gt=0.0)
    deal_price: str = "open"
    open_cost_bps: float = Field(10.0, ge=0.0, le=200.0)
    close_cost_bps: float = Field(10.0, ge=0.0, le=200.0)
    slippage_bps: float = Field(5.0, ge=0.0, le=200.0)
    start_time: str = "2024-01-03"
    end_time: str = "2026-11-18"
    signal_shift_days: int = Field(1, ge=0, le=5)
    tags: dict[str, str] = Field(default_factory=dict)


class CompareRequest(BaseModel):
    run_ids: list[str] = Field(..., min_length=1, max_length=20)


@router.get("/status")
def research_status() -> Any:
    """Qlib engine health, dataset manifest, survivorship bias disclosure, models and strategies."""
    return call_qlib("GET", "/internal/status", timeout=15.0)


@router.post("/data/sync")
def research_data_sync(req: DataSyncRequest = Body(default_factory=DataSyncRequest)) -> Any:
    """Trigger Qlib REG_US historical build or corporate-action-aware incremental sync."""
    return call_qlib("POST", "/internal/data/sync", payload=req.model_dump(), timeout=300.0)


@router.post("/experiments/run")
def research_run_experiment(req: RunExperimentRequest) -> Any:
    """Launch an asynchronous Qlib Workflow + MLflow Recorder backtest job."""
    return call_qlib("POST", "/internal/experiments/run", payload=req.model_dump(), timeout=30.0)


@router.get("/jobs/{job_id}")
def research_job_status(job_id: str) -> Any:
    """Poll status, progress percentage, logs, and completed run_id of a Qlib backtest job."""
    return call_qlib("GET", f"/internal/jobs/{job_id}", timeout=15.0)


@router.get("/experiments")
def research_list_experiments(
    experiment_name: str | None = Query(None),
    model_id: str | None = Query(None),
    strategy: str | None = Query(None),
    limit: int = Query(100, ge=1, le=500),
) -> Any:
    """List recorded Qlib experiments from the persistent MLflow Recorder."""
    params: dict[str, Any] = {"limit": limit}
    if experiment_name:
        params["experiment_name"] = experiment_name
    if model_id:
        params["model_id"] = model_id
    if strategy:
        params["strategy"] = strategy
    return call_qlib("GET", "/internal/experiments", params=params, timeout=30.0)


@router.get("/experiments/{run_id}")
def research_experiment_detail(
    run_id: str,
    positions_limit: int = Query(150, ge=1, le=2000),
    trades_limit: int = Query(500, ge=1, le=5000),
) -> Any:
    """Retrieve complete experiment artifacts: NAV, drawdown, holdings, trades, costs, YAML & metrics."""
    return call_qlib(
        "GET",
        f"/internal/experiments/{run_id}",
        params={"positions_limit": positions_limit, "trades_limit": trades_limit},
        timeout=30.0,
    )


@router.post("/experiments/compare")
def research_compare_experiments(req: CompareRequest) -> Any:
    """Align and compare multiple Qlib Recorder experiments side-by-side."""
    return call_qlib("POST", "/internal/experiments/compare", payload=req.model_dump(), timeout=30.0)


@router.post("/experiments/{run_id}/reproduce")
def research_reproduce_experiment(run_id: str) -> Any:
    """Re-execute a recorded experiment from its stored resolved YAML configuration."""
    return call_qlib("POST", f"/internal/experiments/{run_id}/reproduce", timeout=30.0)


@router.post("/robust/run")
def research_run_robust(req: dict[str, Any] = Body(..., description="config, grid, objective, periods, holdout, min_trades")) -> Any:
    """Choose strategy settings over several separate periods; the winner is checked once on a holdout."""
    return call_qlib("POST", "/internal/robust/run", payload=req, timeout=30.0)


@router.get("/robust")
def research_list_robust(limit: int = Query(30, ge=1, le=200)) -> Any:
    return call_qlib("GET", "/internal/robust", params={"limit": limit}, timeout=15.0)


@router.get("/robust/{run_id}")
def research_robust_detail(run_id: str) -> Any:
    return call_qlib("GET", f"/internal/robust/{run_id}", timeout=15.0)


@router.get("/benchmarks")
def research_benchmarks() -> Any:
    """Return latest persisted 8-group acceptance benchmarks, sensitivity, start-date & CAPM audit reports."""
    return call_qlib("GET", "/internal/benchmarks", timeout=30.0)


@router.get("/low-turnover")
def research_low_turnover() -> dict[str, Any]:
    """Return Phase 4 Step 1 paired Low-Turnover Rank-Buffer study & forward shadow ledger."""
    if not _LOW_TURNOVER_REPORT.exists():
        return {
            "available": False,
            "message": "Phase 4 Step 1 report not generated yet. Run `python -m qlib_engine.benchmarks.run_low_turnover_study` in `.venv-qlib`.",
        }
    data = json.loads(_LOW_TURNOVER_REPORT.read_text(encoding="utf-8"))
    if _FORWARD_SHADOW_REPORT.exists():
        try:
            data["forward_shadow"] = _read_forward_shadow()
        except Exception:
            pass
    return {"available": True, **data}


@router.get("/model-comparison")
def research_model_comparison() -> dict[str, Any]:
    """Return Phase 4 Step 2 low-turnover 4-model x 2-feature comparison & forward shadow ledger."""
    if not _MODEL_COMPARE_REPORT.exists():
        return {
            "available": False,
            "message": "Phase 4 Step 2 report not generated yet. Run `python -m qlib_engine.benchmarks.run_phase4_model_and_forward` in `.venv-qlib`.",
        }
    data = json.loads(_MODEL_COMPARE_REPORT.read_text(encoding="utf-8"))
    if _FORWARD_SHADOW_REPORT.exists():
        try:
            data["forward_shadow"] = _read_forward_shadow()
        except Exception:
            pass
    return {"available": True, **data}


@router.get("/event-study")
def research_event_study() -> dict[str, Any]:
    """Return the Phase 5 earnings/news event study: data audits, signal diagnostics and paired Qlib backtests."""
    if not _EVENT_TRAINING_MANIFEST.exists():
        return {
            "available": False,
            "message": "Phase 5 not generated yet. Run `python -m factor_platform.phase5_event_study` in `.venv`, "
            "then `python -m qlib_engine.benchmarks.run_phase5_event_comparison` in `.venv-qlib`.",
        }
    training = json.loads(_EVENT_TRAINING_MANIFEST.read_text(encoding="utf-8"))
    news = training.get("news", {})
    if isinstance(news.get("event_class"), dict):
        news["event_class"].pop("sample_events", None)
    out: dict[str, Any] = {
        "available": True,
        "training": {k: training.get(k) for k in ("generated_at", "label", "protocol", "earnings", "earnings_feature_ic", "arms", "signal_diagnostics", "phase4_reproduction")},
        "news": news,
        "backtest": None,
    }
    if out["training"].get("earnings"):
        out["training"]["earnings"].pop("revision_chain_example", None)
    if _EVENT_COMPARISON_REPORT.exists():
        rep = json.loads(_EVENT_COMPARISON_REPORT.read_text(encoding="utf-8"))
        rep.pop("signal_diagnostics", None)
        out["backtest"] = rep
    return out


@router.get("/earnings-compare")
def research_earnings_compare(
    ticker: str = Query(..., min_length=1, max_length=20),
    as_of: str | None = Query(None, pattern=r"^\d{4}-\d{2}-\d{2}$", description="Only filings usable by this date count (default: today, New York)"),
    compare: str = Query("qoq", pattern="^(qoq|yoy)$", description="qoq = previous quarter, yoy = same quarter last year"),
) -> dict[str, Any]:
    """Compare two disclosed quarters with first/latest values, revisions and SEC filing links."""
    try:
        return compare_earnings(PITDataStore(), ticker, as_of, compare)
    except SecurityNotFound as exc:
        raise HTTPException(404, str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc


@router.get("/trail")
def research_trail() -> dict[str, Any]:
    """Snapshot, factors, experiments, forward simulation and conclusion, with links; plus where each is used."""
    return build_trail()


@router.get("/agent-evaluation")
def research_agent_evaluation() -> dict[str, Any]:
    """Phase 8: what each stage of the research agents added on the stored cases."""
    if not AGENT_EVAL.exists():
        return {"available": False, "message": "Not generated yet. Run `python -m agents.stage_eval` in `.venv`."}
    return {"available": True, **json.loads(AGENT_EVAL.read_text(encoding="utf-8"))}


@router.get("/return-attribution")
def research_return_attribution(mode: str = Query("live", pattern="^(live|replay|control)$", description="live = forward ledger, replay = labelled historical replay, control = frozen strategies paired with the control group")) -> dict[str, Any]:
    """Excess return over SPY of the three frozen strategies, split into cash, sector, selection and cost."""
    path = _ATTRIBUTION_REPORTS[mode]
    if not path.exists():
        module = {"live": "return_attribution", "replay": "return_attribution --replay", "control": "forward_control"}[mode]
        return {"available": False, "mode": mode, "message": f"Not generated yet. Run `python -m qlib_engine.benchmarks.{module}` in `.venv-qlib`."}
    data = json.loads(path.read_text(encoding="utf-8"))
    for s in data["strategies"]:
        for d in s["daily"]:
            for heavy in ("sector_weights", "benchmark_sector_weights", "benchmark"):
                d.pop(heavy, None)
    return {"available": True, **data}


@router.get("/forward-shadow")
def research_forward_shadow() -> dict[str, Any]:
    """Return frozen forward shadow ledger with pre-trade snapshots, accumulated PnL, and unsettled counts."""
    if not _FORWARD_SHADOW_REPORT.exists():
        return {
            "available": False,
            "message": "Forward shadow ledger not initialized yet.",
        }
    return {"available": True, **_read_forward_shadow()}


@router.get("/cross-validate")
def research_cross_validate(
    model_id: str = Query("ridge|enhanced"),
    top_k: int = Query(12, ge=5, le=25),
    cost_bps: float = Query(10.0, ge=0.0, le=50.0),
) -> Any:
    """Run matched-assumption cross-validation between Qlib native engine and legacy portfolio/backtest.py."""
    return call_qlib(
        "GET",
        "/internal/cross-validate",
        params={"model_id": model_id, "top_k": top_k, "cost_bps": cost_bps},
        timeout=120.0,
    )
