"""Internal FastAPI microservice (:8001 in Docker, :8002 locally) hosting the isolated Microsoft Qlib Research Engine."""
from __future__ import annotations

import json
import os
import sqlite3
import threading
import time
import traceback
import uuid
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import yaml
from ops import store as ops_store
from ops.http_guard import SameOriginOnly, safe_id
from ops.jobs import JobCancelled, queue, track
from fastapi import FastAPI, HTTPException, Query
from pydantic import BaseModel, Field

from qlib_engine import config as C
from qlib_engine.backtest.cross_validate import run_legacy_cross_validation
from qlib_engine.backtest.runner import ensure_qlib_initialized
from qlib_engine.data.adapter import sync_qlib_us_data
from qlib_engine.data.manifest import load_manifest
from qlib_engine.signals.alignment import SIGNAL_MODES
from qlib_engine.signals.loader import get_model_catalog
from qlib_engine.strategies.registry import STRATEGY_CATALOG
from qlib_engine.workflow.experiment import (
    compare_experiments,
    get_experiment_detail,
    list_experiments,
    reproduce_experiment,
    run_recorded_experiment,
)
from qlib_engine.workflow.robust import RobustRequest, get_robust, list_robust, plan, run_robust
from qlib_engine.workflow.schema import BacktestConfig, ExperimentConfig, SignalConfig, StrategyConfig, check_inputs


def _exit_with_parent(pid: int) -> None:
    """Stop this engine once the web server that started it is gone and no experiment is running."""
    import psutil

    try:
        parent = psutil.Process(pid)
        while parent.is_running():          # also false when the pid was reused
            time.sleep(5)
    except psutil.NoSuchProcess:
        pass
    while True:
        with _JOBS_LOCK:
            busy = any(j.get("status") in ("queued", "running") for j in _JOBS.values())
        if not busy:
            os._exit(0)
        time.sleep(5)


@asynccontextmanager
async def _lifespan(_app: FastAPI):
    if os.getenv("QLIB_ENGINE_PARENT_PID"):
        threading.Thread(target=_exit_with_parent, args=(int(os.environ["QLIB_ENGINE_PARENT_PID"]),),
                         daemon=True, name="exit-with-parent").start()
    C.ensure_runtime_dirs()
    ensure_qlib_initialized()
    yield


app = FastAPI(title="AlphaPulse Qlib Research Engine (Internal)", version="1.0.0", lifespan=_lifespan)
app.add_middleware(SameOriginOnly)

# Qlib's singleton global state is safest with serialized backtest execution in a single worker thread
_EXECUTOR = ThreadPoolExecutor(max_workers=1, thread_name_prefix="qlib-worker")
_JOBS_LOCK = threading.Lock()
_JOBS: dict[str, dict[str, Any]] = {}


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _update_job(job_id: str, **patch: Any) -> None:
    with _JOBS_LOCK:
        job = _JOBS.setdefault(job_id, {"job_id": job_id, "created_at": _now_iso(), "logs": []})
        log_msg = patch.pop("log_msg", None)
        if log_msg:
            job.setdefault("logs", []).append({"at": _now_iso(), "msg": log_msg})
        job.update(patch)
        job["updated_at"] = _now_iso()
        C.JOBS_DIR.mkdir(parents=True, exist_ok=True)
        (C.JOBS_DIR / f"{job_id}.json").write_text(json.dumps(job, indent=2, ensure_ascii=False), encoding="utf-8")


def _load_job(job_id: str) -> dict[str, Any] | None:
    if not safe_id(job_id):
        return None
    with _JOBS_LOCK:
        if job_id in _JOBS:
            return dict(_JOBS[job_id])
    p = C.JOBS_DIR / f"{job_id}.json"
    if p.exists():
        return json.loads(p.read_text(encoding="utf-8"))
    return None


BACKTEST_GB = {"sp500_pit": 1.5}                     # measured: 1.0 GB for the S&P 500, 0.2 GB for the 99 stocks


def _backtest_gb(universe: str) -> float:
    return BACKTEST_GB.get(universe, 0.5)


def _submit(kind: str, label: str, need_gb: float, work, *, cancellable: bool = False, link: str = "#/research/backtest", **fields: Any) -> str:
    """Queue work on the single Qlib thread; it shows in this service's job list and in the shared task registry."""
    job_id = queue(kind, label, need_gb=need_gb, link=link, cancellable=cancellable) or uuid.uuid4().hex[:12]
    _update_job(job_id, status="queued", progress=0, log_msg="Waiting for the Qlib worker", **fields)

    def _worker() -> None:
        try:
            with track(kind, label, need_gb=need_gb, link=link, cancellable=cancellable, job_id=job_id) as job:
                def say(pct: float, msg: str) -> None:
                    job.progress(pct, msg)
                    _update_job(job_id, status="running", progress=round(pct), log_msg=msg)

                say(5, "Started")
                res = work(say, job)
                job.result(run_id=res.get("run_id"), id=res.get("id"))
            _update_job(job_id, status="completed", progress=100, run_id=res.get("run_id"), result_id=res.get("id"), metrics=res.get("metrics"), log_msg="Finished")
        except JobCancelled as exc:
            _update_job(job_id, status="cancelled", log_msg=str(exc))
        except Exception as exc:
            _update_job(job_id, status="failed", error=f"{type(exc).__name__}: {exc}", traceback=traceback.format_exc(), log_msg=f"Failed: {exc}")

    _EXECUTOR.submit(_worker)
    return job_id


class SyncPayload(BaseModel):
    force_full: bool = False


class RunPayload(BaseModel):
    experiment_name: str = C.DEFAULT_EXPERIMENT_NAME
    run_name: str | None = None
    description: str = ""
    yaml_config: str | None = None
    universe: str = C.UNIVERSE_NAME
    data_snapshot_id: str | None = None
    pit_mode: str = "latest_as_of"
    model_id: str = "ridge|enhanced"
    predictions_file: str | None = None
    signal_mode: str = "pure_alpha"
    strategy: str = "topk_inv_vol"
    top_k: int = 12
    n_drop: int = 4
    hold_rank_buffer: int = 24
    buy_rank_threshold: int = 12
    max_drop_per_rebalance: int = 3
    weight_drift_band: float = 0.025
    base_weighting: str = "topk_inv_vol"
    rebalance_period: int = 5
    rebalance_offset: int = 0
    max_single_weight: float = 0.10
    max_sector_weight: float = 0.30
    target_exposure: float = 1.0
    fill_from_next_rank: bool = False
    account: float = 1_000_000.0
    deal_price: str = "open"
    open_cost_bps: float = 10.0
    close_cost_bps: float = 10.0
    slippage_bps: float = 5.0
    start_time: str = "2024-01-03"
    end_time: str = "2026-11-18"
    signal_shift_days: int = 1
    tags: dict[str, str] = Field(default_factory=dict)


class ComparePayload(BaseModel):
    run_ids: list[str] = Field(..., min_length=1, max_length=20)


def _payload_to_config(req: RunPayload) -> ExperimentConfig:
    if req.yaml_config and req.yaml_config.strip():
        raw = yaml.safe_load(req.yaml_config)
        if not isinstance(raw, dict):
            raise ValueError("yaml_config must parse into a YAML mapping.")
        return check_inputs(ExperimentConfig.model_validate(raw))

    default_name = req.run_name or f"{req.universe}_{req.model_id.replace('|', '_')}_{req.strategy}_k{req.top_k}"
    return check_inputs(ExperimentConfig(
        experiment_name=req.experiment_name,
        run_name=default_name,
        description=req.description,
        universe=req.universe,
        data_snapshot_id=req.data_snapshot_id,
        pit_mode=req.pit_mode,
        signal=SignalConfig(
            model_id=req.model_id,
            predictions_file=req.predictions_file or str(C.TEST_PREDICTIONS_FILE),
            signal_mode=req.signal_mode,
        ),
        strategy=StrategyConfig(
            name=req.strategy,
            top_k=req.top_k,
            n_drop=req.n_drop,
            hold_rank_buffer=req.hold_rank_buffer,
            buy_rank_threshold=req.buy_rank_threshold,
            max_drop_per_rebalance=req.max_drop_per_rebalance,
            weight_drift_band=req.weight_drift_band,
            base_weighting=req.base_weighting,
            rebalance_period=req.rebalance_period,
            rebalance_offset=req.rebalance_offset,
            max_single_weight=req.max_single_weight,
            max_sector_weight=req.max_sector_weight,
            target_exposure=req.target_exposure,
            fill_from_next_rank=req.fill_from_next_rank,
        ),
        backtest=BacktestConfig(
            start_time=req.start_time,
            end_time=req.end_time,
            account=req.account,
            deal_price=req.deal_price,
            open_cost_bps=req.open_cost_bps,
            close_cost_bps=req.close_cost_bps,
            slippage_bps=req.slippage_bps,
            signal_shift_days=req.signal_shift_days,
        ),
        tags=req.tags,
    ))


@app.get("/health")
def health() -> dict[str, Any]:
    return {"ok": True, "service": "qlib-engine", "region": C.QLIB_REGION, "provider_uri": str(C.QLIB_PROVIDER_URI)}


@app.get("/internal/status")
def status() -> dict[str, Any]:
    ensure_qlib_initialized()
    manifest = load_manifest()
    pit_universes: list[str] = [C.UNIVERSE_NAME]
    pit_snapshots: list[dict[str, Any]] = []
    try:
        from pit_data.catalog import LakehouseCatalog

        cat = LakehouseCatalog()
        pit_snapshots = [
            {
                "snapshot_id": s.get("snapshot_id"),
                "as_of_cutoff": s.get("as_of_cutoff"),
                "dq_status": s.get("dq_status"),
                "created_at": s.get("created_at"),
            }
            for s in cat.list_snapshots()[:15]
        ]
        if cat.table_exists("universe_membership"):
            u_df = cat.query_df("SELECT DISTINCT universe_id FROM universe_membership ORDER BY universe_id")
            for u in u_df["universe_id"].astype(str).tolist():
                if u not in pit_universes:
                    pit_universes.append(u)
    except Exception:
        pass
    return {
        "ok": True,
        "service": "alphapulse-qlib-engine",
        "qlib_region": C.QLIB_REGION,
        "mlflow_uri": C.mlflow_tracking_uri(),
        "manifest": manifest,
        "survivorship_bias": (manifest or {}).get("survivorship_bias", C.SURVIVORSHIP_BIAS_DISCLOSURE),
        "models": get_model_catalog(),
        "strategies": STRATEGY_CATALOG,
        "signal_modes": list(SIGNAL_MODES),
        "universes": pit_universes,
        "snapshots": pit_snapshots,
        "defaults": {
            "universe": C.UNIVERSE_NAME,
            "account": C.DEFAULT_ACCOUNT,
            "top_k": C.DEFAULT_TOP_K,
            "rebalance_period": C.DEFAULT_REBALANCE_PERIOD,
            "rebalance_offset": C.DEFAULT_REBALANCE_OFFSET,
            "max_single_weight": C.DEFAULT_MAX_SINGLE_WEIGHT,
            "max_sector_weight": C.DEFAULT_MAX_SECTOR_WEIGHT,
            "open_cost_bps": C.DEFAULT_OPEN_COST_BPS,
            "close_cost_bps": C.DEFAULT_CLOSE_COST_BPS,
            "slippage_bps": C.DEFAULT_SLIPPAGE_BPS,
            "deal_price": C.DEFAULT_DEAL_PRICE,
            "signal_shift_days": 1,
            "start_time": "2024-01-03",
            "end_time": "2026-11-18",
        },
    }


@app.post("/internal/data/sync")
def data_sync(req: SyncPayload) -> dict[str, Any]:
    try:
        from qlib_engine.data.pit_bridge import sync_lakehouse_to_qlib

        res = sync_lakehouse_to_qlib(force=req.force_full)
        ensure_qlib_initialized(force_reinit=True)
        return res
    except Exception:
        res = sync_qlib_us_data(force_full=req.force_full)
        ensure_qlib_initialized(force_reinit=True)
        return res


@app.post("/internal/experiments/run")
def run_experiment_async(req: RunPayload) -> dict[str, Any]:
    try:
        cfg = _payload_to_config(req)
    except Exception as exc:
        raise HTTPException(status_code=422, detail=f"Invalid experiment config: {exc}") from exc

    job_id = _submit(
        "backtest", f"Backtest {cfg.run_name}", _backtest_gb(cfg.universe),
        lambda say, _job: run_recorded_experiment(cfg, progress_cb=say, evidence=True),
        run_name=cfg.run_name, model_id=cfg.signal.model_id, strategy=cfg.strategy.name,
    )
    return {"job_id": job_id, "status": "queued", "run_name": cfg.run_name}


@app.get("/internal/jobs/{job_id}")
def job_status(job_id: str) -> dict[str, Any]:
    job = _load_job(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail=f"Job '{job_id}' not found.")
    if job["status"] in ("queued", "running"):            # why it waits, and whether it can be stopped
        try:
            shared = ops_store.get_job(job_id) or {}
        except sqlite3.Error:
            shared = {}
        job.update({k: shared.get(k) for k in ("message", "can_cancel")})
        if shared.get("status") == "interrupted":
            job.update(status="failed", error=shared["error"])
    return job


@app.post("/internal/jobs/{job_id}/cancel")
def job_cancel(job_id: str) -> dict[str, Any]:
    if not ops_store.request_cancel(job_id):
        raise HTTPException(status_code=409, detail="This job has finished or cannot be stopped.")
    return {"id": job_id, "status": "stopping"}


@app.get("/internal/experiments")
def experiments_list(
    experiment_name: str | None = Query(None),
    model_id: str | None = Query(None),
    strategy: str | None = Query(None),
    limit: int = Query(100, ge=1, le=500),
) -> dict[str, Any]:
    runs = list_experiments(experiment_name=experiment_name, model_id=model_id, strategy=strategy, limit=limit)
    return {"count": len(runs), "experiments": runs}


@app.get("/internal/experiments/{run_id}")
def experiment_detail(
    run_id: str,
    positions_limit: int = Query(150, ge=1, le=2000),
    trades_limit: int = Query(500, ge=1, le=5000),
) -> dict[str, Any]:
    try:
        return get_experiment_detail(run_id, positions_limit=positions_limit, trades_limit=trades_limit)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@app.post("/internal/experiments/compare")
def experiments_compare(req: ComparePayload) -> dict[str, Any]:
    return compare_experiments(req.run_ids)


@app.post("/internal/experiments/{run_id}/reproduce")
def experiment_reproduce(run_id: str) -> dict[str, Any]:
    if not safe_id(run_id):
        raise HTTPException(status_code=404, detail="Unknown run.")
    job_id = _submit(
        "backtest", f"Repeat of backtest {run_id[:8]}", BACKTEST_GB["sp500_pit"],
        lambda say, _job: reproduce_experiment(run_id, progress_cb=say, evidence=True), reproduced_from=run_id,
    )
    return {"job_id": job_id, "status": "queued", "reproduced_from": run_id}


@app.post("/internal/robust/run")
def robust_run(req: RobustRequest) -> dict[str, Any]:
    """Choose strategy settings over several separate periods and check the winner on a holdout."""
    try:
        cfg, settings = plan(req)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    job_id = _submit(
        "robust_selection", f"Robust selection, {len(settings)} settings on {cfg.universe}", _backtest_gb(cfg.universe) + 0.3,
        lambda say, job: run_robust(req, progress=say, stop=job.check_cancelled), cancellable=True, link="#/research/robust",
    )
    return {"job_id": job_id, "status": "queued", "settings": len(settings), "runs": len(settings) * req.periods + 2}


@app.get("/internal/robust")
def robust_list(limit: int = Query(30, ge=1, le=200)) -> dict[str, Any]:
    return {"runs": list_robust(limit)}


@app.get("/internal/robust/{run_id}")
def robust_detail(run_id: str) -> dict[str, Any]:
    try:
        return get_robust(run_id)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@app.get("/internal/benchmarks")
def benchmarks_report() -> dict[str, Any]:
    p = C.BENCHMARKS_DIR / "validation_report.json"
    if not p.exists():
        return {"available": False, "message": "Validation benchmark report has not been generated yet."}
    data = json.loads(p.read_text(encoding="utf-8"))
    return {"available": True, **data}


@app.get("/internal/cross-validate")
def cross_validate(
    model_id: str = Query("ridge|enhanced"),
    top_k: int = Query(12, ge=5, le=25),
    cost_bps: float = Query(10.0, ge=0.0, le=50.0),
) -> dict[str, Any]:
    return run_legacy_cross_validation(model_id=model_id, top_k=top_k, cost_bps=cost_bps)
