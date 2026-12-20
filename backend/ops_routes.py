"""FastAPI routes (/api/ops/*): overview page, background jobs, alerts and memory."""
from __future__ import annotations

import json
import sqlite3
from pathlib import Path
from typing import Any

import psutil
from fastapi import APIRouter, Body, HTTPException

from backend.research_client import call_qlib
from data_pipeline.monitor import CONTROL, Monitor, preopen_status
from ops import store
from ops.jobs import KEEP_FREE_GB

router = APIRouter(prefix="/api/ops", tags=["Operations"])
ROOT = Path(__file__).resolve().parents[1]
FORWARD = ROOT / "data" / "qlib" / "forward_shadow"
BENCH = ROOT / "data" / "qlib" / "benchmarks"
LABELS = {"orig_base32": "Original Base32", "orig_deepseek_pareto": "Original DeepSeek-enhanced", "challenger_ensemble_deepseek": "Ensemble + DeepSeek"}
monitor: Monitor | None = None               # set by the web app at startup


def start_monitor(location: str) -> None:
    global monitor
    monitor = Monitor(location)
    monitor.start()


def _read(path: Path) -> dict[str, Any] | None:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def _memory() -> dict[str, float]:
    vm = psutil.virtual_memory()
    with store.connect() as con:
        promised = store.promised_gb(con)
    return {"total_gb": round(vm.total / 1024**3, 1), "free_gb": round(vm.available / 1024**3, 1), "promised_gb": round(promised, 1), "keep_free_gb": KEEP_FREE_GB}


@router.get("/summary")
def ops_summary() -> dict[str, Any]:
    """Small and cheap: the page asks for it every few seconds."""
    try:
        alerts, jobs, memory = store.list_alerts(20), store.list_jobs(40), _memory()
    except sqlite3.Error as exc:
        raise HTTPException(503, f"The job registry is not readable: {exc}") from exc
    return {"alerts": alerts, "jobs": jobs, "memory": memory, "checked_at": monitor.checked_at if monitor else None,
            "unread": sum(a["acked"] is None for a in alerts["open"]), "active_jobs": sum(j["status"] in store.ACTIVE for j in jobs)}


@router.post("/check")
def ops_check() -> dict[str, Any]:
    """Run the health check now."""
    if monitor is None:
        raise HTTPException(503, "The monitor is not running.")
    if monitor.check():           # something new: look again at once instead of waiting for the next round
        monitor.check()
    return ops_summary()


@router.post("/alerts/{alert_id}/ack")
def ops_ack(alert_id: int, acked: bool = Body(True, embed=True)) -> dict[str, Any]:
    if not store.ack_alert(alert_id, acked):
        raise HTTPException(404, "This alert is not open any more.")
    return {"id": alert_id, "acked": acked}


@router.get("/jobs/{job_id}")
def ops_job(job_id: str) -> dict[str, Any]:
    job = store.get_job(job_id)
    if job is None:
        raise HTTPException(404, "Unknown job.")
    return job


@router.post("/jobs/{job_id}/cancel")
def ops_cancel(job_id: str) -> dict[str, Any]:
    if store.get_job(job_id) is None:              # in Docker the engine keeps its own list
        return call_qlib("POST", f"/internal/jobs/{job_id}/cancel", timeout=15.0)
    if not store.request_cancel(job_id):
        raise HTTPException(409, "This job has finished or cannot be stopped.")
    return {"id": job_id, "status": "stopping"}


def _latest_orders(folder: Path, sid: str) -> dict[str, Any] | None:
    files = sorted([*folder.glob(f"live_pretrade_for_*_{sid}.json"), *folder.glob(f"rebalance_for_*_{sid}.json")], key=lambda p: p.name.split("_for_")[1])
    d = _read(files[-1]) if files else None
    if not d:
        return None
    w = d.get("target_weights") or {}
    return {"for_session": d["target_execution_date"], "signal_date": d["signal_date"], "cash": round(1 - sum(w.values()), 6),
            "targets": [{"ticker": k, "weight": v} for k, v in sorted(w.items(), key=lambda x: -x[1])]}


def _strategies(preopen: dict[str, Any] | None) -> list[dict[str, Any]]:
    live, ctl = _read(BENCH / "phase7_attribution_live.json") or {}, _read(BENCH / "phase7_attribution_control.json") or {}
    by_id = {s["strategy_id"]: s for r in (ctl, live) for s in r.get("strategies", [])}
    due = {s["strategy_id"]: s for s in (preopen or {}).get("strategies", [])}
    out = []
    for sid, label in LABELS.items():
        row: dict[str, Any] = {"id": sid, "label": label}
        for group, key, folder in (("frozen", sid, FORWARD), ("control", f"ctl_{sid}", CONTROL)):
            s = by_id.get(key) or {}
            r = s.get("result") or {}
            row[group] = {"days": s.get("recorded_days", 0), "net_return": r.get("net_return"), "spy_return": r.get("spy_return"), "excess_return": r.get("excess_return"),
                          "orders": _latest_orders(folder, key), "preopen": due.get(key)}
        out.append(row)
    return out


@router.get("/overview")
def ops_overview() -> dict[str, Any]:
    """Everything the start page shows about the running system. Reads saved files only."""
    try:
        preopen = preopen_status()
    except (OSError, KeyError, ValueError):
        preopen = None
    live = _read(BENCH / "phase7_attribution_live.json") or {}
    return {"preopen": preopen, "window": live.get("first_window"), "strategies": _strategies(preopen), "health": monitor.rows if monitor else [],
            "checked_at": monitor.checked_at if monitor else None}
