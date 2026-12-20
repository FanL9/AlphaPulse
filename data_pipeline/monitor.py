"""Turns the health check, missing pre-open evidence and failed jobs into alerts the web app shows.

The web app runs this every five minutes. By hand:

    D:\\DataMining\\.venv\\Scripts\\python.exe -m data_pipeline.monitor
"""
from __future__ import annotations

import json
import logging
import os
import sqlite3
import threading
import time
from datetime import datetime
from pathlib import Path
from typing import Any

import pandas as pd

from data_pipeline import health_check as H
from ops import store
from pit_data.calendar import NY_TZ, is_trading_day, last_closed_session, next_trading_day, session_open_utc, trading_days

log = logging.getLogger("backend.monitor")
CONTROL = H.ROOT / "data" / "qlib" / "forward_control"
EVERY_S = 300
RECHECK_S = 90                  # longer than the updater's heartbeat interval, so waking from sleep raises no alert
GRACE_H = 5                     # the daily jobs need until about 19:00 New York time after a 16:00 close
DAILY_JOBS = ("daily_update", "lake_rebuild", "forward_task")
JOB_ALERT_S = 24 * 3600
QUIET_JOBS = ("agent_analysis",)            # shown where they were started
# check -> (alert title, what to do, link). The Qlib engine is left out: it starts on demand.
ALERTS = {
    "Updater": ("The price updater is not running", "It restarts together with the web app.", "#/overview"),
    "Last daily update": ("The last daily update needs attention", "The hourly job tries again by itself.", "#/datacenter"),
    "Forward task": ("The daily forward task needs attention", "Run: python -m data_pipeline.run_daily_forward_shadow. It never adds orders after the open.", "#/research/attribution/live"),
    "Control group": ("The control group needs attention", "Run the daily forward task again.", "#/research/attribution/control"),
    "PIT lake": ("The data lake needs attention", "Open the Data Center for the open quality issues.", "#/datacenter"),
    "Market cap": ("Market cap data needs attention", "Run: python -m pit_data.market_cap_audit", "#/datacenter"),
    "Frozen files": ("A frozen strategy file changed", "Restore it from the backup before the next forward run.", "#/research/attribution/live"),
    "Price reconciliation": ("Lake, Qlib and ledger prices differ", "Compare the report data/qlib/benchmarks/forward_price_reconciliation.json before trusting the last forward day.", "#/research/attribution/live"),
}
BEHIND = "Run the daily forward task, or wait for the next one: python -m data_pipeline.run_daily_forward_shadow"


def _order_files(folder: Path, sid: str, day: str) -> list[Path]:
    return [p for p in (folder / f"rebalance_for_{day}_{sid}.json", folder / f"live_pretrade_for_{day}_{sid}.json") if p.exists()]


def preopen_status(now: datetime | None = None, report: Path | None = None, control_report: Path | None = None, day: pd.Timestamp | None = None) -> dict[str, Any]:
    """Does the next (or current) session need orders, and were they on disk before its open?

    The file time on disk counts, not a time written inside the file.
    """
    now = now or datetime.now(NY_TZ)
    today = pd.Timestamp(now.date())
    if day is None:
        day = today if is_trading_day(today) and now.hour < 17 else next_trading_day(today, strict=True)
    open_at = session_open_utc(day)
    out: dict[str, Any] = {"session": f"{day:%Y-%m-%d}", "open_at": open_at.isoformat(), "opened": pd.Timestamp(now) >= open_at, "strategies": []}
    for folder, rep in ((H.FORWARD, report or H.BENCH / "phase4_forward_shadow.json"), (CONTROL, control_report or CONTROL / "control_forward.json")):
        doc = json.loads(rep.read_text(encoding="utf-8"))
        period = int(doc["strategy_rule_summary"]["rebalance_period"])
        for s in doc["tracked_strategies"]:
            first = pd.Timestamp(s["first_valid_exec_date"] or s["first_eligible_exec_date"])
            n = len(trading_days(first, day)) - 1
            due = n >= 0 and n % period == 0
            steps = 0 if due else (period - n % period if n >= 0 else 0)
            following = trading_days(day, day + pd.Timedelta(days=21))
            files = _order_files(folder, s["strategy_id"], out["session"])
            saved = min((p.stat().st_mtime for p in files), default=None)
            out["strategies"].append({
                "strategy_id": s["strategy_id"], "group": "frozen" if folder == H.FORWARD else "control", "due": due,
                "saved_at": saved, "in_time": saved is not None and pd.Timestamp(saved, unit="s", tz="UTC") < open_at,
                "next_rebalance": f"{first if n < 0 else following[steps]:%Y-%m-%d}"})
    return out


def _last_due_session(now: datetime) -> dict[str, Any] | None:
    """The newest rebalance session that has opened already."""
    today = pd.Timestamp(now.date())
    for day in reversed(trading_days(today - pd.Timedelta(days=14), today)):
        if pd.Timestamp(now) >= session_open_utc(day):
            st = preopen_status(now, day=day)
            if any(s["due"] for s in st["strategies"]):
                return st
    return None


def _preopen_alerts(now: datetime | None = None) -> list[dict[str, Any]]:
    """A missed rebalance stays an alert until the next rebalance session; it can be marked read, not solved."""
    now = now or datetime.now(NY_TZ)
    ahead, past = preopen_status(now), _last_due_session(now)
    out = _missing_orders(past) if past else []
    close = pd.Timestamp(last_closed_session(now)).tz_localize(NY_TZ) + pd.Timedelta(hours=16)
    if not ahead["opened"] and pd.Timestamp(now) >= close + pd.Timedelta(hours=3):                   # the task runs about 75 minutes after the close
        out += _missing_orders(ahead)
    return out


def _missing_orders(st: dict[str, Any]) -> list[dict[str, Any]]:
    missing = [s["strategy_id"] for s in st["strategies"] if s["due"] and not s["in_time"]]
    if not missing:
        return []
    late = st["opened"]
    return [{"key": f"preopen:{st['session']}", "severity": "error" if late else "warn",
             "title": f"No pre-open orders for {st['session']}" if late else f"Orders for {st['session']} are not saved yet",
             "detail": ", ".join(missing),
             "hint": "This rebalance is skipped. Orders are never added after the open." if late else "Run the daily forward task before 09:30 New York time: python -m data_pipeline.run_daily_forward_shadow",
             "link": "#/research/attribution/live"}]


def _job_alerts(jobs: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """The newest failure of each kind of job, until a later run of that kind succeeds or a day has passed."""
    out, seen = [], set()
    for j in sorted((j for j in jobs if j["finished"]), key=lambda j: -j["finished"]):
        if j["kind"] in seen or j["kind"] in QUIET_JOBS or j["status"] == "cancelled":
            continue
        seen.add(j["kind"])
        if j["status"] in ("failed", "interrupted") and time.time() - j["finished"] < JOB_ALERT_S:
            out.append({"key": f"job:{j['id']}", "severity": "error" if j["status"] == "failed" else "warn",
                        "title": f"{j['label']} {'failed' if j['status'] == 'failed' else 'was interrupted'}", "detail": (j["error"] or "")[:600],
                        "hint": "Start it again when the cause is fixed.", "link": j["link"] or "#/overview"})
    return out


def _health_alerts(rows: list[dict[str, Any]], jobs: list[dict[str, Any]], now: datetime | None = None) -> list[dict[str, Any]]:
    now = pd.Timestamp(now or datetime.now(NY_TZ))
    working = any(j["kind"] in DAILY_JOBS and j["status"] in store.ACTIVE for j in jobs)
    fresh_close = now < pd.Timestamp(last_closed_session(now)).tz_localize(NY_TZ) + pd.Timedelta(hours=16 + GRACE_H)
    out = []
    for r in rows:
        if r["status"] != H.OK and r["check"] in ALERTS:
            title, hint, link = ALERTS[r["check"]]
            behind = r.get("only_behind", 0)
            if behind:                                   # nothing is wrong, the result is only old
                if working or (behind == 1 and fresh_close):
                    continue
                title, hint = f"{r['check']}: {behind} trading {'day' if behind == 1 else 'days'} behind", BEHIND
            out.append({"key": f"health:{r['check']}", "severity": "error" if r["status"] == H.FAIL else "warn", "title": title, "detail": r["detail"], "hint": hint, "link": link})
    return out


class Monitor:
    """Keeps the last result in memory for the web app and the open alerts in the registry."""

    def __init__(self, location: str):
        self.location = location
        self.rows: list[dict[str, Any]] = []
        self.preopen: dict[str, Any] | None = None
        self.checked_at: float | None = None
        self._before: set[str] = set()
        self._lock = threading.Lock()
        self._wake = threading.Event()

    def check(self) -> bool:
        """One round. Returns True when a new health problem should be looked at again soon."""
        with self._lock:
            jobs = store.list_jobs(store.KEEP_JOBS)
            self.rows = H.run(self.location)
            health = _health_alerts(self.rows, jobs)
            keys = {a["key"] for a in health}
            known = {a["key"] for a in store.list_alerts(0)["open"]}
            # a service that is restarting right now must not raise an alert: a problem counts when two rounds see it
            alerts = [a for a in health if a["key"] in self._before or a["key"] in known]
            fresh = keys - self._before - known
            self._before = keys
            try:
                self.preopen = preopen_status()
                alerts += _preopen_alerts()
            except (OSError, KeyError, ValueError) as exc:
                log.warning("pre-open check not possible: %s", exc)
            alerts += _job_alerts(jobs)
            store.sync_alerts(alerts)
            self.checked_at = time.time()
            return bool(fresh)

    def run_forever(self, first_delay: float = 60.0) -> None:
        wait = first_delay                     # the updater and the engine start together with the web app
        while True:
            self._wake.wait(wait)
            self._wake.clear()
            try:
                wait = RECHECK_S if self.check() else EVERY_S
            except (sqlite3.Error, OSError) as exc:
                log.warning("monitor round failed: %s", exc)
                wait = EVERY_S
            except Exception:
                log.exception("monitor round failed")
                wait = EVERY_S

    def start(self) -> None:
        threading.Thread(target=self.run_forever, daemon=True, name="monitor").start()


def main() -> None:
    m = Monitor(H.running_store() or os.getenv("LIVE_STORE", ""))
    if m.check():
        m.check()
    for a in store.list_alerts(0)["open"]:
        print(f"{a['severity'].upper():<6}{a['title']} | {a['detail']} | {a['hint']}")
    print(json.dumps(m.preopen, indent=2))


if __name__ == "__main__":
    main()
