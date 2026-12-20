"""Background jobs and alerts in one small SQLite file, shared by every process of the project.

In Docker the containers share the file but cannot see each other's processes. A job therefore stores its host, and
jobs of another host count as alive while they write a heartbeat.
"""
from __future__ import annotations

import json
import os
import socket
import sqlite3
import time
import uuid
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator

import psutil

ROOT = Path(__file__).resolve().parents[1]
ACTIVE = ("queued", "waiting_memory", "running")
FINAL = ("done", "failed", "cancelled", "interrupted")
KEEP_JOBS = 300
HOST = socket.gethostname()
SILENT_S = 180.0                # a running or waiting job of another host without a heartbeat for this long is dead
SILENT_QUEUED_S = 6 * 3600.0    # a queued job has no heartbeat yet
_ready: set[str] = set()

_SCHEMA = """
CREATE TABLE IF NOT EXISTS jobs (
    id TEXT PRIMARY KEY, kind TEXT NOT NULL, label TEXT NOT NULL, status TEXT NOT NULL,
    progress REAL DEFAULT 0, message TEXT DEFAULT '', link TEXT DEFAULT '', error TEXT,
    need_gb REAL DEFAULT 0, peak_gb REAL, rss_start REAL DEFAULT 0,
    pid INTEGER, pid_started REAL, host TEXT, cancellable INTEGER DEFAULT 0, cancel_requested INTEGER DEFAULT 0,
    result TEXT, created REAL NOT NULL, started REAL, updated REAL NOT NULL, finished REAL);
CREATE INDEX IF NOT EXISTS jobs_status ON jobs(status);
CREATE INDEX IF NOT EXISTS jobs_created ON jobs(created);
CREATE TABLE IF NOT EXISTS alerts (
    id INTEGER PRIMARY KEY AUTOINCREMENT, key TEXT NOT NULL, severity TEXT NOT NULL, title TEXT NOT NULL,
    detail TEXT DEFAULT '', hint TEXT DEFAULT '', link TEXT DEFAULT '',
    first_seen REAL NOT NULL, last_seen REAL NOT NULL, acked REAL, resolved REAL);
CREATE UNIQUE INDEX IF NOT EXISTS alerts_open ON alerts(key) WHERE resolved IS NULL;
"""


def db_path() -> Path:
    return Path(os.getenv("ALPHAPULSE_OPS_DB") or ROOT / "data" / "ops" / "ops.db")


@contextmanager
def connect(write: bool = False) -> Iterator[sqlite3.Connection]:
    """One short transaction. Writers take the lock at once, so read-then-write steps are atomic across processes."""
    path = db_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    new = str(path) not in _ready or not path.exists()
    con = sqlite3.connect(path, timeout=15, isolation_level=None)
    con.row_factory = sqlite3.Row
    try:
        if new:
            con.executescript(_SCHEMA)
            if "host" not in {r["name"] for r in con.execute("PRAGMA table_info(jobs)")}:
                try:
                    con.execute("ALTER TABLE jobs ADD COLUMN host TEXT")
                except sqlite3.OperationalError:            # another process was faster
                    pass
            _ready.add(str(path))
        con.execute("BEGIN IMMEDIATE" if write else "BEGIN")
        yield con
        con.execute("COMMIT")
    except BaseException:
        if con.in_transaction:
            con.execute("ROLLBACK")
        raise
    finally:
        con.close()


# ---------------------------------------------------------------- processes
def _process_started(pid: int) -> float | None:
    try:
        return psutil.Process(pid).create_time()
    except psutil.Error:
        return None


def process_alive(pid: int | None, started: float | None) -> bool:
    """False when the process is gone or its number now belongs to another process."""
    if not pid:
        return False
    now = _process_started(pid)
    return now is not None and (started is None or abs(now - started) < 2.0)


def tree_rss_gb(pid: int) -> float:
    """Memory of a process and its children; the daily task does its work in child processes."""
    try:
        root = psutil.Process(pid)
        procs = [root, *root.children(recursive=True)]
    except psutil.Error:
        return 0.0
    total = 0
    for p in procs:
        try:
            total += p.memory_info().rss
        except psutil.Error:
            continue
    return total / 1024**3


# ---------------------------------------------------------------- jobs
def create_job(kind: str, label: str, *, need_gb: float = 0.0, link: str = "", cancellable: bool = False, job_id: str | None = None) -> str:
    jid, now, pid = job_id or uuid.uuid4().hex[:12], time.time(), os.getpid()
    with connect(write=True) as con:
        con.execute("INSERT OR REPLACE INTO jobs (id, kind, label, status, need_gb, link, pid, pid_started, host, cancellable, created, updated) VALUES (?,?,?,'queued',?,?,?,?,?,?,?,?)",
                    (jid, kind, label, need_gb, link, pid, _process_started(pid), HOST, int(cancellable), now, now))
        con.execute("DELETE FROM jobs WHERE finished IS NOT NULL AND id NOT IN (SELECT id FROM jobs ORDER BY created DESC LIMIT ?)", (KEEP_JOBS,))
    return jid


def update_job(job_id: str, **fields: Any) -> None:
    if "result" in fields and fields["result"] is not None:
        fields["result"] = json.dumps(fields["result"], ensure_ascii=False, default=str)
    if fields.get("status") in FINAL:
        fields.setdefault("finished", time.time())
    fields["updated"] = time.time()
    with connect(write=True) as con:
        con.execute(f"UPDATE jobs SET {', '.join(f'{k} = ?' for k in fields)} WHERE id = ?", (*fields.values(), job_id))


def _same_host(r: sqlite3.Row) -> bool:
    return r["host"] is None or r["host"] == HOST


def reap(con: sqlite3.Connection) -> None:
    """Jobs whose process died can never finish by themselves."""
    for r in con.execute("SELECT id, pid, pid_started, host, status, updated FROM jobs WHERE status IN (?,?,?)", ACTIVE).fetchall():
        if _same_host(r):
            alive = process_alive(r["pid"], r["pid_started"])
        else:
            alive = time.time() - r["updated"] < (SILENT_QUEUED_S if r["status"] == "queued" else SILENT_S)
        if not alive:
            con.execute("UPDATE jobs SET status = 'interrupted', error = 'The program running this job stopped before it finished.', finished = updated WHERE id = ?", (r["id"],))


def _view(r: sqlite3.Row) -> dict[str, Any]:
    d = dict(r)
    d["result"] = json.loads(d["result"]) if d["result"] else None
    d["cancellable"], d["cancel_requested"] = bool(d["cancellable"]), bool(d["cancel_requested"])
    end = d["finished"] or time.time()
    d["elapsed_s"] = round(end - (d["started"] or d["created"]), 1)
    d["can_cancel"] = d["status"] in ACTIVE and not d["cancel_requested"] and (d["status"] != "running" or d["cancellable"])
    for k in ("pid", "pid_started", "rss_start", "host"):
        d.pop(k)
    return d


def list_jobs(limit: int = 50) -> list[dict[str, Any]]:
    """Active jobs first, then the newest finished ones."""
    with connect(write=True) as con:
        reap(con)
        rows = con.execute("SELECT * FROM jobs ORDER BY finished IS NOT NULL, created DESC LIMIT ?", (limit,)).fetchall()
    return [_view(r) for r in rows]


def get_job(job_id: str) -> dict[str, Any] | None:
    with connect(write=True) as con:
        reap(con)
        r = con.execute("SELECT * FROM jobs WHERE id = ?", (job_id,)).fetchone()
    return _view(r) if r else None


def request_cancel(job_id: str) -> bool:
    job = get_job(job_id)
    if not job or not job["can_cancel"]:
        return False
    update_job(job_id, cancel_requested=1, message="Stopping…")
    return True


def cancel_requested(job_id: str) -> bool:
    with connect() as con:
        r = con.execute("SELECT cancel_requested FROM jobs WHERE id = ?", (job_id,)).fetchone()
    return bool(r and r["cancel_requested"])


def recent_peak_gb(kind: str, n: int = 10) -> float:
    with connect() as con:
        rows = con.execute("SELECT peak_gb FROM jobs WHERE kind = ? AND status = 'done' AND peak_gb IS NOT NULL ORDER BY finished DESC LIMIT ?", (kind, n)).fetchall()
    return max((r["peak_gb"] for r in rows), default=0.0)


# ---------------------------------------------------------------- memory admission
def promised_gb(con: sqlite3.Connection, skip: str = "") -> float:
    """Memory that running jobs were admitted for but do not use yet."""
    total = 0.0
    for r in con.execute("SELECT id, pid, host, need_gb, peak_gb, rss_start FROM jobs WHERE status = 'running' AND need_gb > 0"):
        if r["id"] != skip:
            used = tree_rss_gb(r["pid"]) - r["rss_start"] if _same_host(r) else r["peak_gb"] or 0.0
            total += max(0.0, r["need_gb"] - max(0.0, used))
    return total


def free_gb() -> float:
    return psutil.virtual_memory().available / 1024**3


def try_admit(job_id: str, need_gb: float, keep_free_gb: float, force: bool = False) -> tuple[bool, float]:
    """Mark the job running when its memory fits. Check and reservation are one step, so two jobs cannot both take the last free memory."""
    with connect(write=True) as con:
        reap(con)
        usable = free_gb() - promised_gb(con, skip=job_id) if need_gb > 0 else float("inf")
        ok = force or need_gb <= 0 or usable >= need_gb + keep_free_gb
        if ok:
            now = time.time()
            con.execute("UPDATE jobs SET status = 'running', started = ?, updated = ?, pid = ?, pid_started = ?, host = ?, rss_start = ?, message = '' WHERE id = ?",
                        (now, now, os.getpid(), _process_started(os.getpid()), HOST, tree_rss_gb(os.getpid()), job_id))
    return ok, usable


# ---------------------------------------------------------------- alerts
def sync_alerts(found: list[dict[str, Any]]) -> None:
    """Open alerts become exactly `found`: new ones are added, known ones refreshed, missing ones resolved."""
    now, keys = time.time(), {a["key"] for a in found}
    with connect(write=True) as con:
        for r in con.execute("SELECT id, key FROM alerts WHERE resolved IS NULL").fetchall():
            if r["key"] not in keys:
                con.execute("UPDATE alerts SET resolved = ? WHERE id = ?", (now, r["id"]))
        for a in found:
            old = con.execute("SELECT id, severity FROM alerts WHERE key = ? AND resolved IS NULL", (a["key"],)).fetchone()
            vals = (a["severity"], a["title"], a.get("detail", ""), a.get("hint", ""), a.get("link", ""), now)
            if old is None:
                con.execute("INSERT INTO alerts (severity, title, detail, hint, link, last_seen, key, first_seen) VALUES (?,?,?,?,?,?,?,?)", (*vals, a["key"], now))
            else:
                worse = old["severity"] != "error" and a["severity"] == "error"      # a warning that became an error is shown again
                con.execute(f"UPDATE alerts SET severity = ?, title = ?, detail = ?, hint = ?, link = ?, last_seen = ?{', acked = NULL' if worse else ''} WHERE id = ?", (*vals, old["id"]))
        con.execute("DELETE FROM alerts WHERE resolved < ?", (now - 60 * 86400,))


def list_alerts(history: int = 20) -> dict[str, list[dict[str, Any]]]:
    with connect() as con:
        live = con.execute("SELECT * FROM alerts WHERE resolved IS NULL ORDER BY acked IS NOT NULL, severity != 'error', first_seen DESC").fetchall()
        past = con.execute("SELECT * FROM alerts WHERE resolved IS NOT NULL ORDER BY resolved DESC LIMIT ?", (history,)).fetchall()
    return {"open": [dict(r) for r in live], "resolved": [dict(r) for r in past]}


def ack_alert(alert_id: int, acked: bool = True) -> bool:
    with connect(write=True) as con:
        return con.execute("UPDATE alerts SET acked = ? WHERE id = ? AND resolved IS NULL", (time.time() if acked else None, alert_id)).rowcount > 0
