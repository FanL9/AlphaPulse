"""track(): register a background job, wait until its memory fits, and record how it ended.

    with track("backtest", "Ridge, top 12", need_gb=1.2, link="#/research/backtest") as job:
        job.progress(40, "Running the backtest")

A problem with the registry itself never stops the work: the job then runs untracked and the log says so.
"""
from __future__ import annotations

import logging
import os
import sqlite3
import threading
import time
from contextlib import contextmanager
from typing import Any, Iterator

from ops import store

log = logging.getLogger("ops.jobs")
KEEP_FREE_GB = float(os.getenv("ALPHAPULSE_KEEP_FREE_GB", "1.0"))
POLL_S = 3.0
SAMPLE_S = 1.0
HEARTBEAT_S = 30.0


class JobCancelled(RuntimeError):
    """The user stopped the job."""


class NotEnoughMemory(RuntimeError):
    """The job waited for free memory until its time limit."""


class Job:
    def __init__(self, job_id: str | None):
        self.id = job_id                      # None: the registry is not available
        self.outcome: dict[str, Any] = {}
        self.peak_gb = 0.0

    def _write(self, **fields: Any) -> None:
        if self.id is None:
            return
        try:
            store.update_job(self.id, **fields)
        except sqlite3.Error as exc:
            log.warning("job %s not updated: %s", self.id, exc)

    def progress(self, pct: float, message: str = "") -> None:
        self._write(progress=round(float(pct), 1), message=message)

    def result(self, **data: Any) -> None:
        self.outcome["result"] = data

    def link(self, href: str) -> None:
        self._write(link=href)

    def fail(self, error: str) -> None:
        """For work that reports a failure in its return value instead of raising."""
        self.outcome["status"], self.outcome["error"] = "failed", error

    def cancelled(self) -> bool:
        try:
            return self.id is not None and store.cancel_requested(self.id)
        except sqlite3.Error:
            return False

    def check_cancelled(self) -> None:
        if self.cancelled():
            raise JobCancelled("Stopped by the user.")


def queue(kind: str, label: str, **kw: Any) -> str | None:
    """Show a job before a worker thread picks it up; pass the id to track()."""
    try:
        return store.create_job(kind, label, **kw)
    except sqlite3.Error as exc:
        log.warning("job registry not available: %s", exc)
        return None


def needed_gb(kind: str, default: float) -> float:
    """The given estimate, or more when recent runs of this kind used more (at most twice the estimate)."""
    if default <= 0 or os.getenv("ALPHAPULSE_MEMORY_GATE", "1") == "0":
        return 0.0
    try:
        return round(min(2 * default, max(default, 1.1 * store.recent_peak_gb(kind))), 2)
    except sqlite3.Error:
        return default


def _wait_for_memory(job: Job, need: float, wait_s: float, proceed: bool) -> None:
    deadline = time.monotonic() + wait_s
    while True:
        job.check_cancelled()
        late = time.monotonic() >= deadline
        ok, usable = store.try_admit(job.id, need, KEEP_FREE_GB, force=late and proceed)
        if ok:
            if late and proceed and usable < need + KEEP_FREE_GB:
                log.warning("job %s started with %.1f GB usable memory, %.1f GB wanted", job.id, usable, need)
                job._write(message=f"Started with little free memory ({usable:.1f} GB usable)")
            return
        if late:
            raise NotEnoughMemory(f"Needs about {need:.1f} GB of free memory, {max(0.0, usable):.1f} GB usable after {wait_s / 60:.0f} minutes. Close other programs and start it again.")
        job._write(status="waiting_memory", message=f"Waiting for memory: needs {need:.1f} GB plus {KEEP_FREE_GB:.1f} GB kept free, {max(0.0, usable):.1f} GB usable now")
        time.sleep(min(POLL_S, max(0.05, deadline - time.monotonic())))


def _sample(job: Job, stop: threading.Event) -> None:
    """Highest memory use, and a heartbeat for readers on another host."""
    start, saved, beat = store.tree_rss_gb(os.getpid()), 0.0, time.monotonic()
    while not stop.wait(SAMPLE_S):
        if time.monotonic() - beat > HEARTBEAT_S:
            beat = time.monotonic()
            job._write()
        job.peak_gb = max(job.peak_gb, store.tree_rss_gb(os.getpid()) - start)
        if job.peak_gb > saved + 0.1:
            saved = job.peak_gb
            job._write(peak_gb=round(saved, 2))


@contextmanager
def track(kind: str, label: str, *, need_gb: float = 0.0, link: str = "", wait_s: float = 1800.0,
          proceed: bool = False, cancellable: bool = False, job_id: str | None = None) -> Iterator[Job]:
    """`proceed`: after `wait_s` run anyway. Used for the daily jobs, where a late start is worse than a tight one."""
    need = needed_gb(kind, need_gb)
    job = Job(job_id or queue(kind, label, need_gb=need, link=link, cancellable=cancellable))
    stop, sampler = threading.Event(), None
    try:
        if job.id is not None:
            try:
                _wait_for_memory(job, need, wait_s, proceed)
            except sqlite3.Error as exc:
                log.warning("job registry not available, running untracked: %s", exc)
                job.id = None
        if job.id is not None:
            sampler = threading.Thread(target=_sample, args=(job, stop), daemon=True, name=f"job-{job.id}")
            sampler.start()
        yield job
    except JobCancelled as exc:
        job.outcome.update(status="cancelled", error=str(exc))
        raise
    except BaseException as exc:
        job.outcome.update(status="failed", error=f"{type(exc).__name__}: {exc}"[:2000])
        raise
    finally:
        stop.set()
        if sampler is not None:
            sampler.join(timeout=5)
        done = {"status": "done", "progress": 100, **job.outcome}
        if done["status"] != "done":
            done.pop("progress")
        if job.peak_gb > 0.05:
            done["peak_gb"] = round(job.peak_gb, 2)
        job._write(**done)
