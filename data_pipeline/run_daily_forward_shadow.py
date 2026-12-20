"""Daily Automated Post-Close Forward Shadow Updater (Zero Retraining, Zero LLM, Idempotent).

Executed after each US NYSE close (via Windows Task `AlphaPulse_ForwardShadow_Daily` AND hooked at
the end of `data_pipeline/live_update.py:run_update()`):
  1. Acquires a file lock (`daily_job.lock`) so concurrent invocations never collide.
  2. Appends newly closed NYSE daily bars (`<= last_closed_session()`) via `pit_data.sync_forward_bars`.
  3. Data Completeness & Lateness Gate:
       - Requires `>= 95%` active `sp500_pit` bar coverage AND `SPY` bar on `last_closed_session()`.
       - If incomplete/late, logs `SKIPPED_DATA_INCOMPLETE` and exits cleanly (NEVER backdates trades).
  4. If new bars arrived, syncs PIT Lakehouse -> Qlib REG_US binary store in `.venv-qlib`.
  5. Runs ZERO-RETRAIN frozen inference (`factor_platform.phase4_frozen_inference --infer-only`):
       - Verifies frozen joblib bundle SHA-256 digests.
       - NEVER calls `.fit()`, NEVER re-tunes parameters, NEVER calls any LLM.
       - Deduplicates by `(date, ticker)` when re-run on the same day.
  6. Calls `.venv-qlib` `qlib_engine.benchmarks.forward_shadow_engine` to:
       - Mark new eligible live trading days (`>= first_eligible_exec_date`), strictly deduplicated by date.
       - Persist next pre-open target snapshot strictly BEFORE NYSE 09:30 ET open.
       - Automatically generate the 3-strategy first 5-day holding period comparison once ready.
  7. Persists structured run record to `data/qlib/forward_shadow/scheduler_runs.jsonl` and
     plain-text log to `data/qlib/forward_shadow/daily_scheduler.log`.

Usage:
  D:\\DataMining\\.venv\\Scripts\\python.exe -m data_pipeline.run_daily_forward_shadow
"""
from __future__ import annotations

import json
import logging
import os
import subprocess
import sys
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

import pandas as pd
from filelock import FileLock
from filelock import Timeout as LockTimeout

from ops.jobs import track
from factor_platform.phase4_frozen_inference import infer_latest_closed_days
from pit_data.calendar import last_closed_session
from pit_data.catalog import LakehouseCatalog
from pit_data.config import LAKE_ROOT
from pit_data.price_store import price_write_lock
from pit_data.sync_forward_bars import sync_forward_closed_bars

ET = ZoneInfo("America/New_York")
ROOT = Path(__file__).resolve().parents[1]
FORWARD_DIR = ROOT / "data" / "qlib" / "forward_shadow"
RUNS_JSONL = FORWARD_DIR / "scheduler_runs.jsonl"
LOG_FILE = FORWARD_DIR / "daily_scheduler.log"
LOCK_FILE = FORWARD_DIR / "daily_job.lock"
_JOB_LOCK: FileLock | None = None
QLIB_PYTHON = Path(os.getenv("QLIB_PYTHON_EXE", str(ROOT / ".venv-qlib" / "Scripts" / "python.exe")))
MIN_COVERAGE_RATIO = 0.95

log = logging.getLogger("data_pipeline.run_daily_forward_shadow")


def _now_et() -> datetime:
    return datetime.now(timezone.utc).astimezone(ET)


def _fmt_et(dt: datetime | None = None) -> str:
    return (dt or _now_et()).strftime("%Y-%m-%d %H:%M:%S %Z")


def _configure_logging() -> None:
    FORWARD_DIR.mkdir(parents=True, exist_ok=True)
    fmt = logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s")
    root_log = logging.getLogger()
    root_log.setLevel(logging.INFO)
    if not any(isinstance(h, logging.FileHandler) and Path(getattr(h, "baseFilename", "")) == LOG_FILE for h in root_log.handlers):
        fh = logging.FileHandler(LOG_FILE, encoding="utf-8")
        fh.setFormatter(fmt)
        root_log.addHandler(fh)
    if not any(isinstance(h, logging.StreamHandler) and not isinstance(h, logging.FileHandler) for h in root_log.handlers):
        sh = logging.StreamHandler(sys.stdout)
        sh.setFormatter(fmt)
        root_log.addHandler(sh)


def _acquire_lock() -> bool:
    """One cycle at a time. The operating system drops the lock when the process dies, so a crash or a power cut
    cannot block the following days the way a leftover marker file could."""
    global _JOB_LOCK
    FORWARD_DIR.mkdir(parents=True, exist_ok=True)
    lock = FileLock(str(LOCK_FILE))
    try:
        lock.acquire(timeout=0)
    except LockTimeout:
        return False
    _JOB_LOCK = lock
    return True


def _release_lock() -> None:
    global _JOB_LOCK
    if _JOB_LOCK is not None:
        _JOB_LOCK.release()
        _JOB_LOCK = None


def _append_run_record(rec: dict[str, Any]) -> None:
    FORWARD_DIR.mkdir(parents=True, exist_ok=True)
    with RUNS_JSONL.open("a", encoding="utf-8") as fp:
        fp.write(json.dumps(rec, ensure_ascii=False) + "\n")


def check_daily_bar_completeness(target_date: pd.Timestamp) -> dict[str, Any]:
    """Verify `>= 95%` active `sp500_pit` stocks AND `SPY` have closed bars on `target_date`."""
    cat = LakehouseCatalog()
    t_str = target_date.strftime("%Y-%m-%d")
    um = cat.read_table("universe_membership")
    sm = cat.read_table("security_master")
    active = um[
        (um["universe_id"] == "sp500_pit")
        & (pd.to_datetime(um["effective_from"]) <= target_date)
        & (um["effective_to"].isna() | (pd.to_datetime(um["effective_to"]) >= target_date))
    ]
    active_sids = set(active["security_id"].astype(str).unique())
    spy_rows = sm[sm["current_ticker"].astype(str).str.upper() == "SPY"]
    spy_sid = str(spy_rows["security_id"].iloc[0]) if not spy_rows.empty else None

    df = cat.query_df(
        "SELECT DISTINCT security_id FROM prices_daily WHERE CAST(trade_date AS DATE) = CAST(? AS DATE)",
        [t_str],
    )
    present_sids = set(df["security_id"].astype(str).tolist()) if not df.empty else set()
    active_present = len(active_sids & present_sids)
    total_active = max(1, len(active_sids))
    cov_ratio = active_present / total_active
    spy_ok = bool(spy_sid and spy_sid in present_sids)
    complete = bool(spy_ok and cov_ratio >= MIN_COVERAGE_RATIO)
    return {
        "target_date": t_str,
        "active_total": len(active_sids),
        "active_present": active_present,
        "coverage_ratio": round(cov_ratio, 4),
        "spy_present": spy_ok,
        "complete": complete,
    }


def _run_qlib_subprocess(args: list[str], timeout_s: int = 300) -> subprocess.CompletedProcess:
    exe = str(QLIB_PYTHON) if QLIB_PYTHON.exists() else sys.executable
    return subprocess.run(
        [exe, *args],
        cwd=str(ROOT),
        capture_output=True,
        text=True,
        timeout=timeout_s,
    )


def _run_control_group() -> str:
    """Control signals (main environment), then control orders and ledger (Qlib environment)."""
    try:
        steps = (subprocess.run([sys.executable, "-m", "factor_platform.control_inference"], cwd=str(ROOT), capture_output=True, text=True, timeout=1200),)
        if steps[0].returncode == 0:
            steps += (_run_qlib_subprocess(["-m", "qlib_engine.benchmarks.forward_control"], timeout_s=600),)
        bad = next((p for p in steps if p.returncode != 0), None)
        return "OK" if bad is None else f"FAILED: {(bad.stderr or bad.stdout or '')[-400:]}"
    except (OSError, subprocess.SubprocessError) as exc:
        return f"FAILED: {type(exc).__name__}: {exc}"


def _run_reconciliation() -> str:
    """Compare lake, Qlib and the ledgers just written. Reads only; its exit code 1 means they differ."""
    try:
        p = _run_qlib_subprocess(["-m", "qlib_engine.benchmarks.reconcile_forward_prices"])
    except (OSError, subprocess.SubprocessError) as exc:
        return f"FAILED: {type(exc).__name__}: {exc}"
    if p.returncode == 0:
        return "OK"
    return "MISMATCH: see forward_price_reconciliation.json" if p.stdout.lstrip().startswith("{") else f"FAILED: {(p.stderr or p.stdout or '')[-400:]}"


def run_daily_forward_shadow(trigger_source: str = "cli") -> dict[str, Any]:
    """Execute one idempotent post-close forward shadow update cycle.

    The price writer lock is held for the whole cycle, so a Lakehouse rebuild waits instead of swapping the
    price table between the bar sync, the Qlib sync, the frozen inference and the ledger update.
    """
    _configure_logging()
    # Orders must be on disk before the next open, so a lack of memory delays this job by ten minutes at most
    with track("forward_task", "Daily forward simulation", need_gb=2.0, wait_s=600, proceed=True, link="#/research/attribution/live") as job:
        rec = _locked_cycle(trigger_source)
        if not str(rec["status"]).startswith(("OK", "SKIPPED_LOCKED")):
            job.fail(f"{rec['status']}: {rec.get('skip_reason')}")
        elif rec.get("control", "OK") != "OK":
            job.fail(f"The frozen strategies are up to date, the control group is not. {rec['control']}")
        elif rec.get("reconciliation", "OK") != "OK":
            job.fail(f"The ledgers were written, but the price check did not pass. {rec['reconciliation']}")
        return rec


def _locked_cycle(trigger_source: str) -> dict[str, Any]:
    try:
        with price_write_lock(LAKE_ROOT):
            return _run_cycle(trigger_source)
    except LockTimeout:
        now = _fmt_et()
        rec = {
            "run_id": f"fwd_{datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:6]}",
            "trigger": trigger_source, "started_at_et": now, "finished_at_et": now, "status": "SKIPPED_LOCKED",
            "skip_reason": "A Lakehouse rebuild held the price writer lock for too long.",
            "retrained": False, "llm_calls": 0, "runtime_s": 0.0,
        }
        _append_run_record(rec)
        log.warning("%s", rec["skip_reason"])
        return rec


def _run_cycle(trigger_source: str) -> dict[str, Any]:
    run_id = f"fwd_{datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:6]}"
    started_et = _fmt_et()
    t0 = time.time()

    if not _acquire_lock():
        rec = {
            "run_id": run_id,
            "trigger": trigger_source,
            "started_at_et": started_et,
            "finished_at_et": _fmt_et(),
            "status": "SKIPPED_LOCKED",
            "skip_reason": "Another forward shadow job is currently running.",
            "retrained": False,
            "llm_calls": 0,
            "runtime_s": 0.0,
        }
        _append_run_record(rec)
        log.warning("Run %s skipped: lock held.", run_id)
        return rec

    rec: dict[str, Any] = {
        "run_id": run_id,
        "trigger": trigger_source,
        "started_at_et": started_et,
        "status": "RUNNING",
        "skip_reason": None,
        "retrained": False,
        "llm_calls": 0,
    }
    try:
        expected_closed = pd.Timestamp(last_closed_session()).tz_localize(None).normalize()
        rec["expected_closed_session"] = expected_closed.strftime("%Y-%m-%d")

        # Step 1: Append-only sync of closed NYSE bars
        log.info("[%s] Step 1/4: Checking & syncing closed NYSE bars (target=%s)...", run_id, rec["expected_closed_session"])
        sync_res = sync_forward_closed_bars()
        rec["bar_sync"] = {
            "updated": bool(sync_res.get("updated")),
            "new_dates": sync_res.get("new_dates", []),
            "new_rows": int(sync_res.get("new_rows", 0)),
            "revised_bars": sync_res.get("revised_bars", []),
            "held_back": sync_res.get("held_back", []),
        }

        # Step 2: Completeness gate on expected_closed_session
        cov = check_daily_bar_completeness(expected_closed)
        rec["data_completeness"] = cov
        if not cov["complete"]:
            rec["status"] = "SKIPPED_DATA_INCOMPLETE"
            rec["skip_reason"] = (
                f"Incomplete bars for {cov['target_date']}: coverage={cov['coverage_ratio']*100:.1f}% "
                f"(min {MIN_COVERAGE_RATIO*100:.0f}%), spy_present={cov['spy_present']}. "
                "Refusing to score or generate orders on partial data."
            )
            rec["finished_at_et"] = _fmt_et()
            rec["runtime_s"] = round(time.time() - t0, 2)
            _append_run_record(rec)
            log.warning("[%s] %s", run_id, rec["skip_reason"])
            return rec

        # Recheck the Qlib snapshot even if a prior attempt already appended the bars.
        if cov["complete"]:
            log.info("[%s] Step 2/4: Syncing new PIT bars to Qlib REG_US store...", run_id)
            p_sync = _run_qlib_subprocess(
                ["-c", "from qlib_engine.data.pit_bridge import sync_lakehouse_to_qlib; sync_lakehouse_to_qlib(force=False)"]
            )
            if p_sync.returncode != 0:
                raise RuntimeError(f"Qlib sync failed: {p_sync.stderr[-400:]}")
            rec["qlib_synced"] = True

        # Step 4: Zero-retrain frozen inference
        log.info("[%s] Step 3/4: Running zero-retrain frozen model inference...", run_id)
        inf_res = infer_latest_closed_days()
        rec["inference"] = {
            "status": inf_res.get("status"),
            "inferred_days": int(inf_res.get("inferred_days", 0)),
            "retrained": False,
            "llm_calls": 0,
        }

        log.info("[%s] Step 4/4: Updating audited forward shadow ledger & 5-day comparison...", run_id)
        p_fwd = _run_qlib_subprocess(["-m", "qlib_engine.benchmarks.forward_shadow_engine"])
        if p_fwd.returncode != 0:
            raise RuntimeError(f"Forward shadow engine failed: {p_fwd.stderr[-1400:]}")

        # Read-only report on the ledger just written; a failure here must not fail the forward run
        try:
            p_att = _run_qlib_subprocess(["-m", "qlib_engine.benchmarks.return_attribution"])
            rec["attribution"] = "OK" if p_att.returncode == 0 else f"FAILED: {(p_att.stderr or p_att.stdout)[-400:]}"
        except (OSError, subprocess.SubprocessError) as exc:
            rec["attribution"] = f"FAILED: {type(exc).__name__}: {exc}"
        if rec["attribution"] != "OK":
            log.warning("[%s] Return attribution %s", run_id, rec["attribution"])

        # The control group runs last and in its own folder, so it can neither delay nor change the frozen strategies
        rec["control"] = _run_control_group()
        if rec["control"] != "OK":
            log.warning("[%s] Forward control group %s", run_id, rec["control"])

        rec["reconciliation"] = _run_reconciliation()
        if rec["reconciliation"] != "OK":
            log.warning("[%s] Price reconciliation %s", run_id, rec["reconciliation"])

        rec["status"] = "OK_UPDATED" if (sync_res.get("updated") or inf_res.get("inferred_days", 0) > 0) else "OK_DEDUP_NOOP"
        rec["finished_at_et"] = _fmt_et()
        rec["runtime_s"] = round(time.time() - t0, 2)
        _append_run_record(rec)
        log.info("[%s] Complete (%s) in %.1fs.", run_id, rec["status"], rec["runtime_s"])
        return rec

    except Exception as exc:
        rec["status"] = "ERROR"
        rec["skip_reason"] = f"{type(exc).__name__}: {exc}"
        rec["finished_at_et"] = _fmt_et()
        rec["runtime_s"] = round(time.time() - t0, 2)
        _append_run_record(rec)
        log.exception("[%s] Forward shadow daily run failed: %s", run_id, exc)
        return rec
    finally:
        _release_lock()


def main() -> None:
    trigger = os.getenv("FORWARD_SHADOW_TRIGGER", "cli")
    res = run_daily_forward_shadow(trigger_source=trigger)
    print(json.dumps(res, indent=2, ensure_ascii=False))
    if res.get("status") == "ERROR":
        sys.exit(1)


if __name__ == "__main__":
    main()
