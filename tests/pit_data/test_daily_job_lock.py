"""The daily forward job: one cycle at a time, and a killed run never blocks the next day."""
import subprocess
import sys

from data_pipeline import run_daily_forward_shadow as job


def test_lock_is_exclusive_and_survives_a_leftover_file(tmp_path, monkeypatch):
    monkeypatch.setattr(job, "FORWARD_DIR", tmp_path)
    monkeypatch.setattr(job, "LOCK_FILE", tmp_path / "daily_job.lock")
    (tmp_path / "daily_job.lock").write_text('{"pid": 1, "ts": 0}', encoding="utf-8")       # left by a crashed run
    assert job._acquire_lock()
    try:
        other = "import sys; from filelock import FileLock, Timeout\ntry:\n    FileLock(sys.argv[1]).acquire(timeout=0); print('got it')\nexcept Timeout:\n    print('locked')"
        assert subprocess.run([sys.executable, "-c", other, str(job.LOCK_FILE)], capture_output=True, text=True).stdout.strip() == "locked"
    finally:
        job._release_lock()
    assert job._acquire_lock()
    job._release_lock()


def test_lock_is_released_when_its_process_dies(tmp_path, monkeypatch):
    monkeypatch.setattr(job, "FORWARD_DIR", tmp_path)
    monkeypatch.setattr(job, "LOCK_FILE", tmp_path / "daily_job.lock")
    dying = "import os, sys; from filelock import FileLock; FileLock(sys.argv[1]).acquire(); os._exit(1)"
    subprocess.run([sys.executable, "-c", dying, str(job.LOCK_FILE)])
    assert job._acquire_lock()
    job._release_lock()
