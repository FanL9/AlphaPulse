"""Run a module of this project without a window, so that closing a window cannot stop it.

Used by the Windows task AlphaPulse_ForwardShadow_Daily, directly or through run_forward_shadow_task.cmd:

    pythonw.exe data_pipeline/run_hidden.py data_pipeline.run_daily_forward_shadow windows_scheduler

The second argument is written into the run record as the trigger. When the task calls this file directly, Windows
also sees how long the run takes and how it ended.

Output goes to data/qlib/logs/<module>.out.log. A run that ends with an error before it could register itself is
added to the task list as failed, which raises an alert in the web app.
"""
from __future__ import annotations

import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
KEEP_BYTES = 2_000_000


def run(module: str, kind: str, label: str, log_dir: Path = ROOT / "data" / "qlib" / "logs") -> int:
    from ops import store

    log_dir.mkdir(parents=True, exist_ok=True)
    log = log_dir / f"{module.rsplit('.', 1)[-1]}.out.log"
    if log.exists() and log.stat().st_size > KEEP_BYTES:
        log.replace(log.with_suffix(".old"))
    started = time.time()
    with open(log, "ab") as out:
        # a hidden console, which the processes started by the module share
        code = subprocess.run([str(Path(sys.executable).with_name("python.exe")), "-m", module], cwd=ROOT, stdin=subprocess.DEVNULL,
                              stdout=out, stderr=subprocess.STDOUT, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0)).returncode
    if code and not any(j["kind"] == kind and j["created"] >= started - 1 for j in store.list_jobs()):
        tail = log.read_text(encoding="utf-8", errors="replace").strip().splitlines()[-1:]
        store.update_job(store.create_job(kind, label), status="failed", error=f"Ended with code {code} before it started work. {' '.join(tail)[:500]}")
    return code


if __name__ == "__main__":
    if len(sys.argv) > 2:
        os.environ["FORWARD_SHADOW_TRIGGER"] = sys.argv[2]
    sys.exit(run(sys.argv[1], "forward_task", "Daily forward simulation"))
