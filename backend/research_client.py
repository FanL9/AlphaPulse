"""HTTP client bridging the main AlphaPulse FastAPI gateway to the isolated Qlib Engine microservice."""
from __future__ import annotations

import logging
import os
import subprocess
import threading
import time
from pathlib import Path
from typing import Any

import requests
from fastapi import HTTPException

from ops.http_guard import safe_id

log = logging.getLogger("backend")
# 8001 is the port inside docker-compose, which sets QLIB_ENGINE_URL itself.
DEFAULT_QLIB_URL = "http://127.0.0.1:8002"
ROOT = Path(__file__).resolve().parents[1]
ENGINE_PYTHON = ROOT / ".venv-qlib" / "Scripts" / "python.exe"
ENGINE_LOG = ROOT / "data" / "qlib" / "logs" / "engine.log"
START_TIMEOUT_S = 45.0
autostart = False          # the web server turns this on at startup; tests and scripts never start an engine
_START_LOCK = threading.Lock()


def qlib_engine_url() -> str:
    return os.getenv("QLIB_ENGINE_URL", DEFAULT_QLIB_URL).strip().rstrip("/")


def _answers(timeout: float = 2.0) -> bool:
    try:
        requests.get(f"{qlib_engine_url()}/health", timeout=timeout)
        return True
    except requests.RequestException:
        return False


def start_local_engine() -> bool:
    """Start the engine from .venv-qlib on the default local address and wait until it answers.

    Does nothing when QLIB_ENGINE_URL points elsewhere. The engine exits on its own after this server is gone.
    """
    if not autostart or qlib_engine_url() != DEFAULT_QLIB_URL or not ENGINE_PYTHON.exists():
        return False
    with _START_LOCK:
        if _answers():
            return True
        ENGINE_LOG.parent.mkdir(parents=True, exist_ok=True)
        with open(ENGINE_LOG, "ab") as out:
            proc = subprocess.Popen(
                [str(ENGINE_PYTHON), "-m", "uvicorn", "qlib_engine.server:app", "--host", "127.0.0.1",
                 "--port", DEFAULT_QLIB_URL.rsplit(":", 1)[1]],
                cwd=ROOT, env={**os.environ, "QLIB_ENGINE_PARENT_PID": str(os.getpid())},
                stdin=subprocess.DEVNULL, stdout=out, stderr=subprocess.STDOUT,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        log.info("Qlib engine starting (pid %s)", proc.pid)
        deadline = time.monotonic() + START_TIMEOUT_S
        while time.monotonic() < deadline and proc.poll() is None:
            if _answers():
                return True
            time.sleep(0.5)
        log.warning("Qlib engine did not start (exit code %s), see %s", proc.poll(), ENGINE_LOG)
        if proc.poll() is None:
            proc.kill()
        return False


def call_qlib(
    method: str,
    path: str,
    *,
    params: dict[str, Any] | None = None,
    payload: dict[str, Any] | None = None,
    timeout: float = 120.0,
) -> Any:
    if not all(p == "" or safe_id(p) for p in path.split("/")):           # ids from a request are part of the path
        raise HTTPException(status_code=404, detail="Not found.")
    url = f"{qlib_engine_url()}{path}"

    def send() -> requests.Response:
        return requests.request(method=method.upper(), url=url, params=params, json=payload, timeout=timeout)

    try:
        try:
            resp = send()
        except requests.ConnectionError as exc:
            # Retry only when nothing was listening, so a request is never sent twice
            if "NewConnectionError" not in repr(exc) and "ConnectTimeout" not in type(exc).__name__:
                raise
            if not start_local_engine():
                raise
            resp = send()
    except requests.ConnectionError as exc:
        raise HTTPException(
            status_code=503,
            detail=(
                f"Qlib research engine unreachable at {qlib_engine_url()}. "
                "Start it via `docker compose up -d qlib-engine` or locally with "
                "`.venv-qlib\\Scripts\\uvicorn qlib_engine.server:app --port 8002`."
            ),
        ) from exc
    except requests.Timeout as exc:
        raise HTTPException(status_code=504, detail=f"Qlib engine request timed out ({timeout}s): {path}") from exc
    except requests.RequestException as exc:
        raise HTTPException(status_code=502, detail=f"Qlib engine request failed: {exc}") from exc

    if resp.status_code == 404 and path == "/internal/status":
        raise HTTPException(status_code=503, detail=f"Another program is using {qlib_engine_url()}, so the Qlib engine is not running. Close it, or start the engine on another port and set QLIB_ENGINE_URL.")
    if resp.status_code >= 400:
        try:
            err_body = resp.json()
            detail = err_body.get("detail", err_body)
        except ValueError:
            detail = resp.text[:400]
        raise HTTPException(status_code=resp.status_code, detail=detail)

    try:
        return resp.json()
    except ValueError:
        return {"raw": resp.text}
