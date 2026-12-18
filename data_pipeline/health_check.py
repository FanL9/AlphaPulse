"""One command that says whether the local deployment is healthy. Read-only.

    D:\\DataMining\\.venv\\Scripts\\python.exe -m data_pipeline.health_check          # table; exit code 1 when a check fails
    D:\\DataMining\\.venv\\Scripts\\python.exe -m data_pipeline.health_check --json

FAIL: data or a service this project needs is wrong. WARN: an optional part is off, or something to look at.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Callable

import pandas as pd
import requests

from backend import config as BC
from pit_data.calendar import last_closed_session, trading_days
from pit_data.catalog import LakehouseCatalog

ROOT = Path(__file__).resolve().parents[1]
FORWARD = ROOT / "data" / "qlib" / "forward_shadow"
BENCH = ROOT / "data" / "qlib" / "benchmarks"
OK, WARN, FAIL = "OK", "WARN", "FAIL"
ERROR_FIELDS = ("error", "prediction_error", "paper_fund_error", "pit_sync_error", "qlib_sync_error", "forward_shadow_error", "rag_error")


def sessions_behind(day: Any) -> int:
    last = pd.Timestamp(last_closed_session()).tz_localize(None).normalize()
    return max(0, len(trading_days(pd.Timestamp(day).normalize(), last)) - 1)


def _json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def running_store() -> str | None:
    """The --store of the updater that is running now; the app may be started with a store this shell does not know."""
    try:
        import psutil
    except ImportError:
        return None
    for p in psutil.process_iter(["cmdline"]):
        cmd = p.info["cmdline"] or []
        if any(str(c).endswith("live_update.py") for c in cmd) and "--store" in cmd[:-1]:
            return cmd[cmd.index("--store") + 1]
    return None


def web() -> tuple[str, str]:
    url = os.getenv("ALPHAPULSE_URL", "http://127.0.0.1:8000")
    r = requests.get(f"{url}/api/health", timeout=10)
    return (OK if r.ok else FAIL), f"{url} answered {r.status_code}"


def qlib_engine() -> tuple[str, str]:
    from backend.research_client import qlib_engine_url

    try:
        r = requests.get(f"{qlib_engine_url()}/health", timeout=5)
        if r.status_code == 404:
            return WARN, f"another program is using {qlib_engine_url()}; the Qlib engine is not running"
        return (OK if r.ok else WARN), f"{qlib_engine_url()} answered {r.status_code}"
    except requests.RequestException:
        return WARN, f"{qlib_engine_url()} is off. The web app starts it when the Research Lab is opened"


def updater(location: str) -> tuple[str, str]:
    if location.startswith("mongodb"):
        return WARN, "MongoDB store: check the updater container"
    beat = _json(Path(location) / "scheduler.lock")["beat"]
    age = time.time() - beat
    return (OK if age < 300 else FAIL), f"last heartbeat {age:.0f} s ago ({location})"


def last_update(location: str) -> tuple[str, str]:
    from live_store import open_store

    rec = open_store(location).last_log() or {}
    errors = [f"{k}: {rec[k]}" for k in ERROR_FIELDS if rec.get(k) not in (None, "", "None") and not pd.isna(rec.get(k))]
    behind = sessions_behind(rec["data_through"]) if rec.get("data_through") is not None else None
    status = FAIL if rec.get("status") != "ok" or behind is None or behind > 1 else WARN if errors or behind else OK
    return status, f"{rec.get('status')} at {str(rec.get('finished_at'))[:19]} UTC, prices through {str(rec.get('data_through'))[:10]}" + (f"; {'; '.join(errors)[:300]}" if errors else "")


def forward_task() -> tuple[str, str]:
    rec = {}
    for line in reversed((FORWARD / "scheduler_runs.jsonl").read_text(encoding="utf-8").splitlines()):
        if line.strip():
            rec = json.loads(line)
            break
    good = str(rec.get("status", "")).startswith("OK")
    day = rec.get("expected_closed_session")
    behind = sessions_behind(day) if day else 99
    status = FAIL if not good or behind > 1 else WARN if behind or rec.get("attribution", "OK") != "OK" else OK
    return status, f"{rec.get('status')} for {day} at {rec.get('finished_at_et')}, attribution {rec.get('attribution', 'not run')}" + (f"; {rec['skip_reason']}" if rec.get("skip_reason") else "")


def control_group() -> tuple[str, str]:
    r = _json(BENCH / "phase7_attribution_control.json")
    late = [p["control"] for p in r["pairs"] if not p["orders"]["both_before_open"]]
    days = {str(pd.to_datetime(pd.read_parquet(ROOT / "data" / "qlib" / "forward_control" / "signals" / f"{p['control']}.parquet", columns=["date"])["date"]).max().date()) for p in r["pairs"]}
    behind = max(sessions_behind(d) for d in days)
    status = FAIL if late or r["reconciliation"]["ok"] is False or behind > 1 else WARN if behind else OK
    return status, f"{len(r['pairs'])} pairs, signals through {', '.join(sorted(days))}, {r['common_window']['days']} common forward days" + (f"; orders not saved before the open: {', '.join(late)}" if late else "")


def lake() -> tuple[str, str]:
    cat = LakehouseCatalog()
    snap = cat.get_snapshot("latest") or {}
    last = cat.query_df("SELECT MAX(trade_date) AS d, COUNT(*) - COUNT(DISTINCT (security_id, trade_date, source)) AS dup FROM prices_daily").iloc[0]
    behind = sessions_behind(last["d"])
    status = FAIL if last["dup"] or behind > 1 or snap.get("dq_status") == "FAIL" else WARN if behind or snap.get("dq_status") != "PASS" else OK
    return status, f"snapshot {snap.get('snapshot_id')}, prices through {str(last['d'])[:10]}, {int(last['dup'])} duplicate bars, data quality {snap.get('dq_status')}"


def market_cap() -> tuple[str, str]:
    r = LakehouseCatalog().query_df(
        "WITH d AS (SELECT MAX(trade_date) AS d FROM pit_market_cap) SELECT MAX(d) AS d, COUNT(*) AS n, COUNT(pit_market_cap_usd) AS ok, MAX(pit_market_cap_usd) AS top, "
        "(SELECT COUNT(*) FROM pit_market_cap_v1) AS v1 FROM pit_market_cap, d WHERE trade_date = d.d").iloc[0]
    status = FAIL if not r["v1"] or r["top"] > 2e13 or r["ok"] < 0.95 * r["n"] else OK
    return status, f"{int(r['ok'])} of {int(r['n'])} stocks have a verified cap on {str(r['d'])[:10]}; version 1 kept for the frozen strategies ({int(r['v1']):,} rows)"


def frozen_files() -> tuple[str, str]:
    files = _json(FORWARD / "frozen_manifest.json")["files"]
    changed = [p for p, h in files.items() if not (ROOT / p).exists() or hashlib.sha256((ROOT / p).read_bytes()).hexdigest() != h]
    return (FAIL if changed else OK), (f"changed or missing: {', '.join(changed)}" if changed else f"all {len(files)} files match their recorded SHA-256")


def reconciliation() -> tuple[str, str]:
    r, a = _json(BENCH / "forward_price_reconciliation.json"), _json(BENCH / "phase7_attribution_live.json")
    ok = r["ok"] and a["reconciliation"]["ok"] is not False
    behind = sessions_behind(r["last_bar"])
    return (FAIL if not ok else WARN if behind else OK), f"lake, Qlib and ledgers {'agree' if r['ok'] else 'DISAGREE'} through {r['last_bar']}; attribution covers {a['common_window']['days']} forward days"


def run(location: str) -> list[dict[str, str]]:
    checks: list[tuple[str, Callable[[], tuple[str, str]]]] = [
        ("Web app", web), ("Qlib engine (optional)", qlib_engine), ("Updater", lambda: updater(location)), ("Last daily update", lambda: last_update(location)),
        ("Forward task", forward_task), ("Control group", control_group), ("PIT lake", lake), ("Market cap", market_cap), ("Frozen files", frozen_files), ("Price reconciliation", reconciliation)]
    out = []
    for name, check in checks:
        try:
            status, detail = check()
        except Exception as exc:                                       # a check that cannot run is a failed check
            status, detail = FAIL, f"{type(exc).__name__}: {exc}"
        out.append({"check": name, "status": status, "detail": detail})
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--json", action="store_true")
    ap.add_argument("--store", help="live store (default: the one the running updater uses, then LIVE_STORE)")
    a = ap.parse_args()
    rows = run(a.store or running_store() or BC.LIVE_STORE)
    print(json.dumps(rows, indent=2, ensure_ascii=False) if a.json else "\n".join(f"{r['status']:<5}{r['check']:<24}{r['detail']}" for r in rows))
    return int(any(r["status"] == FAIL for r in rows))


if __name__ == "__main__":
    sys.exit(main())
