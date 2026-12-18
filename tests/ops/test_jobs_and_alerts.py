"""Job registry, memory admission and alerts."""
import subprocess
import sys
import threading
import time
from datetime import datetime

import pytest

from data_pipeline import monitor as M
from ops import jobs, store
from pit_data.calendar import NY_TZ


@pytest.fixture(autouse=True)
def own_db(tmp_path, monkeypatch):
    monkeypatch.setenv("ALPHAPULSE_OPS_DB", str(tmp_path / "ops.db"))
    monkeypatch.setenv("ALPHAPULSE_MEMORY_GATE", "1")
    monkeypatch.setattr(jobs, "POLL_S", 0.02)


def _free(monkeypatch, gb):
    monkeypatch.setattr(store, "free_gb", lambda: gb() if callable(gb) else gb)


def test_job_records_progress_result_and_failure():
    with jobs.track("backtest", "A") as j:
        j.progress(40, "half way")
        assert store.get_job(j.id)["message"] == "half way"
        j.result(run_id="r1")
    done = store.get_job(j.id)
    assert (done["status"], done["progress"], done["result"]) == ("done", 100, {"run_id": "r1"})
    with pytest.raises(ValueError):
        with jobs.track("backtest", "B") as j:
            raise ValueError("bad input")
    assert store.get_job(j.id)["status"] == "failed" and "bad input" in store.get_job(j.id)["error"]
    with jobs.track("forward_task", "C") as j:
        j.fail("SKIPPED_DATA_INCOMPLETE")                      # reported in a return value, not raised
    assert store.get_job(j.id)["status"] == "failed"


def test_job_waits_until_memory_is_free(monkeypatch):
    t0 = time.monotonic()
    _free(monkeypatch, lambda: 2.0 if time.monotonic() - t0 < 0.3 else 9.0)
    jid, seen = jobs.queue("lake_rebuild", "L", need_gb=5.0), []

    def work():
        with jobs.track("lake_rebuild", "L", need_gb=5.0, job_id=jid):
            seen.append(time.monotonic() - t0)

    t = threading.Thread(target=work)
    t.start()
    while not seen and store.get_job(jid)["status"] == "queued":
        time.sleep(0.005)
    assert store.get_job(jid)["status"] == "waiting_memory" and not seen
    t.join(5)
    assert seen[0] >= 0.3 and store.get_job(jid)["status"] == "done"


def test_time_limit_stops_or_proceeds(monkeypatch):
    _free(monkeypatch, 0.5)
    with pytest.raises(jobs.NotEnoughMemory):
        with jobs.track("backtest", "x", need_gb=2, wait_s=0.05):
            pytest.fail("must not run")
    ran = []
    with jobs.track("forward_task", "y", need_gb=2, wait_s=0.05, proceed=True):
        ran.append(1)                                          # the daily job is late rather than missing
    assert ran


def test_two_jobs_cannot_take_the_same_memory(monkeypatch):
    _free(monkeypatch, 6.0)
    a, b = store.create_job("k", "a", need_gb=4), store.create_job("k", "b", need_gb=4)
    assert store.try_admit(a, 4, 1.0)[0]
    ok, usable = store.try_admit(b, 4, 1.0)
    assert not ok and usable == pytest.approx(2.0, abs=0.3)    # 6 free, 4 promised to the first job
    store.update_job(a, status="done")
    assert store.try_admit(b, 4, 1.0)[0]


def test_waiting_job_can_be_cancelled(monkeypatch):
    _free(monkeypatch, 0.1)
    jid, errors = jobs.queue("backtest", "x", need_gb=3), []

    def work():
        try:
            with jobs.track("backtest", "x", need_gb=3, job_id=jid):
                errors.append("ran")
        except jobs.JobCancelled:
            errors.append("cancelled")

    t = threading.Thread(target=work)
    t.start()
    assert store.request_cancel(jid)
    t.join(5)
    assert errors == ["cancelled"] and store.get_job(jid)["status"] == "cancelled"
    assert not store.request_cancel(jid)


def test_job_of_a_dead_process_is_interrupted():
    code = "from ops import store; import os; j = store.create_job('k', 'x'); store.try_admit(j, 0, 0); print(j, flush=True); os._exit(1)"
    jid = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True).stdout.strip()
    assert store.get_job(jid)["status"] == "interrupted"


def test_broken_registry_does_not_stop_the_work(tmp_path, monkeypatch):
    bad = tmp_path / "not_a_db"
    bad.write_bytes(b"this is not a database file" * 50)
    monkeypatch.setenv("ALPHAPULSE_OPS_DB", str(bad))
    ran = []
    with jobs.track("backtest", "x", need_gb=0.1) as j:
        j.progress(10)
        ran.append(1)
    assert ran and j.id is None


def test_alert_lifecycle():
    a = {"key": "k", "severity": "warn", "title": "t"}
    store.sync_alerts([a])
    first = store.list_alerts()["open"][0]
    assert store.ack_alert(first["id"])
    store.sync_alerts([a])
    assert store.list_alerts()["open"][0]["acked"]                                  # read stays read
    store.sync_alerts([{**a, "severity": "error"}])
    assert store.list_alerts()["open"][0]["acked"] is None                          # until it gets worse
    store.sync_alerts([])
    assert not store.list_alerts()["open"] and len(store.list_alerts()["resolved"]) == 1
    store.sync_alerts([a])
    assert store.list_alerts()["open"][0]["id"] != first["id"]


def test_health_problem_needs_two_rounds(monkeypatch):
    rows = [{"check": "Updater", "status": "FAIL", "detail": "old heartbeat"}, {"check": "Qlib engine (optional)", "status": "WARN", "detail": "off"}]
    monkeypatch.setattr(M.H, "run", lambda loc: rows)
    monkeypatch.setattr(M, "preopen_status", lambda *a: {})
    monkeypatch.setattr(M, "_preopen_alerts", lambda *a: [])
    m = M.Monitor("x")
    assert m.check() and not store.list_alerts()["open"]                            # could be a restart
    assert not m.check()
    assert [a["key"] for a in store.list_alerts()["open"]] == ["health:Updater"]    # the engine starts on demand: no alert
    rows.clear()
    m.check()
    assert not store.list_alerts()["open"]


def test_job_alert_clears_after_a_good_run():
    for status in ("failed", "done"):
        j = store.create_job("lake_rebuild", "Lake")
        store.update_job(j, status=status, error="boom" if status == "failed" else None)
        time.sleep(0.01)
        assert len(M._job_alerts(store.list_jobs())) == (status == "failed")


def _preopen(tmp_path, monkeypatch, now, saved=None, first="2026-12-18"):
    import json
    import os
    frozen, control = tmp_path / "f", tmp_path / "c"
    for d in (frozen, control):
        d.mkdir(exist_ok=True)
    monkeypatch.setattr(M.H, "FORWARD", frozen)
    monkeypatch.setattr(M, "CONTROL", control)
    for d, sid in ((frozen, "s"), (control, "ctl_s")):
        rep = {"strategy_rule_summary": {"rebalance_period": 5}, "tracked_strategies": [{"strategy_id": sid, "first_valid_exec_date": None, "first_eligible_exec_date": first}]}
        (d / "rep.json").write_text(json.dumps(rep))
        if saved:
            f = d / f"rebalance_for_{saved[0]}_{sid}.json"
            f.write_text("{}")
            ts = datetime.fromisoformat(saved[1]).replace(tzinfo=NY_TZ).timestamp()
            os.utime(f, (ts, ts))
    return M.preopen_status(datetime.fromisoformat(now).replace(tzinfo=NY_TZ), frozen / "rep.json", control / "rep.json")


def test_preopen_evidence(tmp_path, monkeypatch):
    # five sessions after 18 December, with Christmas in between: the next rebalance is on the 28th
    st = _preopen(tmp_path, monkeypatch, "2026-12-21T10:00")
    assert not any(s["due"] for s in st["strategies"]) and {s["next_rebalance"] for s in st["strategies"]} == {"2026-12-28"}
    st = _preopen(tmp_path, monkeypatch, "2026-12-28T08:00", saved=("2026-12-28", "2026-12-24T17:20"))
    assert all(s["due"] and s["in_time"] for s in st["strategies"])
    st = _preopen(tmp_path, monkeypatch, "2026-12-28T10:00", saved=("2026-12-28", "2026-12-28T09:31"))
    assert all(s["due"] and not s["in_time"] for s in st["strategies"])             # saved after the bell does not count


@pytest.mark.parametrize("opened,severity", [(False, "warn"), (True, "error")])
def test_preopen_alert_text(monkeypatch, opened, severity):
    monkeypatch.setattr(M, "preopen_status", lambda now: {"session": "2026-12-28", "opened": opened, "strategies": [{"strategy_id": "s", "due": True, "in_time": False}]})
    a = M._preopen_alerts(datetime(2026, 12, 28, 10 if opened else 8, tzinfo=NY_TZ))
    assert a[0]["severity"] == severity


def test_api(monkeypatch):
    from fastapi.testclient import TestClient

    from backend.main import app
    c = TestClient(app)
    store.sync_alerts([{"key": "k", "severity": "error", "title": "t"}])
    jid = store.create_job("backtest", "x")
    s = c.get("/api/ops/summary").json()
    assert s["unread"] == 1 and s["active_jobs"] == 1 and s["memory"]["total_gb"] > 1
    assert c.post(f"/api/ops/alerts/{s['alerts']['open'][0]['id']}/ack", json={"acked": True}).status_code == 200
    assert c.get("/api/ops/summary").json()["unread"] == 0
    assert c.post(f"/api/ops/jobs/{jid}/cancel").status_code == 200 and c.post(f"/api/ops/jobs/{jid}/cancel").status_code == 409
    assert c.get("/api/ops/jobs/nope").status_code == 404
    assert len(c.get("/api/ops/overview").json()["strategies"]) == 3


def test_hidden_run_reports_a_crash_before_start(tmp_path):
    from data_pipeline.run_hidden import run
    assert run("this_module_does_not_exist", "forward_task", "Daily forward simulation", tmp_path) != 0
    j = store.list_jobs()[0]
    assert j["status"] == "failed" and "No module named" in j["error"]
    assert M._job_alerts(store.list_jobs())[0]["severity"] == "error"
    assert run("this", "forward_task", "x", tmp_path) == 0 and len(store.list_jobs()) == 1
