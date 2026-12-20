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
    monkeypatch.setattr(M, "preopen_status", lambda *a, **k: {})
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


def test_missed_rebalance_stays_until_the_next_one(tmp_path, monkeypatch):
    frozen, control = tmp_path / "f", tmp_path / "c"
    _preopen(tmp_path, monkeypatch, "2026-12-21T10:00")                                   # writes the two reports
    real = M.preopen_status
    monkeypatch.setattr(M, "preopen_status", lambda now=None, day=None: real(now, frozen / "rep.json", control / "rep.json", day))
    for sid, d in (("s", frozen), ("ctl_s", control)):                                    # the first rebalance was fine
        _saved(d, "2026-12-18", sid, "2026-12-17T17:20")

    def alerts(t):
        return [(a["key"], a["severity"]) for a in M._preopen_alerts(datetime.fromisoformat(t).replace(tzinfo=NY_TZ))]

    assert alerts("2026-12-22T12:00") == [] and alerts("2026-12-24T17:30") == []
    assert alerts("2026-12-28T08:00") == [("preopen:2026-12-28", "warn")]                  # still time to act
    for later in ("2026-12-28T10:00", "2026-12-28T17:05", "2026-12-29T23:00", "2026-12-31T12:00"):
        assert alerts(later) == [("preopen:2026-12-28", "error")], later                    # not "solved" in the evening
    for sid, d in (("s", frozen), ("ctl_s", control)):
        _saved(d, "2027-01-05", sid, "2027-01-04T17:20")
    assert alerts("2027-01-05T10:00") == []


def _saved(folder, day, sid, written):
    import os
    f = folder / f"rebalance_for_{day}_{sid}.json"
    f.write_text("{}")
    ts = datetime.fromisoformat(written).replace(tzinfo=NY_TZ).timestamp()
    os.utime(f, (ts, ts))


def _row(check, status, behind=0):
    return {"check": check, "status": status, "detail": "d", "only_behind": behind}


def test_being_behind_is_not_called_a_price_difference():
    evening, night = (datetime(2026, 12, 21, h, 30, tzinfo=NY_TZ) for h in (17, 22))
    late = [_row("Price reconciliation", "WARN", 1)]
    assert M._health_alerts(late, [], evening) == []                                      # the daily jobs are still to come
    a = M._health_alerts(late, [], night)[0]
    assert a["title"] == "Price reconciliation: 1 trading day behind" and "differ" not in a["title"]
    assert M._health_alerts(late, [{"kind": "daily_update", "status": "running"}], night) == []
    assert M._health_alerts([_row("Price reconciliation", "FAIL")], [], evening)[0]["title"] == "Lake, Qlib and ledger prices differ"


def test_check_now_shows_a_new_problem_at_once(monkeypatch):
    from backend import ops_routes
    monkeypatch.setattr(M.H, "run", lambda loc: [_row("Frozen files", "FAIL")])
    monkeypatch.setattr(M, "preopen_status", lambda *a, **k: {})
    monkeypatch.setattr(M, "_preopen_alerts", lambda *a: [])
    monkeypatch.setattr(ops_routes, "monitor", M.Monitor("x"))
    assert [a["title"] for a in ops_routes.ops_check()["alerts"]["open"]] == ["A frozen strategy file changed"]


def test_old_notes_about_former_members_are_not_an_alert(monkeypatch, tmp_path):
    import json

    import pandas as pd
    rep = {"run_at": "2026-12-19T03:44:07Z", "issues": [
        {"category": "price_volume_anomalies", "severity": "WARNING", "entity": "FRC (OLD)", "sample_date": "2026-12-10", "message": "penny stock jump"},
        {"category": "adj_factor_anomalies", "severity": "WARNING", "entity": "AAA (NOW)", "sample_date": "2013-05-02", "message": "old"},
        {"severity": "INFO", "entity": "x", "sample_date": None, "message": "i"}]}
    path = tmp_path / "data" / "lake" / "reports" / "dq_latest.json"
    path.parent.mkdir(parents=True)
    monkeypatch.setattr(M.H, "ROOT", tmp_path)
    members = pd.DataFrame({"security_id": ["OLD", "NOW"], "effective_from": ["2019-01-02", "2010-01-01"], "effective_to": ["2023-05-04", None]})
    monkeypatch.setattr(M.H, "LakehouseCatalog", lambda: type("C", (), {"query_df": lambda self, q: members.copy()})())
    path.write_text(json.dumps(rep))
    assert M.H._quality_notes() == (2, [])
    rep["issues"].append({"category": "price_volume_anomalies", "severity": "WARNING", "entity": "AAA (NOW)", "sample_date": "2026-12-15", "message": "Extreme return"})
    path.write_text(json.dumps(rep))
    assert M.H._quality_notes()[1] == ["AAA (NOW) 2026-12-15: Extreme return"]


def test_warnings_about_a_whole_table_are_always_shown(monkeypatch, tmp_path):
    import json

    import pandas as pd
    members = pd.DataFrame({"security_id": ["NOW"], "effective_from": ["2010-01-01"], "effective_to": [None]})
    facts = pd.DataFrame({"security_id": ["NOW", "OTHER"], "concept": ["assets", "assets"], "day": ["2026-12-10", "2026-12-11"]})
    found = [facts.iloc[1:]]
    monkeypatch.setattr(M.H, "ROOT", tmp_path)
    monkeypatch.setattr(M.H, "LakehouseCatalog", lambda: type("C", (), {"query_df": lambda self, q: (found[0] if "fundamentals_pit" in q else members).copy()})())
    path = tmp_path / "data" / "lake" / "reports" / "dq_latest.json"
    path.parent.mkdir(parents=True)
    path.write_text(json.dumps({"run_at": "2026-12-19T03:44:07Z", "issues": [
        {"category": "multi_source_conflicts", "severity": "WARNING", "entity": "tiingo_vs_yfinance", "sample_date": None, "message": "2% differ"},
        {"category": "missing_trading_days", "severity": "WARNING", "entity": "SPY", "sample_date": "2013-05-02", "message": "1 session missing"},
        {"category": "financial_anomalies", "severity": "WARNING", "entity": "assets/shares", "sample_date": None, "message": "172 rows"}]}))
    table = ["tiingo_vs_yfinance: 2% differ", "SPY 2013-05-02: 1 session missing"]
    assert M.H._quality_notes() == (3, table)                                  # the known zero values stay quiet
    found[0] = facts
    assert M.H._quality_notes()[1] == [*table, "NOW filed zero assets (2026-12-10)"]


def test_several_processes_ask_for_memory_at_the_same_time(tmp_path):
    """Eight processes, room for two."""
    code = ("import sys, time; from ops import store; store.free_gb = lambda: 7.0\n"
            "j = store.create_job('k', 'x'); store.update_job(j, need_gb=3.0); time.sleep(max(0, float(sys.argv[1]) - time.time()))\n"
            "print(store.try_admit(j, 3.0, 1.0)[0], flush=True); time.sleep(float(sys.argv[2]))")
    start = time.time() + 2.5
    procs = [subprocess.Popen([sys.executable, "-c", code, str(start), "4"], stdout=subprocess.PIPE, text=True) for _ in range(8)]
    assert sum(p.communicate(timeout=40)[0].strip() == "True" for p in procs) == 2


def test_jobs_of_another_host_live_by_their_heartbeat():
    """Docker containers share the registry but not their process numbers."""
    with store.connect(write=True) as con:
        for jid, age in (("fresh", 10), ("silent", 999)):
            con.execute("INSERT INTO jobs (id, kind, label, status, need_gb, peak_gb, pid, pid_started, host, created, updated) VALUES (?, 'k', 'x', 'running', 4, 1, 1, 1, 'other', ?, ?)", (jid, time.time() - age, time.time() - age))
    assert (store.get_job("fresh")["status"], store.get_job("silent")["status"]) == ("running", "interrupted")
    with store.connect() as con:
        assert store.promised_gb(con) == pytest.approx(3.0)


def test_registry_of_the_first_version_is_upgraded(tmp_path, monkeypatch):
    import sqlite3
    old = tmp_path / "old.db"
    monkeypatch.setenv("ALPHAPULSE_OPS_DB", str(old))
    con = sqlite3.connect(old)
    con.executescript(store._SCHEMA.replace(" host TEXT,", ""))
    con.close()
    assert store.get_job(store.create_job("k", "x"))["status"] == "queued"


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
    rows = c.get("/api/ops/overview").json()["strategies"]
    assert len(rows) == 3
    for g in (r[k] for r in rows for k in ("frozen", "control")):
        assert (g["net_return"] is None) == (g["spy_return"] is None)                     # both or neither


def test_hidden_run_reports_a_crash_before_start(tmp_path):
    from data_pipeline.run_hidden import run
    assert run("this_module_does_not_exist", "forward_task", "Daily forward simulation", tmp_path) != 0
    j = store.list_jobs()[0]
    assert j["status"] == "failed" and "No module named" in j["error"]
    assert M._job_alerts(store.list_jobs())[0]["severity"] == "error"
    assert run("this", "forward_task", "x", tmp_path) == 0 and len(store.list_jobs()) == 1
