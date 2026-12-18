"""Control group: real engine and real prices in temporary folders, with a pretended entry on 2026-12-15."""
import json
import os
from datetime import datetime

import pandas as pd
import pytest

from qlib_engine.benchmarks import forward_control as fc
from qlib_engine.benchmarks import forward_shadow_engine as fe
from qlib_engine.benchmarks import return_attribution as ra

BEFORE_OPEN = datetime(2026, 12, 14, 18, 0, tzinfo=fe.ET)


def _place(src, dst, saved_at):
    """A copy of a real pre-open snapshot, re-dated to the 2026-12-15 open."""
    for snap in src.glob("live_pretrade_for_2026-12-18_*.json"):
        doc = json.loads(snap.read_text(encoding="utf-8"))
        doc |= {"signal_date": "2026-12-14", "target_execution_date": "2026-12-15", "freeze_ts_et": fe.fmt_et(saved_at), "prediction_ts_et": fe.fmt_et(saved_at)}
        path = dst / f"live_pretrade_for_2026-12-15_{doc['strategy_id']}.json"
        path.write_text(json.dumps(doc), encoding="utf-8")
        os.utime(path, (saved_at.timestamp(), saved_at.timestamp()))


@pytest.fixture
def folders(tmp_path, monkeypatch):
    frozen, control, out = (tmp_path / x for x in ("frozen", "control", "out"))
    for d in (frozen, control / "signals", out):
        d.mkdir(parents=True)
    real_frozen, real_control = fe.FORWARD_DIR, fc.CONTROL_DIR
    (control / "control_config.json").write_bytes((real_control / "control_config.json").read_bytes())
    for f in (real_control / "signals").glob("*.parquet"):
        (control / "signals" / f.name).write_bytes(f.read_bytes())
    _place(real_frozen, frozen, BEFORE_OPEN)
    _place(real_control, control, BEFORE_OPEN)
    monkeypatch.setattr(fe, "FORWARD_DIR", frozen)
    monkeypatch.setattr(fc, "CONTROL_DIR", control)
    monkeypatch.setattr(fc, "LEDGER_JSON", control / "ledger.json")
    monkeypatch.setattr(ra, "OUT_DIR", out)
    monkeypatch.setattr(ra, "report_path", lambda mode: out / f"{mode}.json")
    return frozen, control


def _frozen_ledgers(frozen):
    """Ledger rows for the frozen side, from its own orders and the engine's simulator."""
    market = ra.Market("2026-12-01")
    days = [d for d in market.calendar if pd.Timestamp("2026-12-15") <= d]
    entry = float(market.sim_prices[1].loc[days[0], "SPY"]) * 1.0005 * 1.001
    for sid in ra.STRATEGIES:
        doc = json.loads(next(frozen.glob(f"live_pretrade_for_*_{sid}.json")).read_text(encoding="utf-8"))
        sim = fe._simulate_forward_from_pretrade(target_weights=doc["target_weights"], signal_date=pd.Timestamp("2026-12-14"), exec_date=days[0], eval_dates=days, sector_map={}, **market.sim_inputs())
        nav = spy = 1.0
        for p in sim["daily_mark_to_market"]:
            n, s = 1 + p["net_return"], float(market.sim_prices[0].loc[pd.Timestamp(p["date"]), "SPY"]) / entry
            fe._append_daily_ledger_jsonl(frozen / f"daily_ledger_{sid}.jsonl", {"date": p["date"], "pretrade_verified": True, "prev_nav_net": round(nav, 6), "nav_net": round(n, 6), "prev_spy_nav": round(spy, 6), "spy_nav": round(s, 6)})
            nav, spy = n, s


def _bytes(folder):
    return {p.name: p.read_bytes() for p in sorted(folder.rglob("*")) if p.is_file()}


def test_pairs_reconcile_and_the_frozen_folder_is_only_read(folders):
    frozen, control = folders
    _frozen_ledgers(frozen)
    before = _bytes(frozen)
    r = fc.run()
    assert _bytes(frozen) == before and fe.FORWARD_DIR == frozen                       # nothing written, pointer restored
    assert r["common_window"]["days"] >= 3 and r["reconciliation"]["ok"]
    result = {s["strategy_id"]: s["result"] for s in r["strategies"]}
    assert len(result) == 6
    for p in r["pairs"]:
        assert p["orders"]["both_before_open"] and p["control"] == f"ctl_{p['frozen']}"
        diff = dict(p["difference"])
        net = diff.pop("net_return")
        assert net == pytest.approx(result[p["control"]]["net_return"] - result[p["frozen"]]["net_return"])
        assert sum(diff.values()) == pytest.approx(net, abs=5e-6)                      # the parts explain the whole difference
    ledgers = {p.name: p.read_bytes() for p in control.glob("daily_ledger_*.jsonl")}
    assert len(ledgers) == 3
    fc.run()
    assert {p.name: p.read_bytes() for p in control.glob("daily_ledger_*.jsonl")} == ledgers      # a rerun adds nothing


def test_orders_saved_after_the_open_are_never_scored(folders):
    frozen, control = folders
    late = datetime(2026, 12, 15, 10, 0, tzinfo=fe.ET)
    for p in control.glob("live_pretrade_for_*.json"):
        os.utime(p, (late.timestamp(), late.timestamp()))
    r = fc.run()
    assert not list(control.glob("daily_ledger_*.jsonl")) and r["common_window"]["days"] == 0
    assert not any(p["orders"]["both_before_open"] for p in r["pairs"])


def test_control_configuration_differs_from_the_frozen_one():
    _, defs = fc.definitions()
    frozen = {json.loads(p.read_text(encoding="utf-8"))["config_sha256"] for p in fe.FORWARD_DIR.glob("live_pretrade_for_*.json")}
    control = {json.loads(p.read_text(encoding="utf-8"))["config_sha256"] for p in fc.CONTROL_DIR.glob("live_pretrade_for_*.json")}
    assert len(defs) == 3 and len(control) == 3 and not frozen & control
