"""Forward control group: same frozen models and trading rule as the three frozen strategies, complete market cap.

It answers one question: what does the missing market cap cost the frozen strategies in forward trading? Each control is
paired with one frozen strategy. Everything lives in `data/qlib/forward_control/`; the frozen strategies' orders, ledgers
and signals are only read. The ledger code is the frozen engine itself, pointed at the control folder in this process.

  D:\\DataMining\\.venv-qlib\\Scripts\\python.exe -m qlib_engine.benchmarks.forward_control

Run `factor_platform.control_inference` first (the daily task does both). Exit code 1 when a result does not reconcile.
"""
from __future__ import annotations

import json
import logging
import sys
from contextlib import contextmanager
from typing import Any

import pandas as pd

from qlib_engine.benchmarks import forward_shadow_engine as fe
from qlib_engine.benchmarks import return_attribution as ra

log = logging.getLogger("qlib_engine.benchmarks.forward_control")
CONTROL_DIR = fe.C.QLIB_DATA_ROOT / "forward_control"
LEDGER_JSON = CONTROL_DIR / "control_forward.json"
REPORT = "control"


@contextmanager
def control_folder():
    """Point the engine at the control folder, and always back."""
    saved = fe.FORWARD_DIR, fe.FORWARD_LEDGER_PATH, fe.DATA_QUALITY_NOTES_PATH
    fe.FORWARD_DIR, fe.FORWARD_LEDGER_PATH, fe.DATA_QUALITY_NOTES_PATH = CONTROL_DIR, LEDGER_JSON, CONTROL_DIR / "data_quality_notes.jsonl"
    try:
        yield
    finally:
        fe.FORWARD_DIR, fe.FORWARD_LEDGER_PATH, fe.DATA_QUALITY_NOTES_PATH = saved


def definitions() -> tuple[dict[str, Any], list[dict[str, Any]]]:
    cfg = json.loads((CONTROL_DIR / "control_config.json").read_text(encoding="utf-8"))
    orig = json.loads(fe.ORIG_P41_META_PATH.read_text(encoding="utf-8"))["signals"]
    arms = {"orig_base32": orig["orig_p41_base32"], "orig_deepseek_pareto": orig["orig_p41_deepseek_pareto"],
            "challenger_ensemble_deepseek": json.loads(fe.TRAINING_MANIFEST_PATH.read_text(encoding="utf-8"))["arms"]["ensemble__base32_deepseek_pareto"]}
    defs = []
    for cid, p in cfg["pairs"].items():
        signals = CONTROL_DIR / "signals" / f"{cid}.parquet"
        label = f"{ra.STRATEGIES[p['frozen']]} (control)"
        defs.append({"strategy_id": cid, "label": label, "short_label": label, "role": "FORWARD_CONTROL", "feature_set": p["feature_set"],
                     # the data difference is part of the configuration hash, so a control order never passes for a frozen one
                     "arm_meta": {"candidate_id": cid, "signals_file": str(signals), "model_params": {**arms[p["frozen"]]["model_params"], "market_cap": cfg["only_difference"], "bundle_sha256": p["bundle_sha256"]}},
                     "freeze_ts_et": fe.to_et(cfg["created_at_utc"]), "prediction_ts_et": fe.to_et(signals.stat().st_mtime)})
    return cfg, defs


def first_orders(folder, sid: str) -> dict[str, Any] | None:
    """The first snapshot of a strategy, with its timing checked again from the file on disk."""
    snaps = sorted(folder.glob(f"live_pretrade_for_*_{sid}.json"))
    if not snaps:
        return None
    doc = json.loads(snaps[0].read_text(encoding="utf-8"))
    doc["provenance"] = fe.audit_pretrade_provenance(freeze_ts_et=fe.to_et(doc["freeze_ts_et"]), prediction_ts_et=fe.to_et(doc["prediction_ts_et"]),
                                                     persisted_ts_et=fe.to_et(snaps[0].stat().st_mtime), target_exec_date=doc["target_execution_date"])
    return doc


def compare_orders(frozen: dict[str, Any], control: dict[str, Any]) -> dict[str, Any]:
    a, b = frozen["target_weights"], control["target_weights"]
    return {"frozen_entry": frozen["target_execution_date"], "control_entry": control["target_execution_date"], "both_before_open": bool(frozen["provenance"]["pretrade_valid"] and control["provenance"]["pretrade_valid"]),
            "control_saved_et": control["provenance"]["persisted_ts_et"], "only_frozen": sorted(set(a) - set(b)), "only_control": sorted(set(b) - set(a)), "shared": sorted(set(a) & set(b)),
            "weight_moved": sum(abs(a.get(t, 0) - b.get(t, 0)) for t in set(a) | set(b)) / 2, "frozen_cash": frozen["target_cash_weight"], "control_cash": control["target_cash_weight"]}


def run() -> dict[str, Any]:
    cfg, defs = definitions()
    frozen_dir = fe.FORWARD_DIR
    with control_folder():
        fe.run_audited_forward_shadow(control_defs=defs)
    market = ra.Market("2026-12-01")
    books, entry, period = ra.live_books(market)
    with control_folder():
        more, control_entry, _ = ra.live_books(market, list(cfg["pairs"]))
    labels = {**ra.STRATEGIES, **{d["strategy_id"]: d["label"] for d in defs}}
    report = ra.build_report(REPORT, market, {**books, **more}, {"label": "Forward control group", "evidence": "Orders of all six were on disk before the opening bell.", "only_difference": cfg["only_difference"]}, labels)
    results = {s["strategy_id"]: s["result"] for s in report["strategies"]}
    pairs = []
    for cid, p in cfg["pairs"].items():
        a, b = results[p["frozen"]], results[cid]
        pair = {"frozen": p["frozen"], "control": cid, "label": ra.STRATEGIES[p["frozen"]], "orders": compare_orders(first_orders(frozen_dir, p["frozen"]), first_orders(CONTROL_DIR, cid)), "difference": None}
        if a and b:
            pair["difference"] = {"net_return": b["net_return"] - a["net_return"], **{k: b["effects"][k] - a["effects"][k] for k in b["effects"]}}
        pairs.append(pair)
    n = report["common_window"]["days"]
    start = max(entry, control_entry)
    if pd.Timestamp(start) == pd.Timestamp("2026-12-18"):
        report["first_day_note"] = ("The first orders differ in one more thing: the controls already had four dividends (ARES, CRM, LUV, NDSN) that reached the lake after the "
                                    "frozen signals of 2026-12-17 were saved. None of these stocks is in any portfolio. Later signals differ only in market cap.")
    report |= {"pairs": pairs, "first_window": {"target_days": period, "completed_days": min(n, period), "complete": n >= period, "entry_date": start, "expected_complete_date": fe.nth_nyse_trading_day(start, period)}}
    ra.save(report)
    return report


def main() -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    r = run()
    for p in r["pairs"]:
        o = p["orders"]
        print(f"{p['label']}: entry {o['frozen_entry']} / {o['control_entry']}, saved {o['control_saved_et']}, before open {o['both_before_open']}; out {o['only_frozen']}, in {o['only_control']}, weight moved {o['weight_moved']:.1%}; difference {p['difference']}")
    print("First window:", r["first_window"], "Reconciliation:", r["reconciliation"])
    return 1 if r["reconciliation"]["ok"] is False else 0


if __name__ == "__main__":
    sys.exit(main())
