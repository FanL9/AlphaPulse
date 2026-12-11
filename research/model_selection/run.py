"""Command-line runner of the Model Selection Agent and the final evaluation.

    python -m research.model_selection.run select    # the agent: experiments on 5-fold CV, fixed rule, rationale
    python -m research.model_selection.run test      # the ONE evaluation on the 2024 - today test set
    python -m research.model_selection.run final     # fit the chosen model on all labelled data and save it

Order matters and each step is frozen once run: the selection uses only the development period;
the test step refuses to run a second time (its result would otherwise invite re-selection);
the final model is what the live pipeline and the API serve.
"""
from __future__ import annotations

import argparse
import json
import time
from datetime import datetime, timezone

import joblib
import numpy as np
import pandas as pd

from . import config as C
from . import experiments as E

SELECTION_FILE = C.OUT_DIR / "selection.json"
TEST_FILE = C.OUT_DIR / "test_results.json"


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def select() -> None:
    from research.factor_agent import llm as L
    from .agent import build_agent

    data = E.Data()
    llm = L.get_llm("deep")
    app, init, results = build_agent(data, llm, L.structured_method("deep"))
    t0 = time.time()
    final = app.invoke(init, config={"recursion_limit": 4 * C.MAX_ROUNDS + 20})
    cands = final["candidates"]
    out = {"created": _now(), "llm": L.describe(), "seed": C.SEED, "runtime_s": round(time.time() - t0),
           "tokens": final["tokens"], "budget": {"max_experiments": C.MAX_EXPERIMENTS, "max_per_round": C.MAX_PER_ROUND},
           "feature_sets": data.columns, "agent_formulas": data.agent["formulas"],
           "plans": final["plans"],
           "experiments": {k: {"family": r["family"], "grid": r["grid"], "feature_set": r["feature_set"],
                               "best_setting": r["best_setting"], "edges": E.grid_edges(r), "runtime_s": r["runtime_s"],
                               "settings": [{"params": s["params"], **s["summary"]} for s in r["settings"]]}
                           for k, r in results.items()},
           "candidates": cands, "decision": final["decision"], "rationale": final["rationale"]}
    SELECTION_FILE.write_text(json.dumps(out, indent=1, default=str))
    # out-of-fold predictions of every candidate, for the notebook's plots
    oof = None
    for k, v in cands.items():
        if v["model"] == "ensemble":
            parts = [E.load_oof(c["source"], c["setting"]).pred.values for c in v["components"].values()]
            pred = np.mean(parts, axis=0)
        else:
            pred = E.load_oof(v["source"], v["setting"]).pred.values
        if oof is None:
            oof = E.load_oof(v.get("source") or next(iter(v["components"].values()))["source"], 0)[
                ["fold", "date", "ticker", "y"]].copy()
        oof[k] = pred.astype(np.float32)
    oof.to_parquet(C.OUT_DIR / "cv_predictions.parquet", index=False)
    print(f"\nChosen: {final['decision']['chosen']} -> {SELECTION_FILE}")


def select_v2() -> None:
    """Version 2 of the agent: factor library subsets x combination methods (research/model_selection/v2.py)."""
    from research.factor_agent import llm as L
    from . import v2
    from .agent_v2 import build_agent2

    data = v2.DataV2()
    app, init, results = build_agent2(data, L.get_llm("deep"), L.structured_method("deep"))
    t0 = time.time()
    final = app.invoke(init, config={"recursion_limit": 80})
    cands = final["candidates"]
    out = {"created": _now(), "version": 2, "llm": L.describe(), "seed": C.SEED, "runtime_s": round(time.time() - t0),
           "tokens": final["tokens"], "feature_sets": data.sets, "plans": final["plans"],
           "experiments": {k: {"family": r["family"], "grid": r["grid"], "feature_set": r["feature_set"],
                               "n_features": r["n_features"], "best_setting": r["best_setting"],
                               "runtime_s": r["runtime_s"],
                               "settings": [{"params": s["params"], **s["summary"]} for s in r["settings"]]}
                           for k, r in results.items()},
           "candidates": cands, "decision": final["decision"], "rationale": final["rationale"]}
    (v2.OUT / "selection.json").write_text(json.dumps(out, indent=1, default=str))
    oof = None
    for k, v in cands.items():
        parts = v["components"].values() if v["model"] == "ensemble" else [v]
        pred = np.mean([v2.load_oof2(p["source"], p["setting"]).pred.values for p in parts], axis=0)
        if oof is None:
            oof = v2.load_oof2(next(iter(parts))["source"], 0)[["fold", "date", "ticker", "y"]].copy()
        oof[k] = pred.astype(np.float32)
    oof.to_parquet(v2.OUT / "cv_predictions.parquet", index=False)
    print(f"\nChosen: {final['decision']['chosen']} -> {v2.OUT / 'selection.json'}")


def reselect_v2() -> None:
    """Apply the current fixed rule of v2.select2 to the cached experiments of the version-2 run (no new training)
    and ask the LLM again for the rationale of the decision."""
    from research.factor_agent import llm as L
    from . import v2
    from .agent_v2 import explain_decision, system_prompt

    path = v2.OUT / "selection.json"
    sel = json.loads(path.read_text())
    data = v2.DataV2(verbose=False)
    results = {k: v2.run_experiment2(data, k) for k in sel["experiments"]}       # cached
    cands = v2.candidates2(results, data)
    decision = v2.select2(cands)
    rationale, tok = explain_decision(L.get_llm("deep"), L.structured_method("deep"), system_prompt(data), cands, decision)
    sel.setdefault("rule_history", []).append({"replaced_at": _now(), "decision": sel["decision"].get("chosen"),
                                               "rule": sel["decision"].get("rule")})
    sel.update(candidates=cands, decision=decision, rationale=rationale, tokens=sel["tokens"] + tok)
    path.write_text(json.dumps(sel, indent=1, default=str))
    print(f"Chosen: {decision['chosen']} (highest mean: {decision['best_by_mean_ic']})")
    print(rationale["rationale"])


def _spec_predict(data: E.Data, spec: dict, train: np.ndarray, test: np.ndarray, cache: dict) -> np.ndarray:
    parts = spec["components"] if spec["model"] == "ensemble" else {spec["model"]: {"params": spec["params"]}}
    preds = []
    for fam, comp in parts.items():
        key = (fam, json.dumps(comp["params"], sort_keys=True), spec["feature_set"], train.sum(), test.sum())
        if key not in cache:
            cache[key] = E.fit_predict(data, fam, comp["params"], spec["feature_set"], train, test)
        preds.append(cache[key])
    return np.mean(preds, axis=0)


def test(force: bool = False) -> None:
    if TEST_FILE.exists() and not force:
        raise SystemExit(f"The final test was already run ({json.loads(TEST_FILE.read_text())['created']}). It is "
                         "used once; pass --force only to reproduce the identical frozen evaluation.")
    sel = json.loads(SELECTION_FILE.read_text())
    chosen = sel["decision"]["chosen"]
    data, cache, t0 = E.Data(), {}, time.time()
    frames = {k: [] for k in ["naive"] + list(sel["candidates"])}
    for name, tr, te in data.wf:
        print(f"{name}: train {tr.sum():,} rows, test {te.sum():,} rows", flush=True)
        frames["naive"].append(E.frame(data, name, te, np.zeros(te.sum())))
        for k, spec in sel["candidates"].items():
            frames[k].append(E.frame(data, name, te, _spec_predict(data, spec, tr, te, cache)))
    results = {}
    for k, fs in frames.items():
        d = pd.concat(fs, ignore_index=True)
        per = E.evaluate(d)
        results[k] = {"per_year": per, "mean_over_years": {m: float(np.nanmean(v)) for m, v in per.items()},
                      "pooled": E.split_metrics(d)}
    preds = pd.concat(frames["naive"], ignore_index=True)[["fold", "date", "ticker", "y"]]
    for k in sel["candidates"]:
        preds[k] = pd.concat(frames[k], ignore_index=True).pred.astype(np.float32).values
    preds.to_parquet(C.OUT_DIR / "test_predictions.parquet", index=False)
    out = {"created": _now(), "chosen": chosen, "years": [w[0] for w in data.wf],
           "note": "The chosen model was fixed by selection.json before this run. The other candidates are reported "
                   "for comparison only and were not used for any decision.",
           "test_period": [str(preds.date.min().date()), str(preds.date.max().date())],
           "runtime_s": round(time.time() - t0), "results": results}
    TEST_FILE.write_text(json.dumps(out, indent=1))
    r = results[chosen]
    print(f"\nChosen {chosen}: Rank IC by year {np.round(r['per_year']['rank_IC'], 4)}, pooled {r['pooled']['rank_IC']:.4f}, "
          f"R2_oos {r['pooled']['R2_oos']:.4f}, long-short {r['pooled']['long_short_bp']:.0f} bp -> {TEST_FILE}")


def _band(data: E.Data, chosen: str) -> dict:
    """Uncertainty band: forecast + q * sigma_5d, where sigma_5d = 60-day volatility * sqrt(5) and q are quantiles of
    the standardised out-of-fold residuals of the development period (2019-2023). The coverage of the band on the
    test period is reported as a check; it is not used to set the band."""
    vol = data.df[["date", "ticker", "vol_60d"]]
    std_resid = lambda d: ((d.y - d[chosen]) / (d.vol_60d * np.sqrt(5))).replace([np.inf, -np.inf], np.nan).dropna()
    cv = pd.read_parquet(C.OUT_DIR / "cv_predictions.parquet", columns=["date", "ticker", "y", chosen]).merge(
        vol, on=["date", "ticker"])
    e = std_resid(cv)
    band = {k: round(float(e.quantile(q)), 4) for k, q in [("q025", 0.025), ("q10", 0.10), ("q90", 0.90),
                                                            ("q975", 0.975)]}
    band["calibrated_on"] = "standardised out-of-fold residuals of the 5 CV folds (2019-2023)"
    test_file = C.OUT_DIR / "test_predictions.parquet"
    if test_file.exists():
        te = std_resid(pd.read_parquet(test_file, columns=["date", "ticker", "y", chosen]).merge(vol, on=["date", "ticker"]))
        band["test_coverage"] = {"80": round(float(((te >= band["q10"]) & (te <= band["q90"])).mean()), 4),
                                 "95": round(float(((te >= band["q025"]) & (te <= band["q975"])).mean()), 4)}
    return band


def final_model() -> None:
    sel = json.loads(SELECTION_FILE.read_text())
    spec = sel["candidates"][sel["decision"]["chosen"]]
    data = E.Data()
    train = np.isfinite(data.y_train)
    parts = spec["components"] if spec["model"] == "ensemble" else {spec["model"]: {"params": spec["params"]}}
    X = data.X[spec["feature_set"]]
    models = {fam: E.make_model(fam, c["params"]).fit(X[train], data.y_train[train]) for fam, c in parts.items()}
    meta = {"created": _now(), "candidate": sel["decision"]["chosen"], "model": spec["model"],
            "feature_set": spec["feature_set"], "columns": data.columns[spec["feature_set"]],
            "agent_formulas": data.agent["formulas"] if spec["feature_set"] == "enhanced" else {},
            "components": {f: c["params"] for f, c in parts.items()},
            "trained_on": [str(data.df.date[train].min().date()), str(data.df.date[train].max().date())],
            "training_rows": int(train.sum()), "missing_inputs": "set to 0 (the cross-sectional mean)",
            "prediction": "average of the component predictions" if len(parts) > 1 else "single model"}
    meta["band"] = _band(data, sel["decision"]["chosen"])
    C.MODEL_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump({"meta": meta, "models": models}, C.MODEL_DIR / "final_model.joblib")
    (C.MODEL_DIR / "final_model.json").write_text(json.dumps(meta, indent=1))
    print(f"Saved {meta['candidate']} trained on {meta['trained_on']} ({meta['training_rows']:,} rows) -> "
          f"{C.MODEL_DIR / 'final_model.joblib'}")


def test_v2(force: bool = False) -> None:
    """SECOND look at the 2024 - today test period, for the version-2 choice.

    The test period was already used once for the version-1 model (test_results.json), and version 2 was built
    after that result was known. This evaluation is therefore not a clean out-of-sample test and is labelled as
    such; the clean check of version 2 is the live forward test. Only the chosen model and, for reference, the
    candidate with the highest mean CV IC are evaluated; nothing is re-selected after this run."""
    from . import v2
    path = v2.OUT / "test_results.json"
    if path.exists() and not force:
        raise SystemExit(f"Already run ({json.loads(path.read_text())['created']}).")
    sel = json.loads((v2.OUT / "selection.json").read_text())
    data = v2.DataV2(verbose=False)
    keys = list(dict.fromkeys([sel["decision"]["chosen"], sel["decision"]["best_by_mean_ic"]]))
    frames = {k: [] for k in keys}
    for name, tr, te in data.wf:
        for k in keys:
            spec = sel["candidates"][k]
            parts = spec["components"] if spec["model"] == "ensemble" else {spec["model"]: {"params": spec["params"]}}
            pred = np.mean([v2.fit_predict2(data, m, c["params"], spec["feature_set"], tr, te) for m, c in parts.items()],
                           axis=0)
            frames[k].append(E.frame(data, name, te, pred))
    results = {}
    for k, fs in frames.items():
        d = pd.concat(fs, ignore_index=True)
        results[k] = {"per_year": E.evaluate(d), "pooled": E.split_metrics(d)}
    preds = pd.concat(frames[keys[0]], ignore_index=True)[["fold", "date", "ticker", "y"]]
    for k in keys:
        preds[k] = pd.concat(frames[k], ignore_index=True).pred.astype(np.float32).values
    preds.to_parquet(v2.OUT / "test_predictions.parquet", index=False)
    v1 = json.loads(TEST_FILE.read_text())
    out = {"created": _now(), "second_look": True, "chosen": sel["decision"]["chosen"],
           "note": "The test period was already used once for the version-1 model; version 2 was developed after that "
                   "result was known, so this is a second look, not a clean out-of-sample test.",
           "results": results, "version1_chosen": {v1["chosen"]: v1["results"][v1["chosen"]]}}
    path.write_text(json.dumps(out, indent=1))
    for k, r in {**results, **{f"v1 {v1['chosen']}": v1["results"][v1["chosen"]]}}.items():
        print(f"{k:45s} test Rank IC {r['pooled']['rank_IC']:.4f} by year {np.round(r['per_year']['rank_IC'], 4)}, "
              f"R2_oos {r['pooled']['R2_oos']:.4f}, long-short {r['pooled']['long_short_bp']:.0f} bp")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("mode", choices=["select", "test", "final", "select-v2", "reselect-v2", "test-v2"])
    ap.add_argument("--force", action="store_true", help="re-run the frozen test (reproduction only)")
    a = ap.parse_args()
    {"select": select, "test": lambda: test(a.force), "final": final_model, "select-v2": select_v2,
     "reselect-v2": reselect_v2, "test-v2": lambda: test_v2(a.force)}[a.mode]()


if __name__ == "__main__":
    main()
