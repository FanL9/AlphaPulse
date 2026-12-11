"""Command-line runner of the Factor Research Agent.

    python -m research.factor_agent.run calibrate [--n 40]   # null distribution of the judge gain: random
                                                             # formulas that pass gates 1-5, as agent candidates
                                                             # must before they reach the judge
    python -m research.factor_agent.run agent                # the LLM research loop (needs an LLM in .env)
    python -m research.factor_agent.run random [--n N]       # control group: as many random formulas as the
                                                             # agent evaluated, through the same gates
    python -m research.factor_agent.run pool                 # set-level test of the agent's candidates
                                                             # against equally selected random sets

Outputs go to the run folder of the configured version (config.RUN_DIR: data/processed/factor_agent/ for
version 4, data/processed/factor_agent/v5/ for version 5; FACTOR_AGENT_VERSION selects it). The agent run
writes the frozen factor list agent_factors.json, which Task 2b reads; it is never re-run during evaluation.
Every agent run, including superseded versions, is summarised in run_history.json so
that the total number of factors tried is reported, not only the last run.
"""
from __future__ import annotations

import argparse
import json
import random
import time
from datetime import datetime, timezone

import numpy as np

from . import config as C
from . import dsl
from .evaluator import ACTIVE_FIELDS, Candidate, FactorEvaluator

NULL_FILE = C.RUN_DIR / "null_distribution.json"
AGENT_FILE = C.RUN_DIR / "agent_factors.json"
HISTORY_FILE = C.OUT_DIR / "run_history.json"       # every version's runs in one list


def _gates() -> dict:
    return {"min_coverage": C.MIN_COVERAGE, "max_similarity": C.MAX_SIMILARITY, "max_abs_corr": C.MAX_ABS_CORR,
            "min_sign_folds": C.MIN_SIGN_FOLDS, "min_abs_ic": C.MIN_ABS_IC, "min_gain_folds": C.MIN_GAIN_FOLDS,
            "min_gain_seeds": C.MIN_GAIN_SEEDS, "judge_model": C.JUDGE_MODEL, "judge_base": C.JUDGE_BASE,
            "judge": C.JUDGE_PARAMS, "judge_seeds": list(C.JUDGE_SEEDS), "fields": list(ACTIVE_FIELDS)}


def _load_threshold(ev: FactorEvaluator) -> float:
    if not NULL_FILE.exists():
        raise SystemExit("Run the 'calibrate' step first: the increment threshold is not calibrated yet.")
    ev.null_threshold = json.loads(NULL_FILE.read_text())["threshold"]
    print(f"Increment threshold (max of 0 and the random-factor {C.NULL_QUANTILE:.0%} quantile): "
          f"{ev.null_threshold:+.4f}")
    return ev.null_threshold


def calibrate(n: int) -> None:
    """The null is conditional on the earlier gates. A first version calibrated on all random formulas;
    most of them are noise that lowers the judge's IC, so the threshold fell to 0 and the matched random
    control then passed the increment gate about as often as the agent (4 vs 5 of 62 in run v2)."""
    ev = FactorEvaluator()
    base = ev.judge_baseline()
    rng = random.Random(C.SEED + 1000)
    rows, screened, t0 = [], 0, time.time()
    while len(rows) < n:
        f = dsl.random_formula(rng, fields=ACTIVE_FIELDS)
        screened += 1
        cand = ev.evaluate(Candidate(name="null", formula=f, source="random"), run_judge=False)
        if cand.status != "passed_screen":
            continue
        gain = ev.judge_gain(cand.formula)
        if gain is None:
            continue
        rows.append({"formula": cand.formula, "judge_gain": round(gain, 5), "fold_ic": cand.metrics["fold_ic"]})
        print(f"[{len(rows):2d}/{n}] {gain:+.4f}  {cand.formula}  (screened {screened})", flush=True)
    gains = np.array([r["judge_gain"] for r in rows])
    q = float(np.quantile(gains, C.NULL_QUANTILE))
    out = {"created": datetime.now(timezone.utc).isoformat(timespec="seconds"), "n": n, "seed": C.SEED + 1000,
           "conditional_on": "gates 1-5 (syntax, originality, coverage, redundancy, stability)",
           "random_formulas_screened": screened,
           "version": C.AGENT_VERSION, "judge_model": C.JUDGE_MODEL, "judge_base": C.JUDGE_BASE,
           "judge_seeds": list(C.JUDGE_SEEDS),
           "quantile": C.NULL_QUANTILE, "quantile_value": round(q, 5),
           "threshold": round(max(q, 0.0), 5),           # a factor must at least not hurt the judge
           "judge_baseline_fold_ic": [round(float(x), 4) for x in base],
           "gain_mean": round(float(gains.mean()), 5), "gain_std": round(float(gains.std()), 5), "samples": rows}
    C.RUN_DIR.mkdir(parents=True, exist_ok=True)
    NULL_FILE.write_text(json.dumps(out, indent=2))
    print(f"Threshold {out['threshold']:+.4f} (mean {out['gain_mean']:+.4f}, std {out['gain_std']:.4f}) "
          f"in {time.time() - t0:.0f}s -> {NULL_FILE}")


def random_control(n: int) -> None:
    ev = FactorEvaluator()
    _load_threshold(ev)
    rng = random.Random(C.SEED + 7)
    results = []
    for i in range(n):
        cand = ev.evaluate(Candidate(name=f"random_{i + 1}", formula=dsl.random_formula(rng, fields=ACTIVE_FIELDS), source="random"))
        results.append(cand.to_dict())
        print(f"[{i + 1:2d}/{n}] {cand.status:8s} {cand.stage:11s} {cand.formula}  {cand.reason}", flush=True)
    summary = {"created": datetime.now(timezone.utc).isoformat(timespec="seconds"), "n": n, "seed": C.SEED + 7,
               "accepted": sum(r["status"] == "accepted" for r in results), "gates": _gates(),
               "threshold": ev.null_threshold, "candidates": results}
    C.RUN_DIR.mkdir(parents=True, exist_ok=True)
    (C.RUN_DIR / "random_control.json").write_text(json.dumps(summary, indent=2))
    print(f"Random control: {summary['accepted']}/{n} accepted -> {C.RUN_DIR / 'random_control.json'}")


def agent() -> None:
    from . import llm as L
    from .graph import build_graph, initial_state, recursion_limit

    ev = FactorEvaluator()
    _load_threshold(ev)
    deep, fast = L.get_llm("deep"), L.get_llm("fast")
    methods = {t: L.structured_method(t) for t in ("deep", "fast")}
    app = build_graph(ev, deep, fast, methods)
    t0 = time.time()
    final = app.invoke(initial_state(), config={"recursion_limit": recursion_limit()})
    history, accepted, drafts = final["history"], final["accepted"], final["drafts"]
    out = {
        "created": datetime.now(timezone.utc).isoformat(timespec="seconds"), "version": C.AGENT_VERSION,
        "llm": L.describe(), "seed": C.SEED, "stop_reason": final["stop_reason"],
        "rounds": final["round"] - 1, "candidates_tried": len(history),
        "drafts_rejected_before_data": len(drafts), "accepted_count": len(accepted),
        "tokens": final["tokens"], "runtime_s": round(time.time() - t0),
        "budget": {"max_rounds": C.MAX_ROUNDS, "formulas_per_round": C.FORMULAS_PER_ROUND,
                   "target_accepted": C.TARGET_ACCEPTED, "max_tokens": C.MAX_TOKENS, "max_repairs": C.MAX_REPAIRS},
        "gates": _gates(), "threshold": ev.null_threshold,
        "judge_fold_ic_baseline": json.loads(NULL_FILE.read_text())["judge_baseline_fold_ic"],
        "judge_fold_ic_final": [round(float(x), 4) for x in ev.judge_baseline()],
        "accepted": [{k: a[k] for k in ("name", "formula", "hypothesis", "explanation", "round", "mode", "metrics")}
                     for a in accepted],
        "lessons": final["lessons"], "rounds_log": final["rounds_log"],
    }
    C.RUN_DIR.mkdir(parents=True, exist_ok=True)
    AGENT_FILE.write_text(json.dumps(out, indent=2))
    (C.RUN_DIR / "agent_candidates.json").write_text(json.dumps({"evaluated": history, "drafts": drafts}, indent=2))
    runs = json.loads(HISTORY_FILE.read_text()) if HISTORY_FILE.exists() else []
    runs.append({k: out[k] for k in ("created", "version", "llm", "rounds", "candidates_tried",
                                     "drafts_rejected_before_data", "accepted_count", "tokens", "runtime_s",
                                     "stop_reason")} | {"accepted": [a["formula"] for a in out["accepted"]]})
    HISTORY_FILE.write_text(json.dumps(runs, indent=2))
    print(f"\nStopped ({final['stop_reason']}): {len(accepted)} of {len(history)} evaluated candidates accepted "
          f"({len(drafts)} drafts rejected before evaluation), {final['tokens']:,} tokens -> {AGENT_FILE}")


def _select(ev: FactorEvaluator, cands: list[dict], k: int, cache: dict) -> list[dict]:
    """Greedy pick of up to k candidates by |validation IC|, each with mean |rank correlation| <= MAX_ABS_CORR
    to the ones already picked (the same rule for the agent's and the random sets)."""
    from .evaluator import row_spearman
    sample = ev.dev_dates[::5]
    z = lambda f: cache.setdefault(f, ev.compute(f))
    picked = []
    for c in sorted(cands, key=lambda c: -abs(c["mean_ic"])):
        zc = z(c["formula"])[0].reindex(sample)
        if all(abs(row_spearman(zc, z(p["formula"])[0].reindex(sample)).mean()) <= C.MAX_ABS_CORR for p in picked):
            picked.append(c)
        if len(picked) == k:
            break
    return picked


def _set_gain(ev: FactorEvaluator, formulas: list[str], cache: dict) -> tuple[np.ndarray, np.ndarray]:
    """Per-fold and per-seed gain of the judge when all formulas are added together."""
    cols = [np.nan_to_num(cache[f][1], nan=0.0).astype(np.float32) for f in formulas]
    base = ev.judge_baseline(per_seed=True)
    with_s = ev._judge_seeds(cols, ("__set__",) + tuple(formulas))
    return (with_s - base).mean(axis=0), (with_s - base).mean(axis=1)


def pool_test(k: int = 8, draws: int = 30) -> None:
    """Set-level test of the frozen agent run (one pre-specified test, no new LLM calls).

    Single weak factors cannot clear the increment gate with 99 stocks and five validation years, but
    weak signals can add up. The agent's candidates that passed gates 1-5 are reduced to a decorrelated
    set of at most k by |validation IC| and added to the judge together. The null is the same selection
    applied to equally large random draws from random formulas that passed gates 1-5 (the calibration
    samples and the random control). The set is accepted only if its gain beats the 95% quantile of the
    random sets, improves at least MIN_GAIN_FOLDS folds and is positive for at least MIN_GAIN_SEEDS seeds.
    """
    ev = FactorEvaluator()
    passed = lambda h: h["stage"] in ("increment", "accepted")
    agent_pool = [{"formula": h["formula"], "mean_ic": h["metrics"]["mean_ic"]}
                  for h in json.loads((C.RUN_DIR / "agent_candidates.json").read_text())["evaluated"] if passed(h)]
    random_pool = [{"formula": s["formula"], "mean_ic": float(np.nanmean(s["fold_ic"]))}
                   for s in json.loads(NULL_FILE.read_text())["samples"]]
    random_pool += [{"formula": h["formula"], "mean_ic": h["metrics"]["mean_ic"]}
                    for h in json.loads((C.RUN_DIR / "random_control.json").read_text())["candidates"] if passed(h)]
    cache, t0 = {}, time.time()
    agent_set = _select(ev, agent_pool, k, cache)
    size = len(agent_set)
    gain_f, gain_s = _set_gain(ev, [c["formula"] for c in agent_set], cache)
    print(f"Agent set: {size} of {len(agent_pool)} candidates, gain {gain_f.mean():+.4f} "
          f"(folds {np.round(gain_f, 4)}, seeds {np.round(gain_s, 4)})", flush=True)
    rng = random.Random(C.SEED + 77)
    null = []
    for d in range(draws):
        sub = rng.sample(random_pool, min(len(agent_pool), len(random_pool)))
        rs = _select(ev, sub, size, cache)
        g, _ = _set_gain(ev, [c["formula"] for c in rs], cache)
        null.append({"size": len(rs), "gain": round(float(g.mean()), 5), "formulas": [c["formula"] for c in rs]})
        print(f"[{d + 1:2d}/{draws}] random set of {len(rs)}: gain {g.mean():+.4f}", flush=True)
    null_gains = np.array([n["gain"] for n in null])
    q = float(np.quantile(null_gains, C.NULL_QUANTILE))
    ok = bool(gain_f.mean() > max(q, 0.0) and (gain_f > 0).sum() >= C.MIN_GAIN_FOLDS
              and (gain_s > 0).sum() >= C.MIN_GAIN_SEEDS)
    out = {"created": datetime.now(timezone.utc).isoformat(timespec="seconds"), "k_max": k, "draws": draws,
           "seed": C.SEED + 77, "agent_pool": len(agent_pool), "random_pool": len(random_pool),
           "agent_set": agent_set, "agent_gain": round(float(gain_f.mean()), 5),
           "agent_gain_folds": [round(float(x), 4) for x in gain_f],
           "agent_gain_seeds": [round(float(x), 4) for x in gain_s],
           "null_mean": round(float(null_gains.mean()), 5), "null_quantile": round(q, 5),
           "share_of_random_sets_beaten": round(float((null_gains < gain_f.mean()).mean()), 3),
           "accepted": ok, "null_sets": null, "runtime_s": round(time.time() - t0)}
    (C.RUN_DIR / "pool_test.json").write_text(json.dumps(out, indent=2))
    print(f"Agent set gain {out['agent_gain']:+.4f} vs random sets mean {out['null_mean']:+.4f}, "
          f"95% quantile {q:+.4f}; beats {out['share_of_random_sets_beaten']:.0%} of random sets -> "
          f"{'ACCEPTED' if ok else 'rejected'} ({C.RUN_DIR / 'pool_test.json'})")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("mode", choices=["calibrate", "random", "agent", "pool"])
    ap.add_argument("--n", type=int, default=None)
    a = ap.parse_args()
    if a.mode == "calibrate":
        calibrate(a.n or 40)
    elif a.mode == "random":
        n = a.n or (json.loads(AGENT_FILE.read_text())["candidates_tried"] if AGENT_FILE.exists()
                    else C.MAX_ROUNDS * C.FORMULAS_PER_ROUND)
        random_control(n)
    elif a.mode == "pool":
        pool_test()
    else:
        agent()


if __name__ == "__main__":
    main()
