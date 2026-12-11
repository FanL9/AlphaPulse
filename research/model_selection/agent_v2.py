"""LangGraph loop of the Model Selection Agent, version 2.

    diagnose (code: factor report, discovery period only) -> plan (LLM) -> run (code) -> ... -> complete (code)
        -> select (code: fixed rule) -> explain (LLM) -> END

The LLM reads the factor diagnostics and decides which factor subsets to combine with which method; the
code trains and scores every experiment on the same 5 CV folds and the fixed rule picks the final model.
"""
from __future__ import annotations

import operator
from typing import Annotated, TypedDict

from langgraph.graph import END, START, StateGraph
from pydantic import BaseModel, Field

from research.factor_agent.graph import _ask

from . import v2
from .agent import RationaleOut


class PlanOut(BaseModel):
    experiments: list[str] = Field(description="up to 4 experiment ids from the menu to run next")
    finish: bool = Field(description="true when no further experiment is worth its cost")
    reason: str = Field(description="why these experiments, citing the factor diagnostics or earlier results")


def system_prompt(data: v2.DataV2) -> str:
    sets = "\n".join(f"  {k}: {len(v)} factors" for k, v in data.sets.items())
    return f"""You are the Model Selection Agent of a stock-return prediction project.

Task: predict each of 99 large US stocks' return over the next 5 trading days. Candidates are compared by the mean
daily Rank IC over 5 expanding-window validation years (2019-2023); typical values are 0.015-0.03 and the
fold-to-fold standard deviation is about 0.02.

You decide which FACTOR SUBSETS to combine and with which METHOD, based on the factor diagnostics below and on
the results of earlier experiments. An experiment id is method:grid:feature_set.

Feature sets (chosen by fixed rules that only use 2011-2018, so they never look at the validation years):
{sets}
  "stable" = library factors whose 2011-2018 IC kept its sign in >= 6 of 8 years; "topK" = the K library
  factors with the largest 2011-2018 t-statistic; "all" = every library factor; all sets are de-correlated
  (|rank correlation| <= 0.8) and start from the 32 factors of the earlier model.

Methods:
  equal, ic_weighted, icir_weighted  classic multi-factor composites: each factor's weight comes from its IC on
                                     the fold's training years (sign only / mean IC / IC divided by its volatility);
                                     grid: drop factors whose training t-statistic is below 0, 1 or 2
  ridge                              linear regression with an L2 penalty (7 settings)
  elasticnet                         linear with L1+L2 penalty, sets weak factors to zero (8 settings)
  lgbm                               gradient-boosted trees, non-linear effects and interactions (base: 12 random
                                     settings; extended: very small trees, 12 settings)
  mlp                                neural network (base: 10 settings, about 15 minutes per feature set;
                                     extended: stronger penalty, 4 settings)
An ensemble (average of the best ridge, lgbm and mlp on a feature set) is formed automatically when all three
have been run on that set.
Budget: at most {v2.MAX_EXPERIMENTS} experiments, at most 4 per step. Required: {', '.join(v2.REQUIRED)}.

You do NOT choose the final model. A fixed rule does: the highest mean Rank IC wins unless a simpler candidate is
within one standard error of the per-fold differences; then the simplest wins (method order
{' < '.join(v2.METHOD_ORDER)}, then fewer factors).

Factor diagnostics:
{data.diagnostics()}"""


def status2(results: dict[str, dict], data: v2.DataV2) -> str:
    done = sorted(results.values(), key=lambda r: -max(s["summary"]["rank_IC"] for s in r["settings"]))
    lines = [f"Experiments run ({len(results)} of {v2.MAX_EXPERIMENTS}), best first:"]
    for r in done:
        b = r["settings"][r["best_setting"]]
        lines.append(f"  {r['id']:42s} best Rank IC {b['summary']['rank_IC']:.4f} (positive in "
                     f"{b['summary']['IC_positive_folds']}/5, by fold {[round(x, 4) for x in b['per_fold']['rank_IC']]}) "
                     f"with {b['params']}")
    if not results:
        lines.append("  none yet")
    remaining = [x for x in v2.menu2(data) if x not in results]
    lines.append(f"Not run yet ({len(remaining)}): " + ", ".join(remaining))
    return "\n".join(lines)


def explain_decision(llm, method: str, system: str, cands: dict, decision: dict) -> tuple[dict, int]:
    top = decision["ranking"][:12]
    table = "\n".join(f"  {r['candidate']:42s} mean Rank IC {r['mean_ic']:.4f}, standard error {r['se']:.4f}, lower bound "
                      f"{r['lcb']:.4f}, positive in {r['positive_folds']}/5, {cands[r['candidate']]['n_features']} factors"
                      for r in top)
    prompt = (f"Candidates ranked by the fixed rule ({decision['rule']}):\n{table}\nHighest mean IC: "
              f"{decision['best_by_mean_ic']}. Chosen: {decision['chosen']}.\n\nExplain for the project report what the "
              "experiments show about which factor groups and which combination methods work in this universe, why the "
              "chosen model wins under the rule, and how reliable the differences are.")
    out, tok = _ask(llm, method, system, RationaleOut, prompt)
    return (out.model_dump() if out else {"rationale": "", "caveats": ""}), tok


def build_agent2(data: v2.DataV2, llm, method: str, log=print):
    results: dict[str, dict] = {}
    system = system_prompt(data)

    class State(TypedDict):
        round: int
        finish: bool
        plans: Annotated[list[dict], operator.add]
        tokens: int
        decision: dict
        candidates: dict
        rationale: dict

    def run_ids(ids):
        for exp_id in ids:
            log(f"  running {exp_id}")
            results[exp_id] = v2.run_experiment2(data, exp_id, log=lambda m: None)
            best = results[exp_id]["settings"][results[exp_id]["best_setting"]]
            log(f"    best Rank IC {best['summary']['rank_IC']:.4f} with {best['params']}")

    def plan(s):
        budget = v2.MAX_EXPERIMENTS - len(results)
        out, tok = _ask(llm, method, system, PlanOut,
                        f"Step {s['round']}.\n{status2(results, data)}\n\nChoose the next experiments, or finish.")
        menu = set(v2.menu2(data))
        chosen = [] if out is None else list(dict.fromkeys(x for x in out.experiments if x in menu and x not in results))
        chosen = chosen[:min(4, budget)]
        ignored = [] if out is None else [x for x in out.experiments if x not in chosen]
        entry = {"round": s["round"], "requested": out.experiments if out else [], "run": chosen, "ignored": ignored,
                 "finish": bool(out and out.finish), "reason": out.reason if out else ""}
        log(f"\n--- Plan {s['round']}: run {chosen or 'nothing'}{' and finish' if entry['finish'] else ''}"
            f"{f' (ignored {ignored})' if ignored else ''}\n    {entry['reason'][:400]}")
        run_ids(chosen)
        return {"plans": [entry], "tokens": s["tokens"] + tok, "round": s["round"] + 1,
                "finish": entry["finish"] or not chosen}

    def route(s):
        return "complete" if s["finish"] or len(results) >= v2.MAX_EXPERIMENTS or s["round"] > 12 else "plan"

    def complete(s):
        missing = [x for x in v2.REQUIRED if x not in results]
        run_ids(missing)
        return {"plans": [{"round": s["round"], "requested": [], "run": missing, "ignored": [], "finish": True,
                           "reason": "required experiments added by code"}] if missing else []}

    def select(s):
        cands = v2.candidates2(results, data)
        decision = v2.select2(cands)
        log(f"\n--- Rule: best mean {decision['best_by_mean_ic']}, chosen {decision['chosen']}")
        return {"candidates": cands, "decision": decision}

    def explain(s):
        out, tok = explain_decision(llm, method, system, s["candidates"], s["decision"])
        log(f"\n--- Rationale: {out['rationale']}\n    Caveats: {out['caveats']}")
        return {"rationale": out, "tokens": s["tokens"] + tok}

    g = StateGraph(State)
    for name, fn in [("plan", plan), ("complete", complete), ("select", select), ("explain", explain)]:
        g.add_node(name, fn)
    g.add_edge(START, "plan")
    g.add_conditional_edges("plan", route, {"plan": "plan", "complete": "complete"})
    g.add_edge("complete", "select")
    g.add_edge("select", "explain")
    g.add_edge("explain", END)
    init = {"round": 1, "finish": False, "plans": [], "tokens": 0, "decision": {}, "candidates": {}, "rationale": {}}
    return g.compile(), init, results
