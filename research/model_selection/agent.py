"""LangGraph loop of the Model Selection Agent.

    plan (LLM) -> run (code) -> ... until the LLM finishes or the budget ends
         -> complete (code: run any required experiment the plan skipped)
         -> select (code: the fixed rule of config.py) -> explain (LLM) -> END

The LLM only schedules experiments from a fixed menu (which grids to run, and whether a grid
should be extended past its edge) and writes the rationale of the decision. Training, scoring
and the choice of the final model are code, so the LLM cannot pick or alter the winner.
"""
from __future__ import annotations

import operator
from typing import Annotated, TypedDict

from langgraph.graph import END, START, StateGraph
from pydantic import BaseModel, Field

from research.factor_agent.graph import _ask

from . import config as C
from . import experiments as E


class PlanOut(BaseModel):
    experiments: list[str] = Field(description=f"up to {C.MAX_PER_ROUND} experiment ids from the menu to run next")
    finish: bool = Field(description="true when no further experiment is worth its cost")
    reason: str = Field(description="why these experiments (or why finish)")


class RationaleOut(BaseModel):
    rationale: str = Field(description="the explanation of the decision for the report, 120-200 words")
    caveats: str = Field(description="limitations a reader should keep in mind, 1-3 sentences")


SYSTEM = f"""You are the Model Selection Agent of a stock-return prediction project.

Task: predict each of 99 large US stocks' return over the next 5 trading days. Models are compared by the mean daily
Rank IC (cross-sectional Spearman correlation of prediction and outcome) over 5 expanding-window validation years
(2019-2023). Typical values are 0.015-0.02; the fold-to-fold standard deviation is about 0.02.

Feature sets:
  benchmark: the 24 factors of the data-preparation task (16 price/volume, 8 SEC-filing factors)
  enhanced:  those 24 plus 8 factors found and frozen by the Factor Research Agent
Model families: ridge (linear), lgbm (gradient-boosted trees), mlp (neural network). An ensemble (average of the best
model of each family) is formed automatically for each feature set.

You schedule experiments from a fixed menu. An experiment id is family:grid:feature_set. The "base" grids are the
benchmark grids; an "extended" grid continues a base grid past its edge:
  ridge extended: alpha 3e6, 1e7, 3e7 (base 1 ... 1e6)
  lgbm extended:  num_leaves 2-3, min_child_samples 1000-6000, n_estimators 150-300 (base: 12 random settings,
                  num_leaves 3-63, min_child_samples 200-3000, n_estimators 75-400)
  mlp extended:   alpha 30 and 100 (base 0.01 ... 10), both architectures
Every base grid must be run on both feature sets; extended grids are optional and cost budget. Request an extended
grid only when the best base setting lies at a grid edge and the scores still improve towards that edge.
Budget: at most {C.MAX_EXPERIMENTS} experiments in total, at most {C.MAX_PER_ROUND} per step.

You do NOT choose the final model. A fixed rule does: the highest mean Rank IC wins unless a simpler candidate is
within one standard error of the per-fold differences, in which case the simpler one is chosen (ridge < lgbm < mlp <
ensemble, then benchmark < enhanced)."""


def status_text(results: dict[str, dict]) -> str:
    lines = []
    for exp_id in E.menu():
        r = results.get(exp_id)
        if r is None:
            lines.append(f"  {exp_id:26s} not run{'  (required)' if exp_id in E.required() else ''}")
            continue
        top = sorted(r["settings"], key=lambda s: -s["summary"]["rank_IC"])[:3]
        edges = E.grid_edges(r)
        lines.append(f"  {exp_id:26s} done: best Rank IC {top[0]['summary']['rank_IC']:.4f} with {top[0]['params']}; "
                     f"best value at grid edge: {', '.join(edges) or 'none'}; next best: "
                     + "; ".join(f"{s['summary']['rank_IC']:.4f} {s['params']}" for s in top[1:]))
    return "\n".join(lines)


def candidates_text(cands: dict[str, dict]) -> str:
    rows = []
    for k, v in sorted(cands.items(), key=lambda kv: -kv[1]["summary"]["rank_IC"]):
        s = v["summary"]
        params = v.get("params") or {f: c["params"] for f, c in v.get("components", {}).items()}
        rows.append(f"  {k:20s} Rank IC {s['rank_IC']:.4f} (std {s['IC_std']:.4f}, positive in {s['IC_positive_folds']}/5)"
                    f" by fold {[round(x, 4) for x in v['per_fold']['rank_IC']]}, R2_oos {s['R2_oos']:.4f}, "
                    f"long-short {s['long_short_bp']:.0f} bp, params {params}")
    return "\n".join(rows)


def build_agent(data: E.Data, llm, method: str, log=print):
    results: dict[str, dict] = {}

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
            results[exp_id] = E.run_experiment(data, exp_id, log=lambda m: None)
            best = results[exp_id]["settings"][results[exp_id]["best_setting"]]
            log(f"    best Rank IC {best['summary']['rank_IC']:.4f} with {best['params']}")

    def plan(s):
        budget = C.MAX_EXPERIMENTS - len(results)
        prompt = (f"Step {s['round']}. Experiments so far ({len(results)} of {C.MAX_EXPERIMENTS}, {budget} left):\n"
                  f"{status_text(results)}\n\nChoose the next experiments, or finish.")
        out, tok = _ask(llm, method, SYSTEM, PlanOut, prompt)
        menu = set(E.menu())
        chosen = [] if out is None else [x for x in out.experiments if x in menu and x not in results]
        chosen = chosen[:min(C.MAX_PER_ROUND, budget)]
        rejected = [] if out is None else [x for x in out.experiments if x not in chosen]
        entry = {"round": s["round"], "requested": out.experiments if out else [], "run": chosen,
                 "ignored": rejected, "finish": bool(out and out.finish), "reason": out.reason if out else ""}
        log(f"\n--- Plan {s['round']}: run {chosen or 'nothing'}{' and finish' if entry['finish'] else ''}"
            f"{f' (ignored {rejected})' if rejected else ''}\n    {entry['reason'][:300]}")
        run_ids(chosen)
        finish = entry["finish"] or not chosen
        return {"plans": [entry], "tokens": s["tokens"] + tok, "round": s["round"] + 1, "finish": finish}

    def route(s):
        if s["finish"] or len(results) >= C.MAX_EXPERIMENTS or s["round"] > C.MAX_ROUNDS:
            return "complete"
        return "plan"

    def complete(s):
        missing = [x for x in E.required() if x not in results]
        if missing:
            log(f"\n--- Required experiments the plan did not run: {missing}")
            run_ids(missing)
        return {"plans": [{"round": s["round"], "requested": [], "run": missing, "ignored": [],
                           "finish": True, "reason": "required experiments added by code"}] if missing else []}

    def select(s):
        cands = E.candidates(results)
        decision = E.select(cands)
        log(f"\n--- Candidates:\n{candidates_text(cands)}\n--- Rule: best {decision['best_by_mean_ic']}, "
            f"tied {[t['candidate'] for t in decision['tied_with_best']]}, chosen {decision['chosen']}")
        return {"candidates": cands, "decision": decision}

    def explain(s):
        d = s["decision"]
        prompt = (f"Candidates (5-fold cross-validation, 2019-2023):\n{candidates_text(s['candidates'])}\n\n"
                  f"Decision of the fixed rule: highest mean Rank IC {d['best_by_mean_ic']}; tied with it: "
                  f"{d['tied_with_best']}; chosen: {d['chosen']}.\n\nExplain this decision for the project report: "
                  "what the comparison of the two feature sets shows about the agent's factors, why the chosen model "
                  "wins under the rule, and how reliable the differences are given the fold-to-fold variation.")
        out, tok = _ask(llm, method, SYSTEM, RationaleOut, prompt)
        r = out.model_dump() if out else {"rationale": "", "caveats": ""}
        log(f"\n--- Rationale: {r['rationale']}\n    Caveats: {r['caveats']}")
        return {"rationale": r, "tokens": s["tokens"] + tok}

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
