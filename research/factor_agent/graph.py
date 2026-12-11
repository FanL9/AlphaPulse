"""LangGraph research loop of the Factor Research Agent.

    schedule (code) -> [plan (LLM)] -> hypothesize (LLM) -> formulate (LLM) -> validate (code)
         ^                                                      ^                 |
         |                                                      +-- repair -------+  (data-free checks failed)
         |                                                                        v
         +------------------------ reflect (LLM) <-------------------------- evaluate (code)

Structure after AlphaAgent (Tang et al. 2025): hypothesis -> formula -> validate -> evaluate ->
reflect, with drafts that fail the data-free checks (syntax, originality) sent back to the LLM
with the error before any data is touched. The scheduler borrows three search ideas:
  * diversified planning initialisation (QuantaAlpha, 2026): explore rounds follow a plan of
    research directions from different families, re-planned when it runs out;
  * mutation and crossover (QuantaAlpha; refinement of promising nodes in "Alpha Jungle",
    Shi et al. 2025): some rounds revise the most promising failed candidate at the step that
    failed, or combine two promising candidates;
  * frequent subtree avoidance ("Alpha Jungle"): in explore rounds the most over-used
    sub-expressions of the run are off-limits.
The LLM only proposes text. Parsing, look-ahead safety, all gates and the judge are code.
"""
from __future__ import annotations

import json
import operator
from collections import Counter
from typing import Annotated, TypedDict

from langchain_core.messages import HumanMessage, SystemMessage
from langgraph.graph import END, START, StateGraph

from . import config as C
from . import dsl
from . import prompts as P
from .evaluator import Candidate, FactorEvaluator


class ResearchState(TypedDict):
    round: int
    mode: str                      # explore | mutate | crossover
    direction: dict
    parents: list[dict]
    plan: list[dict]
    plan_i: int
    hypothesis: str
    rationale: str
    proposals: list[dict]
    repairs: int
    round_results: list[dict]
    history: Annotated[list[dict], operator.add]      # every candidate evaluated on data, in order
    drafts: Annotated[list[dict], operator.add]       # drafts rejected by the data-free checks
    rounds_log: Annotated[list[dict], operator.add]
    accepted: list[dict]
    reflection: str
    lessons: list[str]
    used_parents: list[str]
    tokens: int
    stop_reason: str


# ----------------------------------------------------------------------------- helpers
FATAL_STATUS = (401, 402, 403)        # provider refuses every request (bad key, no balance): stop the run
LLM_FATAL: list[str] = []             # set by _ask; the round router then stops the loop


def _ask(llm, method: str, system: str, schema, prompt: str) -> tuple[object, int]:
    """Structured call with one retry; returns (parsed object or None, tokens used)."""
    if method == "json_mode":
        system += ("\n\nReply with one JSON object only (no markdown), following this JSON schema:\n"
                   + json.dumps(schema.model_json_schema()))
    runnable = llm.with_structured_output(schema, method=method, include_raw=True)
    tokens = 0
    messages = [SystemMessage(system), HumanMessage(prompt)]
    for _ in range(2):
        try:
            out = runnable.invoke(messages)
        except Exception as e:                    # provider-side refusal of a malformed answer
            if getattr(e, "status_code", None) in FATAL_STATUS:
                LLM_FATAL.append(f"{type(e).__name__}: {str(e)[:200]}")
                return None, tokens
            out = {"raw": None, "parsed": None, "parsing_error": e}
        usage = getattr(out["raw"], "usage_metadata", None) or {}
        tokens += int(usage.get("total_tokens", 0))
        if out["parsed"] is not None:
            return out["parsed"], tokens
        messages.append(HumanMessage(f"Your answer could not be parsed ({str(out['parsing_error'])[:300]}). "
                                     "Answer again using exactly the requested structure."))
    return None, tokens


def promise(h: dict) -> float | None:
    """How promising a rejected candidate is as a parent (None = not eligible)."""
    m = h["metrics"]
    if "fold_ic" not in m or h["status"] == "accepted" or abs(m.get("mean_ic", 0)) < C.MIN_ABS_IC:
        return None
    if h["stage"] == "increment":
        bonus = 2.0
    elif h["stage"] == "redundancy" and m["sign_folds"] >= C.MIN_SIGN_FOLDS:
        bonus = 1.5
    elif h["stage"] == "stability" and m["sign_folds"] == C.MIN_SIGN_FOLDS - 1:
        bonus = 1.0
    else:
        return None
    return bonus + 20 * abs(m["mean_ic"]) + 0.1 * m["sign_folds"]


def frequent_subtrees(history: list[dict], exclude: set[str] = frozenset()) -> list[str]:
    counts = Counter(g for h in history for g in dsl.root_genes(h["formula"]))
    return [g for g, n in counts.most_common() if n >= C.FSA_MIN_COUNT and g not in exclude][:C.FSA_TOP_K]


def diverse_examples(history: list[dict], k: int = 3) -> list[dict]:
    """Up to k predictive candidates from different hypotheses (cross-sample selection, FAMA)."""
    ranked = sorted((h for h in history if h["metrics"].get("sign_folds", 0) >= C.MIN_SIGN_FOLDS - 1
                     and abs(h["metrics"].get("mean_ic", 0)) >= C.MIN_ABS_IC),
                    key=lambda h: -abs(h["metrics"]["mean_ic"]))
    out, hyps = [], set()
    for h in ranked:
        if h["hypothesis"] not in hyps:
            out.append(h)
            hyps.add(h["hypothesis"])
        if len(out) == k:
            break
    return out


def build_graph(evaluator: FactorEvaluator, llm_deep, llm_fast, methods: dict | None = None, log=print):
    methods = methods or {"deep": "function_calling", "fast": "function_calling"}
    system = P.system_prompt_for(evaluator, evaluator.null_threshold or 0.0)

    def ask(tier, schema, prompt):
        return _ask(llm_deep if tier == "deep" else llm_fast, methods[tier], system, schema, prompt)

    def ctx(s, forbidden=()):
        return P.context(s["history"], s["accepted"], s["lessons"], list(forbidden), diverse_examples(s["history"]))

    def forbidden_for(s):
        if s["mode"] != "explore":
            return []
        return frequent_subtrees(s["history"])

    # ------------------------------------------------------------------ nodes
    def schedule(s: ResearchState):
        r = s["round"]
        pool = sorted(((promise(h), h) for h in s["history"] if h["formula"] not in s["used_parents"]),
                      key=lambda t: -(t[0] or -1))
        pool = [h for sc, h in pool if sc is not None]
        mode, parents = "explore", []
        if r > 2 and r % 5 == 0:
            pair = next(((a, b) for i, a in enumerate(pool) for b in pool[i + 1:]
                         if a["hypothesis"] != b["hypothesis"]), None)
            if pair:
                mode, parents = "crossover", list(pair)
        if mode == "explore" and r > 2 and r % 2 == 0 and pool:
            mode, parents = "mutate", [pool[0]]
        return {"mode": mode, "parents": parents, "repairs": 0, "proposals": [],
                "used_parents": s["used_parents"] + [p["formula"] for p in parents]}

    def plan(s: ResearchState):
        out, tok = ask("deep", P.PlanOut, P.plan_prompt(ctx(s), C.PLAN_SIZE))
        dirs = [d.model_dump() for d in out.directions] if out else []
        if not dirs:
            dirs = [{"family": f, "idea": f"a new mechanism related to {f}"} for f in (P.FAMILIES_V5 if C.V5 else P.FAMILIES)]
        log(f"\n--- Plan: " + " | ".join(d["family"] for d in dirs))
        return {"plan": s["plan"] + dirs, "tokens": s["tokens"] + tok}

    def hypothesize(s: ResearchState):
        upd = {}
        if s["mode"] == "explore":
            direction = s["plan"][s["plan_i"]]
            prompt = P.explore_prompt(s["round"], direction, ctx(s, forbidden_for(s)), s["reflection"])
            upd = {"direction": direction, "plan_i": s["plan_i"] + 1}
        elif s["mode"] == "mutate":
            prompt = P.mutate_prompt(s["round"], s["parents"][0], ctx(s))
        else:
            prompt = P.crossover_prompt(s["round"], *s["parents"], ctx(s))
        out, tok = ask("deep", P.HypothesisOut, prompt)
        hyp = out or P.HypothesisOut(hypothesis="(no hypothesis returned)", rationale="")
        log(f"\n=== Round {s['round']} ({s['mode']}): {hyp.hypothesis}")
        for p in s["parents"]:
            log(f"    parent: {p['formula']}")
        return {**upd, "hypothesis": hyp.hypothesis, "rationale": hyp.rationale, "tokens": s["tokens"] + tok}

    def formulate(s: ResearchState):
        props = [dict(p) for p in s["proposals"]]
        if s["repairs"] == 0:
            prompt = P.formula_prompt(s["mode"], s["hypothesis"], s["rationale"], ctx(s, forbidden_for(s)),
                                      s["parents"], C.FORMULAS_PER_ROUND)
            out, tok = ask("fast", P.FormulasOut, prompt)
            items = (out.formulas if out else [])[:C.FORMULAS_PER_ROUND]
            props = [{"name": f"r{s['round']}_{i.name}"[:60], "formula": i.formula, "explanation": i.explanation,
                      "ok": False, "error": ""} for i in items]
        else:
            failed = [p for p in props if not p["ok"]]
            out, tok = ask("fast", P.FormulasOut, P.repair_prompt(s["hypothesis"], failed, forbidden_for(s)))
            items = out.formulas if out else []
            for p, i in zip(failed, items):
                p.update(name=f"r{s['round']}_{i.name}"[:60], formula=i.formula, explanation=i.explanation)
        return {"proposals": props, "tokens": s["tokens"] + tok}

    def validate(s: ResearchState):
        props, drafts = [dict(p) for p in s["proposals"]], []
        forbidden = forbidden_for(s)
        for j, p in enumerate(props):
            if p["ok"]:
                continue
            others = {f"formula {k + 1} of this round": q["formula"]
                      for k, q in enumerate(props) if q["ok"] and k != j}
            parsed, stage, reason, _ = evaluator.precheck(p["formula"], others)
            if not stage and forbidden:
                used = dsl.root_genes(parsed) & set(forbidden)
                if used:
                    stage, reason = "avoidance", f"contains the over-used sub-expression {sorted(used)[0]}"
            if stage:
                p["error"] = f"{stage}: {reason}"
                drafts.append({"round": s["round"], "attempt": s["repairs"], "formula": p["formula"],
                               "stage": stage, "reason": reason})
                log(f"  draft    {stage:11s} {p['formula']}  {reason}")
            else:
                p["ok"], p["formula"], p["error"] = True, parsed.formula, ""
        return {"proposals": props, "drafts": drafts}

    def after_validate(s: ResearchState):
        if any(not p["ok"] for p in s["proposals"]) and s["repairs"] < C.MAX_REPAIRS:
            return "repair"
        return "evaluate"

    def repair(s: ResearchState):
        return {"repairs": s["repairs"] + 1}

    def evaluate(s: ResearchState):
        results = []
        for p in s["proposals"]:
            if not p["ok"]:
                continue
            cand = Candidate(name=p["name"], formula=p["formula"], hypothesis=s["hypothesis"], source="agent")
            evaluator.evaluate(cand)
            d = cand.to_dict()
            d.update(round=s["round"], mode=s["mode"], explanation=p.get("explanation", ""),
                     parents=[q["formula"] for q in s["parents"]])
            results.append(d)
            log(f"  {d['status']:8s} {d['stage']:11s} {d['formula']}  {d['reason']}  {P._metrics(d['metrics'])}")
        accepted = s["accepted"] + [r for r in results if r["status"] == "accepted"]
        return {"round_results": results, "history": results, "accepted": accepted}

    def reflect(s: ResearchState):
        out, tok = ask("deep", P.ReflectionOut, P.reflection_prompt(s["hypothesis"], s["round_results"],
                                                                     len(s["accepted"])))
        lessons = list(s["lessons"])
        if out and out.lesson.strip():
            lessons = (lessons + [out.lesson.strip()])[-8:]
        entry = {"round": s["round"], "mode": s["mode"], "hypothesis": s["hypothesis"],
                 "direction": s["direction"] if s["mode"] == "explore" else None,
                 "parents": [p["formula"] for p in s["parents"]], "evaluated": len(s["round_results"]),
                 "accepted": sum(r["status"] == "accepted" for r in s["round_results"]),
                 "reflection": (f"{out.diagnosis} Next: {out.next_step}" if out else "")}
        return {"reflection": entry["reflection"], "lessons": lessons, "rounds_log": [entry],
                "tokens": s["tokens"] + tok, "round": s["round"] + 1}

    def route_round(s: ResearchState):
        if LLM_FATAL:
            log(f"\nLLM unavailable, stopping: {LLM_FATAL[0]}")
            return "stop_llm_unavailable"
        if len(s["accepted"]) >= C.TARGET_ACCEPTED:
            return "stop_target"
        if s["round"] > C.MAX_ROUNDS:
            return "stop_rounds"
        if s["tokens"] >= C.MAX_TOKENS:
            return "stop_tokens"
        return "continue"

    def after_schedule(s: ResearchState):
        return "plan" if s["mode"] == "explore" and s["plan_i"] >= len(s["plan"]) else "hypothesize"

    def finish(reason):
        return lambda s: {"stop_reason": reason}

    g = StateGraph(ResearchState)
    for name, fn in [("schedule", schedule), ("plan", plan), ("hypothesize", hypothesize),
                     ("formulate", formulate), ("validate", validate), ("repair", repair),
                     ("evaluate", evaluate), ("reflect", reflect)]:
        g.add_node(name, fn)
    for reason in ("stop_target", "stop_rounds", "stop_tokens", "stop_llm_unavailable"):
        g.add_node(reason, finish(reason))
        g.add_edge(reason, END)
    g.add_edge(START, "schedule")
    g.add_conditional_edges("schedule", after_schedule, {"plan": "plan", "hypothesize": "hypothesize"})
    g.add_edge("plan", "hypothesize")
    g.add_edge("hypothesize", "formulate")
    g.add_edge("formulate", "validate")
    g.add_conditional_edges("validate", after_validate, {"repair": "repair", "evaluate": "evaluate"})
    g.add_edge("repair", "formulate")
    g.add_edge("evaluate", "reflect")
    g.add_conditional_edges("reflect", route_round, {"continue": "schedule", "stop_target": "stop_target",
                                                     "stop_rounds": "stop_rounds", "stop_tokens": "stop_tokens",
                                                     "stop_llm_unavailable": "stop_llm_unavailable"})
    return g.compile()


def initial_state() -> ResearchState:
    return ResearchState(round=1, mode="explore", direction={}, parents=[], plan=[], plan_i=0, hypothesis="",
                         rationale="", proposals=[], repairs=0, round_results=[], history=[], drafts=[],
                         rounds_log=[], accepted=[], reflection="", lessons=[], used_parents=[], tokens=0,
                         stop_reason="")


def recursion_limit() -> int:
    return (6 + 3 * C.MAX_REPAIRS) * (C.MAX_ROUNDS + 1) + 20
