"""Explanation (for) and Risk (against) agents: one debate round = Explanation, then Risk (fast LLM tier).

The Explanation agent explains why the model forecasts what it does (the largest input contributions in plain
words) and which filing and news evidence is consistent with it. The Risk agent argues against relying on the
forecast and names which of four case-specific reasons for lowering confidence apply:

    event_in_window   an earnings release or another scheduled major event is expected inside the forecast window
    evidence_against  the important findings against the forecast's direction outnumber those for it
    notable_filing    a rare, usually material 8-K (impairment, restatement, delisting, cyber incident, ...) was filed
    data_problem      the forecast is in-sample, the filing index is behind the date, or no evidence was found

Code checks each reason against facts it computes itself (the earnings estimate and 8-K items of the filing index,
the stance and importance of the cited findings, the data flags) and drops the ones without a basis. The cap is the
ceiling lowered by one level per accepted reason, so the Risk agent can only lower confidence. Generic properties of
every 5-day forecast (a band much wider than the forecast, a large average-stock part, partly offsetting inputs, the
model's weak overall skill, no settled forward-test record yet) are not reasons: they are shown to the user with the
calibration figures. In a second round (called by the Supervisor) the Explanation agent answers the Risk agent's
points and the Risk agent revises its case. Both may cite only the numbered evidence of the Filings & News agent.
"""
from __future__ import annotations

from typing import Literal

import pandas as pd
from pydantic import BaseModel, Field

from agents.common import CONFIDENCE, ask, cited, get_llm, strip_citations
from agents.filings_news import to_prompt
from agents.prediction import forecast_text

MAX_POINTS = 5
REASONS = ["event_in_window", "evidence_against", "notable_filing", "data_problem"]


class Point(BaseModel):
    text: str = Field(description="one or two sentences; cite evidence numbers such as [3]; name model inputs by "
                                  "their label")
    basis: Literal["model", "evidence", "track_record"]
    citations: list[int] = Field(default_factory=list, description="evidence numbers the point relies on")


class Case(BaseModel):
    summary: str = Field(description="2-3 sentences")
    points: list[Point] = Field(description=f"at most {MAX_POINTS}")


class RiskPoint(Point):
    severity: Literal["high", "medium", "low"]


class Lowering(BaseModel):
    reason: Literal["event_in_window", "evidence_against", "notable_filing", "data_problem"]
    detail: str = Field(description="one sentence naming the specific event, evidence or data problem, citing [n]")
    citations: list[int] = Field(default_factory=list)


class RiskCase(BaseModel):
    summary: str = Field(description="2-3 sentences")
    points: list[RiskPoint] = Field(description=f"at most {MAX_POINTS}, most severe first")
    lowerings: list[Lowering] = Field(description="only the case-specific reasons from the list that apply; "
                                                  "empty if none applies")


CONFIDENCE_MEANING = """Confidence is relative to this model: "high" means one of the model's most reliable kinds
of forecast (far from the middle of the cross-section, filings and news consistent with it, no major event in the
window), "low" means a forecast to give little weight. The ceiling already reflects how far the forecast is from the
middle of the cross-section, and the model's weak overall skill is shown to the user with the calibration figure.
Properties shared by every 5-day forecast are NOT reasons to lower confidence: a band much wider than the forecast,
a large average-stock part, inputs that partly offset each other, weak overall skill, no settled forward-test record.
Confidence is lowered only for case-specific reasons: an earnings release or major scheduled event inside the
forecast window, recent important evidence pointing against the forecast direction, a rare material 8-K, or a data
problem (in-sample forecast, filing index behind the date, no evidence found)."""

COMMON = """Rules: use only the model forecast data, company-specific numbered evidence, and external context (macro/sector
policy and supply-chain/partner/competitor spillover) given below; cite evidence as [n] with the numbers given;
explicitly distinguish company-specific filings/news from external macro/sector or supply-chain/peer evidence;
no outside knowledge about the company or the market; keep figures exactly as given; do not overstate the model.
Do not give investment advice, price targets or buy/sell recommendations."""

EXPLAIN = f"""You are the Explanation agent in a multi-agent system that explains a model's 5-trading-day return
forecast for a US large-cap stock. Make the case FOR the forecast: explain in plain words why the model forecasts
this (the inputs with the largest contributions and what they measure; note when large contributions offset each
other), and which company-specific filings/news or supportive external macro/sector/supply-chain signals are
consistent with the forecast direction relative to other stocks.
{COMMON}"""

EXPLAIN_REPLY = f"""You are the Explanation agent. The Risk agent has argued against relying on the forecast. Answer
its high and medium severity points and its reasons for lowering confidence: concede what is right, and answer what
you can with the forecast data and the evidence. Do not repeat your first case. {COMMON}"""

RISK = f"""You are the Risk agent in a multi-agent system that explains a model's 5-trading-day return forecast for a
US large-cap stock. Make the case AGAINST relying on the forecast: company-specific evidence pointing the other way,
external macro/sector policy headwinds or supply-chain/partner/competitor negative spillover moves, events in the
forecast window that make a 5-day return less predictable, notable filings, data problems, and the limits of what
the inputs capture. Then list in `lowerings` which of these case-specific reasons apply, each with the specific
event, evidence or problem and its citation:
- event_in_window: an earnings release or another scheduled major event is expected inside the forecast window
  (the filing index estimate or a news item with the date);
- evidence_against: the important (high or medium) findings against the forecast's direction relative to other
  stocks outnumber those in its direction (the counts are given below; cite the findings against);
- notable_filing: a rare material 8-K flagged [NOTABLE] in the filing index;
- data_problem: the forecast is in-sample, the filing index is behind the date, or no evidence was found.
Each accepted reason lowers the confidence by one level from the ceiling; reasons without a basis are dropped by code.
{CONFIDENCE_MEANING}
{COMMON}"""

RISK_REPLY = f"""You are the Risk agent. The Explanation agent has answered your points. Revise your case: keep the
points and lowerings that still stand and drop the ones that were answered. Then list{RISK.split('Then list', 1)[1]}"""


# ----------------------------------------------------------------------------- facts checked by code

def risk_facts(forecast: dict, evidence: dict) -> dict:
    above = forecast["percentile"] > 0.5
    against = "negative" if above else "positive"
    ov = evidence["overview"]
    stale = ov.get("index_up_to", "9999") < f"{pd.Timestamp(evidence['as_of']) - pd.Timedelta(days=1):%Y-%m-%d}"
    important = [f for f in evidence["findings"] if f["importance"] in ("high", "medium")]
    return {
        "direction": "above" if above else "below", "against_stance": against,
        "against_sources": sorted({n for f in important if f["stance"] == against for n in f["citations"]}),
        "important_for": sum(f["stance"] != against and f["stance"] != "neutral" for f in important),
        "important_against": sum(f["stance"] == against for f in important),
        "earnings_in_window": bool(ov["earnings"].get("release_may_fall_in_forecast_window")),
        "notable_8k": [e for e in ov["events_8k"] if e["notable"]],
        "data_problems": [x for x, on in [("the forecast is in-sample", forecast["model"]["in_sample"]),
                                          ("the filing index is behind the date", stale),
                                          ("no relevant evidence was found", evidence["evidence_strength"] == "none")]
                          if on],
    }


def facts_text(facts: dict, ceiling: str) -> str:
    return "\n".join([
        f"Facts computed by code: the forecast is {facts['direction']} the median stock, so evidence against it has "
        f"stance {facts['against_stance']}. Important (high or medium) findings: {facts['important_for']} in the "
        f"forecast direction, {facts['important_against']} against it (passages {facts['against_sources'] or 'none'}).",
        f"Earnings release estimated inside the window from the filing index: {'yes' if facts['earnings_in_window'] else 'no'}. "
        f"Notable 8-K filings: {len(facts['notable_8k'])}. Data problems: {'; '.join(facts['data_problems']) or 'none'}.",
        f"Confidence ceiling: {ceiling}."])


def accept(lowering: dict, facts: dict, valid: set[int]) -> tuple[bool, str]:
    refs = (set(lowering.get("citations") or []) | cited(lowering["detail"])) & valid
    r = lowering["reason"]
    if r == "event_in_window":
        return (facts["earnings_in_window"] or bool(refs)), "needs the filing-index estimate or a cited news item"
    if r == "evidence_against":
        if facts["important_against"] <= facts["important_for"]:
            return False, "important findings against do not outnumber those for the forecast"
        return bool(refs & set(facts["against_sources"])), "needs a cited important finding against the forecast"
    if r == "notable_filing":
        return bool(facts["notable_8k"]), "no notable 8-K in the filing index"
    return bool(facts["data_problems"]), "no data problem found by code"


def risk_cap(lowerings: list[dict], ceiling: str) -> tuple[str, list[dict]]:
    """Ceiling lowered by one level per distinct accepted reason."""
    reasons = {x["reason"] for x in lowerings if x["accepted"]}
    return CONFIDENCE[max(0, CONFIDENCE.index(ceiling) - len(reasons))], sorted(reasons)


# ----------------------------------------------------------------------------- debate

def _case_text(name: str, case: dict) -> str:
    lines = [f"{name}: {case['summary']}"]
    for p in case["points"]:
        sev = f"{p['severity']}, " if "severity" in p else ""
        lines.append(f"- ({sev}{p['basis']}) {p['text']}")
    for x in case.get("lowerings", []):
        lines.append(f"- lowering {x['reason']} ({'accepted' if x['accepted'] else 'dropped: ' + x['why']}): {x['detail']}")
    if "confidence_cap" in case:
        lines.append(f"Confidence cap: {case['confidence_cap']}")
    return "\n".join(lines)


def _clean_points(case: dict, valid: set[int]) -> dict:
    points = []
    for p in case["points"][:MAX_POINTS]:
        refs = sorted((set(p.get("citations") or []) | cited(p["text"])) & valid)
        points.append({**p, "text": strip_citations(p["text"], valid), "citations": refs})
    return {**case, "summary": strip_citations(case["summary"], valid), "points": points}


def debate_round(forecast: dict, evidence: dict, history: list[dict], question: str = "", llm=None) -> list[dict]:
    """One round. history holds the earlier turns ({"agent", "round", ...}); returns the two new turns."""
    llm = llm or get_llm("fast")
    valid = {s["n"] for s in evidence["sources"]}
    ceiling = forecast["confidence_ceiling"]
    facts = risk_facts(forecast, evidence)
    rnd = 1 + max((h["round"] for h in history), default=0)
    ctx = f"{forecast_text(forecast)}\n\n{to_prompt(evidence)}" + (f"\n\nThe Supervisor asks: {question}" if question else "")
    earlier = "\n\n".join(_case_text(h["agent"].capitalize(), h) for h in history)
    exp = ask(llm, "fast", EXPLAIN if rnd == 1 else EXPLAIN_REPLY, Case,
              ctx + (f"\n\nDebate so far:\n{earlier}" if earlier else ""))
    exp = _clean_points(exp.model_dump() if exp else {"summary": "The Explanation agent gave no answer.", "points": []},
                        valid)
    turn_exp = {"agent": "explanation", "round": rnd, **exp}
    debate = earlier + ("\n\n" if earlier else "") + _case_text("Explanation", turn_exp)
    risk = ask(llm, "fast", RISK if rnd == 1 else RISK_REPLY, RiskCase,
               f"{ctx}\n\n{facts_text(facts, ceiling)}\n\nDebate so far:\n{debate}")
    risk = risk.model_dump() if risk else {"summary": "The Risk agent gave no answer.", "points": [], "lowerings": []}
    lowerings = []
    for x in risk["lowerings"]:
        ok, why = accept(x, facts, valid)
        lowerings.append({**x, "detail": strip_citations(x["detail"], valid),
                          "citations": sorted((set(x.get("citations") or []) | cited(x["detail"])) & valid),
                          "accepted": ok, "why": "" if ok else why})
    cap, reasons = risk_cap(lowerings, ceiling)
    turn_risk = {"agent": "risk", "round": rnd, **_clean_points(risk, valid), "lowerings": lowerings,
                 "confidence_cap": cap,
                 "cap_reason": (f"ceiling {ceiling}, lowered for: {', '.join(reasons)}" if reasons
                                else f"ceiling {ceiling}; no case-specific reason accepted"), "facts": facts}
    return [turn_exp, turn_risk]


def debate_text(history: list[dict]) -> str:
    return "\n\n".join(f"Round {h['round']} - " + _case_text(h["agent"].capitalize(), h) for h in history)
