"""Supervisor of the online agents (LangGraph): plans and executes prediction, FinRAG/XBRL retrieval, debate,
quantitative risk/position sizing, and database/memo actions for a user request.

    analyze(ticker, as_of=None, user_request=None, capital=100_000.0, risk_profile="moderate", on_event=None) -> dict

    prediction_api (tool) -> supervisor (deep LLM) --filings_news--> Filings, Live News & XBRL agent --+
                                  ^   |                                                                |
                                  |   +--debate------> Explanation (for) + Risk (against) -------------+
                                  +---+----------------------------------------------------------------+
                                      +--finish------> final (deep LLM) -> check -> risk_sizing -> actions (save + memo)
"""
from __future__ import annotations

import json
import os
import re
import time
import uuid
from datetime import datetime, timezone
from typing import Callable, Literal, TypedDict

import pandas as pd
from pydantic import BaseModel, Field

from agents.common import ask, cited, get_llm, lowest, strip_citations
from agents.debate import CONFIDENCE_MEANING, debate_round, debate_text
from agents.filings_news import FilingsNewsAgent, to_prompt
from agents.memo import build_investment_memo
from agents.prediction import forecast_text, get_forecast, open_live_store
from rag.answer import DISCLAIMER
from rag.retrieve import as_of_timestamp

MAX_EVIDENCE_CALLS = 2
MAX_DEBATE_ROUNDS = 2
MAX_DECISIONS = 6


class Decision(BaseModel):
    action: Literal["filings_news", "debate", "finish"]
    instruction: str = Field(description="filings_news: the topics to search (no expected direction); debate: the "
                                         "question the debate round should settle; finish: empty")
    reason: str = Field(description="one sentence explaining why this step is needed to fulfill the user's request")


class Final(BaseModel):
    explanation: str = Field(description="at most about 200 words: directly address any user request, explain what "
                                         "the model forecasts and why (main inputs in plain words), what the filings, "
                                         "XBRL financials and live news say with citations [n], and the main risks; no advice")
    confidence: Literal["high", "medium", "low"]
    confidence_reason: str = Field(description="one or two sentences")
    key_drivers: list[str] = Field(description="2-4 short items: what drives the forecast")
    key_risks: list[str] = Field(description="2-4 short items")
    evidence_view: Literal["supports", "mixed", "contradicts", "insufficient"] = Field(
        description="whether the filings and news evidence supports the forecast direction relative to other stocks")


SUPERVISOR = """You are the Supervisor of a quantitative multi-agent research and risk system that evaluates a US
large-cap stock's 5-trading-day return forecast in response to a user request. The model's forecast number is fixed;
your job is to plan the evidence collection and bull/bear debate needed to answer the user's request thoroughly.
You decide the next step:
- filings_news: ask the Filings & News agent to search SEC filings, live news, and SEC XBRL financials. Give the
  specific topics to search (including any topic named in the user's request, e.g. "China export controls and XBRL
  gross margins", "upcoming earnings date and guidance"), never the answer you expect.
- debate: run a round of the Explanation agent (for the forecast) and the Risk agent (against relying on it). Give
  the key question the round should settle.
- finish: enough is known to write the final synthesis and run quantitative risk/position sizing.
A second evidence search is worth it only when the debate or user request raised a specific factual question the
evidence does not yet cover; a second debate round only when a high-severity risk point was not answered."""

FINAL = """You are the Supervisor. Write the final synthesis for the user of an educational quantitative research app.
If the user submitted a specific question or request, address that focus directly while grounding every claim in the
forecast data, the numbered evidence (cite as [n]), the external macro/sector and supply-chain/peer context, and the
debate. Clearly distinguish company-specific filings/XBRL/news from external macro/sector or supply-chain/peer
citations. Explain what the model forecasts and why in plain words, whether the evidence is consistent with it, and
the main risks. The forecast number comes from the model: never change it or invent your own return forecast. Every
sentence that refers to filings, XBRL figures, or news, including a closing sentence on the main risks, must cite the
passages it relies on. Describe what the evidence does not cover only as such ("the evidence found does not cover ..."),
never as a fact about the company. Report the forecast exactly as given: it is the stock's own expected return, made
up of the average-stock part and the stock-specific alpha part. Choose a confidence (high / medium / low) for how far
the forecast can be relied on, never above the ceiling and the Risk agent's cap. """ + CONFIDENCE_MEANING + """
Do not give personalised financial advice; note that quantitative position sizing is computed deterministically by the
risk engine."""


class State(TypedDict, total=False):
    ticker: str
    company: str
    as_of: str
    user_request: str
    capital: float
    risk_profile: str
    t0: float
    on_event: object
    forecast: dict
    evidence: dict
    evidence_calls: list[dict]
    debate: list[dict]
    steps: list[dict]
    decision: dict
    final: dict
    problems: list[str]
    repairs: int
    result: dict
    timings: dict
    errors: list[str]


def _emit(s: State, stage: str, title: str, detail: str = "", extra: dict | None = None) -> None:
    fn = s.get("on_event")
    if callable(fn):
        payload = {
            "stage": stage,
            "title": title,
            "detail": detail,
            "elapsed_s": round(time.time() - float(s.get("t0") or time.time()), 1),
            **(extra or {}),
        }
        try:
            fn(payload)
        except Exception:
            pass


def remap_citations(text: str, mapping: dict[int, int]) -> str:
    """Renumber the [n] citations of `text` with `mapping` and remove the numbers it does not contain: a number
    a report cites without a source of its own (left in its summary after a failed repair) would otherwise
    point at a different source of the merged evidence."""
    def fix(m):
        return "".join(f"[{mapping[int(n)]}]" for n in re.split(r"[,;]", m.group(1)) if int(n) in mapping)
    return re.sub(r"\[(\d+(?:\s*[,;]\s*\d+)*)\]", fix, text or "")


def merge_evidence(evidence: dict | None, report: dict) -> dict:
    """Add a Filings & News report to the evidence, renumbering its passages after the existing ones."""
    if evidence is None:
        return {**report, "summaries": [report["summary"]]}
    by_chunk = {s["chunk_id"]: s["n"] for s in evidence["sources"]}
    nxt = max(by_chunk.values(), default=0) + 1
    mapping, sources = {}, list(evidence["sources"])
    for s in report["sources"]:
        if s["chunk_id"] in by_chunk:
            mapping[s["n"]] = by_chunk[s["chunk_id"]]
        else:
            mapping[s["n"]] = nxt
            sources.append({**s, "n": nxt})
            by_chunk[s["chunk_id"]] = nxt
            nxt += 1
    findings = evidence["findings"] + [{**f, "claim": remap_citations(f["claim"], mapping),
                                        "citations": sorted({mapping[n] for n in f["citations"] if n in mapping})}
                                       for f in report["findings"]]
    summary = remap_citations(report["summary"], mapping)
    strength = ["none", "weak", "moderate", "strong"]
    ext = report.get("external_context") or evidence.get("external_context")
    return {**evidence, "findings": findings, "sources": sources, "summaries": evidence["summaries"] + [summary],
            "summary": " ".join(evidence["summaries"] + [summary]), "gaps": report["gaps"],
            "external_context": ext,
            "evidence_strength": max(evidence["evidence_strength"], report["evidence_strength"], key=strength.index)}


def _load_prices_for_risk(ticker: str) -> pd.DataFrame:
    frames = []
    snap = os.path.join(os.path.dirname(os.path.dirname(__file__)), "data", "raw", "prices_tiingo.parquet")
    if os.path.exists(snap):
        p = pd.read_parquet(snap, columns=["ticker", "date", "adjOpen", "adjHigh", "adjLow", "adjClose"])
        frames.append(p[p.ticker.isin([ticker.upper(), "SPY"])])
    try:
        live = open_live_store().read("prices")
        if not live.empty:
            cols = [c for c in ["ticker", "date", "adjOpen", "adjHigh", "adjLow", "adjClose"] if c in live.columns]
            frames.append(live[live.ticker.isin([ticker.upper(), "SPY"])][cols])
    except Exception:
        pass
    if not frames:
        return pd.DataFrame()
    out = pd.concat(frames, ignore_index=True)
    out["date"] = pd.to_datetime(out.date).dt.tz_localize(None).dt.normalize()
    return out.drop_duplicates(["ticker", "date"], keep="last").sort_values(["ticker", "date"]).reset_index(drop=True)


class Supervisor:
    def __init__(self, filings_news: FilingsNewsAgent | None = None, deep=None, fast=None):
        self.filings_news = filings_news or FilingsNewsAgent()
        self.deep = deep or get_llm("deep", temperature=None)
        self.fast = fast or get_llm("fast")
        self.graph = self._build()

    # ------------------------------------------------------------------ helpers
    def _timed(self, s: State, name: str, t0: float) -> dict:
        timings = dict(s.get("timings") or {})
        timings[name] = round(timings.get(name, 0) + time.time() - t0, 1)
        return timings

    @staticmethod
    def allowed(s: State) -> list[str]:
        calls, rounds = len(s.get("evidence_calls") or []), max((d["round"] for d in s.get("debate") or []), default=0)
        out = []
        if calls < MAX_EVIDENCE_CALLS:
            out.append("filings_news")
        if calls >= 1 and rounds < MAX_DEBATE_ROUNDS:
            out.append("debate")
        if rounds >= 1:
            out.append("finish")
        return out

    @staticmethod
    def default_action(s: State) -> str:
        if not s.get("evidence_calls"):
            return "filings_news"
        return "debate" if not s.get("debate") else "finish"

    def _status(self, s: State) -> str:
        parts = []
        if s.get("user_request"):
            parts.append(f"User request: {s['user_request']} (Capital: ${s.get('capital', 100_000):,.0f}, "
                         f"Risk profile: {s.get('risk_profile', 'moderate')})")
        parts.append(forecast_text(s["forecast"]))
        if s.get("evidence"):
            parts.append(to_prompt(s["evidence"]))
        if s.get("debate"):
            parts.append("Debate so far:\n" + debate_text(s["debate"]))
        if s.get("steps"):
            parts.append("Steps so far:\n" + "\n".join(f"- {x['action']}: {x['instruction']}" for x in s["steps"]))
        return "\n\n".join(parts)

    # ------------------------------------------------------------------ nodes
    def prediction(self, s: State) -> dict:
        t0 = time.time()
        _emit(s, "prediction", f"Calling Prediction Model API for {s['ticker']}", "Fetching 5-day return forecast, uncertainty bands & factor contributions")
        f = get_forecast(s["ticker"], s["as_of"])
        api_info = f.get("api_call") or {}
        _emit(
            s,
            "prediction_done",
            f"Forecast {100 * f['pred_ret_5d']:+.2f}% (Rank #{f['rank']}/{f['n_stocks']}, alpha {1e4 * f['stock_part']:+.1f} bp)",
            f"Endpoint: {api_info.get('endpoint', 'model')} · Ceiling: {f['confidence_ceiling']}",
        )
        return {"forecast": f, "evidence": None, "evidence_calls": [], "debate": [], "steps": [], "errors": [],
                "repairs": 0, "timings": self._timed(s, "prediction", t0)}

    def supervisor(self, s: State) -> dict:
        t0 = time.time()
        allowed = self.allowed(s)
        if len(s["steps"]) >= MAX_DECISIONS:
            allowed = ["finish"] if "finish" in allowed else [self.default_action(s)]
        if allowed == ["finish"]:
            d = {"action": "finish", "instruction": "", "reason": "the only step allowed now", "by": "code"}
        else:
            _emit(s, "supervisor", "Supervisor planning next investigation step", f"Allowed tools: {', '.join(allowed)}")
            prompt = f"{self._status(s)}\n\nAllowed next steps: {', '.join(allowed)}."
            out = ask(self.deep, "deep", SUPERVISOR, Decision, prompt)
            if out is None or out.action not in allowed:
                default_inst = s.get("user_request") or ""
                d = {"action": self.default_action(s), "instruction": default_inst if self.default_action(s) == "filings_news" else "",
                     "by": "code", "reason": "the Supervisor's answer was missing or not allowed; the default step was used"}
            else:
                d = {**out.model_dump(), "by": "supervisor"}
        _emit(s, "supervisor_decision", f"Supervisor -> {d['action']}", d.get("instruction") or d.get("reason") or "")
        return {"decision": d, "steps": s["steps"] + [d], "timings": self._timed(s, "supervisor", t0)}

    def route(self, s: State) -> str:
        return s["decision"]["action"]

    def filings_news_step(self, s: State) -> dict:
        t0 = time.time()
        focus = s["decision"]["instruction"] or s.get("user_request") or None
        _emit(s, "filings_news", f"Querying Hybrid FinRAG, Live News & SEC XBRL for {s['ticker']}", f"Focus: {focus or 'recent filings, XBRL facts & catalysts'}")
        report = self.filings_news.run(s["ticker"], s["as_of"], focus)
        errors = s["errors"] + ([f"filings_news: {report['error']}"] if report.get("error") else [])
        calls = s["evidence_calls"] + [{"focus": report["focus"], "findings": len(report["findings"]),
                                        "checks": report["checks"], "tool_calls": report["tool_calls"]}]
        queries_txt = ", ".join(f"{tc['tool']}('{tc['query']}')" for tc in report.get("tool_calls", []))
        _emit(
            s,
            "filings_news_done",
            f"Retrieved {len(report.get('sources', []))} cited sources & {len(report.get('findings', []))} findings",
            queries_txt or f"Evidence strength: {report.get('evidence_strength')}",
        )
        return {"evidence": merge_evidence(s.get("evidence"), report), "evidence_calls": calls, "errors": errors,
                "timings": self._timed(s, "filings_news", t0)}

    def debate_step(self, s: State) -> dict:
        t0 = time.time()
        rnd = 1 + max((d["round"] for d in s.get("debate") or []), default=0)
        _emit(s, "debate", f"Running Bull vs. Bear Debate (Round {rnd})", s["decision"].get("instruction") or "Explanation agent vs. Risk agent")
        turns = debate_round(s["forecast"], s["evidence"], s["debate"], s["decision"]["instruction"], self.fast)
        risk_turn = turns[-1]
        _emit(
            s,
            "debate_done",
            f"Debate Round {rnd} complete · Risk cap: {risk_turn.get('confidence_cap')}",
            risk_turn.get("cap_reason") or "",
        )
        return {"debate": s["debate"] + turns, "timings": self._timed(s, "debate", t0)}

    def final(self, s: State) -> dict:
        t0 = time.time()
        _emit(s, "final", "Supervisor synthesizing cited explanation & confidence verdict", "Grounding every claim and number against sources")
        risk = [d for d in s["debate"] if d["agent"] == "risk"]
        cap = risk[-1]["confidence_cap"] if risk else "low"
        prompt = (f"{self._status(s)}\n\nConfidence ceiling from the forecast: {s['forecast']['confidence_ceiling']}; "
                  f"Risk agent's cap: {cap}.")
        if s.get("problems"):
            prompt += ("\n\nYour previous answer had these problems; fix them:\n- " + "\n- ".join(s["problems"]))
        out = ask(self.deep, "deep", FINAL, Final, prompt)
        final = out.model_dump() if out else None
        return {"final": final, "repairs": s.get("repairs", 0) + bool(s.get("problems")),
                "timings": self._timed(s, "final", t0)}

    def check(self, s: State) -> dict:
        valid = {x["n"] for x in s["evidence"]["sources"]}
        f = s["final"]
        problems = []
        if f is None:
            problems.append("no answer in the requested structure")
        else:
            texts = [f["explanation"], f["confidence_reason"], *f["key_drivers"], *f["key_risks"]]
            bad = sorted(set().union(*(cited(x) for x in texts)) - valid)
            if bad:
                problems.append(f"citations {bad} do not exist; cite only {sorted(valid)}")
        if problems and s.get("repairs", 0) == 0:
            _emit(s, "check_repair", "Citation check requested 1 repair pass", "; ".join(problems))
            return {"problems": problems}
        return {"problems": [], "result": self._result(s, problems)}

    def after_check(self, s: State) -> str:
        return "final" if s.get("problems") else "save_record"

    def _result(self, s: State, problems: list[str]) -> dict:
        from portfolio.risk import evaluate_stock_risk

        valid = {x["n"] for x in s["evidence"]["sources"]}
        f = s["final"] or {"explanation": "The Supervisor could not write the final explanation; see the forecast, "
                                          "the evidence and the debate.", "confidence": "low",
                           "confidence_reason": "no final assessment", "key_drivers": [], "key_risks": [],
                           "evidence_view": "insufficient"}
        risk = [d for d in s["debate"] if d["agent"] == "risk"]
        cap = risk[-1]["confidence_cap"] if risk else "low"
        ceiling = s["forecast"]["confidence_ceiling"]
        confidence = lowest(ceiling, cap, f["confidence"])
        fx = {k: (strip_citations(v, valid) if isinstance(v, str) else [strip_citations(x, valid) for x in v])
              for k, v in f.items() if k in ["explanation", "confidence_reason", "key_drivers", "key_risks"]}

        # Deterministic Quantitative Risk Firewall & Position Sizer coupled with verified Agent Confidence
        _emit(s, "risk_sizing", "Running Quantitative Risk Firewall & Kelly Position Sizer",
              f"Verified confidence: {confidence} · Profile: {s.get('risk_profile', 'moderate')}")
        px = _load_prices_for_risk(s["ticker"])
        risk_sizing = evaluate_stock_risk(
            s["ticker"],
            s["forecast"],
            px,
            overview=(s["evidence"] or {}).get("overview"),
            confidence=confidence,
            evidence_view=f["evidence_view"],
            capital=float(s.get("capital") or 100_000.0),
            risk_profile=str(s.get("risk_profile") or "moderate"),
        )

        tool_summary = [
            {"tool": "call_prediction_api", "detail": (s["forecast"].get("api_call") or {}).get("endpoint", "forecast")},
            *[
                {"tool": tc["tool"], "detail": tc["query"]}
                for call in s["evidence_calls"]
                for tc in call.get("tool_calls", [])
            ],
            {"tool": "evaluate_risk_and_sizing", "detail": f"{risk_sizing['sizing']['action']} ({100 * risk_sizing['sizing']['target_weight']:+.2f}%)"},
        ]

        return {
            "ticker": s["ticker"], "company": s["company"], "as_of": s["as_of"],
            "user_request": s.get("user_request") or "",
            "explanation": fx["explanation"], "confidence": confidence, "confidence_reason": fx["confidence_reason"],
            "confidence_rule": {"ceiling": ceiling, "risk_cap": cap, "supervisor": f["confidence"]},
            "key_drivers": fx["key_drivers"], "key_risks": fx["key_risks"], "evidence_view": f["evidence_view"],
            "risk_sizing": risk_sizing,
            "external_context": (s.get("evidence") or {}).get("external_context"),
            "tool_summary": tool_summary,
            "forecast": s["forecast"], "evidence": s["evidence"], "debate": s["debate"], "steps": s["steps"],
            "checks": {"citations_valid": not problems, "repaired": s.get("repairs", 0) > 0,
                       "evidence_point_in_time": all(c["checks"]["point_in_time"] for c in s["evidence_calls"]),
                       "evidence_calls": len(s["evidence_calls"]),
                       "debate_rounds": max((d["round"] for d in s["debate"]), default=0),
                       "decisions": len(s["steps"])},
            "errors": s["errors"], "disclaimer": DISCLAIMER}

    def save_record(self, s: State) -> dict:
        t0 = time.time()
        _emit(s, "actions", "Executing Action Tools: saving DB record, paper order & Markdown research memo", "")
        result = dict(s["result"])
        memo_md = build_investment_memo(result)
        result["timings"] = self._timed(s, "save_record", t0)
        rec = save_record(result, memo_md=memo_md)
        result["record"] = rec
        result["memo"] = {"analysis_id": rec.get("analysis_id"), "markdown": memo_md}
        result["tool_summary"] = result.get("tool_summary", []) + [
            {"tool": "save_record_and_paper_order", "detail": rec.get("where", "store")},
            {"tool": "generate_investment_memo", "detail": f"memo:{rec.get('analysis_id', '')[:8]}"},
        ]
        _emit(s, "done", f"Analysis & actions completed ({rec.get('analysis_id', '')[:8]})",
              f"Action: {result['risk_sizing']['sizing']['action']} · Weight: {100 * result['risk_sizing']['sizing']['target_weight']:+.2f}%")
        return {"result": result}

    def _build(self):
        from langgraph.graph import END, START, StateGraph
        g = StateGraph(State)
        g.add_node("prediction", self.prediction)
        g.add_node("supervisor", self.supervisor)
        g.add_node("filings_news", self.filings_news_step)
        g.add_node("debate", self.debate_step)
        g.add_node("final", self.final)
        g.add_node("check", self.check)
        g.add_node("save_record", self.save_record)
        g.add_edge(START, "prediction")
        g.add_edge("prediction", "supervisor")
        g.add_conditional_edges("supervisor", self.route, {"filings_news": "filings_news", "debate": "debate",
                                                           "finish": "final"})
        g.add_edge("filings_news", "supervisor")
        g.add_edge("debate", "supervisor")
        g.add_edge("final", "check")
        g.add_conditional_edges("check", self.after_check, ["final", "save_record"])
        g.add_edge("save_record", END)
        return g.compile()

    def run(
        self,
        ticker: str,
        as_of=None,
        user_request: str | None = None,
        capital: float = 100_000.0,
        risk_profile: str = "moderate",
        on_event: Callable[[dict], None] | None = None,
    ) -> dict:
        from rag.news import universe
        ticker = ticker.upper()
        names = dict(zip(universe().ticker, universe().name))
        if ticker not in names:
            raise ValueError(f"{ticker} is not one of the stocks covered by the model")
        t0 = time.time()
        state: State = {
            "ticker": ticker,
            "company": names[ticker],
            "as_of": as_of_timestamp(as_of).isoformat(),
            "user_request": (user_request or "").strip(),
            "capital": float(capital or 100_000.0),
            "risk_profile": risk_profile if risk_profile in ("conservative", "moderate", "aggressive") else "moderate",
            "t0": t0,
            "on_event": on_event,
            "timings": {},
        }
        from langchain_core.callbacks import get_usage_metadata_callback
        with get_usage_metadata_callback() as usage:
            result = self.graph.invoke(state, {"recursion_limit": 40})["result"]
        result["usage"] = {model: dict(u) for model, u in usage.usage_metadata.items()}       # tokens per model
        result["timings"]["total"] = round(time.time() - t0, 1)
        return result


def save_record(result: dict, memo_md: str = "") -> dict:
    """Action tool: persist the analysis, user request, memo, and simulated paper order to MongoDB / FileStore."""
    record_id = uuid.uuid4().hex
    now_iso = datetime.now(timezone.utc).replace(tzinfo=None).isoformat()
    sz = (result.get("risk_sizing") or {}).get("sizing") or {}
    doc = {
        "analysis_id": record_id,
        "created_at": now_iso,
        "user_request": result.get("user_request") or "",
        "model_id": result["forecast"]["model"]["id"],
        "forecast_date": result["forecast"]["date"],
        "pred_ret_5d": result["forecast"]["pred_ret_5d"],
        "stock_alpha_5d": result["forecast"].get("stock_part"),
        **{k: result[k] for k in ["ticker", "as_of", "explanation", "confidence", "confidence_rule", "key_drivers",
                                  "key_risks", "evidence_view", "checks", "risk_sizing", "tool_summary"]},
        "evidence": {k: result["evidence"][k] for k in ["summary", "findings", "sources", "news_tone",
                                                        "evidence_strength"]},
        "debate": result["debate"],
        "steps": result["steps"],
        "memo_markdown": memo_md,
    }
    order_doc = {
        "order_id": record_id[:12],
        "analysis_id": record_id,
        "created_at": now_iso,
        "ticker": result["ticker"],
        "forecast_date": result["forecast"]["date"],
        "action": sz.get("action", "FLAT / NEUTRAL"),
        "target_weight": sz.get("target_weight", 0.0),
        "target_shares": sz.get("target_shares", 0),
        "dollar_allocation": sz.get("dollar_allocation", 0.0),
        "entry_ref_price": result["forecast"].get("close"),
        "stop_loss_price": sz.get("stop_loss_price"),
        "target_price_5d": sz.get("target_price_5d"),
        "confidence": result["confidence"],
        "user_request": result.get("user_request") or "",
    }
    req_doc = {
        "request_id": record_id,
        "created_at": now_iso,
        "endpoint": "/api/analyze",
        "ticker": result["ticker"],
        "user_request": result.get("user_request") or f"Analyze {result['ticker']}",
        "pred_ret_5d": result["forecast"]["pred_ret_5d"],
        "confidence": result["confidence"],
        "recommended_action": sz.get("action"),
        "response_summary": result["explanation"][:500],
    }
    try:
        store = open_live_store()
        if hasattr(store, "db"):  # MongoStore
            store.db["analyses"].insert_one(json.loads(json.dumps(doc, default=str)))
            store.db["user_requests"].insert_one(json.loads(json.dumps(req_doc, default=str)))
            store.db["paper_orders"].insert_one(json.loads(json.dumps(order_doc, default=str)))
            where = "mongodb collections analyses, user_requests, paper_orders"
        else:  # FileStore (Parquet folder)
            path = store.folder / "analyses.jsonl"
            with open(path, "a", encoding="utf-8") as fh:
                fh.write(json.dumps(doc, default=str) + "\n")
            with open(store.folder / "user_requests.jsonl", "a", encoding="utf-8") as fh:
                fh.write(json.dumps(req_doc, default=str) + "\n")
            with open(store.folder / "paper_orders.jsonl", "a", encoding="utf-8") as fh:
                fh.write(json.dumps(order_doc, default=str) + "\n")
            memo_dir = store.folder / "memos"
            memo_dir.mkdir(parents=True, exist_ok=True)
            (memo_dir / f"{record_id}.md").write_text(memo_md, encoding="utf-8")
            where = str(path)
        return {"saved": True, "analysis_id": record_id, "order_id": order_doc["order_id"], "where": where}
    except Exception as e:
        return {"saved": False, "analysis_id": record_id, "error": f"{type(e).__name__}: {e}"}


_DEFAULT = None


def analyze(
    ticker: str,
    as_of=None,
    user_request: str | None = None,
    capital: float = 100_000.0,
    risk_profile: str = "moderate",
    on_event: Callable[[dict], None] | None = None,
) -> dict:
    """Module-level entry point that reuses one Supervisor (and its loaded models) per process."""
    global _DEFAULT
    if _DEFAULT is None:
        _DEFAULT = Supervisor()
    return _DEFAULT.run(
        ticker,
        as_of=as_of,
        user_request=user_request,
        capital=capital,
        risk_profile=risk_profile,
        on_event=on_event,
    )


def main():
    """python -m agents.supervisor TICKER [AS_OF] [USER_REQUEST]"""
    import sys
    tk = sys.argv[1] if len(sys.argv) > 1 else "NVDA"
    ao = sys.argv[2] if len(sys.argv) > 2 and sys.argv[2] != "-" else None
    req = sys.argv[3] if len(sys.argv) > 3 else None
    result = analyze(tk, as_of=ao, user_request=req)
    print(json.dumps({k: result[k] for k in ["explanation", "confidence", "confidence_reason", "confidence_rule",
                                             "key_drivers", "key_risks", "evidence_view", "risk_sizing", "steps",
                                             "checks", "timings", "record", "errors"]}, indent=1, default=str))


if __name__ == "__main__":
    main()
