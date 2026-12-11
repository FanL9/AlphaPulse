"""Filings & News agent: collects cited evidence from SEC filings and company news for one stock and date.

    run_filings_news(ticker, as_of=None, focus=None) -> report (dict)
    filings_news_node(state) -> {"filings_news": report}          # node for the Supervisor's LangGraph

LangGraph sub-graph (fast LLM tier from .env, at most MAX_TOOL_CALLS searches):

    overview (code) -> research (LLM) <-> tools (code: RAG search) -> write (LLM, structured) -> check (code)
                                                                          ^                          |
                                                                          +------ one repair --------+

* overview: point-in-time facts computed by code (agents/filing_facts.py): latest 10-K / 10-Q, 8-K events of the
  last 30 days, earnings timing, Loughran-McDonald tone change and news counts.
* research: the LLM chooses search queries for two tools, search_news and search_filings. The ticker and as_of
  are fixed by code, so the LLM cannot look at another company or at later documents. Calls beyond the budget
  are not run.
* write: the LLM writes a structured report from the numbered passages only. Each finding has a stance (could
  support or weigh on the stock over the next 5 trading days) and an importance. The agent does not see the
  model's forecast, so the evidence is collected before anyone argues for or against it.
* check: every citation must refer to a retrieved passage and every passage must be available on as_of. One
  repair round; findings that still cite missing passages are dropped.

The Explanation (for) and Risk (against) agents use the findings with positive and negative stances; the
Supervisor can pass a focus such as "guidance and demand" in state["tasks"]["filings_news"].
"""
from __future__ import annotations

import json
import re
import sys
from typing import Annotated, Literal, TypedDict

import pandas as pd
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from pydantic import BaseModel, Field

from agents.filing_facts import filing_overview, overview_text
from agents.relations import build_external_context, external_context_text
from rag.answer import DISCLAIMER
from rag.retrieve import Retriever, as_of_timestamp

MAX_TOOL_CALLS = 3
K_PER_SEARCH = 4
MAX_FINDINGS = 6
DEFAULT_FOCUS = "recent events, results, guidance and risks that could move the stock over the next 5 trading days"


# ----------------------------------------------------------------------------- tools and report schema

class search_news(BaseModel):
    """Search the company's news of the last 30 days (headline and summary of each item)."""
    query: str = Field(description="specific search terms, e.g. 'quarterly results guidance' or 'FAA production'")


class search_filings(BaseModel):
    """Search the company's SEC filings available on the date (10-K risk factors and MD&A, 10-Q MD&A)."""
    query: str = Field(description="specific search terms, e.g. 'liquidity debt maturities' or 'export controls'")


class lookup_xbrl_financials(BaseModel):
    """Fetch exact point-in-time SEC XBRL financial statement figures, margins, cash flows, debt, and valuation ratios."""
    metric_focus: str = Field(default="summary", description="what financial figures to verify, e.g. 'revenue margins free cash flow debt'")


TOOLS = {"search_news": "news", "search_filings": "filing", "lookup_xbrl_financials": "xbrl"}


class Finding(BaseModel):
    claim: str = Field(description="one or two sentences with citations such as [2] or [2][5]")
    citations: list[int] = Field(description="numbers of the passages the claim relies on")
    stance: Literal["positive", "negative", "neutral"] = Field(
        description="positive: could support the share price over the next 5 trading days; negative: could "
                    "weigh on it; neutral: background without a clear direction")
    importance: Literal["high", "medium", "low"]


class Report(BaseModel):
    summary: str = Field(description="2-3 sentences with citations")
    findings: list[Finding] = Field(description=f"at most {MAX_FINDINGS}, most important first")
    news_tone: Literal["positive", "negative", "mixed", "neutral", "no_news"]
    evidence_strength: Literal["strong", "moderate", "weak", "none"] = Field(
        description="how much recent, specific information the passages give")
    gaps: list[str] = Field(description="what the focus asks for that the passages do not cover")


# ----------------------------------------------------------------------------- prompts

RESEARCH_SYSTEM = f"""You are the Filings & News analyst in a multi-agent system that explains a model's forecast
of a US large-cap stock's return over the next 5 trading days. Another agent makes the forecast. Your job is only
to collect evidence from the company's SEC filings and recent news that could matter for the stock in that window.

Tools (the company and the date are fixed; you only write the query):
- search_news: news of the last 30 days, newest weighted most (headline and summary only; live news refreshed on demand).
- search_filings: 10-K risk factors and MD&A, 10-Q MD&A available on the date (the newest version is preferred).
- lookup_xbrl_financials: official point-in-time SEC XBRL revenue, margins, net income, operating/free cash flow, debt, buybacks, and valuation ratios (use whenever financial performance, margins, balance sheet, or valuation matters).
You may run at most {MAX_TOOL_CALLS} searches in total, one at a time. Write specific queries ("quarterly results
guidance outlook", "FAA 737 production rate", "export restrictions China"), not just the company name. A good
plan: first the latest news, then the filings or lookup_xbrl_financials on the issues the news or the overview raises (guidance, demand,
margins, liquidity, litigation, regulation). If the overview shows no news items, do not search the news.
When you have enough, stop by replying "done" without a tool call."""

WRITE_SYSTEM = f"""Write the evidence report using ONLY the numbered passages. The overview facts are context
from the SEC filing index; do not repeat them as findings.
Rules:
1. Each finding is one or two sentences and cites the passages it relies on, e.g. [2] or [2][5]; list the same
   numbers in `citations`. Cite only numbers from the passage list. No outside knowledge; keep figures and dates
   exactly as written; say when something happened (news date or filing date). Give the period of a figure
   (quarter, year to date, fiscal year) only as the passage states it; if the passage does not say, do not add one.
2. stance is the direction the passage suggests for the share price over the next 5 trading days: positive,
   negative, or neutral (background). Do not predict the return, do not judge whether something is already
   priced in or what the valuation is, and do not give investment advice.
3. importance: high only for new, specific information (news of the last week, a report filed recently, a
   guidance change, a major event); standing risk-factor language repeated every year is low.
4. At most {MAX_FINDINGS} findings, most important first. Include both positive and negative findings when the
   passages contain both; skip passages that are irrelevant.
5. news_tone summarises the news passages only ("no_news" if there are none). evidence_strength: "none" if no
   passage is relevant, "weak" if only general or old information was found.
6. gaps: parts of the focus that the passages do not cover.
7. summary: 2-3 sentences with citations.
8. Clearly distinguish company-specific evidence (labeled [Company]) from external macro/sector policy or
   supply-chain/partner/competitor evidence (labeled [External: ...]) whenever citing external passages."""


def _scope_label(p: dict) -> str:
    scope = p.get("evidence_scope") or "company"
    if scope == "macro":
        return "External: MACRO"
    if scope == "sector":
        return "External: SECTOR"
    if scope == "supply_chain":
        rel = p.get("relation") or "peer"
        return f"External: Supply-Chain/{rel}"
    return "Company"


def format_passage(p: dict) -> str:
    body = p["content"].split("\n", 1)[-1]
    if p["doc_type"] == "news":
        where = f"news {p['date']} ({p.get('source') or 'news'})"
    elif p["doc_type"] == "xbrl":
        where = f"SEC XBRL CompanyFacts filed {p['date']} ({p.get('section') or 'XBRL'})"
    else:
        where = f"{p['form']} filed {p['date']}, {p['section']}" + (f" - {p['heading']}" if p.get("heading") else "")
    return f"[{p['n']}] [{_scope_label(p)}] {p['ticker']} {where}\n{body}"


def cited(text: str) -> set[int]:
    return {int(n) for group in re.findall(r"\[(\d+(?:\s*[,;]\s*\d+)*)\]", text) for n in re.split(r"[,;]", group)}


def _llm():
    from research.factor_agent.llm import get_llm
    llm = get_llm("fast")
    try:
        return llm.model_copy(update={"temperature": 0.1})
    except Exception:
        return llm


def _structured(llm, schema):
    from research.factor_agent.llm import structured_method
    return llm.with_structured_output(schema, method=structured_method("fast"))


# ----------------------------------------------------------------------------- graph

class State(TypedDict, total=False):
    ticker: str
    company: str
    as_of: str
    focus: str
    overview: dict
    external_context: dict
    messages: Annotated[list, add_messages]
    passages: list[dict]          # numbered evidence, in the order it was found
    tool_calls: list[dict]
    draft: dict
    problems: list[str]
    repairs: int
    report: dict


class FilingsNewsAgent:
    def __init__(self, retriever: Retriever | None = None, llm=None):
        self.retriever = retriever or Retriever()
        self.llm = llm or _llm()
        self.graph = self._build()

    # --- nodes
    def overview(self, s: State) -> dict:
        t = as_of_timestamp(s["as_of"])
        now_utc = pd.Timestamp.now("UTC").tz_localize(None)
        is_live = (now_utc - t).total_seconds() < 36 * 3600
        try:
            from rag.live_news import get_live_catalysts
            cat = get_live_catalysts(s["ticker"], s["as_of"], refresh=is_live, limit=5)
        except Exception:
            cat = None
        o = filing_overview(s["ticker"], s["as_of"], self.retriever.store)
        if cat:
            o["live_catalysts"] = {
                "alert_level": cat.get("alert_level"),
                "sentiment_7d": cat.get("sentiment_7d"),
                "sentiment_impulse": cat.get("sentiment_impulse"),
                "buzz_ratio": cat.get("buzz_ratio"),
                "dominant_catalysts": cat.get("dominant_catalysts"),
                "refreshed_added": (cat.get("refresh") or {}).get("added", 0),
            }
        try:
            live_px = None
            try:
                from agents.prediction import open_live_store
                live_px = open_live_store().read("prices")
            except Exception:
                live_px = None
            ext = build_external_context(s["ticker"], s["as_of"], live_prices=live_px, refresh_context=is_live)
        except Exception:
            ext = {"ticker": s["ticker"], "as_of": s["as_of"], "macro_news": [], "sector_news": [],
                   "related_companies": [], "external_passages": []}
        cat_line = ""
        if cat and cat.get("dominant_catalysts"):
            cat_line = (f"\nLive news catalyst pulse: alert={cat['alert_level']}, 7d tone={cat['sentiment_7d']:+.2f} "
                        f"(impulse {cat['sentiment_impulse']:+.2f}), themes={', '.join(cat['dominant_catalysts'])}.")
        ext_block = external_context_text(ext)
        task = (f"Company: {s['company']} ({s['ticker']}). Date: {pd.Timestamp(s['as_of']):%Y-%m-%d} "
                f"(only information available by then exists for you).\nFocus: {s['focus']}{cat_line}\n\n"
                f"Overview from the SEC filing index:\n{overview_text(o)}"
                + (f"\n\n{ext_block}" if ext_block else ""))
        return {"overview": o, "external_context": ext, "messages": [SystemMessage(RESEARCH_SYSTEM), HumanMessage(task)],
                "passages": [], "tool_calls": [], "repairs": 0}

    def research(self, s: State) -> dict:
        llm = self.llm.bind_tools([search_news, search_filings, lookup_xbrl_financials])
        return {"messages": [llm.invoke(s["messages"])]}

    def tools(self, s: State) -> dict:
        passages, log = list(s["passages"]), list(s["tool_calls"])
        by_chunk = {p["chunk_id"]: p["n"] for p in passages}
        replies = []
        for call in s["messages"][-1].tool_calls:
            name = call["name"]
            if name not in TOOLS:
                replies.append(ToolMessage(f"Unknown tool: {name}", tool_call_id=call["id"]))
                continue
            if len(log) >= MAX_TOOL_CALLS:
                replies.append(ToolMessage("Search budget used up; this search was not run.", tool_call_id=call["id"]))
                continue
            channel = TOOLS[name]
            if channel == "xbrl":
                from rag.xbrl_facts import lookup_xbrl_facts, xbrl_summary_text
                query = str(call["args"].get("metric_focus", "summary")).strip() or "summary"
                xf = lookup_xbrl_facts(s["ticker"], s["as_of"])
                if xf.get("available"):
                    cid = f"xbrl_{s['ticker']}_{xf['latest_period_end']}"
                    found = [{
                        "chunk_id": cid,
                        "doc_type": "xbrl",
                        "ticker": s["ticker"],
                        "form": "SEC XBRL",
                        "date": xf["latest_filed"],
                        "available_from": xf["latest_filed"],
                        "section": f"CompanyFacts ({xf['latest_period_end']})",
                        "heading": "Point-in-Time XBRL Financials",
                        "url": f"https://www.sec.gov/edgar/searchedgar/companysearch",
                        "source": "SEC EDGAR XBRL",
                        "score": 1.0,
                        "content": f"[{s['ticker']} | SEC XBRL | filed {xf['latest_filed']}]\n{xbrl_summary_text(xf)}",
                    }]
                else:
                    found = []
            else:
                query = str(call["args"].get("query", "")).strip()
                if not query:
                    replies.append(ToolMessage("Empty query.", tool_call_id=call["id"]))
                    continue
                found = self.retriever.retrieve(query, s["ticker"], s["as_of"],
                                                K_PER_SEARCH if channel == "filing" else 0,
                                                K_PER_SEARCH if channel == "news" else 0,
                                                include_context=(channel == "news"))
            numbers, blocks = [], []
            for p in found:
                if p["chunk_id"] in by_chunk:
                    numbers.append(by_chunk[p["chunk_id"]])
                    blocks.append(f"[{by_chunk[p['chunk_id']]}] (already shown above)")
                    continue
                p = {**p, "evidence_scope": p.get("evidence_scope", "company"), "n": len(passages) + 1}
                passages.append(p)
                by_chunk[p["chunk_id"]] = p["n"]
                numbers.append(p["n"])
                blocks.append(format_passage(p))
            log.append({"tool": name, "query": query, "passages": numbers})
            replies.append(ToolMessage("\n\n".join(blocks) or "No passages found.", tool_call_id=call["id"]))
        return {"messages": replies, "passages": passages, "tool_calls": log}

    def write(self, s: State) -> dict:
        passages = list(s["passages"])
        by_chunk = {p["chunk_id"]: p["n"] for p in passages}
        ext = s.get("external_context") or {}
        t = as_of_timestamp(s["as_of"])
        # Append PIT external macro/sector/supply-chain passages after company passages so company evidence leads
        for ep in ext.get("external_passages") or []:
            if ep["chunk_id"] in by_chunk:
                continue
            if pd.Timestamp(ep["available_from"]) > t:
                continue
            ep_numbered = {**ep, "n": len(passages) + 1}
            passages.append(ep_numbered)
            by_chunk[ep["chunk_id"]] = ep_numbered["n"]

        evidence = "\n\n".join(format_passage(p) for p in passages) or "(no passages were found)"
        ext_block = external_context_text(ext, citation_map=by_chunk)
        user = (f"Company: {s['company']} ({s['ticker']}). Date: {pd.Timestamp(s['as_of']):%Y-%m-%d}.\n"
                f"Focus: {s['focus']}\n\nOverview from the SEC filing index:\n{overview_text(s['overview'])}"
                + (f"\n\n{ext_block}" if ext_block else "")
                + f"\n\nPassages:\n{evidence}")
        messages = [SystemMessage(WRITE_SYSTEM), HumanMessage(user)]
        if s.get("problems"):
            messages += [AIMessage(json.dumps(s["draft"])), HumanMessage(
                "Fix these problems and write the report again:\n- " + "\n- ".join(s["problems"]))]
        draft = _structured(self.llm, Report).invoke(messages)
        return {"passages": passages, "draft": draft.model_dump(), "repairs": s.get("repairs", 0) + bool(s.get("problems"))}

    def check(self, s: State) -> dict:
        t = as_of_timestamp(s["as_of"])
        by_n = {p["n"]: p for p in s["passages"]}
        late = [p["n"] for p in s["passages"] if pd.Timestamp(p["available_from"]) > t]
        d = s["draft"]
        problems = []
        for i, f in enumerate(d["findings"], 1):
            refs = set(f["citations"]) | cited(f["claim"])
            if not refs:
                problems.append(f"finding {i} cites no passage")
            elif refs - by_n.keys():
                problems.append(f"finding {i} cites passages that do not exist: {sorted(refs - by_n.keys())}")
        if cited(d["summary"]) - by_n.keys():
            problems.append(f"the summary cites passages that do not exist: {sorted(cited(d['summary']) - by_n.keys())}")
        if len(d["findings"]) > MAX_FINDINGS:
            problems.append(f"give at most {MAX_FINDINGS} findings")
        if problems and s.get("repairs", 0) == 0:
            return {"problems": problems}
        return {"problems": [], "report": self._finish(s, problems, late)}

    def _finish(self, s: State, problems: list[str], late: list[int]) -> dict:
        by_n = {p["n"]: p for p in s["passages"]}
        findings = []
        for f in s["draft"]["findings"][:MAX_FINDINGS]:
            refs = sorted(set(f["citations"]) | cited(f["claim"]))
            if not refs or set(refs) - by_n.keys():
                continue                                       # still invalid after the repair: dropped
            kinds = sorted({by_n[n]["doc_type"] for n in refs})
            findings.append({**f, "citations": refs, "source": "+".join(kinds)})
        used = sorted({n for f in findings for n in f["citations"]} | (cited(s["draft"]["summary"]) & by_n.keys()))
        sources = [{**{k: by_n[n].get(k) for k in ["n", "doc_type", "ticker", "evidence_scope", "relation",
                                                   "form", "date", "section", "heading", "url", "chunk_id"]},
                    "evidence_scope": by_n[n].get("evidence_scope", "company"),
                    "text": by_n[n]["content"].split("\n", 1)[-1]} for n in used]
        return {"agent": "filings_news", "ticker": s["ticker"], "as_of": s["as_of"], "focus": s["focus"],
                **{k: s["draft"][k] for k in ["summary", "news_tone", "evidence_strength", "gaps"]},
                "findings": findings, "overview": s["overview"], "external_context": s.get("external_context"),
                "sources": sources, "tool_calls": s["tool_calls"],
                "checks": {"citations_valid": not problems, "point_in_time": not late,
                           "tool_calls_used": len(s["tool_calls"]), "repaired": s.get("repairs", 0) > 0,
                           "dropped_findings": len(s["draft"]["findings"]) - len(findings)},
                "disclaimer": DISCLAIMER}

    # --- edges
    @staticmethod
    def after_research(s: State) -> str:
        last = s["messages"][-1]
        return "tools" if getattr(last, "tool_calls", None) and len(s["tool_calls"]) < MAX_TOOL_CALLS else "write"

    @staticmethod
    def after_tools(s: State) -> str:
        return "write" if len(s["tool_calls"]) >= MAX_TOOL_CALLS else "research"

    @staticmethod
    def after_check(s: State) -> str:
        return "write" if s.get("problems") else END

    def _build(self):
        g = StateGraph(State)
        for name in ["overview", "research", "tools", "write", "check"]:
            g.add_node(name, getattr(self, name))
        g.add_edge(START, "overview")
        g.add_edge("overview", "research")
        g.add_conditional_edges("research", self.after_research, ["tools", "write"])
        g.add_conditional_edges("tools", self.after_tools, ["research", "write"])
        g.add_edge("write", "check")
        g.add_conditional_edges("check", self.after_check, ["write", END])
        return g.compile()

    def run(self, ticker: str, as_of=None, focus: str | None = None) -> dict:
        from rag.news import universe
        ticker = ticker.upper()
        names = dict(zip(universe().ticker, universe().name))
        t = as_of_timestamp(as_of)
        state = {"ticker": ticker, "company": names.get(ticker, ticker), "as_of": t.isoformat(),
                 "focus": focus or DEFAULT_FOCUS}
        try:
            return self.graph.invoke(state, {"recursion_limit": 20})["report"]
        except Exception as e:                                 # the Supervisor goes on without this agent
            overview = filing_overview(ticker, t, self.retriever.store)
            return {"agent": "filings_news", "ticker": ticker, "as_of": t.isoformat(), "focus": state["focus"],
                    "summary": "The Filings & News agent failed; only the filing-index overview is available.",
                    "findings": [], "news_tone": "no_news", "evidence_strength": "none", "gaps": [],
                    "overview": overview, "sources": [], "tool_calls": [], "error": f"{type(e).__name__}: {e}",
                    "checks": {"citations_valid": True, "point_in_time": True, "tool_calls_used": 0,
                               "repaired": False, "dropped_findings": 0},
                    "disclaimer": DISCLAIMER}


def to_prompt(report: dict) -> str:
    """Compact text of a report for the other agents' prompts (Explanation, Risk, Supervisor)."""
    by_n = {s["n"]: s for s in report["sources"]}
    by_chunk = {s["chunk_id"]: s["n"] for s in report["sources"] if s.get("chunk_id")}

    def ref(n):
        s = by_n.get(n, {})
        if not s:
            return str(n)
        scope = _scope_label(s)
        return f"{scope}: {s.get('ticker')} {s.get('form')} {s.get('date')}"
    lines = [f"Filings & News evidence for {report['ticker']} as of {report['as_of'][:10]} "
             f"(evidence {report['evidence_strength']}, news tone {report['news_tone']}):", report["summary"]]
    for f in report["findings"]:
        lines.append(f"- [{f['stance']}, {f['importance']}] {f['claim']} (sources: "
                     f"{'; '.join(f'[{n}] {ref(n)}' for n in f['citations'])})")
    if report.get("gaps"):
        lines.append("Not covered: " + "; ".join(report["gaps"]))
    ext_txt = external_context_text(report.get("external_context"), citation_map=by_chunk)
    if ext_txt:
        lines.append("\n" + ext_txt)
    lines.append("Filing index:\n" + overview_text(report["overview"]))
    return "\n".join(lines)


_DEFAULT = None


def run_filings_news(ticker: str, as_of=None, focus: str | None = None) -> dict:
    global _DEFAULT
    if _DEFAULT is None:
        _DEFAULT = FilingsNewsAgent()
    return _DEFAULT.run(ticker, as_of, focus)


def filings_news_node(state: dict) -> dict:
    """Node for the Supervisor's graph: reads ticker, as_of and an optional focus in state["tasks"]."""
    focus = (state.get("tasks") or {}).get("filings_news")
    return {"filings_news": run_filings_news(state["ticker"], state.get("as_of"), focus)}


def main():
    """python -m agents.filings_news TICKER [AS_OF] [FOCUS]"""
    ticker = sys.argv[1] if len(sys.argv) > 1 else "AAPL"
    as_of = sys.argv[2] if len(sys.argv) > 2 else None
    focus = sys.argv[3] if len(sys.argv) > 3 else None
    report = run_filings_news(ticker, as_of, focus)
    print(to_prompt(report))
    print(json.dumps({k: report[k] for k in ["checks", "tool_calls"]}, indent=2))


if __name__ == "__main__":
    main()
