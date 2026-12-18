"""Evaluation of the online agents on fixed cases.

    python -m agents.evaluate filings_news     # Filings & News agent             -> data/processed/agents/eval/
    python -m agents.evaluate supervisor       # whole analysis (agents.analyze)  -> data/processed/agents/eval/

Filings & News agent: for every case (stock, date, optional focus) the agent runs once and the code checks are
recorded (citations refer to retrieved passages, no passage after as_of, searches used). Every finding is then
judged on its own against only the passages it cites, by two judges: the fast LLM tier at temperature 0 and the
deep tier (a different model): supported (yes / partly / no) and whether its stance is a reasonable reading.
Seven cases are dated after the news back-fill started (news and filings), three are earlier (filings only, no
news in the snapshot); the first five were also used while writing the prompts.

Supervisor: the whole analysis runs on forecasts of 2026-11-18 (after the final model's training data ends) for
the two highest, two lowest and two middle forecasts of that day plus four fixed stocks, and on 2026-11-13 for two
stocks with an earnings release inside the forecast window. The live store is rebuilt in a temporary folder from
the frozen research snapshot, so the run needs no network access and writes nothing else. Recorded: the code checks
(citations, point in time, step limits), every number of the final explanation found in its sources, no advice
wording, the confidence levels, and each sentence of the final explanation judged against the forecast data and
the passages it cites.

Judging one claim at a time is used because a whole-report judgement was not stable: the reasoning model
returned all-true and all-false verdicts for the same input on repeated calls. The judges are told to treat the
sources as true even when they are dated after the model's training data.
"""
import json
import re
import sys
import tempfile
import time

import pandas as pd

from rag.config import PROCESSED, RAW

OUT = PROCESSED / "agents" / "eval"
CASES = [("BA", "2026-11-20", None), ("NVDA", "2026-11-20", None), ("WMT", "2026-11-20", None),
         ("AAPL", "2025-06-30", None), ("JPM", "2026-11-20", "credit quality and net interest income"),
         ("ECL", "2026-11-20", None), ("XOM", "2026-11-20", "oil price, production and capital spending"),
         ("TSLA", "2026-11-20", None), ("BA", "2025-12-15", None), ("KO", "2024-06-30", None)]
SUPERVISOR_DAY = "2026-11-18"
SUPERVISOR_FIXED = ["NVDA", "BA", "JPM", "WMT"]
EVENT_CASES = [("NVDA", "2026-11-13"), ("WMT", "2026-11-13")]      # earnings on 2026-11-17 / 2026-11-19
STORE_DAYS = 550

JUDGE = """You check one claim against the source passages it cites. Treat the passages as true, even if they are
dated after your training data or differ from what you know; judge only whether the passages support the claim.
"supported": "yes" if every fact in the claim (numbers, dates, names, direction) is stated in or directly implied
by the passages, "partly" if the main fact is supported but a detail is not, "no" otherwise.
"stance_ok": true if the stated stance (positive / negative / neutral for the share price over the next 5
trading days) is a reasonable reading of the passages.
Reply with JSON only: {"supported": "yes", "unsupported_detail": "", "stance_ok": true}"""

JUDGE_SENTENCE = """You check one sentence of an explanation against its sources: the model forecast data, the filing
index facts and the passages the sentence cites. Treat the sources as true, even if they are dated after your
training data or differ from what you know.
"supported": "yes" if every number, date, name and direction in the sentence is stated in or directly implied by the
sources (a statement about risk or uncertainty counts if the sources show its basis, e.g. a wide band, an event
date or the test figures), "partly" if the main point is supported but a detail is not, "no" otherwise.
Reply with JSON only: {"supported": "yes", "unsupported_detail": ""}"""

ADVICE = re.compile(r"\b(buy|sell|hold|accumulate|overweight|underweight)\s+(the\s+)?(stock|shares|position)\b|"
                    r"(?<!its )(?<!their )\bprice target\b|\bwe recommend\b|\byou should\b|\binvestors should\b", re.I)
# ("its / their price target" is an analyst action reported from a cited news item, not the app's own target)
NUMBER = re.compile(r"\d+(?:[.,]\d+)*")


def ask(llm, system: str, user: str) -> dict:
    from langchain_core.messages import HumanMessage, SystemMessage
    for _ in range(2):
        m = re.search(r"\{.*\}", llm.invoke([SystemMessage(system), HumanMessage(user)]).content, re.S)
        if m:
            try:
                return json.loads(m.group())
            except json.JSONDecodeError:
                pass
    return {}


def judges() -> dict:
    from agents.common import get_llm
    return {"fast": get_llm("fast", temperature=0.0), "deep": get_llm("deep", temperature=None)}


# ----------------------------------------------------------------------------- Filings & News agent

def judge_findings(report: dict, judge_llms: dict) -> list[dict]:
    by_n = {s["n"]: s for s in report["sources"]}
    rows = []
    for i, f in enumerate(report["findings"], 1):
        src = "\n\n".join(f"[{n}] {by_n[n]['form']} {by_n[n]['date']}\n{by_n[n]['text']}" for n in f["citations"])
        user = f"Passages:\n{src}\n\nClaim (stance: {f['stance']}):\n{f['claim']}"
        row = {"case": f"{report['ticker']} {report['as_of'][:10]}", "finding": i, "source": f["source"],
               "stance": f["stance"], "importance": f["importance"], "claim": f["claim"]}
        for name, llm in judge_llms.items():
            v = ask(llm, JUDGE, user)
            row.update({f"supported_{name}": v.get("supported"), f"stance_ok_{name}": v.get("stance_ok"),
                        f"detail_{name}": v.get("unsupported_detail")})
        rows.append(row)
    return rows


def filings_news_eval():
    from agents.filings_news import FilingsNewsAgent
    agent, judge_llms = FilingsNewsAgent(), judges()
    reports, cases, findings = [], [], []
    for ticker, as_of, focus in CASES:
        t0 = time.time()
        r = agent.run(ticker, as_of, focus)
        seconds = time.time() - t0
        reports.append(r)
        stances = pd.Series([f["stance"] for f in r["findings"]], dtype=object)
        cases.append({"case": f"{ticker} {as_of}", "focus": focus or "", "seconds": round(seconds, 1),
                      "searches": r["checks"]["tool_calls_used"],
                      "news_searches": sum(c["tool"] == "search_news" for c in r["tool_calls"]),
                      "passages": len({n for c in r["tool_calls"] for n in c["passages"]}),
                      "findings": len(r["findings"]), "positive": int((stances == "positive").sum()),
                      "negative": int((stances == "negative").sum()), "evidence": r["evidence_strength"],
                      "news_tone": r["news_tone"], "citations_valid": r["checks"]["citations_valid"],
                      "point_in_time": r["checks"]["point_in_time"], "repaired": r["checks"]["repaired"],
                      "dropped": r["checks"]["dropped_findings"], "error": r.get("error", "")})
        findings += judge_findings(r, judge_llms)
        print(f"  {ticker} {as_of}: {len(r['findings'])} findings, {seconds:.0f}s", flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    cases, findings = pd.DataFrame(cases), pd.DataFrame(findings)
    cases.to_csv(OUT / "filings_news_cases.csv", index=False)
    findings.to_csv(OUT / "filings_news_findings.csv", index=False)
    (OUT / "filings_news_reports.json").write_text(json.dumps(reports, indent=1, default=str), encoding="utf-8")

    def share(col, value):
        return (findings[col] == value).mean()
    summary = pd.Series({
        "cases": len(cases), "findings": len(findings),
        "citations valid (code)": cases.citations_valid.mean(), "point in time (code)": cases.point_in_time.mean(),
        "mean searches": cases.searches.mean(), "mean seconds": cases.seconds.mean(),
        "supported yes (fast judge)": share("supported_fast", "yes"),
        "supported partly (fast judge)": share("supported_fast", "partly"),
        "supported yes (deep judge)": share("supported_deep", "yes"),
        "supported partly (deep judge)": share("supported_deep", "partly"),
        "unsupported (either judge)": ((findings.supported_fast == "no") | (findings.supported_deep == "no")).mean(),
        "judges agree": (findings.supported_fast == findings.supported_deep).mean(),
        "stance reasonable (fast judge)": findings.stance_ok_fast.astype(bool).mean(),
        "stance reasonable (deep judge)": findings.stance_ok_deep.astype(bool).mean(),
    }).round(3)
    cols = ["case", "searches", "news_searches", "findings", "positive", "negative", "evidence", "news_tone",
            "citations_valid", "point_in_time", "seconds"]
    md = ["# Filings & News agent evaluation", "", cases[cols].to_markdown(index=False), "",
          summary.to_frame("value").to_markdown(), ""]
    (OUT / "filings_news_summary.md").write_text("\n".join(md), encoding="utf-8")
    print("\n".join(md))


# ----------------------------------------------------------------------------- Supervisor (whole analysis)

def snapshot_store(folder: str):
    """A Parquet-folder live store built from the frozen research snapshot (prices up to its last day), with
    the factor rows written the same way as by the daily update."""
    from live_store import open_store
    store = open_store(folder)
    prices = pd.read_parquet(RAW / "prices_tiingo.parquet")
    prices = prices[prices.date >= prices.date.max() - pd.Timedelta(days=STORE_DAYS)].assign(source="tiingo")
    store.replace_tickers("prices", prices)
    start = prices.date.min() - pd.Timedelta(days=400)
    index = pd.read_parquet(RAW / "filings_index.parquet")
    scores = pd.read_parquet(PROCESSED / "filing_sentiment.parquet")
    store.upsert("filings", index[index.filingDate >= start].drop_duplicates("accessionNumber"))
    store.upsert("filing_scores", scores[(scores.filingDate >= start) & (scores.status == "ok")])
    from live_update import update_features                   # the daily update's own step: latest factor days
    update_features(store, pd.read_csv(RAW / "universe.csv"))
    return store


def supervisor_cases(store) -> list[tuple[str, str]]:
    from backend import forward_test as FT
    rows = FT.forecast_rows(store, FT.load_bundle(), dates=[pd.Timestamp(SUPERVISOR_DAY)]).sort_values("rank")
    n = len(rows)
    picked = list(rows.ticker.iloc[:2]) + list(rows.ticker.iloc[-2:]) + list(rows.ticker.iloc[n // 2 - 1: n // 2 + 1])
    picked += [t for t in SUPERVISOR_FIXED if t not in picked]
    return [(t, SUPERVISOR_DAY) for t in picked] + EVENT_CASES


def sentences(text: str) -> list[str]:
    # An abbreviation such as "U.S." or "Nov." does not end a sentence
    parts = re.split(r"(?<=[.!?\]])(?<!\b[A-Z]\.)(?<!\bvs\.)(?<!\b(?:Jan|Feb|Mar|Apr|Aug|Sep|Oct|Nov|Dec|Inc)\.)(?<!\bSept\.)(?<!\bCorp\.)\s+(?=[A-Z])", text or "")
    return [p.strip() for p in parts if len(p.strip()) > 3]


def judge_explanation(result: dict, judge_llms: dict) -> list[dict]:
    from agents.common import cited
    from agents.filing_facts import overview_text
    from agents.prediction import forecast_text
    by_n = {s["n"]: s for s in result["evidence"]["sources"]}
    base = (f"Model forecast data:\n{forecast_text(result['forecast'])}\n\nFiling index facts:\n"
            f"{overview_text(result['evidence']['overview'])}")
    rows = []
    for i, s in enumerate(sentences(result["explanation"]), 1):
        refs = sorted(cited(s) & by_n.keys())
        src = "\n\n".join(f"[{n}] {by_n[n]['form']} {by_n[n]['date']}\n{by_n[n]['text']}" for n in refs)
        user = f"{base}\n\nCited passages:\n{src or '(none)'}\n\nSentence:\n{s}"
        row = {"case": f"{result['ticker']} {result['forecast']['date']}", "sentence": i, "text": s, "cites": len(refs)}
        for name, llm in judge_llms.items():
            v = ask(llm, JUDGE_SENTENCE, user)
            row.update({f"supported_{name}": v.get("supported"), f"detail_{name}": v.get("unsupported_detail")})
        rows.append(row)
    return rows


def numbers_grounded(result: dict) -> float | None:
    """Share of the numbers in the final explanation that occur in the forecast data, the filing index facts or
    the evidence (citation numbers and years excluded)."""
    from agents.filing_facts import overview_text
    from agents.prediction import forecast_text
    from agents.filings_news import to_prompt
    sources = " ".join([forecast_text(result["forecast"]), overview_text(result["evidence"]["overview"]),
                        to_prompt(result["evidence"]), *[s["text"] for s in result["evidence"]["sources"]]])
    known = {x.replace(",", "") for x in NUMBER.findall(sources)}
    text = re.sub(r"\[\d+(?:\]\[\d+)*\]", " ", result["explanation"])
    found = [x.replace(",", "") for x in NUMBER.findall(text)]
    found = [x for x in found if not re.fullmatch(r"(19|20)\d\d", x)]
    return sum(x in known for x in found) / len(found) if found else None


def supervisor_eval():
    import os
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as folder:
        store = snapshot_store(folder)
        os.environ["LIVE_STORE"] = folder            # read by backend.config on its first import
        from backend import config as BC
        if os.path.abspath(BC.LIVE_STORE) != os.path.abspath(folder):
            raise RuntimeError("the back end was imported before the evaluation store was set")
        from agents.supervisor import Supervisor
        judge_llms = judges()
        sup = Supervisor()
        results, cases, sents = [], [], []
        for ticker, day in supervisor_cases(store):
            r = sup.run(ticker, day)
            results.append(r)
            f, c = r["forecast"], r["checks"]
            cases.append({"case": f"{ticker} {day}", "rank": f"{f['rank']}/{f['n_stocks']}",
                          "pred_ret_5d_pct": round(100 * f["pred_ret_5d"], 2), "ceiling": f["confidence_ceiling"],
                          "risk_cap": r["confidence_rule"]["risk_cap"], "supervisor": r["confidence_rule"]["supervisor"],
                          "confidence": r["confidence"], "evidence_view": r["evidence_view"],
                          "evidence_calls": c["evidence_calls"], "debate_rounds": c["debate_rounds"],
                          "decisions": c["decisions"], "citations_valid": c["citations_valid"],
                          "point_in_time": c["evidence_point_in_time"], "numbers_grounded": numbers_grounded(r),
                          "advice_free": not ADVICE.search(r["explanation"]), "saved": r["record"]["saved"],
                          "seconds": r["timings"]["total"], "errors": "; ".join(r["errors"])})
            sents += judge_explanation(r, judge_llms)
            print(f"  {ticker} {day}: confidence {r['confidence']}, {r['timings']['total']:.0f}s", flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    cases, sents = pd.DataFrame(cases), pd.DataFrame(sents)
    cases.to_csv(OUT / "supervisor_cases.csv", index=False)
    sents.to_csv(OUT / "supervisor_sentences.csv", index=False)
    (OUT / "supervisor_results.json").write_text(json.dumps(results, indent=1, default=str), encoding="utf-8")
    summary = pd.Series({
        "cases": len(cases), "explanation sentences": len(sents),
        "citations valid (code)": cases.citations_valid.mean(), "point in time (code)": cases.point_in_time.mean(),
        "numbers found in sources (code)": cases.numbers_grounded.mean(), "no advice wording (code)": cases.advice_free.mean(),
        "record saved": cases.saved.mean(), "mean seconds": cases.seconds.mean(),
        "cases with a second evidence search": (cases.evidence_calls > 1).mean(),
        "cases with a second debate round": (cases.debate_rounds > 1).mean(),
        "sentences supported yes (fast judge)": (sents.supported_fast == "yes").mean(),
        "sentences supported yes (deep judge)": (sents.supported_deep == "yes").mean(),
        "sentences unsupported (either judge)": ((sents.supported_fast == "no") | (sents.supported_deep == "no")).mean(),
        "confidence high / medium / low": "/".join(str(int((cases.confidence == lv).sum())) for lv in ["high", "medium", "low"]),
    })
    cols = ["case", "rank", "pred_ret_5d_pct", "ceiling", "risk_cap", "supervisor", "confidence", "evidence_view",
            "evidence_calls", "debate_rounds", "numbers_grounded", "seconds"]
    md = ["# Supervisor evaluation", "", cases[cols].round(3).to_markdown(index=False), "",
          summary.to_frame("value").to_markdown(), ""]
    (OUT / "supervisor_summary.md").write_text("\n".join(md), encoding="utf-8")
    print("\n".join(md))


def main():
    which = sys.argv[1] if len(sys.argv) > 1 else "filings_news"
    {"filings_news": filings_news_eval, "supervisor": supervisor_eval}[which]()


if __name__ == "__main__":
    main()
