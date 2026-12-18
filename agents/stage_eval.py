"""Phase 8: what each stage of the research agents adds, measured on stored runs. No LLM call, no network.

    python -m agents.stage_eval        -> data/processed/agents/eval/stage_eval.{json,md} and stage_eval_claims.csv

Input: the 12 stored Supervisor runs (`supervisor_results.json`) with the sentence verdicts an LLM judge gave then,
and the 10 stored Filings & News reports with their finding verdicts. The stages are cut out of the same runs:

    quant        the model forecast alone
    + filings    the findings that rest on SEC filings
    + news       all findings
    + debate     the Explanation and Risk agents' points and the risk cap
    + supervisor the final explanation and confidence

So this shows what each stage contributed inside one pipeline, not what a separate run without it would have done.

Checks, all by code:
    numbers      every figure must occur, after unit conversion and at the stated precision, in the passages that very
                 sentence cites, or in the model data and filing index given to all agents
    citations    cited numbers exist; share of content words found in the cited passages (a proxy, compared with the judge)
    leakage      corpus timestamp of every source, filing acceptance time in the lake and the model's training end, all against as_of
    SEC facts    dollar amounts in claims looked up in the lake's point-in-time XBRL facts (not found is not wrong)
    outcome      the 5-day return relative to the median stock that followed each forecast
"""
from __future__ import annotations

import json
import re
from collections import Counter
from typing import Any

import numpy as np
import pandas as pd

from agents.common import CONFIDENCE, cited
from agents.evaluate import ADVICE, OUT
from agents.filing_facts import overview_text
from agents.prediction import forecast_text
from rag.config import CHUNKS_FILE, NEWS_SNAPSHOT, PROCESSED

STAGES = ["quant", "+ filings", "+ news", "+ debate", "+ supervisor"]
SCALE = {"k": 1e3, "thousand": 1e3, "m": 1e6, "mn": 1e6, "million": 1e6, "b": 1e9, "bn": 1e9, "billion": 1e9, "t": 1e12, "trillion": 1e12}
NUMBER = re.compile(r"(?<![\w.])(\$)?\s?(\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d+(?:\.\d+)?)\s*(%|percent|pp|bps?|thousand|million|billion|trillion|mn|bn|[kKmMbBtT](?![\w]))?", re.I)
MONTH = r"(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Sept|Oct|Nov|Dec)[a-z]*\.?"
# Labels and dates, not figures. Dates are checked separately against as_of and the sources' dates
NOT_FIGURES = re.compile(
    rf"\[\d+(?:\s*[,;]\s*\d+)*\]|(?:\b[a-z]+-)?\d{{4}}-\d{{2}}-\d{{2}}\b|\b{MONTH}\s+\d{{1,2}}(?:st|nd|rd|th)?(?:,\s+\d{{4}}|(?:,\s*\d{{1,2}})*\s+(?:and|to)\s+\d{{1,2}}\b)?|\b{MONTH}\s+\d{{4}}|\b\d{{1,2}}[/.]\d{{1,2}}[/.]\d{{2,4}}\b|"
    r"\b(?:8|10|6|20)-[KQF](?:/A)?\b|\b[QH][1-4](?:['’]?\d{2,4})?\b|\b(?:FY|fiscal(?: year| Q[1-4])?)\s*'?\d{2,4}\b|\bItem \d+[A-Z]?(?:\.\d+)?|\b\d+-(?:day|week|month|year|quarter)\b|\b(?:19|20)\d{2}\b|\b[A-Za-z]+-?\d+\b|\b\d{3}-\d{1,2}\b", re.I)
STOP = set("the a an and or of to in on for with by from at as is are was were be been it its that this than but not no into over under about after before more most less has have had will would could may might can also which who what when while their they there these those such per said says".split())


def figures(text: str) -> list[tuple[float, float, str]]:
    """(value, half a unit of its last shown digit, kind) with kind "%", "bp" or "n"; billions etc. are expanded."""
    out = []
    for _, num, unit in NUMBER.findall(NOT_FIGURES.sub(" ", text or "")):
        digits = len(num.split(".")[1]) if "." in num else 0
        value, step, unit = float(num.replace(",", "")), 0.5 * 10 ** -digits, (unit or "").lower()
        kind = "%" if unit in ("%", "percent", "pp") else "bp" if unit in ("bp", "bps") else "n"
        f = SCALE.get(unit, 1.0)
        out.append((value * f, step * f, kind))
    return out


def supported(fig: tuple[float, float, str], source: list[tuple[float, float, str]]) -> bool:
    """True when the source shows the figure at the claim's precision. Filing tables in thousands or millions count."""
    v, step, kind = fig
    for s, _, k in source:
        scales = (1.0, 1e3, 1e6, 1e9) if kind == "n" and v >= 1e5 else (1.0,)
        if "%" in (kind, k) and kind != k:
            scales = (1.0, 100.0) if kind == "%" else (1.0,)
        if any(abs(s * f - v) <= step * 1.0001 + 1e-9 * v for f in scales):
            return True
    return False


def words(text: str) -> set[str]:
    return {w[:6] for w in re.findall(r"[a-z]{4,}", NOT_FIGURES.sub(" ", text or "").lower()) if w not in STOP}


def stage_claims(r: dict[str, Any], final_sentences: list[str]) -> list[dict[str, Any]]:
    """Every checkable statement of one run with the stage that first produced it. The final explanation is cut into the
    same sentences the judge saw."""
    rows = [{"stage": "+ filings" if f["source"] == "filing" else "+ news", "agent": "filings_news", "text": f["claim"]} for f in r["evidence"]["findings"]]
    for turn in r["debate"]:
        rows += [{"stage": "+ debate", "agent": turn["agent"], "text": p["text"]} for p in turn["points"]]
    rows += [{"stage": "+ supervisor", "agent": "supervisor", "text": s} for s in final_sentences]
    return rows


def check_claim(text: str, sources: dict[int, dict], shared: list) -> dict[str, Any]:
    refs = cited(text)
    valid = refs & sources.keys()
    passages = " ".join(f"{sources[n].get('heading') or ''} {sources[n]['text']}" for n in valid)
    own = figures(passages)
    figs = figures(text)
    ok = [supported(f, own) or supported(f, shared) for f in figs]
    anywhere = figures(" ".join(s["text"] for s in sources.values()))
    w = words(text)
    return {"citations": len(refs), "bad_citations": len(refs - valid), "figures": len(figs), "figures_ok": sum(ok),
            "figures_only_in_uncited_source": sum(not o and supported(f, anywhere) for f, o in zip(figs, ok)),
            "unsupported_figures": "; ".join(f"{f[0]:g}{'' if f[2] == 'n' else f[2]}" for f, o in zip(figs, ok) if not o),
            "word_overlap": len(w & words(passages)) / len(w) if w and valid else np.nan, "advice_wording": bool(ADVICE.search(text))}


def corpus_times() -> pd.Series:
    """chunk_id -> first moment the passage was available, from the corpora themselves."""
    parts = [pd.read_parquet(p, columns=["chunk_id", "available_from"]) for p in (CHUNKS_FILE, NEWS_SNAPSHOT)]
    t = pd.concat(parts).drop_duplicates("chunk_id").set_index("chunk_id")["available_from"]
    return pd.to_datetime(t, utc=True, format="mixed")


def leakage(runs: list[dict[str, Any]], store) -> dict[str, Any]:
    times, rows = corpus_times(), []
    accepted = store.catalog.query_df("SELECT accession_number, acceptance_datetime_utc AS t FROM filings_pit").drop_duplicates("accession_number").set_index("accession_number")["t"]
    accepted = pd.to_datetime(accepted, utc=True)
    plain = {a.replace("-", ""): v for a, v in accepted.items()}
    for r in runs:
        report = r.get("evidence") or r
        as_of = pd.Timestamp(report["as_of"])
        as_of = as_of.tz_localize("UTC") if as_of.tzinfo is None else as_of
        for s in report["sources"]:
            t = times.get(s["chunk_id"])
            acc = re.search(r"/(\d{18})/", s.get("url") or "")
            a = plain.get(acc.group(1)) if acc else None
            rows.append({"case": f"{report['ticker']} {str(report['as_of'])[:10]}", "type": s["doc_type"], "time_known": t is not None, "late": bool(t is not None and t > as_of),
                         "accepted_known": a is not None, "accepted_late": bool(a is not None and a > as_of)})
    d = pd.DataFrame(rows)
    trained = [str((r.get("forecast") or {}).get("model", {}).get("trained_on", ["", ""])[-1])[:10] for r in runs if r.get("forecast")]
    days = [r["forecast"]["date"] for r in runs if r.get("forecast")]
    return {"sources": len(d), "time_known": int(d["time_known"].sum()), "available_after_as_of": int(d["late"].sum()), "filings_matched_to_sec_acceptance": int(d["accepted_known"].sum()),
            "filings_accepted_after_as_of": int(d["accepted_late"].sum()), "model_trained_past_forecast_day": sum(t >= f for t, f in zip(trained, days)), "latest_training_day": max(trained, default=None)}


def sec_fact_check(runs: list[dict[str, Any]], store) -> dict[str, Any]:
    """Dollar amounts of a million or more in filing and news findings, against XBRL facts public at as_of."""
    found, total, missing = 0, 0, []
    for r in runs:
        day = r["as_of"][:10]
        facts = store.catalog.query_df(
            "SELECT DISTINCT f.value FROM fundamentals_pit f JOIN security_master s USING (security_id) WHERE s.current_ticker = ? AND f.unit = 'USD' AND CAST(f.available_trade_date AS DATE) <= CAST(? AS DATE)", [r["ticker"], day])["value"].abs()
        src = [(float(v), 0.0, "n") for v in facts]
        for f in r["evidence"]["findings"]:
            for m in re.finditer(r"\$\s?\d[\d,.]*\s*(?:million|billion|trillion|bn|mn|[MBT]\b)", f["claim"]):
                fig = figures(m.group())
                if fig and fig[0][0] >= 1e6:
                    total += 1
                    hit = supported(fig[0], src)
                    found += hit
                    if not hit:
                        missing.append(f"{r['ticker']}: {m.group().strip()}")
    return {"amounts": total, "equal_to_an_xbrl_fact": found, "not_in_tracked_facts": missing}


def outcomes(runs: list[dict[str, Any]], store) -> pd.DataFrame:
    """Realized return from the forecast close to the target close, relative to the median of the model's 99 stocks."""
    tickers = store.get_universe_spans("fixed_99")["security_id"].unique()
    px = store.get_prices(start_date=min(r["forecast"]["date"] for r in runs), end_date=max(r["forecast"]["target_date"] for r in runs))
    px = px[px["security_id"].isin(tickers)].assign(d=lambda x: pd.to_datetime(x["trade_date"]).dt.strftime("%Y-%m-%d"))
    names = store.catalog.query_df("SELECT security_id, current_ticker FROM security_master").set_index("security_id")["current_ticker"]
    wide = px.assign(tk=px["security_id"].map(names)).pivot_table(index="d", columns="tk", values="adj_close")
    out = []
    for r in runs:
        f = r["forecast"]
        ret = wide.loc[f["target_date"]] / wide.loc[f["date"]] - 1
        sign = 1 if f["percentile"] > 0.5 else -1
        stance = lambda keep: sum({"positive": 1, "negative": -1}.get(x["stance"], 0) for x in r["evidence"]["findings"] if x["importance"] in ("high", "medium") and keep(x))
        caps = [t["confidence_cap"] for t in r["debate"] if t["agent"] == "risk"]
        out.append({"case": f"{r['ticker']} {f['date']}", "forecast_side": sign, "relative_return": float(ret[r["ticker"]] - ret.median()), "band80_hit": bool(f["band80"][0] <= ret[r["ticker"]] <= f["band80"][1]),
                    "filings_stance": stance(lambda x: x["source"] == "filing"), "all_stance": stance(lambda x: True), "evidence_view": r["evidence_view"],
                    "ceiling": f["confidence_ceiling"], "risk_cap": caps[-1] if caps else None, "confidence": r["confidence"]})
    d = pd.DataFrame(out)
    d["side_hit"] = np.sign(d["relative_return"]) == d["forecast_side"]
    return d


def side_rate(d: pd.DataFrame, col: str) -> dict[str, Any]:
    used = d[d[col] != 0]
    return {"cases_with_a_side": len(used), "hits": int((np.sign(used[col]) == np.sign(used["relative_return"])).sum())}


def judge_agreement(claims: pd.DataFrame, runs: list[dict[str, Any]], store_dir=OUT) -> dict[str, Any]:
    """Does the free word-overlap proxy see what the LLM judges saw? Only then may it stand in for them."""
    fin = claims[claims["stage"] == "+ supervisor"].reset_index(drop=True)
    sent = pd.read_csv(store_dir / "supervisor_sentences.csv")
    out: dict[str, Any] = {"final_sentences": len(sent), "judge_yes_both": float(((sent["supported_fast"] == "yes") & (sent["supported_deep"] == "yes")).mean()),
                           "judge_no_either": int(((sent["supported_fast"] == "no") | (sent["supported_deep"] == "no")).sum()),
                           "judges_disagree": int((sent["supported_fast"] != sent["supported_deep"]).sum())}
    m = fin.merge(sent[["text", "supported_fast", "supported_deep"]], on="text", how="inner")
    m["full"] = (m["supported_fast"] == "yes") & (m["supported_deep"] == "yes")
    g = m.dropna(subset=["word_overlap"])
    out |= {"compared": len(g), "mean_overlap_when_supported": float(g.loc[g["full"], "word_overlap"].mean()), "mean_overlap_when_not": float(g.loc[~g["full"], "word_overlap"].mean()) if (~g["full"]).any() else None}
    find = pd.read_csv(store_dir / "filings_news_findings.csv")
    out["separate_findings_set"] = {"findings": len(find), "judge_yes_both": float(((find["supported_fast"] == "yes") & (find["supported_deep"] == "yes")).mean()), "note": "10 other cases, not the 12 compared here"}
    return out


def time_and_cost(runs: list[dict[str, Any]]) -> dict[str, Any]:
    t = pd.DataFrame([r["timings"] for r in runs])
    stage = {"quant": t["prediction"], "+ filings and news": t["filings_news"], "+ debate": t["debate"], "+ supervisor": t["supervisor"] + t["final"]}
    from agents.filings_news import to_prompt
    size = lambda s: len(s) / 4
    low = []
    for r in runs:
        base = size(forecast_text(r["forecast"])) + size(to_prompt(r["evidence"]))
        debate, out = size(json.dumps(r["debate"])), size(r["explanation"])
        low.append({"debate": 2 * r["checks"]["debate_rounds"] * base + debate, "supervisor_final": (r["checks"]["decisions"] + 1) * base + debate + out, "evidence": sum(size(s["text"]) for s in r["evidence"]["sources"])})
    est = pd.DataFrame(low).mean()
    return {"measured_mean_seconds": {k: round(float(v.mean()), 1) for k, v in stage.items()} | {"total": round(float(t["total"].mean()), 1)},
            "token_usage": "not recorded in the stored runs, so their cost is unknown; runs from now on store `usage`",
            "estimated_minimum_tokens_per_case": {k: int(v) for k, v in est.items()} | {"total": int(est.sum()), "basis": "visible text / 4; hidden reasoning tokens and instructions are missing, so the real number is higher"}}


def arithmetic_of_forecast(runs: list[dict[str, Any]]) -> dict[str, Any]:
    gap = [abs(r["forecast"]["market_part"] + r["forecast"]["stock_part"] - r["forecast"]["pred_ret_5d"]) for r in runs]
    parts = [abs(sum(c["contribution"] for c in r["forecast"]["contributions"]) + r["forecast"]["other_contribution"] - r["forecast"]["stock_part"]) for r in runs]
    return {"max_gap_parts_vs_forecast": max(gap), "max_gap_contributions_vs_stock_part": max(parts)}


def run() -> dict[str, Any]:
    from pit_data.store import PITDataStore

    runs = json.loads((OUT / "supervisor_results.json").read_text(encoding="utf-8"))
    reports = json.loads((OUT / "filings_news_reports.json").read_text(encoding="utf-8"))
    judged = pd.read_csv(OUT / "supervisor_sentences.csv")
    store, rows = PITDataStore(), []
    for r in runs:
        sources = {s["n"]: s for s in r["evidence"]["sources"]}
        shared = figures(forecast_text(r["forecast"]) + " " + overview_text(r["evidence"]["overview"]))
        case = f"{r['ticker']} {r['forecast']['date']}"
        rows += [{"case": case, **c, **check_claim(c["text"], sources, shared)} for c in stage_claims(r, judged.loc[judged["case"] == case, "text"].tolist())]
    claims = pd.DataFrame(rows)
    claims.to_csv(OUT / "stage_eval_claims.csv", index=False, encoding="utf-8-sig")
    table = {"quant": {"claims": 0, "note": "numbers come straight from the model; see forecast_arithmetic"}}
    for stage in STAGES[1:]:
        c = claims[claims["stage"] == stage]
        with_refs = c[c["citations"] > 0]
        table[stage] = {"claims": len(c), "figures": int(c["figures"].sum()), "figures_supported": float(c["figures_ok"].sum() / max(c["figures"].sum(), 1)), "figures_unsupported": int((c["figures"] - c["figures_ok"]).sum()),
                        "of_these_in_a_source_not_cited": int(c["figures_only_in_uncited_source"].sum()), "claims_with_citation": float((c["citations"] > 0).mean()), "bad_citations": int(c["bad_citations"].sum()),
                        "mean_word_overlap": float(with_refs["word_overlap"].mean()), "low_overlap_claims": int((with_refs["word_overlap"] < 0.3).sum()), "advice_wording": int(c["advice_wording"].sum())}
    oc = outcomes(runs, store)
    level = {c: {lv: {"cases": int((oc[c] == lv).sum()), "side_hits": int(oc.loc[oc[c] == lv, "side_hit"].sum())} for lv in CONFIDENCE[::-1]} for c in ("ceiling", "risk_cap", "confidence")}
    views = {v: {"cases": len(g), "side_hits": int(g["side_hit"].sum())} for v, g in oc.groupby("evidence_view")}
    report = {
        "generated_at": pd.Timestamp.now(tz="UTC").isoformat(timespec="seconds"), "llm_calls": 0, "cases": len(runs), "stages": table, "forecast_arithmetic": arithmetic_of_forecast(runs),
        "leakage": {"supervisor_runs": leakage(runs, store), "filings_news_reports": leakage(reports, store)}, "sec_facts": sec_fact_check(runs, store), "judge": judge_agreement(claims, runs),
        "debate_effect": {"caps_lowered": int((oc["ceiling"] != oc["risk_cap"]).sum()), "lowered_again_by_supervisor": int((oc["risk_cap"] != oc["confidence"]).sum()),
                          "reasons_accepted": dict(Counter(x["reason"] for r in runs for t in r["debate"][-1:] for x in t["lowerings"] if x["accepted"])),
                          "reasons_dropped_by_code": dict(Counter(x["reason"] for r in runs for t in r["debate"] if t["agent"] == "risk" for x in t["lowerings"] if not x["accepted"]))},
        "outcome": {"forecast_side_hits": int(oc["side_hit"].sum()), "band80_hits": int(oc["band80_hit"].sum()), "filings_only_side": side_rate(oc, "filings_stance"), "filings_and_news_side": side_rate(oc, "all_stance"),
                    "by_confidence_level": level, "by_evidence_view": views, "cases": oc.to_dict("records"), "note": "12 cases on 2 dates; far too few to judge skill"},
        "time_and_cost": time_and_cost(runs),
        "not_measured": ["independent runs without a stage (needs paid LLM calls)", "LLM-judged support for findings and debate points of these 12 cases", "actual token cost of the stored runs", "answer quality as rated by people"],
    }
    (OUT / "stage_eval.json").write_text(json.dumps(report, indent=1, default=str, ensure_ascii=False), encoding="utf-8")
    (OUT / "stage_eval.md").write_text(markdown(report), encoding="utf-8")
    return report


def markdown(r: dict[str, Any]) -> str:
    s, o, t, j, leak = r["stages"], r["outcome"], r["time_and_cost"], r["judge"], r["leakage"]
    sec = t["measured_mean_seconds"]
    pct = lambda x: f"{100 * x:.1f}%"
    row = lambda k, seconds: f"| {k} | {s[k]['claims']} | {s[k]['figures'] - s[k]['figures_unsupported']} of {s[k]['figures']} ({pct(s[k]['figures_supported'])}) | {pct(s[k]['claims_with_citation'])} | {s[k]['bad_citations']} | {seconds} |"
    rate = lambda d: f"{d['hits']} of {d['cases_with_a_side']}"
    runs = leak["supervisor_runs"]
    return "\n".join([
        "# What each agent stage adds (Phase 8)", "",
        f"{r['cases']} stored cases, no new LLM call. The stages are cut out of the same runs; this is not a set of separate runs without a stage.", "",
        "| Stage | Statements | Figures found in cited passages or model data | Statements with a citation | Citations that do not exist | Mean seconds |", "|---|---:|---:|---:|---:|---:|",
        f"| Quant forecast | 0 | Parts add up to the forecast | | | {sec['quant']} |", row("+ filings", f"{sec['+ filings and news']} with news"), row("+ news", ""), row("+ debate", sec["+ debate"]), row("+ supervisor", sec["+ supervisor"]), "",
        f"**Time leakage.** {runs['sources']} sources, {runs['available_after_as_of']} available after the forecast time; {runs['filings_matched_to_sec_acceptance']} filings checked against the SEC acceptance time, {runs['filings_accepted_after_as_of']} late. Model training ended {runs['latest_training_day']}.", "",
        f"**Does the citation support the sentence?** Stored LLM judges on {j['final_sentences']} final sentences: {pct(j['judge_yes_both'])} fully supported according to both, {j['judge_no_either']} rejected by at least one, {j['judges_disagree']} where they disagree. On {j['separate_findings_set']['findings']} findings of 10 other cases: {pct(j['separate_findings_set']['judge_yes_both'])}. Word overlap does not separate good from bad sentences well ({j['mean_overlap_when_supported']:.2f} against {j['mean_overlap_when_not']:.2f}), so it does not replace the judges.", "",
        f"**Debate.** It lowered the confidence cap in {r['debate_effect']['caps_lowered']} of {r['cases']} cases; code dropped {sum(r['debate_effect']['reasons_dropped_by_code'].values())} reasons without a basis.", "",
        f"**What happened next.** The forecast picked the right side of the median in {o['forecast_side_hits']} of {r['cases']} cases. Findings from filings alone took a side {rate(o['filings_only_side'])} times correctly, filings with news {rate(o['filings_and_news_side'])}. "
        f"Final confidence did not help: medium {o['by_confidence_level']['confidence']['medium']['side_hits']} of {o['by_confidence_level']['confidence']['medium']['cases']} right, low {o['by_confidence_level']['confidence']['low']['side_hits']} of {o['by_confidence_level']['confidence']['low']['cases']}. {o['note']}.", "",
        f"**Cost.** {t['token_usage'][0].upper() + t['token_usage'][1:]}. Visible text alone is at least {t['estimated_minimum_tokens_per_case']['total']:,} tokens per case.", "",
        "**Not measured:** " + "; ".join(r["not_measured"]) + ".", ""])


if __name__ == "__main__":
    print(json.dumps(run(), indent=1, default=str, ensure_ascii=False))
