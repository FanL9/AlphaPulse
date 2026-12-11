"""Evaluation of retrieval and generation on a fixed question set (rag/eval_questions.json).

Each question has:
* id, group (questions about the same fact at different dates share a group), channel ("filing" or "news"),
  ticker, as_of (a plain date means that day's US market close, 20:00 UTC), question;
* answerable - false for control questions whose answer is not in the documents (the model should say so);
* gold - the documents that answer it: a chunk_id, or a (ticker, form, filed, section) description in which
  omitted fields match anything;
* evidence - verbatim phrases from the gold documents that a passage must contain to count as answer evidence;
  evidence_all = true when the answer needs all of them (several facts), otherwise any one is enough;
* key_points - the facts a complete answer states; reference - the reference answer in full.

Retrieval (per mode: vector, bm25, hybrid, hybrid_rerank), over the top 5 passages of the question's channel:
* document level - Hit@3, Hit@5, MRR@5 of the first passage from a gold document (any part of it);
* evidence level - Hit@5 and MRR@5 of the first rank at which the passages contain the evidence (a passage from a
  gold document containing an evidence phrase; with evidence_all, the rank at which all phrases are covered).
Generation (hybrid mode, 4 filing + 2 news passages):
* faithfulness - share of answer sentences that an LLM judge finds supported by the passages;
* citation precision - share of (sentence, cited passage) pairs where that passage supports the sentence;
* completeness - share of key points the answer covers (LLM judge);
* citation validity - every cited number exists among the retrieved passages;
* point-in-time - every cited passage was available at as_of (must be 100%);
* refusals - control questions should be refused, answerable questions should not.
Scores are also averaged per group first, so that one fact asked at several dates does not dominate.
News questions use the frozen news snapshot, so the scores are reproducible.

Usage:
    python -m rag.evaluate check                      # every evidence phrase occurs in a gold document
    python -m rag.evaluate [retrieval|generation|all]
Outputs: data/processed/rag/eval/{retrieval.csv, generation.csv, summary.csv, summary.md}
"""
import json
import re
import sys
from pathlib import Path

import pandas as pd

from rag.config import CHUNKS_FILE, EVAL_DIR, NEWS_SNAPSHOT
from rag.retrieve import MODES, Retriever, as_of_timestamp

QUESTIONS = Path(__file__).with_name("eval_questions.json")
K = 5

JUDGE = """You check whether an answer is supported by source passages.
For each numbered answer sentence decide:
- "supported": true if the passages, taken together, state or directly imply the sentence, else false;
- "citations": for each passage number cited in that sentence, true if THAT passage supports the sentence.
Sentences that only say the information is not available count as supported.
Reply with JSON only: {"sentences": [{"i": 1, "supported": true, "citations": {"2": true}}, ...]}"""

COMPLETENESS = """You grade whether an answer covers the key points of a reference answer.
For each numbered key point, "covered" is true if the answer states it with the same facts, numbers, units,
periods and qualifiers (wording may differ), else false. A key point saying that the documents do not state
something is covered if the answer says so or clearly avoids claiming it.
Reply with JSON only: {"points": [{"i": 1, "covered": true}, ...]}"""


def load_questions() -> list[dict]:
    qs = json.loads(QUESTIONS.read_text(encoding="utf-8"))
    for q in qs:
        q.setdefault("group", q["id"])
        q.setdefault("answerable", bool(q["gold"]))
        q.setdefault("evidence", [])
        q.setdefault("evidence_all", False)
        q.setdefault("key_points", [])
    return qs


def norm(text: str) -> str:
    text = (text.replace("’", "'").replace("‘", "'").replace("“", '"').replace("”", '"')
            .replace("–", "-").replace("—", "-"))
    return re.sub(r"\s+", " ", text).lower()


def is_relevant(p: dict, gold: list[dict]) -> bool:
    for g in gold:
        if "chunk_id" in g:
            if p["chunk_id"] == g["chunk_id"]:
                return True
            continue
        if all(p.get({"filed": "date"}.get(k, k)) == v for k, v in g.items()):
            return True
    return False


def evidence_in(p: dict, q: dict) -> set[int]:
    """Indices of the question's evidence phrases that this passage contains (only passages of gold documents)."""
    if not is_relevant(p, q["gold"]):
        return set()
    text = norm(p["content"])
    return {i for i, e in enumerate(q["evidence"]) if norm(e) in text}


def evidence_rank(passages: list[dict], q: dict) -> int | None:
    if not q["evidence"]:
        return None
    need = len(q["evidence"]) if q["evidence_all"] else 1
    found = set()
    for rank, p in enumerate(passages, 1):
        found |= evidence_in(p, q)
        if len(found) >= need:
            return rank
    return None


def retrieval_eval(retriever: Retriever, questions: list[dict], include_context: bool = True) -> pd.DataFrame:
    rows = []
    for q in questions:
        if not q["answerable"]:
            continue
        for mode in MODES:
            kf, kn = (K, 0) if q["channel"] == "filing" else (0, K)
            ps = retriever.retrieve(q["question"], q.get("ticker"), q["as_of"], kf, kn, mode,
                                    include_context=include_context)
            top_k = ps[:K]
            ranks = [i + 1 for i, p in enumerate(top_k) if is_relevant(p, q["gold"])]
            first, ev = (ranks[0] if ranks else None), evidence_rank(top_k, q)
            rows.append({"id": q["id"], "group": q["group"], "channel": q["channel"], "mode": mode,
                         "doc_rank": first, "doc_hit@3": bool(first and first <= 3),
                         "doc_hit@5": bool(first and first <= 5), "doc_mrr@5": 1 / first if first else 0.0,
                         "evidence_rank": ev, "evidence_hit@5": bool(ev and ev <= 5),
                         "evidence_mrr@5": 1 / ev if ev else 0.0,
                         "leak": any(pd.Timestamp(p["available_from"]) > as_of_timestamp(q["as_of"]) for p in ps)})
        print(f"  retrieval {q['id']} done", flush=True)
    return pd.DataFrame(rows)


def split_sentences(text: str) -> list[str]:
    parts = re.split(r"(?<=[.!?\]])\s+(?=[A-Z*\-•])|\n+", text)
    return [p.strip(" -*•") for p in parts if len(p.strip(" -*•")) > 3]


def _json(llm, system: str, user: str) -> dict:
    from langchain_core.messages import HumanMessage, SystemMessage
    msg = llm.invoke([SystemMessage(system), HumanMessage(user)])
    raw = re.search(r"\{.*\}", msg.content, re.S)
    return json.loads(raw.group()) if raw else {}


def judge(llm, answer_text: str, passages: list[dict]) -> dict:
    sents = split_sentences(answer_text)
    src = "\n\n".join(f"[{p['n']}] {p['content'].split(chr(10), 1)[-1]}" for p in passages)
    body = "\n".join(f"{i + 1}. {s}" for i, s in enumerate(sents))
    out = _json(llm, JUDGE, f"Passages:\n{src}\n\nAnswer sentences:\n{body}")
    sup = [bool(s.get("supported")) for s in out.get("sentences", [])]
    cites = [bool(v) for s in out.get("sentences", []) for v in (s.get("citations") or {}).values()]
    return {"n_sentences": len(sents), "faithfulness": sum(sup) / len(sup) if sup else None,
            "citation_precision": sum(cites) / len(cites) if cites else None}


def completeness(llm, q: dict, answer_text: str) -> float | None:
    if not q["key_points"]:
        return None
    points = "\n".join(f"{i + 1}. {k}" for i, k in enumerate(q["key_points"]))
    out = _json(llm, COMPLETENESS, f"Question: {q['question']}\n\nKey points:\n{points}\n\nAnswer:\n{answer_text}")
    covered = [bool(p.get("covered")) for p in out.get("points", [])][:len(q["key_points"])]
    return sum(covered) / len(q["key_points"])


def generation_eval(retriever: Retriever, questions: list[dict]) -> pd.DataFrame:
    from rag.answer import NOT_FOUND, Answerer, _llm
    answerer = Answerer(retriever)
    judge_llm = _llm("fast")
    rows = []
    for q in questions:
        r = answerer.answer(q["question"], q.get("ticker"), q["as_of"])
        t = as_of_timestamp(q["as_of"])
        cited = {c["n"] for c in r["citations"]}
        in_time = all(pd.Timestamp(p["available_from"]) <= t for p in r["passages"] if p["n"] in cited)
        refused = r["answer"].strip().startswith(NOT_FOUND.rstrip("."))     # a refusal, not a partial answer
        j = judge(judge_llm, r["answer"], r["passages"]) if not refused else {
            "n_sentences": 1, "faithfulness": 1.0, "citation_precision": None}
        rows.append({"id": q["id"], "group": q["group"], "channel": q["channel"], "answerable": q["answerable"],
                     "refused": refused, "citations_valid": r["citations_valid"], "point_in_time": in_time,
                     "n_citations": len(cited), **j,
                     "completeness": completeness(judge_llm, q, r["answer"]) if q["answerable"] else None,
                     "answer": r["answer"],
                     "cited": "; ".join(f"[{c['n']}] {c['ticker']} {c['form']} {c['date']} {c['section']}"
                                        for c in r["citations"])})
        print(f"  generation {q['id']} done", flush=True)
    return pd.DataFrame(rows)


def _by_group(df: pd.DataFrame, cols: list[str], by: str | None = None) -> pd.DataFrame:
    """Mean over question groups of the group means (per value of `by`, e.g. per retrieval mode)."""
    if by:
        return df.groupby([by, "group"])[cols].mean().groupby(level=0).mean()
    return df.groupby("group")[cols].mean().mean().to_frame().T


def summarise(ret: pd.DataFrame | None, gen: pd.DataFrame | None) -> str:
    lines = ["# RAG evaluation", ""]
    tables = []
    if ret is not None and len(ret):
        cols = ["doc_hit@3", "doc_hit@5", "doc_mrr@5", "evidence_hit@5", "evidence_mrr@5"]
        t = ret.groupby("mode")[cols].mean().reindex(MODES).round(3)
        t["questions"] = ret.groupby("mode").id.nunique()
        t["leaks"] = ret.groupby("mode").leak.sum()
        tables.append(t.assign(part="retrieval"))
        lines += ["## Retrieval (top 5 passages of the question's channel)", "",
                  "Document level: a passage from a gold document. Evidence level: the passages contain the "
                  "answer evidence.", "", t.to_markdown(), ""]
        g = _by_group(ret, ["doc_mrr@5", "evidence_hit@5", "evidence_mrr@5"], "mode").reindex(MODES).round(3)
        g["groups"] = ret.groupby("mode").group.nunique()
        tables.append(g.assign(part="retrieval_by_group"))
        lines += ["Averaged per question group first:", "", g.to_markdown(), ""]
        by = ret.pivot_table(index="mode", columns="channel", values="evidence_mrr@5").reindex(MODES).round(3)
        lines += ["Evidence MRR@5 by channel:", "", by.to_markdown(), ""]
    if gen is not None and len(gen):
        ans, control = gen[gen.answerable.astype(bool)], gen[~gen.answerable.astype(bool)]
        s = pd.Series({
            "answerable questions": len(ans),
            "faithfulness": ans.faithfulness.mean(),
            "citation_precision": ans.citation_precision.mean(),
            "completeness": ans.completeness.mean(),
            "completeness (per group)": _by_group(ans, ["completeness"]).iloc[0, 0],
            "citations_valid": ans.citations_valid.mean(),
            "point_in_time": gen.point_in_time.mean(),
            "wrongly refused": ans.refused.mean(),
            "control questions": len(control),
            "control questions refused": control.refused.mean() if len(control) else float("nan"),
        }).round(3)
        tables.append(s.to_frame("value").T.assign(part="generation"))
        lines += ["## Generation (hybrid retrieval, 4 filing + 2 news passages)", "",
                  s.to_frame("value").to_markdown(), ""]
    EVAL_DIR.mkdir(parents=True, exist_ok=True)
    pd.concat(tables).to_csv(EVAL_DIR / "summary.csv")
    md = "\n".join(lines)
    (EVAL_DIR / "summary.md").write_text(md, encoding="utf-8")
    return md


def check(questions: list[dict]) -> bool:
    """Every evidence phrase must occur in a chunk of one of the question's gold documents."""
    chunks = pd.concat([pd.read_parquet(CHUNKS_FILE), pd.read_parquet(NEWS_SNAPSHOT)], ignore_index=True)
    chunks["date"] = chunks.published.astype(str).str[:10]
    ok = True
    for q in questions:
        if not q["answerable"]:
            continue
        sub = chunks[chunks.ticker == q["ticker"]]
        docs = [p for p in sub.to_dict("records") if is_relevant(p, q["gold"])]
        for e in q["evidence"]:
            n = sum(norm(e) in norm(p["content"]) for p in docs)
            ok &= n > 0
            print(f"  {q['id']:4} {'ok     ' if n else 'MISSING'} {n:2} chunk(s): {e[:70]}")
    return ok


def main():
    what = sys.argv[1] if len(sys.argv) > 1 else "all"
    questions = load_questions()
    if what == "check":
        sys.exit(0 if check(questions) else 1)
    retriever = Retriever()
    EVAL_DIR.mkdir(parents=True, exist_ok=True)
    ret = gen = None
    if what in ("retrieval", "all"):
        ret = retrieval_eval(retriever, questions)
        ret.to_csv(EVAL_DIR / "retrieval.csv", index=False)
    elif (EVAL_DIR / "retrieval.csv").exists():
        ret = pd.read_csv(EVAL_DIR / "retrieval.csv")
    if what in ("generation", "all"):
        gen = generation_eval(retriever, questions)
        gen.to_csv(EVAL_DIR / "generation.csv", index=False)
    elif (EVAL_DIR / "generation.csv").exists():
        gen = pd.read_csv(EVAL_DIR / "generation.csv")
    print(summarise(ret, gen))


if __name__ == "__main__":
    main()
