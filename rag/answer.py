"""Answer generation with citations.

    answer(question, ticker=None, as_of=None) -> {"answer", "citations", "passages", "citations_valid", ...}

The LLM (the fast tier configured in .env, see research/factor_agent/llm.py) sees only the retrieved passages.
It must support every claim with a passage number such as [1] or [2], say plainly when the passages do not
contain the answer, and never give investment advice. After generation every cited number is checked against
the retrieved passages; if a number does not exist the model is asked once to correct the answer, and if it
still fails the result is marked citations_valid=False.
"""
import re

from rag.retrieve import Retriever, as_of_timestamp

NOT_FOUND = "The filings and news available for this question do not mention this."
DISCLAIMER = "For educational purposes only. Not investment advice."

SYSTEM = f"""You answer questions about large US listed companies for a student research project.
Use ONLY the numbered passages from SEC filings and news that are given to you.
Rules:
1. Support every factual statement with the number of the passage it comes from, written like [1] or [2][3].
   Cite only numbers that appear in the list of passages.
2. If the passages do not contain the answer, reply exactly: "{NOT_FOUND}" You may add one sentence on what the
   passages do cover.
3. Do not use outside knowledge, do not guess numbers, and keep figures exactly as written in the passages.
4. Do not give investment advice, price targets or buy/sell recommendations.
5. Be concise: at most about 150 words, plain prose or short bullet points."""


def format_passages(passages: list[dict]) -> str:
    blocks = []
    for p in passages:
        body = p["content"].split("\n", 1)[-1]
        scope = p.get("evidence_scope") or "company"
        where = p["section"] if p["doc_type"] in ("filing", "xbrl") else "news"
        tag = f" [External: {scope.upper()}]" if scope != "company" else ""
        blocks.append(f"[{p['n']}] {p['ticker']} {p['form']} {p['date']} ({where}){tag}\n{body}")
    return "\n\n".join(blocks)


def cited_numbers(text: str) -> list[int]:
    return sorted({int(n) for group in re.findall(r"\[(\d+(?:\s*[,;]\s*\d+)*)\]", text)
                   for n in re.split(r"[,;]", group)})


def _llm(tier: str = "fast"):
    from research.factor_agent.llm import get_llm
    llm = get_llm(tier)
    try:
        return llm.model_copy(update={"temperature": 0.1})      # factual answers: little randomness
    except Exception:
        return llm


class Answerer:
    def __init__(self, retriever: Retriever | None = None, llm=None):
        self.retriever = retriever or Retriever()
        self.llm = llm or _llm()

    def answer(self, question: str, ticker: str | None = None, as_of=None, k_filing: int = 4, k_news: int = 2,
               mode: str = "hybrid", include_xbrl: bool = True) -> dict:
        from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
        t = as_of_timestamp(as_of)
        live_refresh = None
        if ticker and as_of is None:
            try:
                from rag.live_news import refresh_context_news, refresh_ticker_news
                live_refresh = refresh_ticker_news(ticker, ttl_minutes=15.0)
                refresh_context_news(ticker, ttl_minutes=30.0)
            except Exception:
                live_refresh = None
        passages = self.retriever.retrieve(question, ticker, t, k_filing, k_news, mode, include_context=True)
        xbrl_block = ""
        xbrl_meta = None
        if include_xbrl and ticker:
            try:
                from rag.xbrl_facts import lookup_xbrl_facts, xbrl_summary_text
                xf = lookup_xbrl_facts(ticker, t)
                if xf.get("available"):
                    n_num = len(passages) + 1
                    xbrl_txt = xbrl_summary_text(xf)
                    passages.append({
                        "n": n_num,
                        "chunk_id": f"xbrl_{ticker}_{xf['latest_period_end']}",
                        "doc_type": "xbrl",
                        "ticker": ticker.upper(),
                        "evidence_scope": "company",
                        "form": "SEC XBRL",
                        "date": xf["latest_filed"],
                        "available_from": xf["latest_filed"],
                        "section": f"CompanyFacts ({xf['latest_period_end']})",
                        "heading": "Point-in-Time XBRL Financials",
                        "url": None,
                        "source": "SEC EDGAR XBRL",
                        "score": 1.0,
                        "content": f"[{ticker.upper()} | SEC XBRL | filed {xf['latest_filed']}]\n{xbrl_txt}",
                    })
                    xbrl_meta = {"latest_period_end": xf["latest_period_end"], "latest_filed": xf["latest_filed"]}
            except Exception:
                pass
        result = {"question": question, "ticker": ticker, "as_of": t.isoformat(), "mode": mode,
                  "passages": passages, "live_news_refresh": live_refresh, "xbrl": xbrl_meta, "disclaimer": DISCLAIMER}
        if not passages:
            return {**result, "answer": NOT_FOUND, "citations": [], "citations_valid": True}
        user = (f"Question{f' about {ticker}' if ticker else ''} (information available up to {t:%Y-%m-%d}):\n"
                f"{question}\n\nPassages:\n{format_passages(passages)}")
        messages = [SystemMessage(SYSTEM), HumanMessage(user)]
        text = self.llm.invoke(messages).content.strip()
        valid = {p["n"] for p in passages}
        bad = [n for n in cited_numbers(text) if n not in valid]
        if bad:                                                  # one correction round
            messages += [AIMessage(text), HumanMessage(
                f"Passages {bad} do not exist. Rewrite the answer citing only passages {sorted(valid)}.")]
            text = self.llm.invoke(messages).content.strip()
            bad = [n for n in cited_numbers(text) if n not in valid]
        by_n = {p["n"]: p for p in passages}
        citations = [{k: by_n[n].get(k) for k in ["n", "ticker", "evidence_scope", "form", "date", "section", "url"]}
                     for n in cited_numbers(text) if n in by_n]
        uncited = NOT_FOUND not in text and not citations
        return {**result, "answer": text, "citations": citations, "citations_valid": not bad and not uncited}


_DEFAULT = None


def answer(question: str, ticker: str | None = None, as_of=None, **kwargs) -> dict:
    """Module-level shortcut that reuses one Answerer per process."""
    global _DEFAULT
    if _DEFAULT is None:
        _DEFAULT = Answerer()
    return _DEFAULT.answer(question, ticker, as_of, **kwargs)
