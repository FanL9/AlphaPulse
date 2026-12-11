"""Helpers shared by the online agents: LLM tiers from .env, structured calls, citations, confidence levels."""
from __future__ import annotations

import json
import re

import rag.config  # noqa: F401  (loads .env and puts data_pipeline on sys.path)
from langchain_core.messages import HumanMessage, SystemMessage

CONFIDENCE = ["low", "medium", "high"]
_CITE = re.compile(r"\[(\d+(?:\s*[,;]\s*\d+)*)\]")


def get_llm(tier: str, temperature: float | None = 0.1):
    from research.factor_agent.llm import get_llm as _get
    llm = _get(tier)
    if temperature is None:
        return llm
    try:
        return llm.model_copy(update={"temperature": temperature})
    except Exception:
        return llm


LAST_USAGE: dict = {}                                # token usage of the latest ask() call (all its attempts)


def _add_usage(raw) -> None:
    u = getattr(raw, "usage_metadata", None) or {}
    cached = (u.get("input_token_details") or {}).get("cache_read") or 0
    for k, v in {"input": u.get("input_tokens") or 0, "cached_input": cached,
                 "output": u.get("output_tokens") or 0}.items():
        LAST_USAGE[k] = LAST_USAGE.get(k, 0) + int(v)


def ask(llm, tier: str, system: str, schema, prompt: str):
    """Structured answer as a pydantic object (None if it cannot be parsed after one retry). Reasoning models
    that cannot be forced to call a tool (LLM_STRUCTURED_<TIER>=json_mode) get the JSON schema in the prompt."""
    from research.factor_agent.llm import structured_method
    method = structured_method(tier)
    if method == "json_mode":
        system += ("\n\nReply with one JSON object only (no markdown), following this JSON schema:\n"
                   + json.dumps(schema.model_json_schema()))
    runnable = llm.with_structured_output(schema, method=method, include_raw=True)
    messages = [SystemMessage(system), HumanMessage(prompt)]
    LAST_USAGE.clear()
    for _ in range(2):
        try:
            out = runnable.invoke(messages)
        except Exception as e:                       # provider-side refusal of a malformed answer
            out = {"parsed": None, "parsing_error": e}
        _add_usage(out.get("raw"))
        if out.get("parsed") is not None:
            return out["parsed"]
        messages.append(HumanMessage(f"Your answer could not be parsed ({str(out.get('parsing_error'))[:300]}). "
                                     "Answer again using exactly the requested structure."))
    return None


def cited(text: str) -> set[int]:
    return {int(n) for group in _CITE.findall(text or "") for n in re.split(r"[,;]", group)}


def strip_citations(text: str, valid: set[int]) -> str:
    """Remove citation numbers that are not in `valid` (and brackets left empty)."""
    def fix(m):
        keep = [n.strip() for n in re.split(r"[,;]", m.group(1)) if int(n) in valid]
        return f"[{']['.join(keep)}]" if keep else ""
    return re.sub(r"\s+([.,;])", r"\1", _CITE.sub(fix, text or ""))


def renumber(text: str, mapping: dict[int, int]) -> str:
    def fix(m):
        return "".join(f"[{mapping.get(int(n), int(n))}]" for n in re.split(r"[,;]", m.group(1)))
    return _CITE.sub(fix, text or "")


def lowest(*levels: str | None) -> str:
    return min((lv for lv in levels if lv in CONFIDENCE), key=CONFIDENCE.index, default="low")
