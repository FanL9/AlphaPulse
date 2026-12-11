"""LLM access through LangChain, configured only in .env so the provider can be changed later.

Example .env entries (one provider):
    LLM_PROVIDER=deepseek            # openai | deepseek | anthropic | google_genai | ...
    LLM_MODEL_DEEP=...               # model for planning, hypotheses and reflection
    LLM_MODEL_FAST=...               # model for writing formulas (defaults to LLM_MODEL_DEEP)
    LLM_STRUCTURED_DEEP=json_mode    # how structured answers are requested: function_calling (default)
    LLM_STRUCTURED_FAST=...          #   or json_mode (needed by reasoning models that cannot be forced
                                     #   to call a tool, e.g. deepseek-reasoner)
    LLM_API_KEY=...
    LLM_BASE_URL=...                 # only for OpenAI-compatible endpoints
"""
import os

from langchain.chat_models import init_chat_model


def describe() -> dict:
    return {"provider": os.getenv("LLM_PROVIDER"), "deep_model": os.getenv("LLM_MODEL_DEEP"),
            "fast_model": os.getenv("LLM_MODEL_FAST") or os.getenv("LLM_MODEL_DEEP"),
            "structured": {t: structured_method(t) for t in ("deep", "fast")}}


def structured_method(tier: str) -> str:
    return os.getenv(f"LLM_STRUCTURED_{tier.upper()}") or "function_calling"


def get_llm(tier: str = "deep"):
    provider = os.getenv("LLM_PROVIDER")
    model = os.getenv(f"LLM_MODEL_{tier.upper()}") or os.getenv("LLM_MODEL_DEEP")
    if not provider or not model:
        raise RuntimeError("No LLM configured: set LLM_PROVIDER and LLM_MODEL_DEEP (and the API key) in .env")
    kwargs = {"temperature": float(os.getenv("LLM_TEMPERATURE", 0.7))}
    if os.getenv("LLM_API_KEY"):
        kwargs["api_key"] = os.getenv("LLM_API_KEY")
    if os.getenv("LLM_BASE_URL"):
        kwargs["base_url"] = os.getenv("LLM_BASE_URL")
    return init_chat_model(model, model_provider=provider, **kwargs)
