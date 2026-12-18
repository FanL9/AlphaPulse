"""Phase 8 checks: figures, citations, sentence splitting and token accounting. No network and no LLM."""
from langchain_core.callbacks import get_usage_metadata_callback
from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage

from agents.evaluate import sentences
from agents.stage_eval import check_claim, figures, supported

SRC = {1: {"text": "Revenue was $115,795 million, up 12.5%, and 3,400 jobs were cut on Nov. 9.", "heading": ""}, 2: {"text": "Capital spending of $35.0 billion.", "heading": ""}}


def test_figures_ignore_dates_and_form_names():
    assert figures("On 2026-11-16 the 10-Q for Q3 2026 and Item 2.02, Nov. 13, 16 and 17 [4][5]") == []
    assert [f[0] for f in figures("$35B, 1.2 million and 7%")] == [35e9, 1.2e6, 7.0]


def test_units_and_rounding():
    table = figures(SRC[1]["text"])
    assert supported(figures("$115.8B")[0], table) and supported(figures("$115.8 billion")[0], table)
    assert not supported(figures("$116.8B")[0], table) and not supported(figures("12.6%")[0], table)


def test_figure_must_be_in_the_cited_passage():
    good = check_claim("Revenue was $115.8B, up 12.5% [1].", SRC, [])
    assert good["figures"] == good["figures_ok"] == 2 and good["bad_citations"] == 0
    wrong = check_claim("It will spend $35B [1].", SRC, [])
    assert wrong["figures_ok"] == 0 and wrong["figures_only_in_uncited_source"] == 1
    assert check_claim("Nothing to see [9].", SRC, [])["bad_citations"] == 1


def test_abbreviations_do_not_split_sentences():
    assert sentences("New U.S. export rules hit AMD. Shares fell on Nov. 16 [2]. Risk stays.") == ["New U.S. export rules hit AMD.", "Shares fell on Nov. 16 [2].", "Risk stays."]


def test_token_usage_is_collected_per_model():
    msg = AIMessage("ok", usage_metadata={"input_tokens": 10, "output_tokens": 3, "total_tokens": 13}, response_metadata={"model_name": "m"})
    with get_usage_metadata_callback() as usage:
        GenericFakeChatModel(messages=iter([msg])).invoke("x")
    assert usage.usage_metadata["m"]["total_tokens"] == 13
