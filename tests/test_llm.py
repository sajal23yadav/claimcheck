"""The LLM backend against a fake OpenAI-compatible server. No key or network needed."""

import json

import httpx
import pytest

from claimcheck.verify import llm
from claimcheck.verify.base import Evidence, Label

CLAIM = "zinc lowers fasting glucose"
PASSAGES = [
    Evidence("p1", "PMC1", "Zinc lowered fasting glucose by 12% over eight weeks.", "neutral", 0.0),
    Evidence("p2", "PMC2", "Participants were recruited at two clinics.", "neutral", 0.0),
]


@pytest.fixture
def model(monkeypatch):
    """model(reply) makes the fake server answer with `reply` and returns the requests it saw."""
    monkeypatch.setenv("OPENAI_API_KEY", "test")
    seen = []

    def answer(reply, status=200):
        def post(url, **kw):
            seen.append({"url": url, **kw})
            text = reply if isinstance(reply, str) else json.dumps(reply)
            return httpx.Response(status, json={"choices": [{"message": {"content": text}}]})

        monkeypatch.setattr(httpx, "post", post)
        return seen

    return answer


def reply(
    label="SUPPORTED", quote="Zinc lowered fasting glucose by 12%", passage=1, stance="support"
):
    return {
        "label": label,
        "confidence": 0.9,
        "reasoning": "r",
        "evidence": [{"passage": passage, "quote": quote, "stance": stance}],
    }


def test_a_verbatim_quote_is_accepted_and_traced_to_its_paper(model):
    seen = model(reply())
    v = llm.verify(CLAIM, PASSAGES)
    assert v.label is Label.SUPPORTED and v.grounded and v.evidence[0].pmcid == "PMC1"
    assert seen[0]["json"]["temperature"] == 0
    assert all(p.quote in seen[0]["json"]["messages"][1]["content"] for p in PASSAGES)


def test_an_invented_quote_downgrades_the_verdict(model):
    model(reply(quote="Zinc cures diabetes in all patients."))
    v = llm.verify(CLAIM, PASSAGES)
    assert v.label is Label.NOT_ENOUGH_EVIDENCE and not v.evidence and not v.grounded
    assert "downgraded" in v.notes


def test_a_real_quote_credited_to_the_wrong_passage_does_not_count(model):
    model(reply(passage=2))
    assert llm.verify(CLAIM, PASSAGES).label is Label.NOT_ENOUGH_EVIDENCE


def test_json_wrapped_in_chatter_still_parses(model):
    model("Sure! Here you go:\n```json\n" + json.dumps(reply()) + "\n```")
    assert llm.verify(CLAIM, PASSAGES).label is Label.SUPPORTED


@pytest.mark.parametrize(
    "bad",
    [
        "I think it is true.",
        "{broken",
        {"label": "MAYBE"},
        {"confidence": 1},
        {"label": "SUPPORTED", "evidence": [{"passage": "one", "quote": "x"}]},
    ],
)
def test_a_malformed_reply_is_never_a_verdict(model, bad):
    model(bad)
    v = llm.verify(CLAIM, PASSAGES)
    assert v.label is Label.NOT_ENOUGH_EVIDENCE and v.confidence == 0.0


def test_a_missing_key_and_a_server_error_say_so(model, monkeypatch):
    model("oops", status=500)
    with pytest.raises(llm.LLMUnavailable, match="500"):
        llm.verify(CLAIM, PASSAGES)
    monkeypatch.delenv("OPENAI_API_KEY")
    with pytest.raises(llm.LLMUnavailable, match="not set"):
        llm.verify(CLAIM, PASSAGES)
