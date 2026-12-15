import asyncio
import json

import pytest

from qr.errors import ProviderError
from qr.index import BM25Index
from qr.pipeline import APP_MODEL, FALLBACK_MODEL, Completion, ScriptedProvider, answer
from qr.prices import PRICES, cost
from qr.prompts import REPAIR_PROMPT
from qr.types import Chunk, Corpus

QUESTION = "What do harbor pilots record?"
TEXT = "Harbor pilots record tide readings before the evening ferry departs."
GOOD = {"sentence": TEXT, "quote": TEXT, "source": "0.md"}
BAD = {**GOOD, "sentence": "Harbor pilots record snow readings before the evening ferry departs."}
REORDERED = {
    **GOOD,
    "sentence": "The evening ferry departs before harbor pilots record tide readings.",
}


@pytest.fixture
def corpus():
    chunks = tuple(Chunk(str(i), f"{i}.md", f"Harbor {i}", TEXT, TEXT) for i in range(5))
    pages = {chunk.page_path: chunk.text for chunk in chunks}
    return Corpus(pages, pages, chunks)


class Clock:
    def __init__(self):
        self.seconds = 0.0

    def __call__(self):
        return self.seconds


def completion(value, *, finish="stop"):
    return Completion(finish, json.dumps(value), 100, 50)


def run(corpus, script=(), *, question=QUESTION, budget_ms=1200, clock=None, on_call=None):
    provider = ScriptedProvider(script, on_call=on_call)
    result = asyncio.run(
        answer(
            question,
            budget_ms,
            corpus=corpus,
            index=BM25Index.build(corpus.chunks),
            provider=provider,
            clock=Clock() if clock is None else clock,
        )
    )
    return result, provider.calls


def test_budget_exhausted_mid_repair_keeps_verified_claims(corpus):
    clock = Clock()

    def advance(request):
        if request.prompt == REPAIR_PROMPT:
            clock.seconds += 1.05

    result, calls = run(
        corpus,
        [completion({"claims": [GOOD, BAD]}), completion(GOOD)],
        clock=clock,
        on_call=advance,
    )
    assert len(calls) == 2
    assert calls[1].data["missing_words"] == ("snow",)
    assert [row["sentence"] for row in result["claims"]] == [TEXT]
    assert result["counters"]["sentences_dropped"] == 1
    assert result["usage"]["calls"] == 2
    assert not result["counters"]["refused"]
    assert result["elapsed_ms"] == 1050


def test_retrieval_miss_returns_refusal(corpus):
    result, calls = run(corpus, question="xylophone")
    assert calls == []
    assert result["counters"]["refused"]
    assert result["claims"][0]["sentence"] == "the corpus does not support an answer"
    assert result["counters"]["quotes_claimed"] == 0


def test_empty_corpus_returns_refusal():
    result, calls = run(Corpus({}, {}, ()))
    assert not calls
    assert result["counters"]["refused"]
    assert result["usage"]["calls"] == 0


def test_provider_error_returns_refusal_with_code(corpus):
    for code, status in (
        ("auth", 401),
        ("not_found", 404),
        ("rate_limit", 429),
        ("timeout", None),
        ("server", 500),
        ("bad_json", None),
    ):
        error = ProviderError(code, status)
        result, calls = run(corpus, [error])
        assert error.status == status
        assert len(calls) == 1
        assert result["counters"]["refused"]
        assert result["claims"][0]["reasons"] == [code]


def test_all_claims_dropped_becomes_refusal(corpus):
    result, calls = run(corpus, [completion({"claims": [BAD]}), completion(BAD)])
    assert len(calls) == 2
    assert result["counters"]["sentences_dropped"] == 1
    assert result["counters"]["refused"]
    assert BAD["sentence"] not in [row["sentence"] for row in result["claims"]]
    assert [(row["source"], row["sentence"]) for row in result["claims"][1:]] == [
        (f"{i}.md", f"Harbor {i}") for i in range(3)
    ]
    result, calls = run(
        corpus,
        [
            completion({"claims": [GOOD, BAD, REORDERED]}),
            Completion("stop", "drop", 100, 50),
            completion(REORDERED),
        ],
    )
    assert len(calls) == 3
    assert result["counters"]["sentences_dropped"] == 2
    assert result["counters"]["quotes_verified"] == 1
    assert result["counters"]["refused"]


def test_counters_add_up(corpus):
    result, calls = run(
        corpus, [completion({"claims": [GOOD, REORDERED, BAD]}), completion(GOOD), completion(BAD)]
    )
    assert len(calls) == 3
    assert calls[1].data["reasons"] == ("word_order",)
    assert calls[1].data["order_instruction"]
    assert len(calls[1].data["spans"]) == 3
    assert set(result) == {
        "question",
        "budget_ms",
        "level",
        "elapsed_ms",
        "claims",
        "counters",
        "usage",
        "version",
    }
    assert set(result["version"]) == {"app", "commit", "questions_sha256"}
    assert result["counters"] == {
        "quotes_claimed": 3,
        "quotes_verified": 2,
        "sentences_dropped": 1,
        "flagged_shown": 0,
        "repairs_used": 2,
        "refused": False,
    }
    assert result["usage"] == {
        "model": APP_MODEL,
        "calls": 3,
        "tokens_in": 300,
        "tokens_out": 150,
        "est_cost_usd": pytest.approx(0.000135),
    }
    assert {APP_MODEL, FALLBACK_MODEL} <= PRICES.keys()
    assert cost(APP_MODEL, 1_000_000, 1_000_000) == pytest.approx(0.75)
    assert result["claims"] == [
        {**GOOD, "verified": True, "repaired": repaired, "flagged": False, "reasons": []}
        for repaired in (False, True)
    ]


def test_same_inputs_same_level(corpus):
    outside = {**GOOD, "source": "4.md"}
    third = {**GOOD, "source": "2.md"}
    script = [completion({"claims": [third, outside, GOOD, GOOD]})]
    for budget_ms, level, context_count, claim_count in (
        (250, "L2", 4, 4),
        (150, "L3", 4, 3),
        (100, "L4", 2, 1),
    ):
        first, calls = run(corpus, script, budget_ms=budget_ms)
        assert first == run(corpus, script, budget_ms=budget_ms)[0]
        assert first["level"] == level
        assert len(calls[0].data["spans"]) == context_count
        assert len(first["claims"]) == claim_count
        assert first["claims"][0]["verified"]  # L4 still allows all four retrieved paths.
        if claim_count > 1:
            assert first["claims"][1]["flagged"]
            assert first["claims"][1]["reasons"] == ["source_not_in_candidates"]
            assert first["counters"]["flagged_shown"] == 1
    result, calls = run(corpus, budget_ms=53)
    assert not calls
    assert result["level"] == "L5"
    assert result["claims"][0]["sentence"] == "no time to answer"
    assert [row["source"] for row in result["claims"][1:]] == ["0.md", "1.md", "2.md"]


def test_truncated_draft_retries_at_two_claims(corpus):
    truncated = completion({"claims": []}, finish="length")
    result, calls = run(corpus, [truncated, completion({"claims": [GOOD] * 3})])
    assert len(calls) == 2
    assert calls[1].max_tokens == 180
    assert "two claims" in calls[1].prompt
    assert result["counters"]["quotes_verified"] == 2
    assert not result["counters"]["refused"]
    result, calls = run(corpus, [truncated, truncated])
    assert len(calls) == 2
    assert result["claims"][0]["reasons"] == ["bad_json"]
    assert not result["counters"]["refused"]


def test_empty_claims_with_stop_is_a_refusal(corpus):
    result, calls = run(corpus, [completion({"claims": []})])
    assert len(calls) == 1
    assert result["counters"]["refused"]
    assert result["counters"]["quotes_claimed"] == 0
    assert result["claims"][0]["sentence"] == "the corpus does not support an answer"
