import asyncio
import json
from types import SimpleNamespace

import pytest

from qr import config
from qr.budget import DRAFT_TAIL_MS, draft_expected_ms
from qr.config import DEFAULT_MS, HIGH_MS, LOW_MS
from qr.errors import ProviderError
from qr.index import BM25Index
from qr.pipeline import (
    APP_MODEL,
    FALLBACK_MODEL,
    Completion,
    ScriptedProvider,
    answer,
    validate_draft,
)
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


def run(
    corpus,
    script=(),
    *,
    question=QUESTION,
    budget_ms=HIGH_MS,
    clock=None,
    on_call=None,
    retrieval_ms=0,
):
    provider = ScriptedProvider(script, on_call=on_call)
    clock = Clock() if clock is None else clock
    index = BM25Index.build(corpus.chunks)

    def search(*args, **kwargs):
        clock.seconds += retrieval_ms / 1000
        return index.search(*args, **kwargs)

    result = asyncio.run(
        answer(
            question,
            budget_ms,
            corpus=corpus,
            index=SimpleNamespace(search=search),
            provider=provider,
            clock=clock,
        )
    )
    return result, provider.calls


def test_deadline_exceeded_mid_repair_returns_refusal(corpus):
    clock = Clock()

    def advance(request):
        assert request.timeout_ms == HIGH_MS - DRAFT_TAIL_MS
        if request.prompt == REPAIR_PROMPT:
            clock.seconds += (HIGH_MS - DRAFT_TAIL_MS + 1) / 1000

    result, calls = run(
        corpus,
        [completion({"claims": [GOOD, BAD]}), completion(GOOD)],
        clock=clock,
        on_call=advance,
    )
    assert len(calls) == 2
    assert calls[1].data["missing_words"] == ("snow",)
    assert result["usage"]["calls"] == 2
    assert result["counters"]["refused"]
    assert result["counters"]["refusal_reason"] == "deadline_exceeded"
    assert result["claims"][0]["reasons"] == ["deadline_exceeded"]
    assert result["elapsed_ms"] == HIGH_MS - DRAFT_TAIL_MS + 1


def test_retrieval_miss_returns_refusal(corpus):
    result, calls = run(corpus, question="xylophone")
    assert calls == []
    assert result["counters"]["refused"]
    assert result["counters"]["refusal_reason"] == "no_verified_claims"
    assert result["spans"] == []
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
        reason = "deadline_exceeded" if code == "timeout" else "provider_error"
        assert result["counters"]["refusal_reason"] == reason
        assert result["claims"][0]["reasons"] == [
            "deadline_exceeded" if code == "timeout" else code
        ]
        assert result["counters"]["finish_reason"] is None
        assert result["counters"]["draft_tokens"] is None
        assert result["counters"]["json_parsed"] is None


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
            completion(BAD),
        ],
    )
    assert len(calls) == 2
    assert result["counters"]["sentences_dropped"] == 1
    assert result["counters"]["quotes_verified"] == 2
    assert not result["counters"]["refused"]


def test_counters_add_up(corpus):
    result, calls = run(
        corpus,
        [completion({"claims": [GOOD, REORDERED, BAD]}), completion(GOOD)],
    )
    assert len(calls) == 2
    assert calls[1].data["reasons"] == ("missing_content",)
    assert "order_instruction" not in calls[1].data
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
    counters = result["counters"]
    expected = {
        "quotes_claimed": 3,
        "quotes_verified": 3,
        "sentences_dropped": 0,
        "flagged_shown": 0,
        "repairs_used": 1,
        "refused": False,
        "level": "L1",
        "level_ceiling": 1399,
        "max_tokens": 1399,
        "elapsed_ms": 0,
        "retrieval_elapsed_ms": 0,
        "finish_reason": "stop",
        "draft_tokens": 50,
        "json_parsed": True,
    }
    assert {key: counters[key] for key in expected} == expected
    draft, repair = counters["attempts"]
    assert counters["draft_attempts"] == [draft]
    assert [draft["kind"], repair["kind"]] == ["draft", "claim_repair"]
    for attempt in (draft, repair):
        assert attempt["predicted_ms_at_cap"] == draft_expected_ms(1399)
        assert attempt["predicted_ms"] == draft_expected_ms(50)
        assert attempt["elapsed_ms"] == 0
        assert attempt["latency_overrun"] is False
        assert attempt["finish_reason"] == "stop"
        assert attempt["json_parsed"] is True
    assert result["usage"] == {
        "model": APP_MODEL,
        "calls": 2,
        "tokens_in": 200,
        "tokens_out": 100,
        "est_cost_usd": pytest.approx(0.00009),
    }
    assert {APP_MODEL, FALLBACK_MODEL} <= PRICES.keys()
    assert cost(APP_MODEL, 1_000_000, 1_000_000) == pytest.approx(0.75)
    assert result["claims"] == [
        {**claim, "verified": True, "repaired": repaired, "flagged": False, "reasons": []}
        for claim, repaired in ((GOOD, False), (REORDERED, False), (GOOD, True))
    ]


def test_same_inputs_same_level(corpus):
    outside = {**GOOD, "source": "4.md"}
    third = {**GOOD, "source": "2.md"}
    script = [completion({"claims": [third, outside, GOOD, GOOD]})]

    def late_draft():
        clock = Clock()

        def advance(_request):
            clock.seconds += 3

        return run(corpus, script, budget_ms=DEFAULT_MS, clock=clock, on_call=advance)

    first, calls = late_draft()
    assert first == late_draft()[0]
    assert first["level"] == "L2"
    assert len(calls[0].data["spans"]) == len(first["claims"]) == 4
    assert first["claims"][0]["verified"]
    assert first["claims"][1]["flagged"]
    assert first["claims"][1]["reasons"] == ["source_not_in_candidates"]
    assert first["counters"]["flagged_shown"] == 1
    result, calls = run(corpus, budget_ms=53)
    assert not calls
    assert result["level"] == "L3"
    assert result["claims"][0]["sentence"] == "no time to answer"
    assert [row["source"] for row in result["claims"][1:]] == ["0.md", "1.md", "2.md"]
    assert result["counters"]["refusal_reason"] == "budget_too_low_for_contract"


def test_low_stop_admits_draft_below_ceiling_after_retrieval(corpus):
    result, calls = run(corpus, [completion({"claims": [GOOD]})], budget_ms=LOW_MS, retrieval_ms=14)
    assert len(calls) == 1
    assert calls[0].max_tokens == 243
    assert calls[0].timeout_ms == LOW_MS - 14 - DRAFT_TAIL_MS
    assert result["level"] == "L3"
    assert result["counters"]["level_ceiling"] == 247
    assert result["counters"]["max_tokens"] == 243
    assert result["counters"]["retrieval_elapsed_ms"] == 14
    assert result["counters"]["quotes_verified"] == 1


@pytest.mark.parametrize("fits", [True, False])
def test_first_attempt_enforces_contract_floor(corpus, fits):
    floor = config.MIN_ANSWER_TOKENS_3 + config.ENVELOPE_TOKENS
    retrieval_ms = LOW_MS - DRAFT_TAIL_MS - draft_expected_ms(floor) - (0.001 if fits else -0.001)
    result, calls = run(
        corpus, [completion({"claims": [GOOD]})], budget_ms=LOW_MS, retrieval_ms=retrieval_ms
    )
    counters = result["counters"]
    assert result["level"] == "L3"
    assert counters["level_ceiling"] == 247
    if fits:
        assert len(calls) == 1
        assert calls[0].max_tokens == counters["max_tokens"] == 240
        assert counters["quotes_verified"] == 1
        return
    assert not calls
    assert result["usage"]["calls"] == 0
    assert counters["refused"]
    assert counters["refusal_reason"] == "budget_too_low_for_contract"
    assert counters["max_tokens"] is counters["finish_reason"] is counters["draft_tokens"] is None
    assert counters["attempts"] == counters["draft_attempts"] == []
    assert len(result["spans"]) == 3


def test_unmeasured_envelope_refuses_without_a_call(corpus, monkeypatch):
    monkeypatch.setattr(config, "ENVELOPE_TOKENS", None)
    result, calls = run(corpus)
    assert not calls
    assert result["counters"]["refusal_reason"] == "draft_envelope_unmeasured"
    assert result["counters"]["max_tokens"] is None


def test_minimal_zero_claim_draft_matches_production_validator():
    assert validate_draft(json.loads('{"claims":[]}')) == []
    with pytest.raises(ProviderError, match="bad_json"):
        validate_draft({})


def test_flagged_only_draft_refuses(corpus):
    clock = Clock()

    def advance(_request):
        clock.seconds += 3

    result, calls = run(
        corpus, [completion({"claims": [BAD]})], budget_ms=DEFAULT_MS, clock=clock, on_call=advance
    )
    assert len(calls) == 1
    assert result["level"] == "L2"
    assert result["counters"]["quotes_verified"] == 0
    assert result["counters"]["refused"]
    assert result["counters"]["refusal_reason"] == "no_verified_claims"
    assert len(result["spans"]) == 3
    assert not any(row["flagged"] for row in result["claims"])


def test_truncated_draft_retries_at_affordable_cap_and_shares_repair_round(corpus):
    clock = Clock()

    def advance(_request):
        clock.seconds += 2.264

    truncated = Completion("length", '{"claims":[', 100, 1399)
    result, calls = run(
        corpus,
        [truncated, completion({"claims": [GOOD, BAD]})],
        budget_ms=HIGH_MS,
        clock=clock,
        on_call=advance,
    )
    assert len(calls) == 2
    assert [call.max_tokens for call in calls] == [1399, 730]
    assert calls[1].data == calls[0].data
    assert "complete JSON" in calls[1].prompt
    assert result["level"] == "L1"
    assert result["counters"]["repairs_used"] == 1
    assert result["counters"]["sentences_dropped"] == 1  # No round left to repair BAD.
    assert result["counters"]["quotes_verified"] == 1
    assert not result["counters"]["refused"]
    first, second = result["counters"]["draft_attempts"]
    assert first["level"] == second["level"] == "L1"
    assert first["finish_reason"] == "length"
    assert first["draft_tokens"] == calls[0].max_tokens
    assert not first["json_parsed"]
    assert second["finish_reason"] == "stop"
    assert second["json_parsed"]


@pytest.mark.parametrize(
    ("reply", "json_parsed", "reason"),
    [
        (Completion("stop", '{"claims":[', 100, 50), False, "draft_not_valid_json"),
        (completion({"claims": [{}]}), True, "draft_not_valid_json"),
        (completion({"claims": []}, finish="length"), True, "budget_too_low_for_contract"),
    ],
)
def test_invalid_draft_gets_at_most_one_repair_at_any_level(corpus, reply, json_parsed, reason):
    for budget_ms, level in [(LOW_MS, "L3"), (DEFAULT_MS, "L2"), (HIGH_MS, "L1")]:
        result, calls = run(corpus, [reply, reply], budget_ms=budget_ms)
        assert len(calls) == 2
        counters = result["counters"]
        assert counters["level"] == level
        assert counters["repairs_used"] == 1
        assert counters["quotes_claimed"] == counters["quotes_verified"] == 0
        assert counters["refusal_reason"] == reason
        assert counters["finish_reason"] == reply.finish_reason
        assert counters["draft_tokens"] == reply.tokens_out
        assert counters["json_parsed"] is json_parsed
        assert result["claims"][0]["reasons"] == [reason]
        assert len(result["spans"]) == 3


@pytest.mark.parametrize(
    ("stop", "first_cap", "repair_cap", "first_seconds"),
    [(LOW_MS, 247, 241, 0.02), (DEFAULT_MS, 808, 513, 1.0), (HIGH_MS, 1399, 730, 2.264)],
)
def test_claim_repair_uses_remaining_time(corpus, stop, first_cap, repair_cap, first_seconds):
    clock = Clock()

    def advance(request):
        if request.prompt != REPAIR_PROMPT:
            clock.seconds += first_seconds

    result, calls = run(
        corpus,
        [completion({"claims": [BAD]}), completion(GOOD)],
        budget_ms=stop,
        clock=clock,
        on_call=advance,
    )
    assert [call.max_tokens for call in calls] == [first_cap, repair_cap]
    assert calls[1].prompt == REPAIR_PROMPT
    assert result["counters"]["repairs_used"] == 1
    assert result["counters"]["quotes_verified"] == 1
    assert result["counters"]["attempts"][1]["max_tokens"] == repair_cap


def test_timeout_during_json_retry_preserves_first_finish_reason(corpus):
    clock = Clock()
    requests = []

    def advance(request):
        requests.append(request)
        if len(requests) == 2:
            raise TimeoutError

    result, calls = run(
        corpus,
        [Completion("length", '{"claims":[', 100, 50)],
        budget_ms=HIGH_MS,
        clock=clock,
        on_call=advance,
    )
    assert len(calls) == 2
    counters = result["counters"]
    assert counters["repairs_used"] == 1
    assert counters["refusal_reason"] == "deadline_exceeded"
    assert [a["finish_reason"] for a in counters["draft_attempts"]] == ["length", None]
    assert counters["json_parsed"] is None
    assert counters["attempts"][1]["predicted_ms"] is None
    assert counters["attempts"][1]["latency_overrun"] is None
    assert len(result["spans"]) == 3


@pytest.mark.parametrize(
    ("finish", "reason"),
    [("length", "budget_too_low_for_contract"), ("stop", "draft_not_valid_json")],
)
def test_unusable_draft_without_time_to_retry_refuses(corpus, finish, reason):
    clock = Clock()

    def advance(_request):
        clock.seconds += (HIGH_MS - 100) / 1000

    result, calls = run(
        corpus,
        [Completion(finish, '{"claims":[', 100, 50)],
        budget_ms=HIGH_MS,
        clock=clock,
        on_call=advance,
    )
    assert len(calls) == 1
    assert result["level"] == "L1"
    assert result["claims"][0]["reasons"] == [reason]
    assert result["counters"]["refused"]
    assert result["counters"]["refusal_reason"] == reason
    assert result["counters"]["repairs_used"] == 0
    assert len(result["spans"]) == 3


@pytest.mark.parametrize(("observed_ms", "overrun"), [(1150, False), (1151, True)])
def test_overrun_uses_actual_tokens_not_cap(corpus, monkeypatch, observed_ms, overrun):
    monkeypatch.setattr(config, "DRAFT_LATENCY_INTERCEPT_MS", 800)
    monkeypatch.setattr(config, "DRAFT_LATENCY_MS_PER_TOKEN", 1)
    monkeypatch.setattr(config, "DRAFT_LATENCY_RMSE_MS", 0)
    clock = Clock()

    def advance(_request):
        clock.seconds += observed_ms / 1000

    result, _ = run(
        corpus,
        [Completion("stop", json.dumps({"claims": [GOOD]}), 100, 200)],
        clock=clock,
        on_call=advance,
    )
    attempt = result["counters"]["attempts"][0]
    assert attempt["elapsed_ms"] == observed_ms
    assert attempt["predicted_ms"] == 1000
    assert attempt["predicted_ms_at_cap"] > observed_ms
    assert attempt["latency_overrun"] is overrun


def test_empty_claims_is_a_refusal(corpus):
    result, calls = run(corpus, [completion({"claims": []})])
    assert len(calls) == 1
    assert result["counters"]["refused"]
    assert result["counters"]["refusal_reason"] == "no_verified_claims"
    assert [span["source"] for span in result["spans"]] == ["0.md", "1.md", "2.md"]
    assert result["counters"]["quotes_claimed"] == 0
    assert result["claims"][0]["sentence"] == "the corpus does not support an answer"
    assert result["counters"]["level_ceiling"] == 1399
    assert result["counters"]["max_tokens"] == 1399
    assert result["counters"]["finish_reason"] == "stop"
    assert result["counters"]["draft_tokens"] == 50


def test_all_claims_dropped_is_a_refusal(corpus):
    absent = {**GOOD, "quote": "This quote never appears in the corpus."}
    result, calls = run(corpus, [completion({"claims": [absent]}), completion(absent)])
    assert len(calls) == 2
    assert result["counters"]["refused"]
    assert result["counters"]["refusal_reason"] == "no_verified_claims"
    assert result["counters"]["quotes_verified"] == 0
    assert result["counters"]["sentences_dropped"] == 1


@pytest.mark.parametrize(
    "repair",
    [
        completion({"quote": TEXT, "source": "0.md"}),
        completion({"sentence": TEXT, "source": "0.md"}),
        completion({"sentence": TEXT, "quote": TEXT}),
        Completion("stop", "drop", 100, 50),
    ],
)
def test_invalid_repair_consumes_round_and_refuses_without_verifying_it(corpus, repair):
    result, calls = run(corpus, [completion({"claims": [BAD]}), repair])
    counters = result["counters"]
    assert len(calls) == 2 and calls[-1].prompt == REPAIR_PROMPT
    assert counters["repairs_used"] == 1
    assert counters["quotes_verified"] == 0
    assert counters["sentences_dropped"] == 1
    assert counters["refused"] and counters["refusal_reason"] == "draft_not_valid_json"
    assert counters["attempts"][-1]["refusal_reason"] == "draft_not_valid_json"
