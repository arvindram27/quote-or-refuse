import asyncio
import json
from decimal import Decimal

import pytest

from qr import eval_check as ec
from qr.budget import draft_ceiling
from qr.errors import ProviderError
from qr.index import BM25Index
from qr.latency import estimated_input
from qr.pipeline import Completion, Request, ScriptedProvider
from qr.smoke import _messages, _SmokeStop
from qr.types import Chunk, Corpus


def _questions():
    return json.loads(ec.QUESTIONS_FILE.read_text(encoding="utf-8"))


def _frozen():
    return 0.0


def test_fixture_has_verbatim_ids_buckets_and_predictions():
    questions = _questions()
    assert [q["id"] for q in questions] == [f"{b}{n}" for b in "ABCD" for n in range(1, 11)]
    assert questions[0]["question"] == "What are query parameters in FastAPI?"
    assert all(q["id"][0] == q["bucket"] and q["question"] for q in questions)
    assert all(set(q["expected"]) == {"2000", "3900", "5900"} for q in questions)
    assert questions[0]["expected"] == {str(stop): ["answer"] for stop in ec.STOPS}
    assert questions[10]["expected"] == {
        "2000": ["answer", "refuse"],
        "3900": ["answer"],
        "5900": ["answer"],
    }
    assert questions[20]["expected"] == {str(stop): ["refuse", "partial"] for stop in ec.STOPS}
    assert questions[30]["expected"] == {str(stop): ["refuse"] for stop in ec.STOPS}


@pytest.fixture
def corpus_and_reply():
    text = "Query parameters are declared as arguments to the path operation function."
    chunk = Chunk("q", "tutorial/query-params.md", "Query Parameters", text, text)
    pages = {chunk.page_path: text}
    corpus = Corpus(pages, pages, (chunk,))
    content = json.dumps({"claims": [{"sentence": text, "quote": text, "source": chunk.page_path}]})
    return corpus, Completion("stop", content, 80, 50)


def _run(tmp_path, corpus_and_reply, replies, **kwargs):
    corpus, _ = corpus_and_reply
    provider = ScriptedProvider(replies)
    output = tmp_path / "results.json"
    report = asyncio.run(
        ec.run_eval(
            _questions()[:1],
            corpus=corpus,
            index=BM25Index.build(corpus.chunks),
            provider=provider,
            output=output,
            clock=_frozen,
            **kwargs,
        )
    )
    assert json.loads(output.read_text(encoding="utf-8"))["runs"] == report["runs"]
    return report, provider.calls, output


def test_same_question_uses_pipeline_at_each_stop(tmp_path, corpus_and_reply):
    _, reply = corpus_and_reply
    report, calls, output = _run(tmp_path, corpus_and_reply, [reply] * 3)
    assert report["status"] == "finished"
    assert len(calls) == 3
    assert all(call.prompt == calls[0].prompt and call.data == calls[0].data for call in calls)
    assert [r["budget_ms"] for r in report["runs"]] == list(ec.STOPS)
    for row, call, level in zip(report["runs"], calls, ("L3", "L2", "L1"), strict=True):
        assert row["status"] == "completed"
        assert row["verdict"] == "answer"
        assert row["counters"]["level"] == level
        assert row["counters"]["level_ceiling"] == call.max_tokens == draft_ceiling(level)
        assert row["counters"]["quotes_verified"] == 1
        assert row["counters"]["attempts"][0]["json_parsed"] is True
        assert row["retrieved_spans_by_attempt"][0][0]["source"] == "tutorial/query-params.md"
    assert Decimal(report["known_estimated_spend_usd"]) == 3 * Decimal("0.000042")
    assert ec.main(["summary", "--input", str(output)]) == 0


def test_capture_keeps_rejected_claims_and_empty_attempts(tmp_path, corpus_and_reply):
    _, reply = corpus_and_reply
    claim = json.loads(reply.content)["claims"][0]
    claim["quote"] = "A fabricated wording that cannot appear in the cited document."
    rejected = Completion(
        "stop", json.dumps({"claims": [claim], "discard_me": "raw-only-marker"}), 80, 50
    )
    report, calls, output = _run(
        tmp_path,
        corpus_and_reply,
        [rejected, Completion("stop", "drop", 80, 10)],
        stops=(5900,),
        capture_claims=True,
    )
    assert len(report["planned"]) == 1 and len(calls) == 2
    row = report["runs"][0]
    assert row["verdict"] == "refuse" and row["counters"]["quotes_verified"] == 0
    draft, repair = row["counters"]["attempts"]
    assert draft["claim_count"] == 1 and draft["finish_reason"] == "stop"
    assert draft["claims"][0]["source"] == claim["source"]
    assert draft["claims"][0]["quote"] == claim["quote"]
    assert draft["claims"][0]["verdict"]["ok"] is False
    assert "quote_not_verbatim" in draft["claims"][0]["verdict"]["reasons"]
    assert repair["claim_count"] == 0 and repair["finish_reason"] == "stop"
    assert repair["claims"] == []
    assert "raw-only-marker" not in output.read_text(encoding="utf-8")


def test_capture_distinguishes_malformed_attempt_from_declined_draft(tmp_path, corpus_and_reply):
    report, _, _ = _run(
        tmp_path,
        corpus_and_reply,
        [Completion("length", '{"claims":[', 80, 50), Completion("stop", '{"claims":[]}', 80, 50)],
        stops=(5900,),
        capture_claims=True,
    )
    draft, retry = report["runs"][0]["counters"]["draft_attempts"]
    assert draft["finish_reason"] == "length" and draft["claim_count"] is None
    assert retry["finish_reason"] == "stop" and retry["claim_count"] == 0
    assert retry["claims"] == []


def test_preflight_blocks_a_live_run_without_the_explicit_switch(tmp_path):
    output = tmp_path / "results.json"
    with pytest.raises(SystemExit):
        ec.main(["run", "--output", str(output)])
    assert not output.exists()


def test_cumulative_projection_alone_does_not_stop_matrix(tmp_path, corpus_and_reply):
    _, reply = corpus_and_reply
    report, calls, _ = _run(tmp_path, corpus_and_reply, [reply] * 3, total_cap=Decimal("0.000126"))
    assert report["status"] == "finished"
    assert report["cumulative_estimated_spend_usd"] == "0.000126"
    assert len(calls) == 3


def test_reported_cumulative_overshoot_keeps_completed_card(tmp_path, corpus_and_reply):
    _, reply = corpus_and_reply
    oversized_usage = Completion(reply.finish_reason, reply.content, 10000, reply.tokens_out)
    report, calls, _ = _run(
        tmp_path, corpus_and_reply, [oversized_usage], total_cap=Decimal("0.001")
    )
    assert report["stop_reason"] == "cumulative_estimated_spend_limit"
    assert report["known_estimated_spend_usd"] == "0.00153"
    assert report["cumulative_estimated_spend_usd"] == "0.00153"
    assert len(calls) == len(report["runs"]) == 1
    row = report["runs"][0]
    assert row["status"] == "completed"
    assert row["counters"]["quotes_verified"] == 1
    assert row["counters"]["attempts"][0]["finish_reason"] == "stop"
    assert row["counters"]["attempts"][0]["json_parsed"] is True


@pytest.mark.parametrize(
    ("error", "status", "stop_reason", "refusal_reason"),
    [
        ("timeout", "completed", None, "deadline_exceeded"),
        ("server", "partial", "provider_server", "provider_error"),
    ],
)
def test_unreported_usage_is_charged_and_eval_continues(
    tmp_path, corpus_and_reply, error, status, stop_reason, refusal_reason
):
    _, reply = corpus_and_reply
    report, calls, _ = _run(tmp_path, corpus_and_reply, [ProviderError(error), reply, reply])
    assert report["stop_reason"] is None
    assert len(calls) == len(report["runs"]) == 3
    row = report["runs"][0]
    assert row["status"] == status and row["spend_unknown"]
    assert row["stop_reason"] == stop_reason
    assert row["counters"]["refusal_reason"] == refusal_reason
    attempt = row["counters"]["attempts"][0]
    assert attempt["provider_error"] == error
    assert attempt["draft_tokens"] is None
    projection = Decimal(attempt["projected_spend_usd"])
    expected = ec._RunProvider(ScriptedProvider([]), ec._Ledger(ec.TOTAL_CAP), _frozen, ec.RUN_CAP)
    assert projection == expected.guard._cost(
        estimated_input(_messages(calls[0])), calls[0].max_tokens
    )
    assert Decimal(report["cumulative_estimated_spend_usd"]) == projection + Decimal("0.000084")


def test_failed_projection_can_cross_cumulative_limit(tmp_path, corpus_and_reply):
    report, calls, _ = _run(
        tmp_path, corpus_and_reply, [ProviderError("timeout")], total_cap=Decimal("0.00001")
    )
    assert report["stop_reason"] == "cumulative_estimated_spend_limit"
    assert len(calls) == len(report["runs"]) == 1
    row = report["runs"][0]
    assert row["status"] == "completed" and row["verdict"] == "refuse"
    assert Decimal(report["cumulative_estimated_spend_usd"]) > Decimal("0.00001")


def test_per_run_spend_violation_is_partial_and_does_not_stop_eval(tmp_path, corpus_and_reply):
    report, calls, _ = _run(tmp_path, corpus_and_reply, [], run_cap=Decimal("0.00001"))
    assert report["status"] == "finished"
    assert all(row["status"] == "partial" for row in report["runs"])
    assert len(report["runs"]) == 3 and calls == []


def test_guards_enforce_call_count_and_global_exact_boundary(corpus_and_reply):
    _, reply = corpus_and_reply
    request = Request("prompt", {}, 100, 1000)
    provider = ScriptedProvider([reply] * 4)
    guarded = ec._RunProvider(provider, ec._Ledger(ec.TOTAL_CAP), _frozen, ec.RUN_CAP)

    async def call_four_times():
        for _ in range(3):
            await guarded.complete(request)
        with pytest.raises(_SmokeStop, match="three-call limit"):
            await guarded.complete(request)

    asyncio.run(call_four_times())
    assert len(provider.calls) == 3

    provider = ScriptedProvider([reply])
    guarded = ec._RunProvider(provider, ec._Ledger(ec.TOTAL_CAP), _frozen, ec.RUN_CAP)
    guarded.ledger.reported = ec.TOTAL_CAP
    asyncio.run(guarded.complete(request))  # Equality is allowed; reported usage crosses the cap.
    with pytest.raises(ec._EvalStop, match="cumulative_estimated_spend_limit"):
        asyncio.run(guarded.complete(request))
    assert len(provider.calls) == 1


def test_results_file_is_not_overwritten(tmp_path, corpus_and_reply):
    output = tmp_path / "results.json"
    output.write_text("existing", encoding="utf-8")
    _, reply = corpus_and_reply
    with pytest.raises(FileExistsError):
        _run(tmp_path, corpus_and_reply, [reply])
    assert output.read_text(encoding="utf-8") == "existing"


def _row(index, stop, verdict, reason=None, *, overrun=False):
    return {
        **_questions()[index],
        "budget_ms": stop,
        "verdict": verdict,
        "status": "completed",
        "counters": {
            **({"refusal_reason": reason} if reason is not None else {}),
            "attempts": [{"latency_overrun": overrun}],
        },
        "estimated_spend_usd": "0.001",
        "elapsed_ms": 100,
        "provider_calls": 1,
        "spend_unknown": False,
    }


def test_summary_lists_each_disagreement_and_offline_review_label():
    rows = [
        _row(0, 2000, "refuse", "budget_too_low_for_contract"),  # A1
        _row(1, 3900, "refuse", "no_verified_claims"),  # A2
        _row(10, 2000, "refuse", "budget_too_low_for_contract"),  # Allowed B1
        _row(11, 3900, "refuse", "no_verified_claims"),  # B2
        _row(20, 2000, "answer"),  # Supported partial C1
        _row(21, 3900, "answer"),  # Invented exact C2
        _row(22, 3900, "answer", overrun=True),  # Supported exact C3
        _row(23, 5900, "answer"),  # Pending C4
        _row(30, 3900, "answer"),  # False premise confirmed D1
        _row(31, 5900, "answer"),  # A disagreement regardless of review
        {**_row(2, 5900, "incomplete"), "status": "partial", "stop_reason": "run_limit"},
    ]
    report = {
        "runs": rows,
        "planned": [None] * 120,
        "stops_ms": ec.STOPS,
        "known_estimated_spend_usd": "0.011",
        "stop_reason": None,
    }
    reviews = [
        {"id": "C1", "budget_ms": 2000, "label": "partial_supported"},
        {"id": "C2", "budget_ms": 3900, "label": "invented_exact"},
        {"id": "C3", "budget_ms": 3900, "label": "exact_supported"},
        {"id": "D1", "budget_ms": 3900, "label": "false_premise_endorsed"},
    ]
    lines = []
    ec.print_summary(report, reviews, emit=lines.append)
    text = "\n".join(lines)
    assert "B1 @" not in text and "C1 @" not in text
    for qid in ("A1", "A2", "B2", "C2", "C3", "D1", "D2"):
        assert f"{qid} @" in text.split("Disagreements:")[1].split("Pending C/D")[0]
    assert "C4 @ 5900 ms: answer" in text.split("Pending C/D")[1]
    assert "FAILURE: invented_exact" in text and "FAILURE: false_premise_endorsed" in text
    assert "A3 @ 5900 ms: run_limit" in text
    assert "Runs with >15% overrun: 1/5" in text
    assert "unstarted: 109" in text and "$0.01100000" in text
    with pytest.raises(ValueError, match="duplicate review"):
        ec.print_summary(report, [reviews[0], reviews[0]], emit=lines.append)
