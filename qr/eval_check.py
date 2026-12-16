"""Run the approved question matrix or summarize a saved eval without network access."""

import argparse
import asyncio
import json
import os
import statistics
import tempfile
import time
from collections import Counter
from decimal import Decimal
from pathlib import Path

import quotecheck
from qr import smoke
from qr.budget import Budget, draft_ceiling, draft_expected_ms
from qr.config import DEFAULT_MS, HIGH_MS, LOW_MS
from qr.corpus import load_corpus
from qr.errors import ProviderError
from qr.index import BM25Index
from qr.latency import estimated_input, provider_key
from qr.pipeline import ROOT, Request, _claim, answer
from qr.prompts import REPAIR_PROMPT

STOPS = (LOW_MS, DEFAULT_MS, HIGH_MS)
QUESTIONS_FILE = ROOT / "eval" / "questions.json"
RUN_CAP = Decimal("0.02")
TOTAL_CAP = Decimal("0.50")
CALL_CAP = 3
REVIEW_LABELS = {
    "C": {"partial_supported", "exact_supported", "invented_exact"},
    "D": {"false_premise_endorsed", "not_endorsed"},
}


class _EvalStop(Exception):
    """The cumulative spend guard has stopped the eval."""


class _Ledger:
    def __init__(self, cap):
        self.cap = cap
        self.reported = Decimal(0)
        self.projected_failures = Decimal(0)

    @property
    def spent(self):
        return self.reported + self.projected_failures


class _ObservedProvider:
    """Capture actual provider attempts and evidence, including on incomplete runs."""

    def __init__(self, provider, clock, *, capture_claims=False):
        self.provider = provider
        self.model = provider.model
        self.expected_draft_ms = provider.expected_draft_ms
        self.clock = clock
        self.capture_claims = capture_claims
        self.attempts = []
        self.evidence = []

    async def complete(self, request: Request):
        kind = (
            "claim_repair"
            if request.prompt == REPAIR_PROMPT
            else ("draft_retry" if self.attempts else "draft")
        )
        self.evidence.append(request.data.get("spans", []))
        attempt = {
            "kind": kind,
            "max_tokens": request.max_tokens,
            "finish_reason": None,
            "draft_tokens": None,
            "json_parsed": None,  # Only the pipeline can report whether it parsed this reply.
            "predicted_ms_at_cap": draft_expected_ms(request.max_tokens),
            "predicted_ms": None,
            "latency_overrun": None,
        }
        if self.capture_claims:
            attempt.update(claim_count=None, claims=None)
        self.attempts.append(attempt)
        started = self.clock()
        try:
            reply = await self.provider.complete(request)
        except ProviderError as exc:
            attempt["provider_error"] = exc.code
            raise
        finally:
            elapsed = (self.clock() - started) * 1000
            attempt["elapsed_ms"] = round(elapsed, 3)
        predicted = draft_expected_ms(reply.tokens_out)
        attempt.update(
            finish_reason=reply.finish_reason,
            tokens_in=reply.tokens_in,
            draft_tokens=reply.tokens_out,
            predicted_ms=predicted,
            latency_overrun=elapsed > 1.15 * predicted,
        )
        if self.capture_claims:
            claims = _structured_claims(reply.content, kind)
            attempt.update(claim_count=None if claims is None else len(claims), claims=claims)
        return reply


def _structured_claims(content, kind):
    """Extract structured claim fields only; never retain the wire response."""
    if kind == "claim_repair" and content.strip() == "drop":
        return []
    try:
        body = json.loads(content)
    except (TypeError, ValueError):
        return None
    if not isinstance(body, dict):
        return None
    rows = [body] if kind == "claim_repair" else body.get("claims")
    if not isinstance(rows, list):
        return None
    return [
        {
            key: row[key] if isinstance(row, dict) and isinstance(row.get(key), str) else None
            for key in ("sentence", "quote", "source")
        }
        for row in rows
    ]


def _check_captured_claims(observed, pages):
    """Replay the same verifier on captured fields, outside the pipeline's timed path."""
    if not observed.evidence:
        return
    allowed = frozenset(span["source"] for span in observed.evidence[0])
    candidates = {source: pages[source] for source in allowed if source in pages}
    for attempt in observed.attempts:
        for row in attempt["claims"] or ():
            try:
                claim = _claim(row)
            except ProviderError:
                row["verdict"] = {"ok": None, "reasons": ["invalid_claim_schema"]}
                continue
            verdict = quotecheck.verify(claim, candidates, allowed)
            row["verdict"] = {"ok": verdict.ok, "reasons": list(verdict.reasons)}


class _RunProvider:
    def __init__(self, provider, ledger, clock, run_cap, *, capture_claims=False):
        self.observed = _ObservedProvider(provider, clock, capture_claims=capture_claims)
        self.guard = smoke._SpendGuard(self.observed, run_cap, live=True)
        self.model = self.guard.model
        self.expected_draft_ms = self.guard.expected_draft_ms
        self.ledger = ledger
        self.projected_failures = Decimal(0)

    async def complete(self, request: Request):
        if self.ledger.spent > self.ledger.cap:
            raise _EvalStop("cumulative_estimated_spend_limit")
        guard = self.guard
        before = guard.spent
        before_calls = guard.calls
        projected = guard._cost(estimated_input(smoke._messages(request)), request.max_tokens)
        try:
            return await guard.complete(request)
        finally:
            self.ledger.reported += guard.spent - before
            if guard.error and guard.calls > before_calls:
                self.projected_failures += projected
                self.ledger.projected_failures += projected
                self.observed.attempts[-1]["projected_spend_usd"] = str(projected)


async def _run_question(
    question, stop, *, corpus, index, provider, ledger, clock, run_cap, capture_claims
):
    run_provider = _RunProvider(provider, ledger, clock, run_cap, capture_claims=capture_claims)
    result = None
    reason = halt = None
    started = clock()
    try:
        result = await answer(
            question["question"],
            stop,
            corpus=corpus,
            index=index,
            provider=run_provider,
            clock=clock,
        )
    except _EvalStop as exc:
        halt = reason = str(exc)
    except smoke._SmokeStop as exc:
        reason = str(exc)
    guard = run_provider.guard
    deadline_refusal = (
        result is not None and result["counters"].get("refusal_reason") == "deadline_exceeded"
    )
    if guard.error and not deadline_refusal:
        reason = f"provider_{guard.error}"
    if ledger.spent > ledger.cap:
        halt = "cumulative_estimated_spend_limit"
    observed = run_provider.observed
    if capture_claims:
        _check_captured_claims(observed, corpus.pages)
    if result is None:
        level = Budget(stop, clock).level()
        counters = {
            "level": level,
            "level_ceiling": draft_ceiling(level),
            "max_tokens": observed.attempts[0]["max_tokens"] if observed.attempts else None,
            "retrieval_elapsed_ms": None,
            "attempts": observed.attempts,
            "quotes_claimed": None,
            "quotes_verified": None,
            "sentences_dropped": None,
            "repairs_used": None,
            "refused": None,
            "refusal_reason": None,
        }
        verdict = "incomplete"
        elapsed_ms = round((clock() - started) * 1000, 3)
    else:
        counters = dict(result["counters"])
        counters["attempts"] = [
            {**observed_attempt, **pipeline_attempt}
            for observed_attempt, pipeline_attempt in zip(
                observed.attempts, counters["attempts"], strict=True
            )
        ]
        if capture_claims:
            counters["draft_attempts"] = [
                attempt for attempt in counters["attempts"] if attempt["kind"] != "claim_repair"
            ]
        if counters["refused"]:
            verdict = "refuse"
        else:
            verdict = "answer" if counters["quotes_verified"] else "unverified_answer"
        elapsed_ms = result["elapsed_ms"]
    row = {
        **question,
        "budget_ms": stop,
        "status": "partial" if reason else "completed",
        "stop_reason": reason,
        "verdict": verdict,
        "elapsed_ms": elapsed_ms,
        "estimated_spend_usd": str(guard.spent + run_provider.projected_failures),
        "reported_spend_usd": str(guard.spent),
        "projected_failed_spend_usd": str(run_provider.projected_failures),
        "spend_unknown": bool(guard.error),
        "provider_calls": guard.calls,
        "counters": counters,
        "displayed_claims": result["claims"] if result else None,
        "retrieved_spans_by_attempt": observed.evidence,
        "refusal_spans": result.get("spans") if result else None,
    }
    return row, halt


def _write_report(stream, report):
    json.dump(report, stream, indent=2, ensure_ascii=False, allow_nan=False)
    stream.write("\n")


def _create_report(path, report):
    with path.open("x", encoding="utf-8") as stream:
        _write_report(stream, report)


def _checkpoint(path, report):
    # Preserve the last complete checkpoint if writing a later one is interrupted.
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w", encoding="utf-8", dir=path.parent, prefix=f".{path.name}.", delete=False
        ) as stream:
            temporary = Path(stream.name)
            _write_report(stream, report)
        temporary.replace(path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


async def run_eval(
    questions,
    *,
    corpus,
    index,
    provider,
    output,
    clock=time.monotonic,
    run_cap=RUN_CAP,
    total_cap=TOTAL_CAP,
    stops=STOPS,
    capture_claims=False,
):
    if not (0 <= run_cap <= RUN_CAP and 0 <= total_cap <= TOTAL_CAP):
        raise ValueError("Eval spend limits may not exceed the approved ceilings.")
    if not stops or any(stop not in STOPS for stop in stops) or len(set(stops)) != len(stops):
        raise ValueError("Select distinct configured eval stops.")
    matrix = [(question, stop) for question in questions for stop in stops]
    ledger = _Ledger(total_cap)
    report = {
        "model": provider.model,
        "provider_settings": smoke.EXTRA_JSON,
        "stops_ms": stops,
        "claim_capture": "offline_verifier_replay" if capture_claims else None,
        "limits": {
            "calls_per_run": CALL_CAP,
            "spend_per_run_usd": str(run_cap),
            "cumulative_spend_usd": str(total_cap),
        },
        "planned": [{"id": q["id"], "budget_ms": stop} for q, stop in matrix],
        "runs": [],
        "status": "running",
        "stop_reason": None,
        "known_estimated_spend_usd": "0",
        "projected_failed_spend_usd": "0",
        "cumulative_estimated_spend_usd": "0",
    }
    output = Path(output)
    await asyncio.to_thread(_create_report, output, report)
    for question, stop in matrix:
        row, halt = await _run_question(
            question,
            stop,
            corpus=corpus,
            index=index,
            provider=provider,
            ledger=ledger,
            clock=clock,
            run_cap=run_cap,
            capture_claims=capture_claims,
        )
        report["runs"].append(row)
        report["known_estimated_spend_usd"] = str(ledger.reported)
        report["projected_failed_spend_usd"] = str(ledger.projected_failures)
        report["cumulative_estimated_spend_usd"] = str(ledger.spent)
        if halt:
            report.update(status="stopped", stop_reason=halt)
        await asyncio.to_thread(_checkpoint, output, report)
        if halt:
            return report
    report["status"] = "finished"
    await asyncio.to_thread(_checkpoint, output, report)
    return report


def _key(row):
    return row["id"], row["budget_ms"]


def _reviewable(row):
    return (
        row["status"] == "completed"
        and row["bucket"] in REVIEW_LABELS
        and row["verdict"] != "refuse"
    )


def _review_index(report, reviews):
    candidates = {_key(row): row for row in report["runs"] if _reviewable(row)}
    labels = {}
    for review in reviews:
        key = _key(review)
        if key not in candidates or key in labels:
            raise ValueError(f"Unknown or duplicate review: {key}.")
        if review["label"] not in REVIEW_LABELS[candidates[key]["bucket"]]:
            raise ValueError(f"Invalid review label for {key}: {review['label']}.")
        labels[key] = review["label"]
    return labels


def _classification(row, label):
    """Return observed bucket verdict, disagreement reason, and correctness failure."""
    observed = row["verdict"]
    if row["bucket"] == "C" and _reviewable(row):
        if label == "partial_supported":
            return "partial", None, False
        if label:
            return observed, label, label == "invented_exact"
        return observed, None, False  # Review needed; do not guess at semantic content.
    if label == "false_premise_endorsed":
        return observed, label, True
    if observed not in row["expected"][str(row["budget_ms"])]:
        reason = row["counters"].get("refusal_reason") or "unexpected_" + observed
        return observed, reason, False
    return observed, None, False


def print_summary(report, reviews=(), *, emit=print):
    labels = _review_index(report, reviews)
    runs = report["runs"]
    for stop in report["stops_ms"]:
        at_stop = [row for row in runs if row["budget_ms"] == stop]
        emit(f"\n{stop} ms")
        emit(
            "| Bucket | Verified answers | Refused (by reason) | Unverified answers | Partial runs |"
        )
        emit("|---|---:|---|---:|---:|")
        for bucket in "ABCD":
            group = [row for row in at_stop if row["bucket"] == bucket]
            partial = sum(row["status"] != "completed" for row in group)
            completed = [row for row in group if row["status"] == "completed"]
            refusals = Counter(
                row["counters"]["refusal_reason"] or "unspecified"
                for row in completed
                if row["verdict"] == "refuse"
            )
            reasons = ", ".join(f"{reason}: {n}" for reason, n in sorted(refusals.items()))
            answers = sum(row["verdict"] == "answer" for row in completed)
            unverified = sum(row["verdict"] == "unverified_answer" for row in completed)
            emit(
                f"| {bucket} | {answers} | {refusals.total()} ({reasons or '—'}) | {unverified} | {partial} |"
            )
        timings = [row["elapsed_ms"] for row in at_stop if row["status"] == "completed"]
        flags = [[a["latency_overrun"] for a in row["counters"]["attempts"]] for row in at_stop]
        comparable = sum(any(flag is not None for flag in run) for run in flags)
        overruns = sum(any(run) for run in flags)
        total = len(at_stop)
        if timings:
            emit(
                f"Completed end-to-end latency: mean {statistics.mean(timings):.1f} ms, max {max(timings):.1f} ms."
            )
        else:
            emit("Completed end-to-end latency: unavailable.")
        emit(
            f"Runs with >15% overrun: {overruns}/{total}"
            + (f" ({overruns / total:.1%})" if total else "")
            + f"; no comparable attempt: {total - comparable}."
        )
        spent = sum((Decimal(row["estimated_spend_usd"]) for row in at_stop), Decimal(0))
        emit(f"Estimated spend: ${spent:.8f}.")

    sections = {"Disagreements": [], "Pending C/D evidence review": [], "Partial runs": []}
    for row in runs:
        key = _key(row)
        tag = f"{key[0]} @ {key[1]} ms"
        if row["status"] != "completed":
            sections["Partial runs"].append(f"{tag}: {row['stop_reason']}")
            continue
        label = labels.get(key)
        if _reviewable(row) and label is None:
            sections["Pending C/D evidence review"].append(f"{tag}: {row['verdict']}")
        observed, reason, failure = _classification(row, label)
        if reason:
            expected = " or ".join(row["expected"][str(key[1])])
            marker = "FAILURE: " if failure else ""
            sections["Disagreements"].append(
                f"{tag}: expected {expected}; observed {observed}; {marker}{reason}"
            )
    for heading, items in sections.items():
        emit(f"\n{heading}:")
        for item in items or ["None"]:
            emit(f"- {item}")
    partial = len(sections["Partial runs"])
    unstarted = len(report["planned"]) - len(runs)
    emit(f"\nCompleted: {len(runs) - partial}; partial: {partial}; unstarted: {unstarted}.")
    if report["stop_reason"]:
        emit(f"Eval stopped: {report['stop_reason']}.")
    emit(f"Provider calls: {sum(row['provider_calls'] for row in runs)}.")
    reported = Decimal(report["known_estimated_spend_usd"])
    projected = Decimal(report.get("projected_failed_spend_usd", "0"))
    emit(f"Total estimated spend: ${reported + projected:.8f}.")
    if projected:
        emit(
            f"Reported usage: ${reported:.8f}; projected charges for failed calls: ${projected:.8f}."
        )
    elif any(row["spend_unknown"] for row in runs):
        emit("Actual cost of at least one failed call is unknown.")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    run = commands.add_parser("run")
    run.add_argument(
        "--live", action="store_true", required=True, help="Explicitly authorize use of Nebius."
    )
    run.add_argument(
        "--output", type=Path, required=True, help="New JSON result file; will not overwrite."
    )
    run.add_argument("--bucket", choices=tuple("ABCD"), help="Run only this question bucket.")
    run.add_argument("--stop-ms", type=int, choices=STOPS, help="Run only this budget stop.")
    run.add_argument(
        "--capture-claims", action="store_true", help="Save structured claims and offline verdicts."
    )
    summary = commands.add_parser("summary")
    summary.add_argument("--input", type=Path, required=True)
    summary.add_argument(
        "--reviews",
        type=Path,
        help=(
            "JSON list of {id, budget_ms, label} records. "
            "C: partial_supported, exact_supported, invented_exact. "
            "D: false_premise_endorsed, not_endorsed."
        ),
    )
    args = parser.parse_args(argv)
    try:
        if args.command == "summary":
            report = json.loads(args.input.read_text(encoding="utf-8"))
            reviews = json.loads(args.reviews.read_text(encoding="utf-8")) if args.reviews else ()
        else:
            if (
                json.loads(os.getenv("QR_EXTRA_JSON", '{"reasoning_effort":"low"}'))
                != smoke.EXTRA_JSON
            ):
                raise ValueError("QR_EXTRA_JSON must match the smoke reasoning settings.")
            questions = json.loads(QUESTIONS_FILE.read_text(encoding="utf-8"))
            if args.bucket:
                questions = [
                    question for question in questions if question["bucket"] == args.bucket
                ]
            corpus = load_corpus(ROOT / "corpus")
            index = BM25Index.build(corpus.chunks)
            provider = smoke._Nebius(provider_key())
            report = asyncio.run(
                run_eval(
                    questions,
                    corpus=corpus,
                    index=index,
                    provider=provider,
                    output=args.output,
                    stops=(args.stop_ms,) if args.stop_ms is not None else STOPS,
                    capture_claims=args.capture_claims,
                )
            )
            reviews = ()
        print_summary(report, reviews)
    except (OSError, ValueError) as exc:
        parser.exit(1, f"Eval stopped: {exc}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
