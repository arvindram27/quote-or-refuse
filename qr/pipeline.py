"""Offline-testable retrieval, drafting, verification, and repair."""

import asyncio
import hashlib
import json
import subprocess
import time
from collections import deque
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

import quotecheck
from qr import config
from qr.budget import (
    DRAFT_TAIL_MS,
    RENDER_MS,
    RETRIEVE_GUARD_MS,
    RETRIEVE_MS,
    VERIFY_MS,
    VERIFY_TAIL_MS,
    Budget,
    draft_cap_for_time,
    draft_ceiling,
    draft_expected_ms,
)
from qr.config import MIN_ANSWER_TOKENS_3
from qr.corpus import CorpusEmpty
from qr.errors import ProviderError
from qr.prices import cost
from qr.prompts import DRAFT_PROMPT, REPAIR_PROMPT

APP_MODEL = "openai/gpt-oss-120b"
FALLBACK_MODEL = "moonshotai/Kimi-K3.1-Pro"
QUESTIONS = (
    "What are query parameters in FastAPI?",
    "How do you declare path parameters in FastAPI?",
    "What is a request body in FastAPI?",
)
ROOT = Path(__file__).resolve().parents[1]


def _commit() -> str:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "--short=7", "HEAD"],
            cwd=ROOT,
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


VERSION = {
    "app": "0.4.3",
    "commit": _commit(),
    "questions_sha256": hashlib.sha256(json.dumps(QUESTIONS).encode()).hexdigest(),
}


@dataclass(frozen=True)
class Request:
    prompt: str
    data: dict
    max_tokens: int
    timeout_ms: float


@dataclass(frozen=True)
class Completion:
    finish_reason: str
    content: str
    tokens_in: int
    tokens_out: int


class Provider(Protocol):
    model: str
    expected_draft_ms: float

    async def complete(self, request: Request) -> Completion: ...


class ScriptedProvider:
    """Consumes a script; delay hooks can advance an injected clock without sleeping."""

    def __init__(
        self,
        script: Iterable[Completion | ProviderError],
        *,
        model: str = APP_MODEL,
        expected_draft_ms: float = 100,
        on_call: Callable[[Request], None] | None = None,
    ):
        self.model = model
        self.expected_draft_ms = expected_draft_ms
        self.calls: list[Request] = []
        self._script = deque(script)
        self._on_call = on_call

    async def complete(self, request: Request) -> Completion:
        self.calls.append(request)
        if self._on_call is not None:
            self._on_call(request)
        result = self._script.popleft()
        if isinstance(result, ProviderError):
            raise result
        return result


def _span(chunk) -> dict:
    return {"source": chunk.page_path, "heading": chunk.page_title, "text": chunk.text}


def _entry(
    sentence, quote="", source="", *, verified=False, repaired=False, flagged=False, reasons=()
) -> dict:
    return {
        "sentence": sentence,
        "quote": quote,
        "source": source,
        "verified": verified,
        "repaired": repaired,
        "flagged": flagged,
        "reasons": list(reasons),
    }


def _claim(value) -> quotecheck.Claim:
    fields = ("sentence", "quote", "source")
    if not isinstance(value, dict) or not all(
        isinstance(value.get(key), str) and value[key].strip() for key in fields
    ):
        raise ProviderError("bad_json")
    return quotecheck.Claim(*(value[key] for key in fields))


def validate_draft(body) -> list[quotecheck.Claim]:
    if not isinstance(body, dict) or not isinstance(body.get("claims"), list):
        raise ProviderError("bad_json")
    return [_claim(value) for value in body["claims"]]


class _StageTimeout(Exception):
    """The pipeline's own deadline elapsed, rather than a provider reporting an error."""


async def answer(
    question: str, budget_ms: int, *, corpus, index, provider: Provider, clock=time.monotonic
) -> dict:
    budget = Budget(budget_ms, clock)
    level = budget.level()
    ceiling = draft_ceiling(level)
    envelope = config.ENVELOPE_TOKENS
    retrieval_elapsed_ms = None
    spans = []
    attempts: list[dict] = []
    usage = {
        "model": provider.model,
        "calls": 0,
        "tokens_in": 0,
        "tokens_out": 0,
        "est_cost_usd": 0.0,
    }
    counters = {
        "quotes_claimed": 0,
        "quotes_verified": 0,
        "sentences_dropped": 0,
        "flagged_shown": 0,
        "repairs_used": 0,
        "refused": False,
    }
    insufficient = "the corpus does not support an answer"

    def render(claims: list[dict]) -> dict:
        counters["flagged_shown"] = sum(claim["flagged"] for claim in claims)
        elapsed_ms = round(budget.elapsed_ms())
        draft_attempts = [attempt for attempt in attempts if attempt["kind"] != "claim_repair"]
        latest = draft_attempts[-1] if draft_attempts else {}
        counters.update(
            level=level,
            level_ceiling=ceiling,
            max_tokens=draft_attempts[0]["max_tokens"] if draft_attempts else None,
            elapsed_ms=elapsed_ms,
            retrieval_elapsed_ms=retrieval_elapsed_ms,
            finish_reason=latest.get("finish_reason"),
            draft_tokens=latest.get("draft_tokens"),
            json_parsed=latest.get("json_parsed"),
            attempts=attempts,
            draft_attempts=draft_attempts,
        )
        return {
            "question": question,
            "budget_ms": budget_ms,
            "level": level,
            "elapsed_ms": elapsed_ms,
            "claims": claims,
            "counters": counters,
            "usage": usage,
            "version": dict(VERSION),
        }

    def card(
        message: str, *, code=None, no_time=False, refusal_reason="no_verified_claims"
    ) -> dict:
        # Cards use the same envelope; neither the header nor suggestions count as claims.
        counters["refused"] = True
        counters["refusal_reason"] = refusal_reason
        suggestions = []
        seen = set()
        for span in spans:
            if not no_time and span["source"] in seen:
                continue
            suggestions.append(_entry(span["heading"], span["text"], span["source"]))
            seen.add(span["source"])
            if len(suggestions) == 3:
                break
        result = render([_entry(message, reasons=() if code is None else (code,)), *suggestions])
        result["spans"] = spans[:3]
        return result

    def rejected_draft(finish_reason):
        if finish_reason == "length":
            return card(
                "draft hit its token cap",
                code="budget_too_low_for_contract",
                refusal_reason="budget_too_low_for_contract",
            )
        return card(
            "draft did not return valid JSON",
            code="draft_not_valid_json",
            refusal_reason="draft_not_valid_json",
        )

    def contract_refusal(*, no_time=False):
        return card(
            "no time to answer" if no_time else "budget is too low for a three-claim answer",
            code="no_time" if no_time else None,
            no_time=no_time,
            refusal_reason="budget_too_low_for_contract",
        )

    def deadline_refusal():
        return card(
            "the model call ran out of time",
            code="deadline_exceeded",
            no_time=True,
            refusal_reason="deadline_exceeded",
        )

    async def call(prompt, data, *, kind):
        if kind != "draft" and counters["repairs_used"]:
            return None
        started = budget.elapsed_ms()
        timeout_ms = budget_ms - started - DRAFT_TAIL_MS
        cap = min(ceiling, draft_cap_for_time(timeout_ms))
        if cap < envelope + MIN_ANSWER_TOKENS_3:
            return None
        request = Request(prompt, data, cap, timeout_ms)
        attempt = {
            "kind": kind,
            "level": level,
            "max_tokens": cap,
            "finish_reason": None,
            "draft_tokens": None,
            "json_parsed": None,
            "predicted_ms_at_cap": draft_expected_ms(cap),
            "predicted_ms": None,
            "latency_overrun": None,
        }
        attempts.append(attempt)
        usage["calls"] += 1
        if kind != "draft":
            counters["repairs_used"] += 1
        try:
            async with asyncio.timeout(timeout_ms / 1000):
                reply = await provider.complete(request)
        except TimeoutError:
            raise _StageTimeout from None
        finally:
            call_elapsed = budget.elapsed_ms() - started
            attempt["elapsed_ms"] = round(call_elapsed, 3)
        predicted_ms = draft_expected_ms(reply.tokens_out)
        attempt.update(
            finish_reason=reply.finish_reason,
            draft_tokens=reply.tokens_out,
            json_parsed=False,
            predicted_ms=predicted_ms,
            latency_overrun=call_elapsed > 1.15 * predicted_ms,
        )
        usage["tokens_in"] += reply.tokens_in
        usage["tokens_out"] += reply.tokens_out
        usage["est_cost_usd"] = cost(provider.model, usage["tokens_in"], usage["tokens_out"])
        if call_elapsed > timeout_ms:
            raise _StageTimeout
        return reply

    try:
        if not corpus.pages:
            raise CorpusEmpty
        if not budget.fits(RETRIEVE_MS, RENDER_MS + RETRIEVE_GUARD_MS):
            return contract_refusal(no_time=True)
        retrieval_started = budget.elapsed_ms()
        chunks = [chunk for chunk, _ in index.search(question, k=4)]
        spans = [_span(chunk) for chunk in chunks]
        retrieval_elapsed_ms = round(budget.elapsed_ms() - retrieval_started, 3)
    except CorpusEmpty:
        return card(insufficient)

    if not spans:
        return card(insufficient)
    if ceiling is None:
        return card(
            "draft envelope has not been measured", refusal_reason="draft_envelope_unmeasured"
        )

    allowed = frozenset(span["source"] for span in spans)
    pages = {source: corpus.pages[source] for source in allowed if source in corpus.pages}
    data = {"question": question, "spans": spans}
    previous_finish = None
    while True:
        retry = bool(attempts)
        prompt = DRAFT_PROMPT
        if retry:
            prompt += " The previous draft did not complete cleanly. Return only complete JSON."
        try:
            reply = await call(prompt, data, kind="draft_retry" if retry else "draft")
        except _StageTimeout:
            return deadline_refusal()
        except ProviderError as exc:
            if exc.code == "timeout":
                return deadline_refusal()
            return card("provider error", code=exc.code, refusal_reason="provider_error")
        if reply is None:
            return rejected_draft(previous_finish) if retry else contract_refusal(no_time=True)
        try:
            body = json.loads(reply.content)
            attempts[-1]["json_parsed"] = True
            if reply.finish_reason != "stop":
                raise ProviderError("bad_json")
            claims = validate_draft(body)
        except (TypeError, ValueError, ProviderError):
            previous_finish = reply.finish_reason
            if retry:
                return rejected_draft(previous_finish)
        else:
            if not budget.fits(VERIFY_MS, VERIFY_TAIL_MS):
                return card("no time to answer", no_time=True, refusal_reason="no_time")
            break

    if not claims:
        return card(insufficient)

    verdicts = [quotecheck.verify(claim, pages, allowed) for claim in claims]
    counters["quotes_claimed"] = len(claims)
    counters["quotes_verified"] = sum(verdict.ok for verdict in verdicts)
    rows = [None] * len(claims)
    for i, (claim, verdict) in enumerate(zip(claims, verdicts, strict=True)):
        if verdict.ok:
            rows[i] = _entry(claim.sentence, claim.quote, claim.source_id, verified=True)
            continue
        payload = {
            "sentence": claim.sentence,
            "quote": claim.quote,
            "source": claim.source_id,
            "reasons": verdict.reasons,
            "missing_words": verdict.missing,
            "spans": spans[:3],
        }
        if "word_order" in verdict.reasons:
            payload["order_instruction"] = "Keep the content words in the exact order of the quote."
        try:
            repaired = await call(REPAIR_PROMPT, payload, kind="claim_repair")
        except _StageTimeout:
            return deadline_refusal()
        except ProviderError as exc:
            if exc.code == "timeout":
                return deadline_refusal()
            return card("provider error", code=exc.code, refusal_reason="provider_error")
        if repaired is None:
            if level == "L2":
                rows[i] = _entry(
                    claim.sentence,
                    claim.quote,
                    claim.source_id,
                    flagged=True,
                    reasons=verdict.reasons,
                )
            continue
        try:
            body = json.loads(repaired.content)
        except (TypeError, ValueError):
            body = None
        else:
            attempts[-1]["json_parsed"] = True
        if repaired.finish_reason != "stop":
            continue
        try:
            corrected = _claim(body)
        except ProviderError:
            attempts[-1]["refusal_reason"] = "draft_not_valid_json"
            counters["sentences_dropped"] = len(claims) - counters["quotes_verified"]
            return card(
                "repair did not return a complete claim",
                code="draft_not_valid_json",
                refusal_reason="draft_not_valid_json",
            )
        if not budget.fits(VERIFY_MS, VERIFY_TAIL_MS):
            continue
        if quotecheck.verify(corrected, pages, allowed).ok:
            rows[i] = _entry(
                corrected.sentence,
                corrected.quote,
                corrected.source_id,
                verified=True,
                repaired=True,
            )
            counters["quotes_verified"] += 1

    survivors = [row for row in rows if row is not None]
    dropped = len(rows) - len(survivors)
    counters["sentences_dropped"] = dropped
    if not budget.fits(0, RENDER_MS):
        return card("no time to answer", no_time=True, refusal_reason="no_time")
    if not counters["quotes_verified"] or dropped * 2 > len(rows):
        return card(insufficient)
    return render(survivors)
