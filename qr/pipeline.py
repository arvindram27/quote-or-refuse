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
from qr.budget import (
    DRAFT_CAPS,
    DRAFT_SHARE,
    DRAFT_TAIL_MS,
    RENDER_MS,
    REPAIR_SHARE,
    RETRIEVE_GUARD_MS,
    RETRIEVE_MS,
    SAFETY_FACTOR,
    VERIFY_MS,
    VERIFY_TAIL_MS,
    Budget,
    draft_expected_ms,
    draft_fits,
)
from qr.config import LOW_MS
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
    "app": "0.4.2",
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


def _decode(completion: Completion):
    if completion.finish_reason != "stop":
        raise ProviderError("bad_json")
    try:
        return json.loads(completion.content)
    except (TypeError, ValueError) as exc:
        raise ProviderError("bad_json") from exc


class _StageTimeout(Exception):
    """The pipeline's own deadline elapsed, rather than a provider reporting an error."""


async def answer(
    question: str, budget_ms: int, *, corpus, index, provider: Provider, clock=time.monotonic
) -> dict:
    budget = Budget(budget_ms, clock)
    level = "L5"
    spans = []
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
        return {
            "question": question,
            "budget_ms": budget_ms,
            "level": level,
            "elapsed_ms": round(budget.elapsed_ms()),
            "claims": claims,
            "counters": counters,
            "usage": usage,
            "version": dict(VERSION),
        }

    def card(message: str, *, code=None, no_time=False, refused=True) -> dict:
        # Cards use the same envelope; neither the header nor suggestions count as claims.
        counters["refused"] = refused
        suggestions = []
        seen = set()
        for span in spans:
            if not no_time and span["source"] in seen:
                continue
            suggestions.append(_entry(span["heading"], span["text"], span["source"]))
            seen.add(span["source"])
            if len(suggestions) == 3:
                break
        return render([_entry(message, reasons=() if code is None else (code,)), *suggestions])

    async def call(prompt, data, cap, timeout_ms):
        request = Request(prompt, data, cap, timeout_ms)
        usage["calls"] += 1
        started = budget.elapsed_ms()
        try:
            async with asyncio.timeout(timeout_ms / 1000):
                reply = await provider.complete(request)
        except TimeoutError:
            raise _StageTimeout from None
        usage["tokens_in"] += reply.tokens_in
        usage["tokens_out"] += reply.tokens_out
        usage["est_cost_usd"] = cost(provider.model, usage["tokens_in"], usage["tokens_out"])
        if budget.elapsed_ms() - started > timeout_ms:
            raise _StageTimeout
        return reply

    try:
        if not corpus.pages:
            raise CorpusEmpty
        if not budget.fits(RETRIEVE_MS, RENDER_MS + RETRIEVE_GUARD_MS):
            return card("no time to answer", no_time=True)
        chunks = [chunk for chunk, _ in index.search(question, k=4)]
        spans = [_span(chunk) for chunk in chunks]
    except CorpusEmpty:
        return card(insufficient)

    expected = getattr(provider, "expected_draft_ms", LOW_MS)
    level = budget.level(expected)
    if not spans:
        return card(insufficient)
    if level == "L5":
        return card("no time to answer", no_time=True)

    allowed = frozenset(span["source"] for span in spans)
    pages = {source: corpus.pages[source] for source in allowed if source in corpus.pages}
    context = spans[:2] if level == "L4" else spans
    data = {"question": question, "spans": context}
    cap = DRAFT_CAPS[level]
    limit = 1 if level == "L4" else 3 if level == "L3" else None

    async def draft(max_tokens, instruction=""):
        left = budget.left_ms()
        if not draft_fits(left, draft_expected_ms(expected, max_tokens)):
            raise _StageTimeout
        timeout = min(left * DRAFT_SHARE * SAFETY_FACTOR, left - DRAFT_TAIL_MS)
        return await call(DRAFT_PROMPT + instruction, data, max_tokens, timeout)

    truncated = False
    try:
        reply = await draft(cap, " Return one claim instead." if level == "L4" else "")
        if reply.finish_reason == "length":
            truncated = True
            reply = await draft(180, " Return two claims instead.")
            limit = 1 if level == "L4" else 2
        if not budget.fits(VERIFY_MS, VERIFY_TAIL_MS):
            raise _StageTimeout
        body = _decode(reply)
        if not isinstance(body, dict) or not isinstance(body.get("claims"), list):
            raise ProviderError("bad_json")
        claims = [_claim(value) for value in body["claims"][:limit]]
    except _StageTimeout:
        if truncated:
            return card("truncated draft", code="bad_json", refused=False)
        if usage["calls"] == 0:
            level = "L5"
        return card("no time to answer", no_time=True)
    except ProviderError as exc:
        return card(
            "provider error", code=exc.code, refused=not truncated or exc.code != "bad_json"
        )

    if not claims:
        return card(insufficient)

    verdicts = [quotecheck.verify(claim, pages, allowed) for claim in claims]
    counters["quotes_claimed"] = len(claims)
    counters["quotes_verified"] = sum(verdict.ok for verdict in verdicts)
    rows = [None] * len(claims)
    repair_rounds = {"L0": 2, "L1": 1}.get(level, 0)
    for i, (claim, verdict) in enumerate(zip(claims, verdicts, strict=True)):
        if verdict.ok:
            rows[i] = _entry(claim.sentence, claim.quote, claim.source_id, verified=True)
            continue
        if not repair_rounds and level in ("L2", "L3", "L4"):
            rows[i] = _entry(
                claim.sentence, claim.quote, claim.source_id, flagged=True, reasons=verdict.reasons
            )
            continue
        left = budget.left_ms()
        repair_ms = left * REPAIR_SHARE
        if not repair_rounds or left < repair_ms * SAFETY_FACTOR + DRAFT_TAIL_MS:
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
        repair_rounds -= 1
        counters["repairs_used"] += 1
        try:
            repaired = await call(REPAIR_PROMPT, payload, 180, repair_ms * SAFETY_FACTOR)
        except _StageTimeout:
            continue
        except ProviderError as exc:
            return card("provider error", code=exc.code)
        if not budget.fits(VERIFY_MS, VERIFY_TAIL_MS):
            continue
        if repaired.finish_reason == "stop" and repaired.content.strip() == "drop":
            continue
        try:
            corrected = _claim(_decode(repaired))
        except ProviderError:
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
    if not survivors or dropped * 2 > len(rows):
        return card(insufficient)
    return render(survivors)
