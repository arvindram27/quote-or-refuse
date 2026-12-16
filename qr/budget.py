"""Deadline accounting and the post-retrieval quality ladder."""

import math
import time
from collections.abc import Callable

from qr import config

RENDER_MS = 25
RETRIEVE_MS = 10
RETRIEVE_GUARD_MS = 15
VERIFY_MS = 3
VERIFY_GUARD_MS = 10
VERIFY_TAIL_MS = RENDER_MS + VERIFY_GUARD_MS
DRAFT_TAIL_MS = VERIFY_TAIL_MS + VERIFY_MS
STOP_BY_LEVEL = {"L3": config.LOW_MS, "L2": config.DEFAULT_MS, "L1": config.HIGH_MS}


def draft_expected_ms(tokens: int) -> float:
    """Admission estimate: the latency fit plus one RMSE of safety margin."""
    return (
        config.DRAFT_LATENCY_INTERCEPT_MS
        + config.DRAFT_LATENCY_MS_PER_TOKEN * tokens
        + config.DRAFT_LATENCY_RMSE_MS
    )


def draft_cap_for_time(available_ms: float) -> int:
    """Find the largest nonnegative token cap for time that already excludes the tail."""
    cap = max(
        0,
        math.floor(
            (available_ms - config.DRAFT_LATENCY_INTERCEPT_MS - config.DRAFT_LATENCY_RMSE_MS)
            / config.DRAFT_LATENCY_MS_PER_TOKEN
        ),
    )
    # Resolve floating-point inversion at an exact integer boundary using the forward fit.
    if cap and draft_expected_ms(cap) > available_ms:
        return cap - 1
    if draft_expected_ms(cap + 1) <= available_ms:
        return cap + 1
    return cap


def draft_ceiling(level: str) -> int | None:
    stop = STOP_BY_LEVEL.get(level)
    return None if stop is None else draft_cap_for_time(stop - DRAFT_TAIL_MS)


class Budget:
    def __init__(self, total_ms: int, clock: Callable[[], float] = time.monotonic):
        self._total_ms = total_ms
        self._clock = clock
        self._start = clock()

    def elapsed_ms(self) -> float:
        return (self._clock() - self._start) * 1000

    def left_ms(self) -> float:
        return max(0.0, self._total_ms - self.elapsed_ms())

    def fits(self, expected_ms: float, tail_ms: float) -> bool:
        return self.left_ms() >= expected_ms + tail_ms

    def level(self) -> str:
        """Select a ceiling by requested budget, before spending time on retrieval."""
        if config.ENVELOPE_TOKENS is None or config.ENVELOPE_TOKENS <= 0:
            return "L5"
        if self._total_ms >= STOP_BY_LEVEL["L1"]:
            return "L1"
        if self._total_ms >= STOP_BY_LEVEL["L2"]:
            return "L2"
        return "L3"
