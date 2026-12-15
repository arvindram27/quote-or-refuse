"""Deadline accounting and the post-retrieval quality ladder."""

import time
from collections.abc import Callable

from qr.config import DRAFT_MAX_TOKENS

# Leave 30% slack for variation in stage latency before dipping into the fixed tail.
SAFETY_FACTOR = 1.3
RENDER_MS = 25
RETRIEVE_MS = 10
RETRIEVE_GUARD_MS = 15
VERIFY_MS = 3
VERIFY_GUARD_MS = 10
VERIFY_TAIL_MS = RENDER_MS + VERIFY_GUARD_MS
DRAFT_TAIL_MS = VERIFY_TAIL_MS + VERIFY_MS * SAFETY_FACTOR
DRAFT_SHARE = 0.55
REPAIR_SHARE = 0.60
DRAFT_CAPS = {
    "L0": DRAFT_MAX_TOKENS,
    "L1": DRAFT_MAX_TOKENS,
    "L2": DRAFT_MAX_TOKENS,
    "L3": 180,
    "L4": 90,
}


def draft_expected_ms(full_draft_ms: float, cap: int) -> float:
    """Scale the draft planning estimate down for shorter output caps."""
    return full_draft_ms * cap / DRAFT_MAX_TOKENS


def draft_fits(left: float, expected_ms: float) -> bool:
    return expected_ms <= left * DRAFT_SHARE and left >= expected_ms * SAFETY_FACTOR + DRAFT_TAIL_MS


class Budget:
    def __init__(self, total_ms: int, clock: Callable[[], float] = time.monotonic):
        self._total_ms = total_ms
        self._clock = clock
        self._start = clock()

    def elapsed_ms(self) -> float:
        return (self._clock() - self._start) * 1000

    def left_ms(self) -> float:
        return max(0.0, self._total_ms - self.elapsed_ms())

    def fits(self, expected_ms: float, tail_ms: float, factor: float = SAFETY_FACTOR) -> bool:
        return self.left_ms() >= expected_ms * factor + tail_ms

    def level(self, expected_draft_ms: float) -> str:
        """Plan from current time; the pipeline rechecks before executing each stage."""
        left = self.left_ms()
        if draft_fits(left, expected_draft_ms):
            remaining = left - expected_draft_ms * SAFETY_FACTOR - VERIFY_MS * SAFETY_FACTOR
            rounds = 0
            for _ in range(2):
                repair = remaining * REPAIR_SHARE * SAFETY_FACTOR
                if remaining < repair + DRAFT_TAIL_MS:
                    break
                rounds += 1
                remaining -= repair + VERIFY_MS * SAFETY_FACTOR
            return ("L2", "L1", "L0")[rounds]
        for level in ("L3", "L4"):
            if draft_fits(left, draft_expected_ms(expected_draft_ms, DRAFT_CAPS[level])):
                return level
        return "L5"
