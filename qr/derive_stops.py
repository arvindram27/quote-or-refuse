"""Print the three budget stops from the committed draft samples.

No network, no model, no clock. Paste the output into qr/config.py;
tests/test_config_defaults.py recomputes the same numbers and fails if they drift.

    python -m qr.derive_stops docs/measure/draft-latency.json
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

from qr.budget import DRAFT_TAIL_MS


def p95_nearest_rank(samples: list[int]) -> int:
    s = sorted(samples)
    return s[math.ceil(0.95 * len(s)) - 1]


def ceil100(ms: float) -> int:
    return int(math.ceil(ms / 100.0) * 100)


def stops(draft_p95_ms: int, tail_ms: int = DRAFT_TAIL_MS) -> dict:
    return {
        "LOW_MS": ceil100(draft_p95_ms + tail_ms),
        "DEFAULT_MS": ceil100(2 * draft_p95_ms + tail_ms),
        "HIGH_MS": ceil100(3 * draft_p95_ms + 2 * tail_ms),
    }


def main(argv: list[str]) -> int:
    path = Path(argv[1] if len(argv) > 1 else "docs/measure/draft-latency.json")
    doc = json.loads(path.read_text(encoding="utf-8"))
    p95 = p95_nearest_rank(doc["samples_ms"])
    st = stops(p95)
    print(
        f"from {path.as_posix()}  n={len(doc['samples_ms'])}  draft p95 {p95} ms  "
        f"tail {DRAFT_TAIL_MS} ms"
    )
    print()
    print("paste into qr/config.py, replacing the three stop lines:")
    print(f'MEASURED_FILE = r"{path.as_posix()}"')
    print(f"DRAFT_P95_MS = {p95}")
    print("REPAIR_P95_MS = DRAFT_P95_MS  # stated upper bound, not a measurement")
    for k, v in st.items():
        print(f"{k} = {v}  # Source: {path.as_posix()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
