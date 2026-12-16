MEASURED_FILE = r"docs/measure/draft-latency.json"
DRAFT_P95_MS = 1912
LOW_MS = 2000  # Source: docs/measure/draft-latency.json
DEFAULT_MS = 3900  # Source: docs/measure/draft-latency.json
HIGH_MS = 5900  # Source: docs/measure/draft-latency.json
# Observed in G3: one three-claim answer used 216 of the 260 cap. Not a p95.
MIN_ANSWER_TOKENS_3 = 216
# Minimal zero-claim draft, measured 2026-12-16 on openai/gpt-oss-120b.
ENVELOPE_TOKENS: int | None = 24
# OLS over the 133 completed-token attempts in results-2026-12-17-full-current.json.
DRAFT_LATENCY_MS_PER_TOKEN = 3.38479697
DRAFT_LATENCY_INTERCEPT_MS = 936.958930
DRAFT_LATENCY_RMSE_MS = 188.412
# DRAFT_TAIL_MS lives in qr/budget.py to avoid a circular import.
# Historical cap used by the original baseline derivation, not the pipeline.
DRAFT_MAX_TOKENS = 260  # Source: docs/baseline-final.json
