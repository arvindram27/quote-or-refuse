"""Per-million-token Nebius Token Factory list prices.

Rates are USD per 1M input and output tokens. The optional ``QR_PRICE_JSON``
environment variable may override or extend this table with the same shape:
``{"model/id": {"input": 0.00, "output": 0.00}}``.
"""

import json
import os
from decimal import Decimal, InvalidOperation

SOURCE_URL = "https://tokenfactory.nebius.com/model-catalog.md"
READ_DATE = "2026-12-15"

PRICES = {
    # https://tokenfactory.nebius.com/model-catalog.md (read 2026-12-15)
    "nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B": {"input": 0.06, "output": 0.24},
    # https://tokenfactory.nebius.com/model-catalog.md (read 2026-12-15)
    "Qwen/Qwen3-30B-A3B-Instruct-2507": {"input": 0.10, "output": 0.30},
    # https://tokenfactory.nebius.com/model-catalog.md (read 2026-12-15)
    "zai-org/GLM-5.3-Flash": {"input": 0.15, "output": 0.50},
    # https://tokenfactory.nebius.com/model-catalog.md (read 2026-12-15)
    "openai/gpt-oss-120b": {"input": 0.15, "output": 0.60},
    # https://tokenfactory.nebius.com/model-catalog.md (read 2026-12-15)
    "deepseek-ai/DeepSeek-V4.1-Flash-1017": {"input": 0.30, "output": 1.20},
    # https://tokenfactory.nebius.com/model-catalog.md (read 2026-12-15)
    "moonshotai/Kimi-K3.1-Pro": {"input": 2.00, "output": 10.00},
}


def nonnegative_decimal(value):
    try:
        number = Decimal(str(value))
    except InvalidOperation:
        raise ValueError("Prices and budget must be finite nonnegative numbers.") from None
    if not number.is_finite() or number < 0:
        raise ValueError("Prices and budget must be finite nonnegative numbers.")
    return number


def price_table():
    """Return built-in prices merged with the optional QR_PRICE_JSON override."""
    table = {model: dict(rate) for model, rate in PRICES.items()}
    override = os.environ.get("QR_PRICE_JSON", "").strip()
    if not override:
        return table
    try:
        entries = json.loads(override)
    except json.JSONDecodeError:
        raise ValueError("QR_PRICE_JSON must be a JSON object keyed by model ID.") from None
    if not isinstance(entries, dict):
        raise TypeError("QR_PRICE_JSON must be a JSON object keyed by model ID.")
    for model, rate in entries.items():
        if not isinstance(model, str) or not isinstance(rate, dict):
            raise TypeError("QR_PRICE_JSON entries must be objects with input and output rates.")
        if not {"input", "output"} <= rate.keys():
            raise ValueError("QR_PRICE_JSON entries must include input and output rates.")
        table[model] = rate
    return table


def prices_for(models):
    """Return (input, output) rates per model, or None when no price is known."""
    table = price_table()
    rates = {}
    for model in models:
        entry = table.get(model)
        rates[model] = (
            None
            if entry is None
            else tuple(nonnegative_decimal(entry[kind]) for kind in ("input", "output"))
        )
    return rates


def cost(model: str, tokens_in: int, tokens_out: int) -> float:
    """Estimate cost at the pinned list price; fail closed on unknown models."""
    rate = PRICES[model]
    return (rate["input"] * tokens_in + rate["output"] * tokens_out) / 1_000_000
