"""List confirmed models or make one explicitly requested provider smoke call."""

import argparse
import json
import os
import sys
import time
import urllib.error
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MODELS_FILE = ROOT / "docs/models.json"
SMOKE_MARKER = ROOT / "scripts/__pycache__/provider_smoke_attempted"


def list_models(key, candidates, request, write_json):
    with request("/models", key) as response:
        ids = [entry["id"] for entry in json.load(response)["data"]]
    if not all(isinstance(model, str) for model in ids):
        raise ValueError("Provider returned an invalid model catalogue.")
    write_json(MODELS_FILE, ids)
    for model in candidates:
        print(f"{model}: {'FOUND' if model in ids else 'MISSING'}")


def smoke(args, runtime, candidates, price_book=None):
    if price_book is None:
        from qr import prices as price_book

    if args.max_tokens != 16:
        raise ValueError("--smoke requires --max-tokens 16.")
    if SMOKE_MARKER.exists() and not args.force:
        raise ValueError("A smoke call was already attempted; use --force to allow another.")
    if not MODELS_FILE.is_file():
        raise ValueError("Run --list-models before --smoke.")
    ids = json.loads(MODELS_FILE.read_text(encoding="utf-8"))
    if not isinstance(ids, list):
        raise TypeError("The saved catalogue must be a JSON list of model IDs.")
    confirmed = [model for model in candidates if model in ids]
    if not confirmed:
        raise ValueError("None of the four candidate models is confirmed.")
    rates = price_book.prices_for(confirmed)
    messages = [{"role": "user", "content": "Reply with the single word OK."}]
    tokens_in_est = runtime.estimated_input(messages)
    priced = [model for model in confirmed if rates[model] is not None]
    model = (
        min(priced, key=lambda m: runtime.cost(rates[m], tokens_in_est, 16))
        if priced
        else confirmed[0]
    )
    key = runtime.provider_key()
    SMOKE_MARKER.parent.mkdir(parents=True, exist_ok=True)
    try:
        with SMOKE_MARKER.open("a" if args.force else "x", encoding="utf-8"):
            pass
    except FileExistsError:
        raise ValueError("A smoke call was already attempted; use --force to allow another.") from None
    started = time.perf_counter()
    body = {"model": model, "messages": messages, "max_tokens": 16, "stream": False}
    with runtime.request("/chat/completions", key, body) as response:
        result = json.load(response)
    elapsed_ms = (time.perf_counter() - started) * 1000
    in_tokens, out_tokens = runtime.usage_counts(result.get("usage"))
    estimated = runtime.cost(rates[model], in_tokens, out_tokens)
    cost_text = "unknown" if estimated is None else f"{estimated:.8f}"
    print(f"tokens_in={in_tokens} tokens_out={out_tokens} elapsed_ms={elapsed_ms:.3f} "
          f"est_cost_usd={cost_text}")


def main():
    sys.path.insert(0, str(ROOT))
    from qr import latency, prices

    candidates = (
        latency.DEFAULT_MODEL,
        "openai/gpt-oss-120b",
        "moonshotai/Kimi-K3.1-Pro",
        "zai-org/GLM-5.3-Flash",
    )
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--provider", default=os.environ.get("QR_PROVIDER", "nebius"))
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--list-models", action="store_true")
    action.add_argument("--smoke", action="store_true")
    parser.add_argument("--max-tokens", type=int, default=16)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    if args.provider != "nebius":
        parser.error("Only the nebius provider is supported.")
    try:
        if args.list_models:
            list_models(latency.provider_key(), candidates, latency.request, latency.write_json)
        else:
            smoke(args, latency, candidates, prices)
    except urllib.error.HTTPError as exc:
        parser.exit(1, f"Refused: provider returned HTTP {exc.code}.\n")
    except (OSError, KeyError, TypeError, AttributeError, json.JSONDecodeError):
        parser.exit(1, "Refused: a file or provider response could not be read or written.\n")
    except ValueError as exc:
        parser.exit(1, f"Refused: {exc}\n")


if __name__ == "__main__":
    main()
