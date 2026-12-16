"""Run up to three fixed questions with a pre-call spend check."""

import argparse
import asyncio
import json
import os
import sys
import time
import urllib.error
import urllib.request
from decimal import Decimal

from qr.config import DEFAULT_MS, LOW_MS
from qr.corpus import load_corpus
from qr.errors import ProviderError
from qr.index import BM25Index
from qr.latency import NoRedirect, estimated_input, provider_key, usage_counts
from qr.pipeline import APP_MODEL, QUESTIONS, ROOT, Completion, Request, ScriptedProvider, answer
from qr.prices import PRICES, nonnegative_decimal

ENDPOINT = "https://api.tokenfactory.nebius.com/v1/chat/completions"
EXTRA_JSON = {"reasoning_effort": "low"}


def _messages(request):
    return [
        {"role": "system", "content": request.prompt},
        {"role": "user", "content": json.dumps(request.data, ensure_ascii=False)},
    ]


class _Nebius:
    """Dormant unless the CLI explicitly selects the live provider."""

    model = APP_MODEL
    expected_draft_ms = LOW_MS

    def __init__(self, key):
        self._key = key

    async def complete(self, request: Request) -> Completion:
        return await asyncio.to_thread(self._post, request)

    def _post(self, request):
        body = {
            "model": self.model,
            "messages": _messages(request),
            "max_tokens": request.max_tokens,
            **EXTRA_JSON,
        }
        post = urllib.request.Request(
            ENDPOINT,
            data=json.dumps(body).encode(),
            headers={"Authorization": f"Bearer {self._key}", "Content-Type": "application/json"},
            method="POST",
        )
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}), NoRedirect)
        started = time.monotonic()
        try:
            with opener.open(post, timeout=request.timeout_ms / 1000) as response:
                data = json.load(response)
        except urllib.error.HTTPError as exc:
            code = {401: "auth", 403: "auth", 404: "not_found", 429: "rate_limit"}.get(
                exc.code, "server"
            )
            exc.close()
            raise ProviderError(code, exc.code) from None
        except urllib.error.URLError as exc:
            raise ProviderError(
                "timeout" if isinstance(exc.reason, TimeoutError) else "server"
            ) from None
        except TimeoutError:
            raise ProviderError("timeout") from None
        except OSError:
            raise ProviderError("server") from None
        except ValueError:
            raise ProviderError("bad_json") from None
        try:
            tokens_in, tokens_out = usage_counts(data["usage"])
            choice = data["choices"][0]
            finish_reason = choice["finish_reason"]
            content = choice["message"]["content"] or ""
            if not isinstance(finish_reason, str) or not isinstance(content, str):
                raise TypeError
        except (IndexError, KeyError, TypeError, ValueError):
            raise ProviderError("bad_json") from None
        print(f"draft_ms={round((time.monotonic() - started) * 1000)}", file=sys.stderr)
        return Completion(finish_reason, content, tokens_in, tokens_out)


class _SmokeStop(Exception):
    pass


class _SpendGuard:
    def __init__(self, provider, cap, *, live):
        self._provider = provider
        self._cap = cap
        self._live = live
        self.model = provider.model
        self.expected_draft_ms = provider.expected_draft_ms
        self.spent = Decimal(0)
        self.calls = 0
        self.error = None
        rates = PRICES[self.model]
        self._in = Decimal(str(rates["input"]))
        self._out = Decimal(str(rates["output"]))

    def _cost(self, tokens_in, tokens_out):
        return (tokens_in * self._in + tokens_out * self._out) / 1_000_000

    async def complete(self, request: Request) -> Completion:
        if self.error:
            raise _SmokeStop(f"provider {self.error}; actual cost of failed call unknown")
        projected = self._cost(estimated_input(_messages(request)), request.max_tokens)
        if self.spent + projected > self._cap:
            raise _SmokeStop("projected cost would exceed --max-cost-usd")
        if self._live and self.calls >= 3:
            raise _SmokeStop("three-call limit reached")
        self.calls += 1
        try:
            result = await self._provider.complete(request)
        except ProviderError as exc:
            self.error = exc.code
            raise
        except asyncio.CancelledError:
            self.error = "timeout"
            raise
        self.spent += self._cost(result.tokens_in, result.tokens_out)
        if self.spent > self._cap:
            raise _SmokeStop("reported usage exceeded the estimate; no further calls made")
        return result


def _fake_completion(question, index):
    matches = index.search(question, k=4)
    claims = []
    if matches:
        chunk = matches[0][0]
        quote = " ".join(chunk.text.split()[:22])
        claims.append({"sentence": quote, "quote": quote, "source": chunk.page_path})
    content = json.dumps({"claims": claims})
    return Completion("stop", content, 300, 80)


def _frozen_clock():
    return 0.0


async def _run(args, cap, budget_ms):
    corpus = load_corpus(ROOT / "corpus")
    index = BM25Index.build(corpus.chunks)
    if args.fake:
        # One script for the run; each call consumes its next recorded completion.
        script = [_fake_completion(question, index) for question in QUESTIONS[: args.questions]]
        provider = ScriptedProvider(script, model=args.model)
        clock = _frozen_clock
    else:
        if json.loads(os.getenv("QR_EXTRA_JSON", '{"reasoning_effort":"low"}')) != EXTRA_JSON:
            raise ValueError("QR_EXTRA_JSON must be the approved reasoning settings")
        provider = _Nebius(provider_key())
        clock = None
    guard = _SpendGuard(provider, cap, live=not args.fake)
    try:
        for number, question in enumerate(QUESTIONS[: args.questions], 1):
            kwargs = {} if clock is None else {"clock": clock}
            result = await answer(
                question, budget_ms, corpus=corpus, index=index, provider=guard, **kwargs
            )
            usage = result["usage"]
            print(
                f"{number} level={result['level']} counters={json.dumps(result['counters'])} "
                f"tokens_in={usage['tokens_in']} tokens_out={usage['tokens_out']} "
                f"cost=${usage['est_cost_usd']:.8f} running_total=${guard.spent:.8f}"
            )
            if guard.error:
                raise _SmokeStop(f"provider {guard.error}; actual cost of failed call unknown")
    finally:
        print(f"Total estimated cost: ${guard.spent:.8f}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--provider", choices=("fake", "nebius"))
    parser.add_argument("--model", default=APP_MODEL, choices=tuple(PRICES))
    parser.add_argument("--questions", type=int, choices=(1, 2, 3), default=3)
    parser.add_argument("--budget-ms", default="default")
    parser.add_argument("--max-cost-usd", required=True)
    parser.add_argument("--fake", action="store_true")
    args = parser.parse_args()
    args.fake = args.fake or args.provider == "fake"
    if not args.fake and args.provider != "nebius":
        parser.error("select --fake or explicitly select --provider nebius for an approved run")
    try:
        cap = nonnegative_decimal(args.max_cost_usd)
        budget_ms = DEFAULT_MS if args.budget_ms == "default" else int(args.budget_ms)
        if budget_ms < 0:
            raise ValueError("--budget-ms must be nonnegative")
        if not args.fake and (args.model != APP_MODEL or cap > Decimal("0.05")):
            raise ValueError("live smoke requires the app model and a cap of $0.05 or less")
        asyncio.run(_run(args, cap, budget_ms))
    except (_SmokeStop, ValueError) as exc:
        parser.exit(1, f"Refused: {exc}\n")


if __name__ == "__main__":
    main()
