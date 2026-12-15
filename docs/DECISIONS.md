# Decisions

## Runtime provider

Use Nebius Token Factory for explicit live runs. The initial configured model is
`nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B`; catalogue availability has not been checked.
Export the variables from `.env.example` in the shell; the commands do not load `.env`.
List IDs with `python scripts/check_provider.py --provider nebius --list-models`.
List prices in USD per million input and output tokens are built into `qr/prices.py`
from `https://tokenfactory.nebius.com/model-catalog.md`, read on 2026-12-15. The
commands do not fetch prices at runtime. `QR_PRICE_JSON` optionally overrides the
table with an object keyed by exact model ID and `input` and `output` rates; it is
not required. A model without a rate still runs, but its cost is reported as
unknown. `--smoke` picks the cheapest priced candidate for the fixed 16-token
request and records the attempt locally before sending it. A second attempt
requires `--force`, even if the first request failed.

## Fireworks plan and trial

Not selected for this build; plan and trial status were not verified.

## Credit balance and expiry

Unknown. No provider account or billing data was accessed.

## Draft cap

Default: 260 output tokens. The benchmark uses the draft JSON contract
(`claims` with sentence and verbatim quote, or an empty `claims` array with a
nonempty `refusal`) and three built-in evidence fixtures. `--prompts` can replace
the fixtures with a three-element JSON array of objects with `question`, `chunks`
(a list of strings), and `expect_refusal`. Supply a numeric question, a
three-source question, then an unanswerable question, in that order.

## Derived timing constants

No timings were measured in the offline build. With a provider key and current
rates exported, use `python -m qr.latency --models MODEL --max-cost-usd USD`
to record results. A run checks projected spend before each request using a
conservative estimated input count and the full output cap, then uses reported
usage for completed calls. It is not a provider-side billing limit.
Time to first token includes streamed reasoning when the provider exposes it;
wall time runs until the stream completes. The benchmark reports JSON parsing
and draft validity separately.
Then run `python -m qr.latency --derive --in docs/latency_baseline.json --write
qr/config.py`. `LOW_MS`, `DEFAULT_MS`, and `HIGH_MS` are based on the 10th, 50th,
and 95th percentiles of valid, uncapped wall times across models; the values are
rounded up and ties adjusted to preserve ordering. Derivation requires at least
18 records and valid coverage of all three prompts for every declared model.
- 2026-12-16: Pinned FastAPI corpus at commit fa942656050bc6f5db4b0191f8edb54cabc8a7af0: 159 pages, 2399 chunks, index build 120.195 ms.
2026-12-16: pip install -e . succeeds in a clean py -3.13 venv (.venv-pkg). Importing quotecheck leaves sys.modules['qr'] as None and verify returns ok on a clean claim, so the check is usable with nothing but the package.
2026-12-16: first live answers. Pipeline works end to end at budget 5000ms: 3 answers, 7 claims, 7 verified, 0 dropped, total $0.00081. At the derived default 1227ms and at high 1945ms every draft call timed out with tokens_in 0, because the harness measured streaming wall time while the pipeline calls without streaming. The three budget stops must be re-derived from non-streaming latency.
