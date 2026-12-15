# Decisions

## Runtime provider

Use Nebius Token Factory for explicit live runs. The initial configured model is
`nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B`; catalogue availability has not been checked.
Export the variables from `.env.example` in the shell; the commands do not load `.env`.
List IDs with `python scripts/check_provider.py --provider nebius --list-models`.
For paid calls, export `QR_PRICE_JSON` as an object keyed by exact model ID, with
`input` and `output` prices in USD per million tokens. Use verified, uncached rates;
the commands do not fetch prices. `--smoke` requires rates for each of the four
candidate models that the saved list confirms, picks the cheapest for the fixed
16-token request, and records the attempt locally before sending it. A second
attempt requires `--force`, even if the first request failed.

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
