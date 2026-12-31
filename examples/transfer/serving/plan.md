# Booking slot extraction · plan before scoring

Frozen 2026-12-31 UTC. Smoke checks used only Legal and Marketing bookings
9700–9723. Neither scored split was run. Save this plan's SHA-256 in the recording.

- Transfer the [catalog](../../improvement/serving/) development summary under
  protocol `smollm2-prefix-v1`. Keep the source order (`cache-16`, `cache-32`)
  for the cold start. Give each search one development trial. Freeze both orders
  before scoring any booking. Share measurements if both try the same method.
  Build new KV caches from booking demonstrations only.
- Use local HuggingFaceTB/SmolLM2-135M-Instruct revision
  `12fd25f77366fa6b3b4b768ec3050bf629380bac`, serial batch one on Metal.
  Prefix 32 examples with `Write the day and time of each booking.\n`.
  Request `Booking <id> | <team> | <day> at <time>\nSlot:`. Require the
  exact three greedy tokens for ` <day> <time>\n`. Abort on variation across
  repetitions. Cache through example 16 or 32 without changing the input.
- Cycle Monday, Tuesday, Thursday, Friday and morning, noon, evening, starting
  both cycles at zero in each split. Demonstrate on 0000–0031 cycling Sales,
  Design, Product, Support, Audit. Warm up all modes on Planning, Training,
  Recruiting (9800–9802). Use 12 bookings per team for Operations and Finance
  (development 3000–3023), then Research and Engineering (validation 4000–4023).
- Time each prefix build separately once after warmup. Interleave fresh prefill
  with the chosen caches for three rounds. Rotate left by row plus round,
  counting from zero. Synchronize before timing and at the first token on CPU.
  Include fresh cache creation and uncached prefill. Exclude model load,
  tokenization, cache build, remaining generation and cache reset.
- On each split, require a strictly lower median warm time to first token
  across 72 requests, nearest-rank p95 no higher than fresh, 24/24 exact
  answers and 24/24 token sequences identical to fresh. Freeze both winners
  before one shared validation run against fresh, reusing the selected caches.
  Skip validation if neither qualifies. Compare eligible arms by held-out
  median, report setup separately and stop without retuning.
