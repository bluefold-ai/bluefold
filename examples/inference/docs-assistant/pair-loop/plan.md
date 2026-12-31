# CLI Assistant paired example acceptance plan

Use the P7 experimental classifier as the reference. Add the 120 reserved requests from the P7 diagnosis experiment to the 1,056 earlier development cases. Evaluate up to six strategies on these 1,176 cases in four folds grouped by source. Include a plain refit of the P7 recipe as a control to measure what the generated pairs add.

Keep the 228 fixed seed examples in every training fold. Within each fold, generate and quality-check paired examples automatically using only the training side. Keep validation requests out of generation, filtering and fitting. Freeze the selection before opening the [reserved set](fresh.json) for scoring. Report the reference, plain refit and selected candidate on the same reserved requests.

A separate author wrote 120 synthetic English requests from the CLI descriptions, help text and command implementations, five per command for 24 commands. After normalization with `bluefold.auto_improve.key`, the requests are unique and disjoint from all 1,176 development cases, 228 seeds and 96 supplementary examples. Results cover these phrasings only.

Require 100% accuracy, a strict gain over the reference on the reserved set and zero regressions. Both mean and p95 warm classification latency must be at most 0.025 ms. Record any failed checks. Leave the default assistant unchanged.

Reserved JSON SHA-256 `4498f0ee990f8f8022c22f10d04860f7d887508ba600e01fec5ac3ab1ca12a4a`.
