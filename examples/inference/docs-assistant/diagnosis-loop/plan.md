# CLI Assistant bottleneck diagnosis acceptance plan

Use the P6 experimental classifier as the reference. Combine the 936 earlier development cases and the 120 questions from the previous experiment memory evaluation into 1,056 development cases. Diagnose the bottleneck on prior evidence and development data. Test up to six strategies, including a plain refit of the reference recipe as a control. Use four folds grouped by source. Fit only on the training side of each fold with the 228 fixed seed examples.

Lock the selection before opening the [reserved set](fresh.json) for scoring. A separate author used the CLI command descriptions and help text to write 120 synthetic English requests, five per command for 24 commands. No normalized prompt overlaps the 1,056 development cases, 228 seed examples or 20 prior contrast examples. Results cover these phrasings only.

Require 100% accuracy, a strict gain on the reserved set over the reference, and zero regressions. Both mean and p95 warm classification latency must be at most 0.025 ms. Record failed checks. Leave the default assistant unchanged.

Reserved JSON SHA-256 `64814d66b3719f566835f4db093261937de7e56adfd0fbe04a06a2f7ed6537da`.
