# CLI Assistant experiment memory acceptance plan

Use the P5 experimental classifier as the reference. The 816 earlier development cases and 120 questions from the previous research evaluation now form 936 development cases. Use four folds grouped by source. Fit only on the training side of each fold with the fixed seed set. Use the 22 P5 trials as prior evidence for selecting new experiments. Recheck each selected strategy on the current data. Include a plain refit of the reference recipe as a control. Train up to six selected strategies.

Lock the selection before opening the [reserved set](fresh.json) for scoring. A separate author familiar with earlier examples and command descriptions prepared 120 synthetic English requests, five per command for 24 commands. No normalized prompt overlaps the 936 development cases, 228 seed examples or 20 prior contrast examples. Results cover these phrasings only.

Require 100% accuracy, a strict gain on the reserved set over the reference, and zero regressions. Both mean and p95 warm classification latency must be at most 0.025 ms. Record failed checks. Leave the default assistant unchanged.

Reserved JSON SHA-256 `440da39b07f9a2a1d8ada37614d44333a93defda999946328d1c4097f75a765f`.
