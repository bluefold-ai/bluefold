# CLI Assistant research loop acceptance plan

Use the existing fast P3 classifier as the baseline. Combine the 672 development cases with the previous 96 pilot and 48 confirmation cases for 816 development inputs. Use four-fold cross-validation grouped by source. Fit on the training side of each fold only. Select the method and freeze the candidate before opening the reserved questions for scoring.

The new [reserved set](fresh.json) contains 120 synthetic English requests, five for each of the same 24 commands as the previous confirmation set. A separate author with access to the prior examples and command descriptions wrote these requests. No normalized prompt overlaps the development data, 228 seed examples or 20 earlier contrast examples. This is a synthetic phrasing test, not a production traffic sample.

Require 100% accuracy, no loss of previous passes, and a strict improvement in correct answers on the reserved set. Both mean and p95 warm classification latency must be at most 0.025 ms on the reserved set. Report failed checks. Do not deploy or change the default.

Reserved JSON SHA-256 `0646c6e05b909b6d97c34749bd3452a860a042810398391ccd4de358fbccee06`.
