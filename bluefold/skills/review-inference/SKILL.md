---
name: review-inference
description: Audit benchmark comparability, output parity and tail latency.
---

Check warmup, concurrency, generated tokens, device and precision in each paired round. Reject output truncation as a speedup. Separate per-call p95 from TTFT and check every required latency threshold. Report any lost passes even if overall accuracy was unchanged.
