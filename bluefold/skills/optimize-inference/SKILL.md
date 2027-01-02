---
name: optimize-inference
description: Localize latency and throughput bottlenecks across the serving stack.
---

Separate queueing, prefill and decode before attributing latency to a kernel. Bound the end-to-end gain by the measured time share. Isolate one change, fixing request trace, token lengths, precision and GPU. Request missing measurements explicitly and include a rollback criterion.
