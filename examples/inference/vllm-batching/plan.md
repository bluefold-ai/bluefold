# Offline AG News classification protocol

Use the [AG News test CSV](https://github.com/mhjabreel/CharCnn_Keras/blob/master/data/ag_news_csv/test.csv) in file order. The recorder checks its SHA-256. Use rows 1–32 for diagnosis only. Give Codex aggregate measurements from single-item submissions and choose one width from 4, 8 and 16 before measuring rows 33–288. This contiguous slice is a workload sample, not a full AG News benchmark.

Use one warmed Qwen2.5-3B-Instruct engine on one T4. Generate one greedy token per article. Change only how many ready prompts the caller passes to each blocking generate call. Measure four paired rounds, alternating which arm runs first. Count articles per second over summed synchronized call durations, including tokenization and excluding template preparation, network and queueing. Report the median rate per arm. Profile the first 16 items separately after timing.

Accept the offline change only if every pair clears 1.5× or better, pooled nearest-rank candidate call p95 is below 100 ms and all predictions are identical across arms and repeats. Report Yoomi's separate absolute quality check against the labels even if it fails. Ask Claude Code to review the aggregate result. No deployment or online latency claim.

Codex selected batch 4. Also report its stricter check of p95 under 100 ms in each round.
