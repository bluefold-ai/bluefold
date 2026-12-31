# Choosing a cache for booking requests

With one trial per search, the catalog-guided search cut median warm time to
first token by **58.2%** compared with the cold search on 24 held-out bookings.
It took **14.126 ms more** to build its cache. Both searches returned
`review`. Every booking had the right day and time, and all three output token
IDs matched fresh prefill on every item in both splits.

| Search | Cached tokens | Build (ms) | Development median / p95 (ms) | Held-out median / p95 (ms) |
| --- | ---: | ---: | ---: | ---: |
| Fresh prefill | 0 | — | 36.5455 / 40.670 | 36.4225 / 40.376 |
| Cold, 16 examples | 333 | 19.189 | 25.2375 / 29.010 | 24.8685 / 29.270 |
| Transfer, 32 examples | 656 | 33.315 | 10.847 / 13.387 | 10.400 / 12.630 |

“Cold” means choosing the first method in the original order. Both searches
used warm caches. The [catalog search](../../improvement/serving/) accepted both
lengths on development and selected 32, so transfer tried 32 first. The
[runner](../serving.py) built both prefixes from booking examples. Only the
method order came from catalog results.

The [plan](plan.md) fixed the two searches and checks before scoring. Each
split interleaved the two caches with the same fresh baseline for three rounds
of 24 serial requests. Both winners were fixed before the single held-out
comparison. [Recorded evidence](results.json) includes the 72 timings per
mode per split, answers, token IDs, setup costs and runtime versions.

This comparison used one Apple M4 Pro, one model and a shared 656-token
prefix. With two trials the cold search could also try both lengths. A
changing prefix may cost more to rebuild than it saves on requests. These
timings exclude tokenization and work after the first token.

## Reproduce

From the repository root, rescore the recording offline on CPU with
`python -m examples.transfer.serving`. To measure again, use Metal and a local
HuggingFaceTB/SmolLM2-135M-Instruct snapshot at revision
`12fd25f77366fa6b3b4b768ec3050bf629380bac`. Use a new output path.

```sh
python -m examples.transfer.serving --model-dir /path/to/snapshot --output rerun.json
```

Reruns use the same cases. Reserve new bookings before tuning further.
