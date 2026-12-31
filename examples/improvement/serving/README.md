# Selecting a prompt cache for catalog extraction

Yoomi selected the cache covering all 32 demonstrations. On 24 held-out products, median warm time to first token fell **69.9%**. Every answer matched the expected color and size, and every three-token sequence matched fresh prefill. The engine returned `review`. Building the winning cache took **36.971 ms** once, so a single request may be slower.

| Split | Cached tokens | Median (ms) | p95 (ms) | Build (ms) |
| --- | ---: | ---: | ---: | ---: |
| Development | 0 | 40.4915 | 43.148 | — |
| Development | 359 | 26.868 | 30.190 | 21.123 |
| Development | 708 | 11.803 | 13.736 | 36.971 |
| Validation | 0 | 40.331 | 43.436 | — |
| Validation | 708 | 12.1235 | 13.365 | reused |

The [runner](../serving.py) interleaves three repetitions per item and pools 72 measurements per row. The [plan](plan.md) fixes the selection and safety checks. Only the winner faced validation. The [recording](results.json) stores round timings, answers, token IDs, model and runtime details, and the optimizer report.

## Reproduce

From the repository root, replay on CPU with `python -m examples.improvement.serving`. The command checks the saved report against the per-request evidence.

For new timings, use Apple Silicon with Metal and a local copy of HuggingFaceTB/SmolLM2-135M-Instruct revision `12fd25f77366fa6b3b4b768ec3050bf629380bac`. The recording used Python 3.12.12, mlx 0.33.0, mlx-lm 0.32.2, transformers 5.27.1, tokenizers 0.23.3 and huggingface-hub 2.8.0.

```sh
python -m examples.improvement.serving --model-dir /path/to/snapshot --output rerun.json
```

This measures serial requests on one Apple M4 Pro with a long identical prefix. Held-out products use new names and IDs in the same synthetic template. The timings exclude tokenization and work after the first token. They do not establish throughput under load or gains on changing prefixes. Reruns use the same items. Reserve new items before tuning further.
