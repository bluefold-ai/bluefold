# Reusing a shared prompt on Apple Silicon

On one Apple M4 Pro, median time to the first generated token fell from **142.135 ms** with full prefill to **13.008 ms** with a warm prefix cache. Building that cache separately took **141.918 ms** with the model already warm. The two modes produced identical greedy token sequences for all 24 synthetic records. Each mode copied all 24 status labels correctly.

The recording uses [Qwen2.5-0.5B-Instruct, 4-bit](https://huggingface.co/mlx-community/Qwen2.5-0.5B-Instruct-4bit/tree/a5339a4131f135d0fdc6a5c8b5bbed2753bbe0f3) on the Metal GPU under macOS 15.5 with Python 3.12.12. The [raw measurements](results.json) include the model revision, weights checksum, library versions and recording time. The [benchmark](prefix_cache.py) runs MLX directly, outside the Loopomi client.

## Reproduce the experiment

On an Apple Silicon Mac with Python 3.12 and Metal, run these commands in the script directory. The first run downloads a pinned public 4-bit Qwen2.5-0.5B-Instruct snapshot, about 290 MB. To use an existing snapshot offline, pass `--model-dir /path/to/snapshot`.

```sh
python3.12 -m venv .venv
.venv/bin/python -m pip install mlx==0.33.0 mlx-lm==0.32.2 transformers==5.27.1 tokenizers==0.23.3 huggingface-hub==2.8.0
.venv/bin/python prefix_cache.py > rerun.json
```

## What was timed

- All requests share the same 1,093-token system message with 48 examples. Each user message adds 27–29 tokens including the chat template. The task is to copy an explicit label. This tests consistency on simple inputs.
- After four warm-up pairs, the script runs each of 24 questions three times per mode, one request at a time. It alternates which mode runs first and reverses that order each round.
- Full prefill starts with an empty key/value cache. Reuse starts with the exact shared tokens already cached. After each reused request, every layer is trimmed back to the shared prefix. Both modes use greedy decoding through the stop token, up to eight new tokens.
- The clock starts after tokenization, before setting up the request and processing its uncached input. It stops when the first token ID is available on the CPU. MLX synchronizes the device at both boundaries. Model loading, prefix construction, later tokens, text decoding, network time and queueing are excluded.
- The reported medians pool all 72 times per mode. Each row in `results.json` contains the three paired timings in round order and the complete output IDs, including the stop token. The script checks that repeated outputs agree within each mode.

The 90.8% reduction applies to this single-device workload with a long, identical prefix and short suffixes. A first request must still pay for the prefix. These measurements cannot establish throughput under load or quality on more complex tasks.
