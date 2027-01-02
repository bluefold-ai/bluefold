# Why did the gap between tokens nearly double?

On a single NVIDIA T4, increasing prompt length from 1,024 to 4,096 tokens added **2.32 ms** between generated tokens at batch 1. At batch 4, it added **25 ms**. The KV cache was enabled throughout.

[Explore the measurements](https://yoomi-labs.github.io/yoomi/#cuda-profile) · [Download the full CUDA trace](https://yoomi-labs.github.io/yoomi/assets/runs/t4-long.json) · [Paired measurements and sampled kernels](sweep.json.gz)

## 1. Separate first-token latency from decode

We ran four [synthetic log analysis tasks](t4_prompts.py) individually and as a batch. Qwen2.5-1.5B-Instruct used FP16, Transformers 4.53.3, PyTorch 2.7.1, CUDA 12.6 and scaled dot product attention (SDPA). Each sequence produced 24 greedy tokens. The table shows the standard implementation.

| Input tokens per prompt | Batch | Output tokens/s | TTFT | Mean token gap |
| ---: | ---: | ---: | ---: | ---: |
| 128 | 1 | 35.95 | 28.87 ms | 27.77 ms |
| 128 | 4 | 134.00 | 63.86 ms | 28.33 ms |
| 1,024 | 1 | 30.64 | 142.72 ms | 27.83 ms |
| 1,024 | 4 | 79.47 | 551.25 ms | 28.55 ms |
| 4,096 | 1 | 18.35 | 614.82 ms | 30.15 ms |
| 4,096 | 4 | 24.26 | 2,726.08 ms | 53.55 ms |

Prefill and decode shared a process and GPU. No queue or inter-worker transfer of KV blocks was involved. In a disaggregated deployment, check scheduling, KV transfer and which worker emits the first token before attributing latency to GPU execution.

For the long batch, the first token took 2,726.08 ms. The next 23 steps took 1,231.75 ms. We isolated those steps to investigate the gap.

## 2. Find the repeated work in Yoomi

Open **Inference → Inference flow → CUDA kernels → Open kernel JSON**. Choose [t4-long.json](../../../site/assets/runs/t4-long.json). Under **Compare operators**, look at the Decode column for `self_attn`. This [separate Kineto capture](../modal_kernels.py) covers the standard 4 × 4,096 workload.

| Operator | Launches | GPU sum | Share of all decode kernel time |
| --- | ---: | ---: | ---: |
| `aten::copy_` | 1,288 | 359.73 ms | 32.63% |
| `aten::_efficient_attention_forward` | 644 | 269.78 ms | 24.47% |
| `aten::cat` | 2,576 | 112.14 ms | 10.17% |

Copies took more GPU time than attention itself. Click the Decode cell for `aten::copy_`. Yoomi selects the slowest copy at token 2, layer 5. Its input shape is `[4, 2, 6, 4097, 128]`. At token 12 the context dimension has grown to 4,107.

![Yoomi shows 1,288 copies under Decode and the input shape for the slowest copy](desktop.png)

There are **two full-context copies per layer**, across 28 layers and 23 steps. The sixfold expansion matches the [Transformers SDPA implementation](https://github.com/huggingface/transformers/blob/v4.53.3/src/transformers/integrations/sdpa_attention.py#L10-L48), which expands two KV heads to serve twelve query heads. Appending a position to the cache appears separately under `cat`.

Kernel durations sum to 1,102.37 ms across 27,531 decode launches. They can overlap, and profiling adds overhead. Measure latency in a separate run.

## 3. Change one part of decode and retest

The [Python experiment](record.py) changes the execution layout of an existing grouped-query model. During single-position decode, it reshapes the queries from `[B, 12, 1, 128]` to `[B, 2, 6, 128]`. Each group of six queries can attend directly to its KV head. Only unpadded inputs with no mask or future positions are supported. Prefill is unchanged. This is an experimental change outside Yoomi Desktop.

| Input | Batch | Paired trials | Mean gap, standard → grouped | Decode time saved | Total time saved |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 128 | 1 | 16 | 27.77 → 26.40 ms | 5.11% | 4.90% |
| 128 | 4 | 4 | 28.33 → 27.00 ms | 4.81% | 4.80% |
| 1,024 | 1 | 16 | 27.83 → 26.45 ms | 4.88% | 4.19% |
| 1,024 | 4 | 4 | 28.55 → 26.94 ms | 5.45% | 2.32% |
| 4,096 | 1 | 16 | 30.15 → 26.88 ms | 10.95% | 5.28% |
| 4,096 | 4 | 4 | 53.55 → 29.69 ms | 44.50% | 13.80% |

On the long batch, TTFT moved from 2,726.08 to 2,727.95 ms. Total time fell from 3,957.83 to 3,411.54 ms. Output throughput rose from 24.26 to 28.14 tokens/s.

Separate profiles sampled tokens 2, 12 and 24. At token 12 of the long batch, **56 full-context copies** totaling 18.01 ms disappeared. The grouped layout added 28 smaller copies totaling 0.09 ms. Attention kernel time also changed from 11.95 to 6.71 ms. We cannot attribute the entire improvement to removing copies.

### Measurement method

- We warmed both variants. Each case ran twice in each order, with case order shuffled by round. The timer starts before transferring pretokenized inputs and ends when the last token reaches the host. Throughput counts output tokens across the batch. Divide the first-to-last interval by 23 for the mean gap.
- We compute the time reduction within each pair, take the median of four reductions per case, then the median across cases in each row. Reported times use the same two-stage median separately, so their ratio can differ from the paired percentage.
- All 60 pairs finished faster with the grouped layout. All 96 sequence comparisons across repeats matched, covering 2,304 token IDs. These are repeats of four tasks at three lengths. Answer quality, other attention backends and concurrent serving remain untested.

## Reproduce the analysis

Run from the repository root. Node 24 executes the [same operator and shape checks as Desktop](inspect.mjs). Python 3.11+ [recomputes the tables](replay.py) from local recordings. Both work offline without a GPU.

```sh
node --experimental-strip-types examples/inference/kv-profile/inspect.mjs
python3 examples/inference/kv-profile/replay.py
python3 examples/inference/kv-profile/replay.py --json
```

To collect new data, use an authenticated Modal account in a separate Python 3.12 environment with Modal 1.7.1. Each command allocates one T4 and spends credits. Pick new output paths.

```sh
python examples/inference/kv-profile/record.py my-sweep.json --run-gpu
python examples/inference/modal_kernels.py my-trace.json --long-batch --run-gpu
```
