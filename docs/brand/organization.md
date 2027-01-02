[![Yoomi — Your own AI research team.](https://raw.githubusercontent.com/yoomi-labs/yoomi/main/docs/brand/readme.png)](https://yoomi-labs.github.io/yoomi/)

Yoomi is an open-source desktop app for testing AI agents and models on your own workload. Ask Codex or Claude Code for a fix. Compare both versions on the same cases. See what got faster and which answers broke.

**[Explore Yoomi](https://github.com/yoomi-labs/yoomi)** · [Download](https://yoomi-labs.github.io/yoomi/#download) · [Set up an agent team](https://github.com/yoomi-labs/yoomi/blob/main/docs/connect.md#run-a-team-in-yoomi) · [Python quickstart](https://github.com/yoomi-labs/yoomi/tree/main/examples/improvement#start-with-a-predictor)

## Why did the gap between tokens nearly double?

We gave Qwen2.5 1.5B longer prompts on a T4. With the KV cache on, the delay between tokens grew by **2.32 ms** at batch 1 and **25 ms** at batch 4.

Yoomi traced **1,288 copies** to attention during decode. The copies took **359.73 ms** of GPU time. The attention kernel took **269.78 ms**. We tested a different query layout across three input lengths and two batch sizes.

[Inspect the CUDA trace](https://yoomi-labs.github.io/yoomi/#cuda-profile) · [Replay all 60 paired comparisons](https://github.com/yoomi-labs/yoomi/tree/main/examples/inference/kv-profile)

## Would you ship it?

- **[Replay a vLLM benchmark](https://yoomi-labs.github.io/yoomi/#batch-check)**. On one NVIDIA T4, Qwen2.5 3B processed 49% more articles per second. Batch p95 rose from 58.0 to 131.3 ms. Change the targets to see when batch 4 wins.
- **[Find the regression](https://yoomi-labs.github.io/yoomi/cli-assistant/)**. Our CLI assistant scored 96/96 on development questions, then broke two previously correct answers on fresh questions.

Both replays use recorded results. No GPU or account required.

[Investigate a paper](https://github.com/yoomi-labs/yoomi/blob/main/docs/research.md#investigate-selected-passages) · [Review a saved run](https://github.com/yoomi-labs/yoomi/blob/main/docs/desktop.md#review-training-and-evaluation-results) · [Check model routing on 48 tasks](https://github.com/yoomi-labs/yoomi/blob/main/examples/inference/docs-assistant/route-study.md)

## Contribute to Yoomi

| If you have | A useful first contribution |
| --- | --- |
| A browser | [Reverse the voting order](https://yoomi-labs.github.io/yoomi/community/) and [propose a rule for ties](https://github.com/yoomi-labs/yoomi/issues/7). |
| Python | [Replay the benchmark on CPU](https://github.com/yoomi-labs/yoomi/tree/main/examples/inference/vllm-batching) and [suggest a regression case](https://github.com/yoomi-labs/yoomi/issues/12). |
| A GPU | [Compare 40 answers with vLLM](https://github.com/yoomi-labs/yoomi/issues/16) or [test training recovery over SSH](https://github.com/yoomi-labs/yoomi/issues/19). |

[Open tasks](https://github.com/yoomi-labs/yoomi/issues?q=is%3Aissue%20is%3Aopen%20label%3A%22help%20wanted%22) · [Contributor guide](https://github.com/yoomi-labs/yoomi/blob/main/CONTRIBUTING.md) · [Offer a review](https://github.com/yoomi-labs/yoomi/blob/main/MAINTAINERS.md#offer-a-review)

## Explore the desktop app

[Post-training](https://yoomi-labs.github.io/yoomi/#post-training) · [Inference](https://yoomi-labs.github.io/yoomi/#inference) · [GPU profiling](https://yoomi-labs.github.io/yoomi/#profiling) · [Agent evaluation](https://yoomi-labs.github.io/yoomi/#example) · [Experiments](https://yoomi-labs.github.io/yoomi/#experiments)

[Compare CUDA kernels](https://github.com/yoomi-labs/yoomi/blob/main/docs/kernel-profiling.md#compare-a-kernel-change) · [Reuse experiment history](https://github.com/yoomi-labs/yoomi/blob/main/docs/experiment-memory.md)
