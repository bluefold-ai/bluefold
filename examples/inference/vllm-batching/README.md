# Batching a vLLM news classifier

A backlog of independent news articles is ready to classify. Can we clear it faster on one NVIDIA T4 without changing any predictions? See the [protocol](plan.md) and [recorder](record.py).

## Replay locally

From the repository root with Yoomi installed, run

```sh
python -m examples.inference.vllm-batching.replay
```

This recomputes each pair from recorded call durations and checks every output against its AG News label through Yoomi's regression command. A failed absolute gate means the classifier made mistakes. The separate batching decision measures whether this change preserved behavior and met the throughput and latency targets.

## Repeat the measurement

Use a separate environment with Modal 1.7.1 and an authenticated account. Both commands below allocate a GPU and may cost money. The recording includes labels and predictions in CSV order, timings in milliseconds and a separate CUDA profile. No news text is committed. Downloads and model initialization happen outside the timers.

```sh
cd examples/inference/vllm-batching
curl -fL https://raw.githubusercontent.com/mhjabreel/CharCnn_Keras/master/data/ag_news_csv/test.csv -o test.csv
python record.py test.csv new-pilot.json --run-gpu
python record.py test.csv new-results.json --run-gpu --batch 4
```

To inspect what the agents saw, run `python review.py codex` or `python review.py claude` with Yoomi installed. These commands preview the checked-in measurements. Adding `--approve` sends the aggregate packet to that configured agent and may incur charges. Recommendations may differ.

## What failed before the comparison

We reused only the first 32 stories to debug the prompt. They have 25 Tech labels, six Sports labels and one Business label. Always predicting Tech would score 25/32. These pilots say little about model rankings.

| Qwen2.5 Instruct | Prompt and output | Correct |
| --- | --- | --- |
| 0.5B | [Numeric label](failed-pilot.json), always predicted Sports | 6/32 |
| 0.5B | [Four illustrative examples](few-shot-pilot.json), numeric label | 4/32 |
| 0.5B | [Section name](small-pilot.json) | 13/32 |
| 3B | [Section name](pilot.json) | 17/32 |

The final recorder uses the last prompt and model. The mapping of labels 1 through 4 is World, Sports, Business, Tech. We counted unexpected tokens such as `Science` as errors even when the subject was related. No label correction or second generation pass was allowed. The three earlier files document abandoned pilots.

## What changed

[Codex](codex.json) picked 4 after seeing aggregate pilot metrics and two kernel summaries. The benchmark tests the same Python submission loop with two widths.

```diff
- width = 1
+ width = 4
  for i in range(0, len(inputs), width):
      chunk = inputs[i : i + width]
      outputs = engine.generate(chunk, sampling, use_tqdm=False)
```

This changes how many prompts vLLM can schedule together. We did not modify vLLM, CUDA code or the model. The separate profiler records CUDA events excluding memcpy and memset, grouped by kernel name. Summed event durations can overlap and do not measure end-to-end latency.

## Decision

**Keep batch 1 under the stated limits.** Median throughput rose from 21.85 to 32.46 articles/s (about 49%). Only the first of four pairs reached 1.5×. Pooled call p95 rose from 58.0 to 131.3 ms, above the 100 ms limit. The separate 16-article pass recorded 7,088 versus 1,772 kernel launches. See [raw measurements](results.json) and [Claude Code’s review](claude.json).

| Reference | Correct in both arms | Total |
| --- | ---: | ---: |
| World | 63 | 73 |
| Sports | 76 | 76 |
| Business | 45 | 48 |
| Tech | 31 | 59 |
| Overall | 215 | 256 |

All 256 predictions matched across arms and repeats. Of the 41 errors, nine outputs were outside the four allowed labels. Thirteen tech stories were classified as business. The next quality investigation should focus on those cases with a new development split.

This is an offline comparison against serial blocking calls on one GPU. The results cannot establish an online speedup, savings in dollar cost or performance on long generations. Four rounds reuse the same articles. They measure timing variation, not 1,024 independent classification cases.
