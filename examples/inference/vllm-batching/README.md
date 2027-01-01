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
