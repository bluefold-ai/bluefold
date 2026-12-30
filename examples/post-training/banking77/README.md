# Did more training improve ticket routing?

The longer run got **64 of 80** practice tickets right, up from **62**. It fixed nine mistakes and introduced seven. Every new error sent a transfer cancellation to the refund queue. Yoomi recommended revising the change. We kept the baseline.

| What the customer needed | 12 steps | 24 steps |
| --- | ---: | ---: |
| Card arrival | 19/20 | 20/20 |
| PIN change | 19/20 | 19/20 |
| Transfer cancellation | 14/20 | 7/20 |
| Refund | 10/20 | 18/20 |
| Practice loss | 0.2067 | 0.1194 |

[Inspect the 80 paired answers](results.json). Case 25 is the first regression. The expected label was `CANCEL`. The baseline returned `CANCEL` and the longer run returned `REFUND`. Case numbers follow practice file order, starting at one.

## How we chose the trial

1. **Yoomi trained and scored the baseline** on one Apple M4 Pro using MLX-LM 0.32.2 and Metal. Practice loss fell from 5.1134 at step 0 to 0.3794 at step 6 and 0.2067 at step 12.
2. **Codex reviewed the baseline summary** through Yoomi's `review_flow` API. We sent aggregate metrics and a goal to improve routing while preserving every correct answer. Given one trial and a choice of 24, 48 or 72 steps, Codex proposed 24. Loss was still falling, and the smallest extension would test whether more training helped. See the [recorded input, proposed change and acceptance criteria](proposal.json).
3. **We approved a fresh trial.** Yoomi trained from the same base and paired the answers by ticket ID. The trial cleared the proposed minimum of 63 correct but failed the requirement to keep all 62 previous successes. Of those, 55 stayed correct.

Both runs completed within their step budgets with finite losses. Codex also suggested flagging a throughput drop above 10%. The median of MLX-LM's first 12 per-step readings rose from 79 to 130 tokens/s. These short, sequential runs can differ in startup and cache state. We draw no speed conclusion from them.

## Check the recording offline

Run this from the repository root with Python 3.11 or newer. It recomputes exact matches, fixes and regressions from the saved label pairs. It needs no account, download or GPU. A successful check means the comparison is consistent, even when the candidate failed the acceptance rule.

```sh
python3 examples/post-training/banking77/run.py --check examples/post-training/banking77/results.json
```

## Train on Apple silicon

Use macOS 15 or later with [uv](https://docs.astral.sh/uv/getting-started/installation/) and run the following from the repository root. If Yoomi already has MLX-LM and this model revision, skip the first two commands.

```sh
uv run yoomi tools install mlx-lm
uv run yoomi models download HuggingFaceTB/SmolLM2-135M-Instruct --revision 12fd25f77366fa6b3b4b768ec3050bf629380bac --yes
work=$(mktemp -d)
curl -fsSL https://raw.githubusercontent.com/PolyAI-LDN/task-specific-datasets/57ec275d8078af65b7731c2a98be812d844a6d6b/banking_data/train.csv -o "$work/train.csv"
uv run python examples/post-training/banking77/run.py "$work/train.csv" "$work"
```

Review the baseline. The following command explicitly approves and runs the second trial using the same project. It reuses the recorded choice of 24 steps without calling Codex. Read the new comparison in `$work/results.json`.

```sh
uv run python examples/post-training/banking77/run.py "$work/train.csv" "$work" --steps 24
```

## Data and limits

We selected four intents from [PolyAI's Banking77](https://huggingface.co/datasets/PolyAI/banking77) under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The [script](run.py) verifies the source checksum, deduplicates normalized text, shuffles with seed 42 and relabels examples. Each intent contributes 80 training and 20 practice tickets from the original training split. The recording omits the customer messages.

Both runs used supervised LoRA fine-tuning on [SmolLM2-135M-Instruct](https://huggingface.co/HuggingFaceTB/SmolLM2-135M-Instruct/tree/12fd25f77366fa6b3b4b768ec3050bf629380bac), rank 16, scale 2, seed 42 and effective batch size 4. Each run started at a learning rate of 0.001 and decayed linearly over its own step budget. The two runs processed 48 and 96 examples from the same 320-ticket pool. We scored greedy replies on the same 80 practice tickets with a 32-token limit. This single-seed experiment used no final test data. It measures performance on those four intents only.
