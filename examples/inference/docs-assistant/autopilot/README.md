# Can Yoomi fix the 12 missed CLI questions?

**All 12 were fixed on the development set. Two regressions on new questions blocked the candidate.** The [earlier experiment](../comparison/) left 84 correct answers out of 96. We gave Yoomi those 96 cases, including the expected commands, and froze [48 different requests](unseen.json) before the search.

| Strategy | Correct on 96 known requests | Qwen calls | Correct on 48 new requests | Qwen calls |
| --- | ---: | ---: | ---: | ---: |
| Previous router | 84 | 7 | 26 | 9 |
| Qwen on every request | 86 | 96 | 26 | 48 |
| Router with selected vocabulary | 96 | 5 | 31 | 8 |

Calls count requests routed to Qwen for one pass. They exclude Codex planning, warmups and repeated measurements. We did not measure end-to-end speed.

## What changed

[Yoomi's example runner](../auto_repair.py) asked Codex for synonyms for existing commands. It kept the model, instructions and 0.5 routing threshold fixed. Each trial replayed the same saved Qwen answers for low-confidence requests. Yoomi compared every trial with the latest accepted version on all 96 cases. The [plan](plan.md) allowed six proposals and at most seven Qwen calls per pass.

1. The first proposal fixed all 12 misses but broke a previously correct request about registering local weights. Yoomi rejected the batch and tried its 11 edits separately. It kept nine edits and reached 94/96.
2. The second proposal revised the vocabulary for `new` and `watch`. Yoomi reached 96/96 and stopped after 13 comparisons. The [search record](search.json) includes the rejected changes.

We froze the vocabulary and ran the [five selected model requests](repair-explicit.json) on an Apple M4 Pro. Every answer matched the replay. On the new questions, all three strategies shared the same [48 Qwen measurements](unseen-explicit.json). Full and cached prefill produced identical token IDs in both recordings.

The new vocabulary fixed seven of the 48 questions and broke two. Both mistakes were direct matches to `log`. The words “loss history” outweighed “TensorBoard” on a request for `curves`. The word “trainer” tipped an installation request away from `tools`. The [report](report.json) lists each change and all 17 remaining failures. We kept the default unchanged. These 48 requests now belong to the regression suite. Future changes need a fresh independent check.

## Reproduce the result

Run from the repository root with Yoomi installed from this checkout. The offline check uses the recorded proposals and measurements. It succeeds if the entire result reproduces, including the blocked decision. Use a new directory to keep the traces and `next.jsonl` with 17 failures, 56 repaired cases and 71 other controls. Each input contains only an ID and a question.

```sh
python examples/inference/docs-assistant/auto_repair.py --check --project cli-repair
python -m yoomi regression --project cli-repair --baseline routed-96 --candidate repair-96
python -m yoomi regression --project cli-repair --baseline blind-router-reuse --candidate blind-repair-reuse --show-case-ids
```

The first regression check exits 0. The second exits 1 and identifies BLIND-10 and BLIND-25 as regressions.

To try the selected vocabulary on one question, use the opt-in variant. It prints the command name without executing it. Low-confidence questions require the [MLX setup](../README.md#measure-on-an-apple-silicon-mac).

```sh
python examples/inference/docs-assistant/ask.py --variant repaired "What can I use to reconnect to the progress display for a job that's been training all morning?"
```

With MLX available, substitute `--remeasure new-directory` for `--check --project cli-repair` to run the frozen selection on Metal again. To start a fresh search, use `--record new-directory`. This sends the bundled command reference, failed development questions, expected and observed commands, and search history to the configured Codex CLI up to six times. It can incur usage charges. Both modes accept `--model-dir /path/to/snapshot` and create a separate project in the output directory. Neither installs a new default.
