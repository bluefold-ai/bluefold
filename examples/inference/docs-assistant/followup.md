# Can we fix the wrong commands and keep the cache?

**Yes, on this workload.** On 24 fresh questions, the original assistant got 13 right. The final version got 24 right in both inference modes. The first candidate had scored 24/24 with a warm cache and still failed our check.

The simplest control matters. Returning the first matching help entry without calling a model also scored 24/24 on the final set. These results support improving the reference and retrieving a relevant entry. They leave the incremental value of the model open.

[Plan](plan.md) · [Prompt and retrieval](assistant.py) · [Command reference](commands.txt) · [Scores](runs/report.json) · [Raw measurements](runs/)

## Replay it

With Yoomi installed from this checkout, run the following command from the repository root. CPU replay checks the saved inputs and timings, imports the original responses, repeats Yoomi's diagnosis and plan, and scores the decoded answers again. It does not regenerate tokens or measure speed.

```sh
python examples/inference/docs-assistant/followup.py --check
```

Add `--project /path/to/a/new/project` to keep the Yoomi traces. For example, compare `first-base` with `first-retrieval-full` or `first-retrieval-reuse` to inspect the failure. Compare `fresh-base` with `fresh-explicit-reuse` for the final check.

To measure again, use the [same MLX setup](README.md#measure-on-an-apple-silicon-mac) and a new output directory. Optionally supply the pinned local snapshot with `--model-dir`. The example includes both question sets. Use different unseen questions to evaluate further changes.

```sh
.venv-docs/bin/python examples/inference/docs-assistant/followup.py --record rerun-cli
.venv-docs/bin/python examples/inference/docs-assistant/followup.py --check rerun-cli
```

## Ask a new question

Use the same environment and pinned model. The default prints the revised model's reply. The lookup control needs no model. Neither runs the generated command.

```sh
.venv-docs/bin/python examples/inference/docs-assistant/ask.py "How can I export run metrics to TensorBoard?"
python examples/inference/docs-assistant/ask.py --variant lookup "How can I export run metrics to TensorBoard?"
```

## What changed

Yoomi reproduced three wrong commands and diagnosed an answer mismatch on CLI-05. It proposed clarifying the prompt while protecting every previous pass. We wrote and screened the instructions, and MLX generated the replies. Yoomi provided the unlabelled regression inputs, tracked fixes and regressions against the same answers, and applied its default checks. The experiment also required identical token IDs across modes and warm median time to first token below half the full median.

| Stage | Full prefill | Warm cache | Decision |
| --- | ---: | ---: | --- |
| Original 12 questions | 9/12 | 9/12 | Investigate three misses |
| Rewrite the reference for all 38 commands | 11/12 | 11/12 | Still missed `merge` |
| Retrieve one help entry per question | 12/12 | 12/12 | Freeze and try new questions |
| First 24 unseen questions | 23/24 | 24/24 | Block on NEW-05 |
| Clarify output on the original 12 | 12/12 | 12/12 | Keep testing |
| Recheck the first 24, now development data | 24/24 | 24/24 | Freeze the revised instructions |
| Final 24 unseen questions | 24/24 | 24/24 | Ready for review |

A second end-to-end run reproduced all full and cached output IDs across the nine recordings, including the failed case. The tables use the first measurements. Latency varied with machine load. During the repeat, the original and revised warm medians on the final set were 20.12 and 26.55 ms respectively.

The table shows the measured milestones. We explored multiple phrasings, formats and example orders on development data. The replay compares the selected versions. It does not repeat that search. An independent writer prepared each set before tuning for that round. Only the [final set](holdout2.json) was unseen by the final prompt design. Each set covers two new requests per original command, all in English. We did not test all 38 commands or execute any model output.

### Why the first candidate failed

> How do I make a pull request fail if the new agent breaks tasks the old agent passed?

With [the same input](runs/first-retrieval.json), full prefill returned `commit`, an invalid command. The warm cache returned `regression`. Each result repeated in all three timing rounds. A separate, untimed first-token probe found two close scores. Processing the prefix separately reversed their order.

| First token | Full prefill logit | Split prefill logit |
| --- | ---: | ---: |
| `commit` | 18.390625 | 18.390625 |
| `reg` | 18.375000 | 18.421875 |

Reproduce the diagnosis with the original retrieval prompt, then switch to `--variant explicit` for the final version.

```sh
.venv-docs/bin/python examples/inference/docs-assistant/ask.py --variant retrieval --inspect \
  "How do I make a pull request fail if the new agent breaks tasks the old agent passed?"
```

The final version asks for one command from the reference and ends each user turn with `Subcommand:`. It retains the same retrieval algorithm, command descriptions, model and decoding. Both modes generated `regression` on [the recheck](runs/first-explicit.json). No question-specific overrides or corrections were applied. This fixes the observed disagreement on the tested requests. Other inputs could still diverge.

### Where the improvement came from

The helper ranks the 38 descriptions by shared words weighted by inverse document frequency. It adds the top match to each question and both example turns. With no match it omits the hint. Model outputs are scored directly, including spelling mistakes and truncation.

| Questions | Original | Top match alone | Final prompt with retrieval |
| --- | ---: | ---: | ---: |
| Development | 9/12 | 12/12 | 12/12 |
| First set, reused for development | 14/24 | 23/24 | 24/24 |
| Fresh set | 13/24 | 24/24 | 24/24 |

On NEW-12 the user had a job folder ready and wanted to start training. Search suggested `models` and the model answered `run`. This is an example from development. The fresh set gives no evidence that adding the model beats retrieval alone. The next useful test would target ambiguous queries, irrelevant matches and requests outside the CLI.

## The cost of the extra context

Median first-token latency on the last 24 questions, Apple M4 Pro, MLX, Qwen2.5-0.5B-Instruct 4-bit, batch size one.

| Version | Full prefill | Warm cache | One-time prefix build | Median tokens after prefix |
| --- | ---: | ---: | ---: | ---: |
| [Original](runs/fresh-base.json) | 107.10 ms | 14.15 ms | 101.84 ms | 30 |
| [Final](runs/fresh-explicit.json) | 94.35 ms | 19.30 ms | 80.46 ms | 60.5 |

The final warm median was **79.5% lower** than its own full prefill median and **5.15 ms slower** than the original warm median. A separate CPU lookup took about 0.02 ms per question on this machine. The model timing excludes lookup, tokenization, loading, cache setup and tokens after the first. Both paths use an already loaded model. The [benchmark](bench.py) alternated mode order across three rounds per question, with four warm-up pairs per version. Each median pools 72 timings. The accuracy denominator is 24 distinct questions.

The final version cleared the predeclared checks for review. No defaults or deployed models changed.
