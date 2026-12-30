# Can we skip most model calls without breaking the CLI assistant?

**Keep the existing assistant and investigate the failures.** The proposed route passed all 60 historical questions using one model call. On 36 unseen questions, it needed six calls and lost two correct answers. Direct lookup got the same 24 questions right with no model.

Codex alone and Codex with Yoomi history chose the same route in all three pairs. This experiment found no decision-quality advantage for either arm. It did demonstrate how to turn a failed proposal into a repeatable regression check.

[Study plan](plan.md) · [Six decisions](decisions.json) · [Scores and failures](results.json) · [Independent questions](../challenge.json)

## How history changed the experiment

The [previous study](../followup.md) had 60 questions across three sets. On the last 24, simple word matching tied the model at 24/24. Looking at all three sets exposed an earlier mistake. For NEW-12 the job folder was ready and the user wanted to start training. Lookup picked `models`. The right command was `run`.

Yoomi's [regression memory](../../../../docs/experiment-memory.md#agent-regression) found **24 previously failed cases** and put them before 36 controls. On the first cache comparison, NEW-05 had failed only under full prefill. It stayed in the queue after the prompt was fixed. The model sees only case IDs and questions when the suite is exported.

We tried a simple decision rule. If the top two help entries are close, ask the model. Otherwise, take the first entry. The margin is the difference in matching word weights. It is not a calibrated probability.

| Strategy on the 60 historical questions | Correct | Model calls |
| --- | ---: | ---: |
| Always use lookup | 59 | 0 |
| Use the model below a margin of 0.25 or 0.5 | 60 | 1 |
| Use the model below 1 | 60 | 2 |
| Always use the final model prompt | 60 | 60 |

The historical check rejected lookup alone. The tie rule selected 0.5. Looking only at the last set would have picked 1, with no model calls on those 24 requests. No new question was used to choose a cutoff.

## What Codex contributed

We asked Codex to choose the cheapest passing policy and audit the saved evidence. The six checks covered the policy, model call count and four exact lists of case IDs. The [runner](../compare_codex.py) scored each response from the raw observations. Codex made a decision from a fixed menu. It did not train the model or invent the routing algorithm.

| Three sessions per arm | Codex | Codex + Yoomi |
| --- | ---: | ---: |
| Correct checks, by session | 6/6, 6/6, 6/6 | 6/6, 6/6, 6/6 |
| Wall time, seconds | 16.136, 15.664, 17.268 | 15.727, 15.308, 16.787 |
| Median seconds | 16.136 | 15.727 |
| Shell commands, total | 6 | 6 |
| Input tokens, total | 125,102 | 126,166 |
| Of which cached | 81,169 | 82,298 |
| Output tokens, total | 1,670 | 1,590 |

Both arms received the same case-level observations, the same read-only local tools, one submission and 180 seconds each. The Yoomi arm also received a generated summary of past failures and checks for all seven policies. Input preparation took 0.010 s once for the shared data and another 0.089 s once for the Yoomi summary. Those times are separate from session times. The CLI reported token counts. We did not estimate a dollar cost.

We requested `gpt-6.3-astra` at medium effort through Codex CLI 0.180.0. Sessions were ephemeral and ran in A/B, B/A, A/B order. Three repeats of a single task cannot establish a speed advantage. Prior history was small enough for both arms to audit successfully.

## What happened on new requests

All six choices were saved before the [challenge](../challenge.json) was opened. It covered new phrasing for the original 12 commands, plus one question each for 12 other commands. We ran the [original prompt](test-base.json) and [revised prompt](test-explicit.json) on the same M4 Pro with Qwen2.5-0.5B-Instruct 4-bit. Both cache modes generated identical token IDs for each question in three timing rounds. We applied the frozen rule to those shared outputs, then ran the selected requests separately as part of the retest.

| Strategy | Original commands | Additional commands | Overall | Model calls per 36 requests |
| --- | ---: | ---: | ---: | ---: |
| Original assistant | 12/24 | 4/12 | 16/36 | 36 |
| Revised assistant on every request | 22/24 | 4/12 | **26/36** | 36 |
| Lookup alone | 21/24 | 3/12 | 24/36 | 0 |
| Both arms' selected rule | 21/24 | 3/12 | 24/36 | 6 |

**Two regressions blocked the change.** TEST-16 asked to launch a prepared training job. Lookup returned `models` instead of `run`. TEST-20 asked to query a finished run. Lookup returned `merge` instead of `ask`. Their margins were 1.386 and 8.428. Both looked decisive even though the top matches were wrong. Counting calls does not measure end-to-end latency.

The existing assistant also missed ten questions. Eight of those were about the twelve additional commands. A useful next experiment would test command descriptions on those less-covered intents, with a fresh independent set. No candidate cleared the strict release check.

## Replay or extend the study

With Yoomi installed from this checkout, run these offline checks from the repository root. Both use saved evidence, with no model or Codex calls. Supply a new project directory to keep the regression suite.

```sh
python examples/inference/docs-assistant/compare_codex.py --check
python examples/inference/docs-assistant/challenge.py --check --project cli-study
```

The project's `next.jsonl` starts with the 12 current failures, followed by 37 repaired cases and 47 controls. Each row contains only an ID and question. The [separate queue run](queue-explicit.json) used the model on 7 of the 96 requests. It reproduced all 12 failures. This is a repeat of known cases and cannot be counted as another independent test.

A successful replay means the measurements agree. The following release check returns **exit code 1** and identifies both regressions.

```sh
python -m yoomi regression --project cli-study --baseline explicit-96 \\
  --candidate routed-96 --show-case-ids --json
```

For a new candidate, run it on `next.jsonl` and use the `explicit-96` suite stamp with `api.score_traces`. Keep the same checks. The next new-data evaluation needs different questions.

To repeat the local GPU measurement, use the [MLX setup](../README.md#measure-on-an-apple-silicon-mac) and `challenge.py --record NEW_DIRECTORY`. To request six more paid or subscription-backed Codex sessions, use `compare_codex.py --record NEW_FILE`. Neither command overwrites the bundled study.
