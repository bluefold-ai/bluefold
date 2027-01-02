# Does smart routing choose the right model?

On 48 CLI Assistant questions, Yoomi chose the smaller model for 23 and the larger one for 25. **Routing got 38 right. Shuffling those same model assignments would average 37.8.** This run shows a trade-off between speed and accuracy. It gives little evidence that task categories helped pick which questions needed the larger model.

| Strategy | Correct | Mean time | P95 time | Input + output tokens |
| --- | ---: | ---: | ---: | ---: |
| Always Qwen2.5-1.5B-Instruct | 31/48 (64.6%) | 224 ms | 376 ms | 33,492 |
| Smart routing | 38/48 (79.2%) | 387 ms | 588 ms | 33,590 |
| Always Qwen3-8B | 44/48 (91.7%) | 565 ms | 593 ms | 33,685 |

Against the small model, routing gained seven passes, lost none and took 73% longer on average. Against the large model, it saved 32% of mean time but lost six passes. The slowest 5% saw little change. These are measurements from one local run. Neither dollar costs nor energy consumption were measured. Tokens across different models do not represent equal compute.

## Where routing failed

| Category assigned by Home | Selected | Small correct | Large correct |
| --- | --- | ---: | ---: |
| Analysis | Small | 16/23 | 22/23 |
| Training | Large | 13/21 | 18/21 |
| Experiments | Large | 2/4 | 4/4 |

All six missed opportunities were under **Analysis**, the default category. For example, BLIND-38 asks how to inspect requests in progress. The small model returned `runs`, while the large model returned the expected `tasks`. The other five missed IDs are BLIND-02, BLIND-08, BLIND-09, BLIND-41 and BLIND-44.

Both models missed BLIND-16, BLIND-23, BLIND-30 and BLIND-37. Even with hindsight, choosing between these recorded replies can get at most 44 right. On these tasks a better answer needs a change to the assistant itself.

The large model alone solved 13 questions that the small model missed. The small model had no unique successes. Uniformly choosing 25 of 48 questions for the large model would therefore yield `31 + 25 × 13 / 48` passes on average. Of all such assignments, 57.0% match or beat 38. This exact calculation holds the number of calls per model fixed. Actual token counts, costs and times may vary across assignments.

## What was measured

- We reused the 48 `fresh` questions and references from the [previous study](../../../site/assets/cli-study.json). These questions are public and have been used before. This is a diagnostic comparison, with no new holdout or training.
- [The runner](route_study.py) calls the desktop's `homePurpose` on each question alone. It then adds the same [command reference](commands.txt) to each model's input. The exact expected subcommand stays with the local grader. No subcommand is executed.
- In a temporary Yoomi profile, the smaller model specializes in analysis and drafting. The larger one specializes in training, trials, code, research and review. The smaller model wins ties. No usage history, ratings, quota readings or price estimates were supplied. These are experiment settings. Your saved routing list is untouched.
- The production selector chose all recipients before either model answered a scored question. Each model answered each question once. The starting model alternated. Each strategy uses the same underlying measurements, so the three rows required 96 calls, plus one unscored warm-up per model. Success requires the exact subcommand after trimming surrounding whitespace.
- Times cover request dispatch and completion, including local server communication. Both models were loaded and warm. Shared prompt prefixes could be reused. Routing adds the measured local ranking time (0.26 ms per case on average). These are replayed strategy latencies, excluding UI time and model loading. Model load, concurrent activity, caching and call order can affect a deployment.
- The local run used Apple silicon, llama-cpp-python 0.3.38, both GGUF models loaded with Metal, a 2,048-token context, greedy decoding, a JSON grammar, a 32-token response limit and thinking disabled for Qwen3. The model file SHA-256 values are `183715c435899236895da3869489cc30ac241476b4971a20285b1a462818a5b4` and `a3de86cd1c132c822487ededd47a324c50491393e6565cd14bafa40d0b8e686f`, respectively.

## Reproduce the comparison

For an offline review, open **Agents → Smart routing → Evaluate routing → View CLI Assistant results**. Or use the [Python API](../../../docs/api.md#evaluate-agent-routing) to rescore the [recorded choices and answers](../../../bluefold/routing_study.json). Neither needs a model or provider login.

For a fresh run from the repository root, supply both local GGUF files and a new output path. The runner uses Node with TypeScript stripping, an optional Python dependency, an isolated temporary profile and a loopback server. It never downloads weights or sends questions to an external provider.

```sh
uv run --with llama-cpp-python==0.3.38 python examples/inference/docs-assistant/route_study.py \
  /path/to/qwen2.5-1.5b-instruct.gguf /path/to/qwen3-8b.gguf routing-results.json
```

Use **Open saved results** to inspect the new record. For a follow-up experiment, estimate difficulty on separate development questions, freeze the rule and compare it with the same model counts on new questions.
