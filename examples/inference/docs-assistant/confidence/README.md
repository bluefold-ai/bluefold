# Can a confidence check recover six mistakes without slowing replies?

**All six known failures passed.** On 72 new requests the selected route answered one more question correctly and cut mean warm latency by 43%. One previously correct answer broke, so Yoomi blocked the change.

| Workload | Correct, previous → selected | Encoder calls | Mean latency | 95th percentile |
| --- | ---: | ---: | ---: | ---: |
| 384 development cases | 378 → 384 | 390 → 33 | 11.43 → 1.09 ms | 13.76 → 10.45 ms |
| 72 new requests | 67 → 68 | 80 → 33 | 9.57 → 5.44 ms | 16.92 → 14.79 ms |

The [previous route](../cascade/) always called Qwen2.5 and sometimes SmolLM2. The new route first scores words and character trigrams with a linear classifier. If the top two scores differ by at least 0.4, it uses that command. Otherwise two classifiers share a single Qwen3-Reranker-0.6B forward pass. One uses the average representation of the question. The other uses the average and final token. Their scores receive weights of 25% and 75%. The margin is a decision threshold, not a probability.

The [search](selection.json) used 4,914 configurations and compared the three finalists with Yoomi. Both stages used only the prior 228 synthetic pairs and 312 development questions for training. The six failures influenced selection but were excluded from fitting. The original 312 are easier for the lexical classifier to recall, so the new requests are a better speed check.

We [reserved 72 new synthetic questions](fresh.json) across the same 24 commands before selection. The author knew the earlier failures. After freezing the weights, we ran both methods in alternating order with one warmup and five timed passes on an Apple M4 Pro with resident models. Timings cover the complete answer after model loading. Encoder counts exclude CPU classification. The [recording](measurements.json) includes calls per request and elapsed totals. All repeated answers and routing decisions matched.

The lexical classifier got all 39 direct answers right. All four remaining errors occurred on the 33 escalated requests. On the one regression, the user asked to prepare a future training job. The model returned `pack` instead of `new`. It also missed another job preparation request, cancellation and a single model query. No commands were executed.

## Replay

From the repository root with Yoomi installed, choose a new directory. The regression command exits 1 because of the remaining failures.

```sh
E=examples/inference/docs-assistant
python "$E/confidence_route.py" replay-456
python -m yoomi regression --project replay-456 --baseline cascade-new --candidate confidence-new --show-case-ids
```

The replay checks the [report](report.json) and creates a 456-request queue in `next.jsonl`, starting with the regression and three persistent errors. Only IDs and prompts appear in that file. Keep the labeled `failures.jsonl` separate.

With the [local MLX setup](../model-study/#refit-on-apple-silicon), add `--rebuild` to the first command to recreate and verify the weights. Try the opt-in example with `python "$E/ask.py" --variant confidence-384 --weights replay-456/confidence.npz --inspect "How can I follow a running job?"`. For a new development search in a disposable checkout, use `confidence_route.prepare(folder, model_dir)` followed by `confidence_route.run(folder, project, archive, model_dir)`. Use pathlib paths for a new feature folder, a new project, the previous cascade.npz and the pinned Qwen2.5 snapshot. This rewrites the selection recording. Reserve new questions before further tuning.

[Continue with the Qwen3 review experiment](../review/) for the four remaining mistakes.
