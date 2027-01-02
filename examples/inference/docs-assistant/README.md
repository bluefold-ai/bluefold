# Can a CLI assistant answer faster with the same instructions?

[Does smart routing choose the right model?](route-study.md) The selector answered 38 of 48 questions correctly. Shuffling the same model assignments would average 37.8.

[Auto improve on 600 CLI questions](auto-improve/) fixed two known mistakes and left three new ones unresolved. In the [next 672-question study](strategy/), Yoomi tested 14 strategies and caught three new regressions. [Grouped training and speed checks](generalization/) then tested the fast classifier on 144 more questions. The [research loop](research-loop/) tried 22 combinations and checked the winner on 120 reserved questions. [Experiment memory](memory-loop/) used those results to prioritize six trials. The new model tied the reference on 120 more questions.

[Diagnosing the bottleneck](diagnosis-loop/) compared adding examples with changing the classifier’s features. The candidate fixed two mistakes without losing a pass and still missed seven of 120 new questions.

[Generating targeted training pairs](pair-loop/) recovered one more correct answer than a plain refit on the next 120 questions. The candidate scored 114/120 with no regressions and stayed within the 25 µs classification limit.

[Comparing classifier architectures](architecture-loop/) found that a second stage improved all four development folds. On a separate 120 questions it tied a plain refit at 110 correct and lost one previous pass. Yoomi blocked the change.

[Training small experts](expert-loop/) identified 24 confusing command pairs. On the next 120 requests, experts reviewed four and changed two. One fix and one regression left the score tied with plain retraining at 113/120.

[Focusing on repeated mistakes](gap-loop/) trained nine experts with 36 additional examples. All four models scored 120/120 on new requests. On a separate 108-question challenge, experts lost two correct answers compared with the text refit. Yoomi kept the previous model.

[Learning the current request](intent-loop/) improved on a matched text refit by one answer in each of two independent evaluations. It scored 117/120 on general questions and 98/108 on matched changes of intent, with no lost passes. Both scores fell short of the 100% target.

[Learning when each expert should step in](routing-loop/) restored two specialists and tested a different score gap for each command pair. The model matched fixed routing at 117/120 general and 98/108 targeted requests. It corrected one more answer and lost one, so Yoomi blocked the change.

[Learning what to leave alone](scope-loop/) recovered three more targeted answers than the same experts without the new training. It scored 81/108 on requests about competing actions and 114/120 on general requests. Both sets met the 25 µs prediction budget. Lost passes against the previous reference blocked adoption.

A developer asks how to export metrics to TensorBoard. Yoomi's command for this is `curves`. Our small language model suggested `log` in both trials. The cached version returned its first token sooner, and the same mistake survived.

We used [Qwen2.5-0.5B-Instruct 4-bit](https://huggingface.co/mlx-community/Qwen2.5-0.5B-Instruct-4bit/tree/a5339a4131f135d0fdc6a5c8b5bbed2753bbe0f3) on one Apple M4 Pro to answer [12 questions](questions.json) about the [actual Yoomi CLI](help.txt). The model chose a single subcommand. The benchmark never executed a generated command.

| MLX on Metal · batch size 1 | Full prefill | Warm prefix cache |
| --- | ---: | ---: |
| Median time to first token | 109.300 ms | 12.494 ms |
| One-time cache build, measured separately | — | 104.425 ms |
| Correct commands | 9/12 | 9/12 |

Reusing the prefix reduced median first-token latency by **88.6%** on this workload. All 12 generated token sequences matched across modes, including stop tokens. The [Yoomi regression check](../../../docs/regression.md) found zero regressions and zero fixes. **The default release check failed.** The assistant still missed three commands.

| Case | Task | Expected | Both modes returned |
| --- | --- | --- | --- |
| CLI-05 | Check two agent versions in CI | `regression` | `comparison` |
| CLI-08 | Export metrics to TensorBoard | `curves` | `log` |
| CLI-11 | Combine a finished run into a single model | `merge` | `new` |

## Did we fix the three mistakes?

[Follow the next experiment](followup.md). A revised command reference and a retrieved help entry fixed all three. On the first unseen set, one answer changed with the cache, so we rejected that prompt. After another revision, the assistant improved from **13/24 to 24/24** on a fresh set with identical outputs in both modes. Retrieval alone also got 24/24. The revised warm path took an extra 5.15 ms per first token on that set.

## When can the assistant skip a model call?

[Compare Codex alone and Codex with Yoomi history](comparison/). Both chose a rule that passed all 60 earlier questions. On 36 new requests it used six model calls, lost two correct answers and failed the release check. Replay the study locally and inspect all 96 regression cases.

## Can Yoomi repair the remaining 12 mistakes?

[Yoomi tried 13 vocabulary changes and combinations](autopilot/) and fixed all 12 while preserving the other 84 answers. On 48 new questions, the selected version improved from 26 to 31 correct. Two previously correct requests now returned `log`, so the release check blocked it.

[Continue from those 17 remaining errors](continuation/). Yoomi recovered all 17 while keeping the earlier passes. On 72 independent questions it improved from 43 to 46 correct with no regressions. The 26 remaining failures kept the release check closed.

## Can a learned classifier handle the next 26?

[Compare the prompt, two LoRA runs and learned classifiers](model-study/). The selected pair recovered 21 of 26 in six-fold development testing. On 96 fresh requests it improved from 61 to 84 correct, with one regression. The previous route remains available and the candidate is opt-in.

## Verify the recording on a CPU

From the repository root, use a virtual environment with Yoomi installed (`python -m pip install .`). The following command recomputes medians and token agreement from [the recording](results.json), then reruns `yoomi regression` on the decoded replies. It exits successfully when the recorded figures and gate result reproduce, even when that gate rejects the candidate.

```sh
python examples/inference/docs-assistant/bench.py --check examples/inference/docs-assistant/results.json
```

## Measure on an Apple silicon Mac

From the repository root with Python 3.12 and Metal available, run the following commands. The first run downloads the pinned public weights and tokenizer. To use an existing local snapshot, add `--model-dir /path/to/snapshot` to the benchmark command.

```sh
python3.12 -m venv .venv-docs
.venv-docs/bin/python -m pip install . mlx==0.33.0 mlx-lm==0.32.2 transformers==5.27.1 tokenizers==0.23.3 huggingface-hub==2.8.0
.venv-docs/bin/python examples/inference/docs-assistant/bench.py > rerun.json
.venv-docs/bin/python examples/inference/docs-assistant/bench.py --check rerun.json
```

## How it works

1. The system prompt, a snapshot of `yoomi --help` and two example conversations form an 834-token prefix. Each question adds 16–27 tokens including the chat template. Both modes get identical inputs and use greedy decoding with an eight-token cap.
2. MLX runs both modes sequentially. Full prefill starts with an empty KV cache. The warm trial reuses the exact prefix and trims the new tokens from every layer after each request. The [timing helper](../prefix-cache/prefix_cache.py) synchronizes the GPU before request setup and when the first token ID reaches the CPU.
3. After four warm-up pairs, the script times the cache build once. It runs all 12 questions three times per mode, alternating which mode goes first and reversing the order on each round. Each median pools 36 observations. Repeated outputs must agree within each mode.
4. Yoomi matches case IDs, questions and references across the two sets of generated replies. It checks exact answers after trimming outer whitespace and rejects truncated responses. The report leaves end-to-end duration blank because the benchmark only measures first-token latency.

The timing excludes tokenization, model load, prefix setup, subsequent tokens, networking and queueing. A cold request still needs the shared prefix processed. These measurements apply to this exact prompt, model and machine. Throughput under load remains unmeasured.
