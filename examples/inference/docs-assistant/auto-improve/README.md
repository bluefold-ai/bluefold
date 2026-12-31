# Can Yoomi repair its own CLI Assistant?

**Two known mistakes fixed, no gain on new questions.** Yoomi kept the original assistant. The [plan](plan.md) and [72 synthetic questions](fresh.json) were frozen before optimization. Their author knew the previous failures. These results measure command selection on this set, not performance on real user traffic.

| Live inputs | Correct before → after | Regressions | Mean warm ms | p95 ms |
| --- | ---: | ---: | ---: | ---: |
| 528 development | 526 → 528 | 0 | 2.46 → 2.51 | 11.73 → 11.82 |
| 72 reserved | 69 → 69 | 0 | 7.27 → 7.43 | 15.14 → 15.38 |

Yoomi found two cases where the [previous assistant](../review/) returned `check`. It looked for terms shared with at least two passing examples of the expected command. It replayed each proposed rule on all development answers. A rule had to improve accuracy and preserve every passing case.

1. Matching `how` lost seven passes. Rejected.
2. Matching `checkpoint` redirected `check` to `models`. Accepted.
3. Matching `with` lost two passes. Rejected.
4. Matching the five-letter prefix `gener` redirected `check` to `sample`. Accepted.

The policy reads only the prompt and original answer. It adds no model calls, changes no weights and executes no commands. When rules disagree it preserves the original answer. Answer records establish a mismatch, but cannot explain which internal stage caused it.

The [live report](report.json) includes individual trials and timing totals. Each path ran once to warm up, then once on development and five times on reserved inputs, alternating order. Both mean and p95 on reserved inputs stayed within the default 5% slowdown allowance. Timing varies by run. AUTO-08, AUTO-20 and AUTO-36 still failed the 100% accuracy target. If these cases inform the next change, reserve new questions for its evaluation.

## Reproduce from the repository root

Check the saved policy and [reserved responses](answers.json) without loading a model.

```sh
python -m pytest -q tests/test_auto_improve_agent.py
```

For a live run use the [Apple Silicon setup](../model-study/#refit-on-apple-silicon) and two new project folders.

```sh
E=examples/inference/docs-assistant
python "$E/review_route.py" replay-528 --rebuild
python "$E/auto_run.py" replay-600 --weights replay-528/review.npz
python -m yoomi auto-improve review-528 --project replay-600 --diagnose
python -m yoomi auto-improve review-528 --project replay-600 --goal 100 --trials 8 --validation auto-fresh-before --json
```

Open replay-600 in **Regression → Auto improve**. Choose `review-528` and `auto-fresh-before`. The desktop and CLI replay saved responses locally. Only the [Python example](../auto_run.py) runs the actual assistant.

For your own agent, call `yoomi.auto_improve.run(project, baseline, predict, validation)` with a recorded version and a list of dictionaries containing only `id`, `prompt` and `expected`. Use distinct inputs and IDs. Supply a trusted, deterministic, side-effect-free local function returning one short label. It runs four times per development input and twelve times per validation input by default. Choose a new `prefix` for each run. Review the four saved before/after versions before using any policy. No changes are applied automatically.
