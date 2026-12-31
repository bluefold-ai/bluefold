# Choosing a repair for the CLI Assistant

**Keep the current default.** All three previous misses were fixed. On [72 reserved questions](fresh.json), the selected classifier fixed three other cases and broke three previously passing cases. The [report](report.json) records the blocked decision and all 14 trials. The [answers](answers.json) show both versions.

| Input | Correct before → after | Regressions | Mean warm ms | p95 ms |
| --- | ---: | ---: | ---: | ---: |
| 600 development | 597 → 600 | 0 | 3.128 → 0.069 | 12.958 → 0.114 |
| 72 reserved | 69 → 69 | 3 | 5.931 → 0.062 | 12.060 → 0.102 |

The baseline is the [previous experimental policy](../auto-improve/) with its Qwen3 reviewer, including the previous 72 questions in development. Both arms use the same final label policy. The first classifier was right on AUTO-08, AUTO-20 and AUTO-36 before review. Yoomi prioritized routing trials. Bypassing review alone lost 31 passes. Changing the score blend or removing the instruction also lost passes. Augmenting examples fixed one mistake without losses. Refitting the lexical classifier and bypassing review fixed all three.

The selected model uses word and character trigram features fitted on 228 original training pairs and the 597 passing development examples. The three errors were excluded from fitting and used to select the winner. Development scores include training examples. No Qwen3 weights changed. The speedup comes from skipping model review. These warm timings exclude loading, training and CLI startup.

The same author familiar with the earlier failures wrote the synthetic questions before strategy selection. No normalized prompt overlaps the development, original training or contrast sets. The 100% target, zero regression requirement and 5% allowance on both mean and p95 were checked after selection. The fresh regressions were tools → tasks (09), split → watch (19) and merge → serve (63). Two live runs produced identical per-case answers. Reserve another evaluation set if tuning on these failures.

## Reproduce

From the repository root, with NumPy, rebuild and verify the experimental classifier against all 672 cases. Use a new archive path.

```sh
E=examples/inference/docs-assistant
python "$E/strategy_candidate.py" candidate.npz --rebuild --question "How do I put a percentage of the full file aside for validation?"
```

For live selection, use the [MLX setup](../model-study/#refit-on-apple-silicon) and new project directories.

```sh
python "$E/review_route.py" replay-528 --rebuild
python "$E/strategy_run.py" replay-672 --weights replay-528/review.npz
```

The [example](../strategy_run.py) passes a local registry to `yoomi.auto_improve.run` through `strategies`. Each family (route, prompt, augment, refit) maps trial names to trusted Python builders. Each builder receives only passing development pairs and returns a deterministic prompt-to-label function. An optional `first_pass` function reports early predictions. The runner prioritizes routing when a correct early answer was lost, augmentation for sparse labels, otherwise prompt changes. It accepts only strict reductions of the remaining error set, then reruns both arms live. Builders run in the caller's process. Use local functions without side effects. The desktop replay does not execute these callbacks.
