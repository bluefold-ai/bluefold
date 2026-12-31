# Does grouped training improve unseen CLI answers within the speed budget?

**Keep the experimental model offline.** It corrected the three remaining development failures. On 48 separate confirmation prompts it fixed one dataset split request but lost a previously correct training launch request. Accuracy was unchanged. Both speed limits passed.

| Questions | P2 → P3 correct | Fixed / lost | Warm mean ms | Warm p95 ms |
| --- | ---: | ---: | ---: | ---: |
| Development, 672 | 669 → 672 | 3 / 0 | 0.0299 → 0.0270 | 0.0455 → 0.0413 |
| Pilot inputs replayed, 96 | 84 → 89 | 5 / 0 | 0.0201 → 0.0176 | 0.0245 → 0.0211 |
| Confirmation, 48 | 44 → 44 | 1 / 1 | 0.0205 → 0.0179 | 0.0250 → 0.0214 |

The [recording](report.json) includes per-question answers, calibration timings and fold scores. Timings cover warm classification in the same process, excluding loading, training and CLI startup. The baseline is the fast [P2 experiment](../strategy/). We alternate order, warm up both arms, and time ten passes per reserved set and one per development comparison. Two runs agreed on all predictions. These small synthetic sets share an author familiar with earlier errors. They provide limited evidence about real traffic.

## Selection and the failed pilot

The [plan](plan.md) reserved [96 requests](fresh.json). We split 12 development batches into four folds by source. Each fit saw 228 seed examples plus only the training folds. We tested four ridge penalties with and without automatically paired examples. For augmentation, we shorten polite requests with shared words and different labels. We retain the original labels. The best plain fit scored 636/672 out of fold at penalty 0.5. The augmented version scored 635. These are selection scores. The final fast classifier refits all 672 examples plus the seed, precomputes weighted rows and skips score normalization for argmax. No response rules or Qwen3 weights are needed for this candidate.

The [first pilot](pilot.json) scored 91/96 but missed the speed budget. Calibration triggered no actual Qwen3 calls because a second routing check could bypass review. Mean latency jumped from 0.0271 to 0.3380 ms on reserved prompts. After this observation we reserved [48 new prompts](confirm.json) and required actual reviewer execution during calibration. The revised test triggered 15 and 3 Qwen3 calls per 180 inputs at thresholds 0.08 and 0.02. Neither fit the budget. The selected threshold was zero. Treat the 96 inputs as a replay after this change.

A recommendation requires 100% accuracy, no regressions, improvement on reserved inputs, and at most 5% slowdown in both mean and p95 on each split. No policy is deployed. CONFIRM-22 asks to launch training, but the candidate chose job setup. Preserve this distinction in future testing and reserve new inputs before tuning further.

## Reproduce

From the repository root with the [MLX setup](../model-study/#refit-on-apple-silicon), use new paths for each output.

```sh
E=examples/inference/docs-assistant
python "$E/review_route.py" replay-528 --rebuild
python "$E/strategy_candidate.py" p2.npz --rebuild
python "$E/generalize.py" replay-p3 --baseline p2.npz --review replay-528/review.npz
```

The [runner](../generalize.py) saves selection.json and candidate.npz before opening the reserved files, then records gen.json and confirm.json. Calibration depends on hardware and load. Use `python -m pytest -q tests/test_generalization.py` to inspect the recorded decisions without loading a model.
