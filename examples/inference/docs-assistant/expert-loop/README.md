# Can small experts correct the CLI Assistant on close calls?

**The expert model and a plain refit each answered 113 of 120 new questions correctly.** Four questions reached an expert. One wrong answer became correct and one correct answer became wrong. The [acceptance checks](plan.md) blocked the change, leaving the default assistant untouched.

| Model | Correct on new requests | Gain over previous text model | Passes lost vs previous text model |
| --- | ---: | ---: | ---: |
| [P9 text control](../architecture-loop/) | 110/120 | — | — |
| Text control refit on expanded data | 113/120 | +3 | 1 |
| Same refit with 24 binary experts | 113/120 | +3 | 0 |

The previous reference is the text control from P9. P9's two-stage candidate was blocked. All three models answered the same [120 synthetic English questions](fresh.json), five per command. The older 120 P9 questions moved into development. The gain of three over the previous text model also appeared with retraining alone.

## What did the experts do?

Each [expert](../../../../yoomi/pair_experts.py) can distinguish just two labels. The final model uses up to 256 weighted words and character fragments per pair. The 24 expert records occupy 81,032 bytes as compact JSON, excluding the main classifier and in-memory lookup tables. At most one expert runs for each question.

| Case | Request in brief | First two choices | Final answer | Effect vs refit |
| --- | --- | --- | --- | --- |
| EXPERT-022 | Cancel a checkpoint transfer by ID | stop, tasks | stop | Still wrong |
| EXPERT-025 | Abort a waiting background installer | stop, tasks | tasks | Fixed |
| EXPERT-047 | Prepare a job with a custom system prompt | new, ask | new | Still correct |
| EXPERT-060 | Poll the current step and time remaining | watch, limit | limit | Regressed |

The [review log](review.json) also shows why some misses never reached an expert. On EXPERT-016 and EXPERT-044 the first two choices were `models` and `sample`, in opposite orders. The scores were close but that pair had no trained expert. A useful next experiment would collect more examples distinguishing local model registration from starting the sample job. These questions now belong to development if used to guide further changes.

## How the pairs were selected

The [runner](../expert_loop.py) used 1,416 development requests grouped by source. Within each of four outer training splits, three inner folds generated out-of-fold text predictions. An error nominated a pair if the first score was positive and the runner-up was correct. Yoomi ranked pairs by mistake count and kept at most 24 with at least three development examples per label. The 228 fixed seed examples helped fit the inner classifiers. Neither seed nor generated examples counted toward error counts or minimum support.

For each outer split, all strategies trained on the same development portion, fixed seeds and regenerated [P8 pairs](../pair-loop/). Each specialist used only examples of its two labels. The [selection](selection.json) records the separate expert lists for all folds and the full fit. The four training splits each produced 23 experts. The full fit produced 24.

| Strategy | Correct across 1,416 held-out predictions | Reviewed | Fixed | Lost |
| --- | ---: | ---: | ---: | ---: |
| Text refit | 1,367 | — | — | — |
| Word pairs, 25% gap | 1,368 | 48 | 4 | 3 |
| Character fragments, 25% gap | **1,370** | 48 | 5 | 2 |
| Word pairs, 50% gap | 1,367 | 103 | 7 | 7 |
| Character fragments, 50% gap | 1,369 | 103 | 6 | 4 |

All five full fits recovered the ten known development misses. The winning expert model required a positive first score and a gap of at most 25% of that score. The competing label needed a net vote of at least a quarter of the total absolute evidence. Missing experts, tied expert votes and weak votes left the first answer in place. The runner froze selection and weights before opening the new questions, then verified that the primary weights matched the refit exactly.

## What did review cost?

| Warm classification | Overall mean / p95 | Mean / p95 on the four reviewed questions |
| --- | ---: | ---: |
| Original expert implementation | 8.7 / 11.6 µs | 24.6 / 31.2 µs |
| Rebuilt with precomputed word fragments | 9.0 / 11.8 µs | 11.6 / 15.4 µs |
| Matched text refit in that rebuild | 7.8 / 10.3 µs | 6.9 / 9.2 µs |

Only 4 of 120 questions needed a second stage, so the [initial overall measurement](report.json) concealed the [slower reviewed cases](routed-before.json). At load time Yoomi now indexes the relevant fragments for up to 4,096 words from the primary model. Unseen words use the same feature extraction on demand. No evaluation prompt is cached.

The [clean rebuild](rebuild.json) reproduced the same expert lists, fold scores, weight digests, routes and predictions. A separate [replay](review.json) measured 15.7 µs p95 on the same four reviewed requests. Each comparison used ten alternating warm passes. Timings exclude training, loading and command execution. Four distinct requests offer limited evidence about latency on other difficult cases.

## Reproduce the study

Use an installed checkout with NumPy. The first command separates model selection from evaluation. Omit it for a single end-to-end run in a new folder.

```sh
E=examples/inference/docs-assistant
python "$E/expert_loop.py" study-p10 --select-only
python "$E/expert_loop.py" study-p10
python "$E/expert_loop.py" study-p10
python "$E/expert_loop.py" replay-p10 --replay
```

A [restart](resume.json) recognizes all five trials and trains zero new models. [Replay](verification.json) uses the archived selection in an empty folder or the local selection in a completed project. It rediscovers the pairs, rebuilds the weights and checks predictions. Machine load can affect latency eligibility.

The [desktop option](../../../../docs/desktop-classifier.md#train-pair-experts) uses a smaller averaged perceptron, with no fixed CLI seed or generated pairs. A separate interface check reused the same data. Word experts improved that text model from 106 to 108 correct with no lost control passes. They still trailed the recorded reference at 110, so the app blocked that change too.
