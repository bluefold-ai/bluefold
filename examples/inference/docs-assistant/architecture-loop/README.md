# Should the CLI Assistant switch to a two-stage classifier?

**Keep the current architecture.** The second stage helped in all four development folds, but on 120 new requests it corrected one error and introduced another. Refitting the existing classifier got the same total with fewer regressions and lower latency. The [acceptance checks](plan.md) blocked the switch and left the default assistant unchanged.

| Model on the same new requests | Correct | Fixed vs previous P8 | Lost vs previous P8 | Mean / p95 |
| --- | ---: | ---: | ---: | ---: |
| Frozen [P8](../pair-loop/) | 106/120 | — | — | 7.7 / 10.4 µs |
| P8 refit on expanded data | 110/120 | 4 | 0 | 7.7 / 10.2 µs |
| P9 text classifier with label-vector review | 110/120 | 5 | 1 | 9.2 / 16.8 µs |

The [new set](fresh.json) has five independently written synthetic English requests for each of 24 commands. Previous studies used different questions. These numbers measure command selection, with no command execution or external model calls. Latencies cover ten alternating warm passes against the frozen P8 model, excluding loading and fitting. Both P9 statistics were under 25 µs. The slower tail includes calls to the second stage.

## What did the second stage change?

Stage two reviewed 13 requests and changed three answers. The [report](report.json) contains all predictions and case IDs.

| Case | Request in brief | Refit → P9 | Expected | Effect |
| --- | --- | --- | --- | --- |
| ARCH-015 | Start installing TRL in the background | tasks → run | tools | Still wrong |
| ARCH-038 | Identify fields that job creation ignores | run → check | check | Fixed |
| ARCH-063 | Stop the experiment after closing its progress display | stop → watch | stop | Regressed |

Would wider routing help? In a separate [post-evaluation check](review.json), the expected command ranked second on seven of the refit's ten misses. The reviewer gave a unique, positive top score to the expected command only on ARCH-038, which was already fixed. Sending more requests to this same reviewer cannot recover another miss on this set. The audit did not change the threshold or selection.

Six of the ten remaining misses had an expected command of `tools`, `models` or `tasks`. A future test could distinguish starting an operation from checking or cancelling an existing one. It would need new evaluation data.

## How Yoomi chose a challenger

The [runner](../architecture_loop.py) rebuilt P8 and verified its weights and predictions. It moved P8's 120 evaluation cases into development and divided the resulting 1,296 requests into four folds by source. Each fit used 228 fixed seeds. Each fold regenerated the P8 pairs from the older training sources only, yielding 0, 9, 10 and 7 pairs, respectively. Every architecture saw the same data in a given split. Both full-data fits in the comparison used all seven original P8 pairs and recovered the six known mistakes.

| Architecture | Held-out correct | Reviewed | Changed | Fixed / lost by review |
| --- | ---: | ---: | ---: | ---: |
| P8 refit | 1,252 | — | — | — |
| Label vectors | 1,201 | — | — | — |
| Latent semantic analysis | 1,227 | — | — | — |
| Text then label vectors | **1,260** | 78 | 14 | 11 / 3 |
| Text then latent semantic analysis | 1,244 | 78 | 28 | 9 / 17 |

The [local models](../../../../yoomi/classifier_architecture.py) learn from training text and labels. The label model represents a word or word pair by its positive association with each command and compares a request with class centroids. The latent model projects the training matrix onto its leading 256 modes and fits ridge regression. Both projections are folded into the inference weights.

Two-stage candidates start with the P8 text classifier. They request a second opinion when the leaders tie or when the gap is within 25% of the positive top score. The reviewer must uniquely prefer the runner-up with a positive score to change the answer. The [selected model](selection.json) gained 1, 1, 1 and 5 correct predictions in the four folds. Its choice and weight digest were frozen before opening the new set. Only this challenger and the two controls went through final evaluation.

## Reproduce locally

Use an installed checkout with NumPy. The first two commands separate selection from evaluation. Omit the first command to run both together. Use an empty project folder for a new study.

```sh
E=examples/inference/docs-assistant
python "$E/architecture_loop.py" study-p9 --select-only
python "$E/architecture_loop.py" study-p9
python "$E/architecture_loop.py" study-p9
python "$E/architecture_loop.py" replay-p9 --replay
```

The [restart](resume.json) found all five trials and trained zero new models. [Replay](verification.json) rebuilt both refits and reproduced all three sets of predictions and review events. An empty replay folder uses the archived selection. A completed study folder checks the local selection. Runtime load can affect latency eligibility.

The [desktop comparison](../../../../docs/desktop-classifier.md#compare-architectures) uses a smaller text classifier and the project's own cases. A separate interface check reused this cohort. Its text control got 95/120 and its two-stage candidate got 101/120. Both trailed the recorded P8 predictions. Yoomi blocked this candidate too.
