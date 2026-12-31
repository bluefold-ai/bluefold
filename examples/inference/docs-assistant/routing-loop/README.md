# When should a CLI expert step in?

**The two restored experts changed no answers. Learning a different limit for each command pair recovered one additional answer and lost one compared with a fixed 25% limit.** The [frozen candidate](selection.json) stayed within the 25 µs budget on both full evaluations. Yoomi [blocked the change](report.json) because it still missed requests, lost previous passes and failed to beat fixed routing on individual answers.

| Classifier | General requests | Targeted requests | Both actions right |
| --- | ---: | ---: | ---: |
| Previous [P12 text reference](../intent-loop/) | 117/120 | 92/108 | 38/54 |
| Text refit on 1,992 development rows | 116/120 | 94/108 | 40/54 |
| Fixed 25%, restored experts switched off | 117/120 | 98/108 | 44/54 |
| Fixed 25%, all 15 experts | 117/120 | 98/108 | 44/54 |
| Learned limits without contrasts or clause selection | 118/120 | 96/108 | 43/54 |
| **Learned limits, all 15 experts** | **117/120** | **98/108** | **45/54** |

The [general set](fresh.json) covers 24 commands with five new requests each. The [targeted set](challenge.json) changes the requested action within 54 matched situations across nine known confusions. Both sets are synthetic English requests. They have different sampling rules. Neither estimates live traffic or accuracy on the 14 extra labels found only in the seeds.

## Where the extra reviews went

Against plain retraining, the experts fixed one general answer and five targeted answers, losing one targeted pass. The general regression against the previous reference (ROUTE-101) originated in the text refit. Its top two labels were `watch` and `stop`, a pair with no expert. The expert for `stop` and `tasks` rescued ROUTE-113.

Holding the learned weights and selector constant isolates the effect of routing. Restoring `check / new` and `merge / pack` increased targeted reviews from 11 to 14 at the same 25% limit. Every prediction stayed the same. Learning separate limits increased reviews to 24, including two consequential calls to the `stop / tasks` expert at its new 40% limit.

| Request | Score gap | Fixed 25% | Learned 40% | Expected |
| --- | ---: | --- | --- | --- |
| SWITCH-101, end training by run ID | 30.1% | tasks | **stop** | stop |
| SWITCH-098, cancel the transfer and leave training alone | 36.0% | **tasks** | stop | tasks |

The second request was “How can I cancel the transfer and leave the training alone?” The feature extractor paired the leading verb with several later words. In the frozen `stop / tasks` weights, `cancel transfer` favored `tasks` by 3,251, while `cancel training` favored `stop` by 8,401. The specialist gave `stop` 58% net support. Even a 50% vote requirement would allow this change. A useful next experiment would distinguish the object of the action from the object the user wants to leave untouched. It would require new evaluations.

The [targeted audit](challenge-review.json) explains ten remaining errors. Four answers were outside the top two. Two lacked a specialist for the right pair and two exceeded the learned gap. One specialist abstained on a weak vote and one overturned a correct transfer answer. In the [general audit](review.json), experts reviewed five requests, changed one, agreed on three and abstained once.

## How Yoomi chose the limits

Both former P12 evaluations joined development. The [runner](../routing_loop.py) rebuilt the P12 text predictions, including one missed development answer. Each of four outer folds kept entire sources together. Within each training portion, current nominations used grouped inner folds. Separately, [historical replay](../../../../yoomi/expert_memory.py) trained P12 specialists on the first four source groups and tested on the next two, expanding the training prefix after each round. Each historical evaluation case contributed once. Only the fixed seeds and supported actions were available to these probes alongside their training groups. The primary fit also used the fold-specific P8 supplements.

The planner counts earlier fixes, losses and reviews at five possible relative gaps. A loss rules out that gap and wider ones. With a safe win, the narrowest gap recovering the most mistakes wins. Sparse evidence defaults to 25% when safe. One earlier win can restore a pair, so evidence for a revived expert can be thin. Yoomi refits the specialist weights on the current training split. It caches probe outcomes locally under the exact ordered training and evaluation groups, labels, prompts and recipe. The file stores fingerprints and outcomes without prompt text. Completed windows remain reusable when new groups arrive.

The [first attempt](initial.json) failed before either new evaluation. Full refitting improved 16 previous errors but overturned two correct answers. The cautious alternative lost one. We [amended the training procedure](plan.md) to let a harmful override on the training portion veto a gap. These in-sample checks cannot widen a limit or earn a nomination. They reduced `curves / log` from 40% to 25% and `pack / tools` from 50% to 10%. Development informed this amendment, so independent evaluations carry more weight.

| Grouped cross-validation | Correct / 1,992 | Reviews | Fixes vs refit | Lost vs refit |
| --- | ---: | ---: | ---: | ---: |
| Text refit | 1,912 | — | — | — |
| **Adaptive** | **1,921** | 51 | 9 | 0 |
| Same without contrasts | 1,916 | 51 | 6 | 2 |
| Cautious adaptive | 1,917 | 51 | 5 | 0 |
| Same without contrasts | 1,912 | 51 | 1 | 1 |

The four training splits produced 11, 12, 14 and 12 specialists. The final fit used 15 specialists and 120 matched pairs. Eleven limits stayed at 25%. The others were 10% for `pack / tools`, 40% for `stop / tasks`, 50% for `ask / tokens` and 75% for `models / tasks`. Weights, limits and selector occupy 67,102 bytes as compact JSON excluding the text primary. Both the refit and selected candidate answered every development request correctly.

## Warm prediction latency

| Scope | Text refit mean / p95 | Learned limits mean / p95 |
| --- | ---: | ---: |
| General, 120 requests | 12.1 / 15.3 µs | 13.9 / 18.1 µs |
| Targeted, 108 requests | 12.1 / 15.0 µs | 15.0 / 23.3 µs |
| Only the five general reviews | 9.1 / 10.7 µs | 16.1 / 20.0 µs |
| Only the 24 targeted reviews | 12.5 / 15.4 µs | 21.0 / 25.1 µs |

Ten alternating warm passes exclude training, loading and command execution. The gate applies to each complete cohort. The separately timed targeted reviews exceeded 25 µs at p95 by 0.1 µs. These small subsets repeat the same inputs and timing varies by run.

## Reproduce

Use an installed checkout with NumPy. Start with an empty project directory.

```sh
E=examples/inference/docs-assistant
python "$E/routing_loop.py" study-p13 --select-only
python "$E/routing_loop.py" study-p13
python "$E/routing_loop.py" study-p13
python "$E/routing_loop.py" replay-p13 --replay
```

The first command freezes the guarded fit before scoring. A [restart](resume.json) skips all five strategies. [Replay](verification.json) rebuilds the archived model and split plans without the local cache, checks weight digests, predictions, reviews and controls, and reconstructs the decision with the original timings.

In [desktop Auto improve](../../../../docs/desktop-classifier.md#learn-routing-limits), the smaller averaged perceptron uses project examples. On the same development data it built 22 specialists, restored one and generated 176 matched pairs. No general validation requests reached the experts. Both the desktop candidate and its text refit scored 112/120, below the recorded 117/120. The desktop candidate was also blocked.
