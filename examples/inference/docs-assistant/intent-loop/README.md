# Can the CLI Assistant tell what the user wants now?

**The intent experts corrected one additional answer on each of two new evaluations, preserving every pass from plain retraining.** Yoomi kept the previous assistant because both scores fell short of the [100% goal](plan.md).

| Classifier | General requests | Targeted requests | Both actions correct in a pair |
| --- | ---: | ---: | ---: |
| Previous [P11 text reference](../gap-loop/) | 115/120 | 92/108 | 38/54 |
| Text refit on expanded development data | 116/120 | 97/108 | 43/54 |
| Action and object experts without contrasts | 116/120 | 97/108 | 43/54 |
| **Intent experts trained on contrasts** | **117/120** | **98/108** | **44/54** |

The [general questions](fresh.json) cover the same 24 commands as development, five requests each. Another 14 labels appear only in the fixed seeds and have no independent accuracy estimate. The [targeted questions](challenge.json) focus on nine previously troublesome pairs. Each adjacent pair shares background and changes what the user asks for. Separate authors wrote both English sets for this experiment. These are synthetic requests. The targeted score measures the chosen confusions and does not estimate general traffic accuracy.

## What changed?

One targeted pair starts with “The TensorBoard folder is shared between Yoomi and another trainer.”

| Current request | Text refit | Intent experts |
| --- | --- | --- |
| Read the loss history the other trainer left there. | curves | **log** |
| Write run elm's metrics there as a new event file. | curves | **curves** |

The intent model selected the request to read the loss history and changed the first prediction (FOCUS-049). It left the second answer alone. Experts without contrasts also got this pair right, but lost a different pass (FOCUS-104) about checking an installation. On the general set, the expert distinguished creating a job from checking three input files (INTENT-018).

The [frozen report](report.json) includes each selected clause, vote and decision. Across the two sets the experts reviewed six requests. They changed two answers, agreed with three and abstained once when they could not identify a clear request. The abstention kept a correct answer (FOCUS-071). Six reviews give limited evidence about future mistakes.

| Targeted commands, 12 requests each | Previous | Text refit | Intent experts |
| --- | ---: | ---: | ---: |
| ask / tokens | 11 | 11 | 11 |
| check / split | 10 | 11 | 11 |
| models / sample | 11 | 11 | 11 |
| models / tasks | 10 | 11 | 11 |
| curves / log | 10 | 10 | 11 |
| pack / tools | 10 | 11 | 11 |
| merge / pack | 11 | 11 | 11 |
| set-test / watch | 10 | 11 | 11 |
| stop / tasks | 9 | 10 | 10 |
| **Total** | **92** | **97** | **98** |

## Why ten hard cases still failed

On all ten remaining [targeted misses](challenge-review.json), the correct command ranked second. Seven lacked a matching expert. For example, on FOCUS-032 the assistant proposed `sample` before `models` for a request to register an existing folder. This pair qualified in P11 but disappeared from the new list. The other three had an expert, but the leading score put the runner-up outside the 25% routing threshold. None reached the second stage. On the [general set](review.json), all three remaining errors lacked a matching expert and one correct answer ranked below second place.

A useful follow-up would retain evidence about pairs that drop out between rounds and check whether the retained specialists still improve unseen requests. These two evaluations would then become development data.

## What Yoomi trained

P11's former general and targeted evaluations moved into development, bringing the total to 1,764. The [runner](../intent_loop.py) grouped four outer folds by source, keeping the previous targeted set together. Four inner folds on each training portion found repeated close calls. Only a positive winner with a correct runner-up within 50% of its score could nominate a pair. Each pair needed two such mistakes and at least three examples per label. The outer fits produced 12, 10, 9 and 8 specialists. The final fit selected 10.

Yoomi built **80 matched pairs** from the [documented actions](../pair-loop/actions.json), varying clause order and time references. A [small linear selector](../../../../yoomi/intent_experts.py) learned to recognize the current request using leading words, question forms and temporal markers. Each binary expert scored the chosen clause using words, an approximate action from the first content word, the remaining object terms and their combinations. These English heuristics can miss implicit actions. The selector and specialists together occupy 44,888 bytes as compact JSON, excluding the primary model.

All alternatives used the same primary training data, including 228 seeds and fold-specific P8 supplements. The matched controls use the full prompt with the same action and object features, removing both the extra examples and the learned selector. That comparison measures their combined effect.

| Four-fold results | Correct / 1,764 | Reviewed | Fixed vs refit | Lost vs refit |
| --- | ---: | ---: | ---: | ---: |
| Text refit | 1,693 | — | — | — |
| Whole-request word experts, 25% | 1,697 | 31 | 8 | 4 |
| Whole-request word experts, 50% | 1,695 | 99 | 8 | 6 |
| **Intent, 25%** | **1,699** | **31** | **7** | **1** |
| Same without contrasts | 1,697 | 31 | 5 | 1 |
| Cautious, 25% | 1,696 | 31 | 4 | 1 |
| Same without contrasts | 1,693 | 31 | 1 | 1 |
| Intent, 50% | 1,698 | 99 | 8 | 3 |
| Same without contrasts | 1,697 | 99 | 6 | 5 |

The [selection](selection.json) was frozen before either evaluation. A single expert may review a positive first score when the relative gap is at most 25%. Overriding requires two distinct content words supporting the second label and a net vote worth at least 25% of the total absolute evidence. The cautious alternative requires 50%. The selected full fit recovered 16 of 17 prior development errors with no lost passes, leaving HARD-050. Plain retraining also recovered 16.

## Warm prediction latency

| Scope | Text refit mean / p95 | Intent experts mean / p95 |
| --- | ---: | ---: |
| General, 120 requests | 10.0 / 13.0 µs | 11.1 / 14.3 µs |
| Targeted, 108 requests | 10.2 / 14.9 µs | 11.6 / 17.5 µs |
| Only the five targeted requests reviewed | 9.6 / 13.5 µs | 16.0 / 20.6 µs |

The measurements cover ten alternating warm passes. They exclude load time, training and command execution. The 25 µs budget held on both cohorts. The last row repeats just five distinct inputs and has higher uncertainty. The single reviewed general request was timed separately in the [general audit](review.json).

## Reproduce

Use an installed checkout with NumPy. The first command makes the selection boundary explicit. It is optional in an empty project.

```sh
E=examples/inference/docs-assistant
python "$E/intent_loop.py" study-p12 --select-only
python "$E/intent_loop.py" study-p12
python "$E/intent_loop.py" study-p12
python "$E/intent_loop.py" replay-p12 --replay
```

A [restart](resume.json) skips all nine trials. [Replay](verification.json) rebuilds the training plans, checks weights, repeats all four predictions on each set, checks votes and reconstructs the decision with the original timings. It writes separate general and targeted review files. A second training run in an empty project reproduced the fold scores, examples, weight digests, predictions and decision. A new training run may see different latencies.

In [desktop Auto improve](../../../../docs/desktop-classifier.md#focus-on-current-request), the smaller averaged perceptron uses project requests for generation. On the same CLI development data it trained 24 experts with 192 matched pairs. It tied its text refit at 110/120 general requests, behind the recorded 115/120. The app blocked the change.
