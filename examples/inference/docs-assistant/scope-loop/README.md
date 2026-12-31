# Which action should the CLI Assistant leave alone?

**On 108 new requests about competing actions, teaching experts to set aside excluded wording fixed three additional answers without losing a pass.** The general score stayed flat against the same experts. Yoomi [blocked the change](report.json) because the model fell short of the 100% goal, lost previous passes and showed no general gain.

| Classifier | General requests | Targeted requests | Both actions right |
| --- | ---: | ---: | ---: |
| Previous [P13 text reference](../routing-loop/) | 115/120 | 77/108 | 24/54 |
| Text refit on 2,220 development rows | 114/120 | 74/108 | 21/54 |
| Same specialists without the new role training | 114/120 | 78/108 | 25/54 |
| **Specialists with role training** | **114/120** | **81/108** | **28/54** |

The [general set](fresh.json) contains five questions per command across 24 commands. The [targeted set](challenge.json) tests six matched reversals for each of nine command pairs. Each reversal changes what the user wants to do or preserve. The targeted questions emphasize exclusions. Both sets are synthetic English requests. They use different sampling rules, and scores from earlier studies used different questions.

## What changed an answer?

One user asks “How can I estimate the input length without getting a reply from the base model?” The original expert saw a request about a reply. The trained role classifier set aside “without getting a reply from the base model” and the specialist chose `tokens`.

| New fix | Requested action | Excluded action | Before → after |
| --- | --- | --- | --- |
| OBJECT-002 | Estimate input length | Get a reply | ask → tokens |
| OBJECT-084 | Create a merged checkpoint | Rebuild an offline folder | pack → merge |
| OBJECT-092 | Supply held-out questions | Open a live view | watch → set-test |

The two expert variants saw the same 33 targeted and two general requests. On the targeted set the new model recognized exclusions in 16 reviews. All three extra fixes involved “without”. This gives limited evidence for other phrasings. The model made seven correct overrides in total, agreed 20 times and abstained six times. On the general set it changed no answers.

The new `stop / tasks` questions illustrate the remaining limit. The assistant answered six of twelve correctly. None reached that specialist. In four of its six misses, the correct command ranked second but fell outside the 25% review limit. In the other two, it ranked below second place.

Compared with the **previous text reference**, the new model lost one general pass and four targeted passes. Those five misses were already present in the expanded text refit. For example, SCOPE-075 asked about creating a job and supplying test data later. The refit answered `set-test` instead of `new`. The expert stage never received that request.

## The original transfer error

In a separate [historical replay](diagnostic.json), we reconstructed the P13 model on its original 1,992 rows and added only the new role training. The assistant gave these answers with the same primary weights, experts and routing limits.

| Historical request | Before | After |
| --- | --- | --- |
| Cancel the transfer and leave the training alone | stop | **tasks** |
| Cancel the training and leave the transfer alone | stop | **stop** |

The transfer case (SWITCH-098) formerly combined “cancel” with “training”. Removing the protected clause left insufficient evidence for an override, so the primary answer stood. This recovered one historical answer, raising targeted accuracy from 98 to 99 of 108 with no regression. The reverse is a hand-written check. This replay informed development and carries no credit in the new evaluation.

## How Yoomi trained and selected the model

The [runner](../scope_loop.py) moved both previous evaluations into development and verified the previous text predictions. It rebuilt the earlier supplements, historical probes, nominations and routing limits inside four source-grouped folds and again for the full fit. The [selection](selection.json) was frozen before scoring either new cohort. The matched control, called `unaugmented` in the report, keeps the existing intent examples, primary, selector, specialist weights, routing limits and vote threshold.

The final fit used 17 specialists, including four restored pairs. From 136 matched pairs in the existing training plan, the [generator](../../../../yoomi/scope_experts.py) built **192 additional pairs** that switch the requested and excluded actions. It also varies which comes first. It skips sources that already contain competing clauses. Each pair stays together during duplicate filtering. Yoomi checks complete prompts and both annotated spans for overlap with held-out data.

The shared classifier learns signed weights for English grammatical cues from the annotated spans. The 17 weights occupy 299 bytes as compact JSON. Only routed requests reach this classifier. When it recognizes a protected clause, the expert scores the remaining request with its existing action and object features. Two supporting content words are still required for an override. The trained cues and clause boundaries cover a limited set of English constructions.

| Four-fold scores | Correct / 2,220 | Fixes vs refit | Lost vs refit |
| --- | ---: | ---: | ---: |
| Text refit | 2,133 | — | — |
| Adaptive experts | 2,140 | 9 | 2 |
| **Action scope** | **2,141** | **9** | **1** |
| Cautious adaptive experts | 2,137 | 5 | 1 |
| Cautious action scope | 2,138 | 5 | 0 |

All expert variants reviewed 92 held-out requests. The [planned selection rule](plan.md) favored total correct among eligible new candidates. The selected full fit recovered all 18 previous development errors with zero training losses.

## Warm prediction latency

| Scope | Text refit mean / p95 | With role training mean / p95 |
| --- | ---: | ---: |
| General, 120 requests | 8.0 / 11.5 µs | 9.1 / 12.9 µs |
| Targeted, 108 requests | 10.8 / 13.9 µs | 14.9 / 24.2 µs |
| Two general requests reviewed | 5.8 / 7.5 µs | 12.1 / 15.2 µs |
| 33 targeted requests reviewed | 11.0 / 13.7 µs | 20.4 / 24.3 µs |

Both cohorts passed the 25 µs mean and p95 budget. Ten alternating warm passes exclude loading, training and execution of commands. Timing varies by run, especially on small subsets. See the [general](review.json) and [targeted](challenge-review.json) review audits.

## What did the routing limit miss?

Of 27 targeted errors, seven had the correct command outside the top two, two lacked a matching specialist and six survived review. The other twelve had a matching specialist and the correct runner-up, but the score gap prevented review.

A [post-evaluation diagnostic](capacity.json) let every available specialist vote when the top score was positive. It included correct predictions as well as mistakes. Across 21 extra general and 50 extra targeted reviews, one general answer and eight targeted answers would change from wrong to right with no lost passes. This deliberately bypassed the gap limit after evaluation. It has no latency result or independent validation. A follow-up could test whether a protection cue warrants review even when the primary leads by a wide margin.

## Reproduce

Use an installed checkout with NumPy and start the study in an empty directory.

```sh
E=examples/inference/docs-assistant
python "$E/scope_diagnostic.py"
python "$E/scope_loop.py" study-p14 --select-only
python "$E/scope_loop.py" study-p14
python "$E/scope_loop.py" study-p14
python "$E/scope_loop.py" replay-p14 --replay
python "$E/scope_capacity.py"
```

[Restart](resume.json) skips all five trials. [Replay](verification.json) rebuilds the archived study without cached probes, verifies both weight digests, predictions, reviews and matched controls, then checks the decision using the recorded timings.

[Desktop Auto improve](../../../../docs/desktop-classifier.md#distinguish-what-to-keep) uses a smaller averaged perceptron with project examples. On these development rows it built 24 specialists and 228 additional reversal pairs. Five general requests reached the experts. Two fixes and no losses raised the desktop text score from 108 to 110 of 120. The recorded reference scored 115. The app blocked this candidate too.
