# Can Yoomi find missing experts and train them on better examples?

**Yoomi found nine recurring confusions, including `models` versus `sample`, and trained nine experts with 36 additional examples. It kept the previous assistant.** All four models got all 120 new requests right. On a separate challenge the experts turned two correct answers into errors. Adding examples changed the weights of all nine experts, but did not change a single answer on either evaluation.

| Frozen classifier | [New requests](report.json) | [Targeted challenge](challenge-results.json) | Challenge mean / p95 |
| --- | ---: | ---: | ---: |
| Previous text model from [P10](../expert-loop/) | 120/120 | 91/108 | 9.7 / 12.5 µs |
| Text refit on expanded data | 120/120 | 91/108 | 9.7 / 12.3 µs |
| Same refit with experts, no new examples | 120/120 | 89/108 | 11.4 / 17.8 µs |
| Same refit with experts and new examples | 120/120 | 89/108 | 11.4 / 18.1 µs |

The [primary evaluation](fresh.json) used five unseen synthetic English requests for each of 24 commands. No expert ran. The [acceptance plan](plan.md) required a strict improvement over both the previous model and plain retraining. Yoomi blocked the change. Classification took 8.4 µs on average and 11.8 µs at p95 with experts enabled. The refit took 7.1 and 9.3 µs.

## Where the experts helped or hurt

An independent author then wrote [108 new synthetic questions](challenge.json) for the frozen models. Each pair got six requests per side, often sharing a topic but asking for different actions. This [diagnostic](challenge-plan.md) deliberately overrepresents difficult pairs. Its score cannot estimate performance on normal traffic. It played no role in model selection or adoption.

| Requested commands | Previous | Refit | With experts | Reviewed |
| --- | ---: | ---: | ---: | ---: |
| ask / tokens | 11 | 11 | 11 | 1 |
| check / split | 11 | 11 | 11 | 2 |
| models / sample | 10 | 11 | 11 | 2 |
| models / tasks | 11 | 11 | 11 | 0 |
| curves / log | 9 | 9 | 9 | 3 |
| pack / tools | 8 | 7 | 7 | 2 |
| merge / pack | 11 | 11 | 11 | 2 |
| set-test / watch | 9 | 9 | 8 | 1 |
| stop / tasks | 11 | 11 | 10 | 1 |
| **Total** | **91** | **91** | **89** | **14** |

On `models` versus `sample`, the refit alone learned to register weights under a local name (HARD-031). The expert left that answer alone. The remaining miss asked to train on bundled data (HARD-035). The primary ranked `models` and `check` first, so the `sample` expert could never fix it.

The refit missed 17 requests. The right label was second on 14. One pair lacked an expert. Seven of the other 13 exceeded the 25% routing gap. Experts saw six wrong answers and eight correct ones. They kept all six mistakes and changed two correct answers.

| Case | User's intent | Refit → expert | Strongest cues favoring the change |
| --- | --- | --- | --- |
| HARD-094 | Follow training progress after supplying test questions | watch → set-test | “questions”, “final”, “the final” |
| HARD-108 | Cancel an ongoing tool installation by ID | tasks → stop | “run”, “the wrong”, “wrong” |

Both experts gave too much weight to the background of the request. The [vote audit](challenge-results.json) records the net vote, total absolute weight and five strongest active terms for each reviewed case. Positive terms favor the runner-up. In these two cases the votes were 30.0% and 29.0%, above the 25% override threshold. Without new examples, both experts made the same mistakes.

The 14 reviewed requests took 15.7 µs on average and 19.0 µs at p95 with experts. Timings on the two new sets use ten alternating warm passes. Development timings use three. All exclude fitting, loading and command execution. The candidate stayed within 25 µs on these measurements.

## How the experts were chosen

P10's 120 former evaluation questions moved into development for a total of 1,536. The [runner](../gap_loop.py) used four outer folds grouped by source. In each training split, four inner folds identified unseen requests where a positive winner outranked the correct runner-up by at most half the winning score. Yoomi required three examples per label and at least two such errors per pair. It prioritized mistakes in both directions. Four pairs in the final fit met that stronger condition. The four outer fits discovered 8, 9, 11 and 10 pairs respectively.

For each pair, Yoomi ranked [documented actions](../pair-loop/actions.json) by the wording of each label's errors. It generated two balanced pairs using shared request frames. Each new example trained only the expert for that pair. All alternatives used identical primary training data within each split, including the 228 seed examples and any [P8 supplements](../pair-loop/) regenerated inside the split. The nine expert records occupy 38,256 bytes as compact JSON, excluding the primary model.

| Strategy | Without new examples | With new examples | Reviewed | Fixed / lost with examples |
| --- | ---: | ---: | ---: | ---: |
| Text refit | 1,473 | — | — | — |
| Word pairs, 25% | 1,475 | **1,475** | 25 | 4 / 2 |
| Fragments, 25% | 1,474 | 1,474 | 25 | 4 / 3 |
| Word pairs, 50% | 1,474 | 1,475 | 63 | 4 / 2 |
| Fragments, 50% | 1,472 | 1,472 | 63 | 4 / 5 |

The word models with new examples tied on total and worst fold accuracy. Menu order selected the 25% version. [Selection](selection.json) and [weight digests](freeze.json) were frozen before opening the primary questions. All training rows passed the final fit, including the seven previously missed requests. The text refit also recovered those seven.

## Reproduce locally

Use a checkout with NumPy installed. The first command makes the selection boundary explicit. Omit it for a one-command study in an empty project.

```sh
E=examples/inference/docs-assistant
python "$E/gap_loop.py" study-p11 --select-only
python "$E/gap_loop.py" study-p11
python "$E/gap_loop.py" study-p11
python "$E/gap_loop.py" replay-p11 --replay
python "$E/gap_challenge.py" replay-p11
```

A [restart](resume.json) remembered all nine trials and trained zero new models. [Replay](verification.json) reconstructs the selected expert list and weights, verifies all four prediction vectors and checks routing. The [diagnostic runner](../gap_challenge.py) additionally rebuilds all training folds to check separation before scoring. A clean run reproduced the frozen selection, examples, weights and predictions. Machine load can affect latency eligibility.

The [desktop option](../../../../docs/desktop-classifier.md#fill-expert-gaps) uses a smaller averaged perceptron and examples derived from the project's own requests. On the same CLI rows that separate workflow trained 18 experts with 68 additional examples. It improved its own text control from 112/120 to 113/120, still below the recorded reference of 120/120. The app blocked that change too.
