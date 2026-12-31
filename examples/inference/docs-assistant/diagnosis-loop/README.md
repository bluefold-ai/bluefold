# What held the CLI Assistant back?

**The candidate answered 113 of 120 new questions correctly.** The previous experimental model got 111 and a plain refit got 112 on these same questions. The candidate preserved all previous passes. Seven misses kept it below the [precommitted target](plan.md), so Yoomi left the default assistant unchanged.

## Which change helped?

| Model | Correct on the new set | Gain over P6 |
| --- | ---: | ---: |
| P6 as previously trained | 111/120 | — |
| P6 recipe refit on the larger development set | 112/120 | +1 |
| P7 with three- and four-character fragments | 113/120 | +2 |

A plain refit learned to route a request to export training curves to `curves` (DIAGNOSIS-118). The extra feature change also routed an evaluation tool filter to `tools` (DIAGNOSIS-014). This is a one-question advantage over refitting. The [120 synthetic English requests](fresh.json) cover five phrasings for each of 24 commands. They provide limited evidence about future requests. The [previous study](../memory-loop/) measured a different set.

## From a stalled run to a testable hypothesis

The [runner](../diagnosis_loop.py) reproduced the P6 candidate, moved its previous 120 evaluation questions into development and retained its four mistakes. It grouped the 1,056 development questions by source into four folds. Each training split kept the same 228 seed examples.

| Development probe | Held-out correct |
| --- | ---: |
| First half of each training split | 993/1,056 |
| Complementary half | 987/1,056 |
| Full training split | 1,020/1,056 |
| Full split with additional character features | 1,021/1,056 |

The full training split beat the average of its halves in all four folds. Extra features helped in one fold. Neither full model answered the four prior mistakes correctly when their source was held out. No competing label crossed the wording-overlap threshold on those mistakes. This check cannot rule out ambiguity.

The [diagnosis](diagnosis.json) prioritized broader training coverage. It also ranked character features first among the bundled method notes. The runner used a fixed menu for the diagnosed category. There was no network search. Four extra data trials held the P6 recipe constant.

| Added training source | Examples | Held-out correct | Change from plain refit |
| --- | ---: | ---: | ---: |
| [Command descriptions](../commands.txt) | 38 | 1,018 | −2 |
| [CLI help](../help.txt) | 38 | 1,019 | −1 |
| [Earlier contrast examples](../review/contrast.json) | 20 | 1,020 | 0 |
| All three sources | 96 | 1,014 | −6 |

More examples from the existing distribution helped in the probe. Appending the available reference material failed to improve on a plain refit. All six final fits answered all 1,056 development questions correctly. The runner froze the [selection](selection.json) and model digest before opening the new set.

## Latency and reproducibility

| Measurement | P6 mean / p95 | P7 mean / p95 |
| --- | ---: | ---: |
| [Original evaluation](report.json) | 8.1 / 11.0 µs | 9.2 / 14.3 µs |
| [Rebuild with precomputed fragment sums](verification.json) | 8.0 / 10.6 µs | 7.8 / 10.1 µs |

The first evaluation showed a slowdown within the 25 µs budget. In the subsequent rebuild, Yoomi summed each known four-character fragment with its three-character prefix at model load time. This preserved the weight digest and every prediction. Each comparison used one warmup and ten timed passes, alternating order. The measurements cover local classification only. They exclude loading, training and command execution. No predicted command ran. The rebuild reused the same questions.

The [follow-up](follow-up.json) recommends collecting requests that contrast similar actions. A useful pair would ask to cancel a model download (`tasks cancel`) and stop a training run (`stop`). Both can mention a job ID. Keep new evaluation cases separate from those examples.

## Run locally

Use an installed checkout with NumPy. The first two commands split selection from evaluation so the selection can be inspected. Omitting `--select-only` runs both stages at once.

```sh
E=examples/inference/docs-assistant
python "$E/diagnosis_loop.py" study-p7 --select-only
python "$E/diagnosis_loop.py" study-p7
python "$E/diagnosis_loop.py" study-p7
python "$E/diagnosis_loop.py" replay-p7 --replay
```

The [restart](resume.json) trains zero additional strategies. In an empty output folder, replay rebuilds the archived candidate. In a completed study folder it checks that folder's candidate. Different machines and workloads can affect which candidates meet the latency limit.
