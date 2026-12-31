# Do generated training pairs help the CLI Assistant?

**Yoomi answered 114 of 120 new questions correctly (95%).** Retraining on the expanded development set alone got 113. The extra correct answer came from a request to track a package installation by ID. All previously correct answers stayed correct. Six mistakes kept the result below the [100% target](plan.md), so the default assistant stayed unchanged.

| Classifier | Correct on the same 120 questions | Previously correct answers lost |
| --- | ---: | ---: |
| Previous [P7 candidate](../diagnosis-loop/) | 112 | — |
| P7 refit on all 1,176 development questions | 113 | 0 |
| P8 with seven generated pairs | 114 | 0 |

A separate author wrote [five synthetic English requests per command](fresh.json) for 24 commands. The new set differs from the one used in the P7 study. A one-question gain on this set provides limited evidence about future requests.

## How Yoomi generated the pairs

The [runner](../pair_loop.py) moved the previous 120 evaluation requests into development alongside 1,056 older cases. It kept the same 228 seed examples and P7 ridge classifier. Within each of four folds grouped by source, Yoomi rebuilt the reference on the older training sources and identified label confusions on the training side. The fold that held out the previous evaluation source yielded no training mistakes and no pairs.

The [action catalog](actions.json) was compiled separately from the [command descriptions](../commands.txt), [help text](../help.txt) and [CLI implementation](../../../../bluefold/engine/cli.py). Each entry specifies which verbs and objects can go together. Yoomi automatically ranks combinations by words shared with observed errors and between the two actions, then places both in the same English question frame. One pair illustrates the distinction between two cancellation commands.

- **stop** · How would I cancel a running training job?
- **tasks** · How would I cancel a pending download by task ID?

The [generator](../../../../yoomi/contrast_pairs.py) checks support, wording, label conflicts and duplicates. It rejects an entire pair if either side fails. These checks cannot guarantee that every paraphrase has the right meaning. Each split gets its own batch. A normalized collision with a held-out or reserved question invalidates the evaluation. The [generation record](generation.json) includes source references, rejection counts, split digests and full-fit examples.

## What changed the result?

| Training condition | Pairs in final fit | Correct across four held-out folds |
| --- | ---: | ---: |
| Plain refit | 0 | 1,143 / 1,176 |
| One focused pair per confusion | 7 | **1,145 / 1,176** |
| Up to two focused pairs | 14 | 1,142 / 1,176 |
| Up to four focused pairs | 28 | 1,141 / 1,176 |
| Up to two pairs ignoring error wording | 14 | 1,143 / 1,176 |
| Up to two pairs from correct recorded requests | 13 | 1,141 / 1,176 |

All six final fits recovered the seven known misses on development. The winning condition gained two correct predictions in one fold and tied the plain refit in the other three. Yoomi froze the [selection and model digest](selection.json) and the generated data before evaluating the new questions.

On PAIR-013, removing an old version of TRL, both refits correctly chose `tools`. Only P8 answered PAIR-022 correctly. The user already had a package installation ID and wanted to follow its progress until completion. Both earlier classifiers chose `tools`. P8 chose `tasks`.

| Remaining case | Request in brief | Expected | P8 predicted |
| --- | --- | --- | --- |
| PAIR-023 | Cancel a background transfer of weights | tasks | stop |
| PAIR-027 | Find questions too long for a checkpoint | tokens | set-test |
| PAIR-049 | Save settings, instructions and data as a job | new | check |
| PAIR-058 | Print a running job's status once | watch | run |
| PAIR-079 | Ask the original base model | ask | notify |
| PAIR-113 | Read a learning rate series from an event file | log | curves |

The training pair about cancellation still left PAIR-023 unresolved. Future experiments should reserve new evaluation questions before using any of these six for training.

## Speed and replay

The [evaluation](report.json) measured warm local classification over ten alternating passes. Mean / p95 latency measured 8.2 / 11.1 µs for P7 and 8.1 / 10.9 µs for P8, within the 25 µs limit. These small differences may reflect timing noise. The measurements exclude model loading, training and command execution. No predicted command ran.

Use an installed checkout with NumPy and a new output folder. Omit `--select-only` to run selection and evaluation together.

```sh
E=examples/inference/docs-assistant
python "$E/pair_loop.py" study-p8 --select-only
python "$E/pair_loop.py" study-p8
python "$E/pair_loop.py" study-p8
python "$E/pair_loop.py" replay-p8 --replay
```

The [restart](resume.json) recognized all six trials and trained zero additional models. The [replay](verification.json) reproduced the chosen pairs, model weights and all three sets of predictions. Replay uses the archived selection in an empty folder or the local selection in a completed study folder. Hardware and local load can affect latency eligibility.

The [desktop option](../../../../docs/desktop-classifier.md#generate-contrast-pairs) uses correct recorded requests and four perceptron configurations. In a separate interface check on the same development data, it generated 13 pairs. All four paired fits scored below their matching plain refits in cross-validation. Only the word-based pair model met the time limit. Its four-fold score fell from 1,011 to 1,005 correct. The desktop kept the baseline.
