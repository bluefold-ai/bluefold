# Can the CLI Assistant learn from earlier experiments?

**Yoomi avoided repeating 22 trials. The new model still missed four of 120 reserved questions.** It fixed one mistake and lost one previous pass. The [acceptance plan](plan.md) required a strict gain, zero regressions, 100% accuracy and both latency measures within 25 µs. Yoomi blocked the change. The default assistant is unchanged.

| Check | P5 reference | P6 candidate |
| --- | ---: | ---: |
| Development | 931/936 | 936/936 |
| Reserved | 116/120 | 116/120 |
| Mean warm classification time | 7.8 µs | 7.7 µs |
| Warm p95 | 11.2 µs | 10.9 µs |

On MEMORY-095 the user wanted to continue after a cancellation. The prediction changed from `stop` to the correct `carry-on`. On MEMORY-055 the user wanted to start training in an existing directory. The prediction changed from `run` to `new`. The [report](report.json) records both answers for every question, plus a control trained with the P5 recipe on all 936 development cases. That control also scored 116/120. No predicted command ran.

## What the history changed

1. The [runner](../memory_loop.py) restored 22 [P5 trials](../research-loop/selection.json) into the project's local database. With the same 816 inputs, training seeds, evaluation protocol, validation set and limits, all 22 methods were already covered.
2. The previous 120 evaluation questions became development examples. The changed inputs required fresh measurements. Yoomi used development regressions, cross-validation accuracy and latency to prioritize six methods, including the P5 recipe. The other 16 were outside the trial budget. Their performance on the larger dataset is unknown.
3. Each method trained on three of four folds grouped by source, plus 228 fixed seed examples. Ridge with character and word features scored 903/936 across held-out folds. The P5 recipe, which also uses NB-SVM weighting, scored 901/936. The runner refit the candidate on the full development data and seeds. It saved the [selection and weight digest](selection.json) before scoring the [new questions](fresh.json).
4. Each of the 24 commands has five new synthetic English requests. These results only cover those phrasings. The runner alternated the two prediction paths over a warmup and ten timed passes. The timings exclude setup, fitting, tool execution and network calls. Both models fit the budget. The small difference can vary across runs.
5. A [restart](resume.json) trained zero additional candidates. The [independent rebuild](verification.json) reproduced the weights and all three sets of predictions. Reserve a new test set before another round of model selection.

## Reproduce

Use an installed checkout with NumPy. The first command runs selection in a new project. The second checks the stop condition in that same project. The last command rebuilds the archived model without repeating the search.

```sh
E=examples/inference/docs-assistant
python "$E/memory_loop.py" study-p6
python "$E/memory_loop.py" study-p6
python "$E/memory_loop.py" study-p6 --replay
```

This example uses the archived paper search and project-local history. The [desktop workflow](../../../../docs/desktop-classifier.md#experiment-memory) supports optional sharing of aggregate scores across local projects. Its reused validation data is for exploration.
