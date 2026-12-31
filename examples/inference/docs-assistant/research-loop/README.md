# Can research improve the CLI Assistant under a 25 µs budget?

**The generated model was faster. Its accuracy tied a straightforward refit.** On 120 reserved questions it fixed three mistakes and lost a previous pass. The check blocked adoption. The default assistant remains unchanged.

| Model | Reserved correct | Mean warm latency | Warm p95 |
| --- | ---: | ---: | ---: |
| Previous P3 model | 113/120 | 15.8 µs | 22.0 µs |
| P5 candidate | 115/120 | 6.6 µs | 9.4 µs |
| P3 refit on the expanded data, separate paired run | 115/120 | 15.8 µs | 22.5 µs |
| Same P5 candidate in that paired run | 115/120 | 6.7 µs | 9.6 µs |

The [report](report.json) lists all three predictions per question. On RESERVED-078 the user asked to try a single message against the trained weights. Both P3 versions answered `ask`. P5 predicted `notify`. No predicted command was executed. The [acceptance plan](plan.md) required 100%, an improvement over the prior P3 model, zero lost passes, and both mean and p95 at most 25 µs. New accuracy gains beyond retraining have yet to be demonstrated.

## From a blocked result to an experiment

1. The [research planner](../../../../yoomi/research_planner.py) read the earlier blocked [generalization runs](../generalization/). It detected a development gap, stagnant scores, regressions and latency issues. It searched saved reading and public papers using four fixed method queries. The preview library had no matches. Each public query returned 12 records, which can overlap. The [evidence record](research.json) distinguishes public hits from four supplied method summaries. A keyword hit suggests an idea. It does not validate the method for these tasks.
2. The [program generator](../../../../yoomi/research_program.py) combined supported operations into 15 linear classifier variants. The sources motivated [word n-grams](https://aclanthology.org/E17-2068/), [subword features](https://aclanthology.org/Q17-1010/), [log-count ratios](https://aclanthology.org/P12-2018/) and [averaging perceptron weights](https://aclanthology.org/W02-1001/). The implementations adapt these ideas to command labels. No retrieved source code runs. A generated Python module calls the selected local training and prediction functions.
3. The [selection log](selection.json) covers four folds grouped by source for 816 development inputs. Each fit also saw the same 228 seed examples. The first 15 programs scored at most 734/816 out of fold. P3 refit reached 777/816, triggering seven feature combinations on its ridge objective. The highest score was 779/816. We required no development regressions, a development gain, both development latency limits, and at least the control's fold score. Cross-validation served model selection, not final evaluation.
4. The selected model uses word bigrams, within-word character four-grams and a shared feature weight based on the largest absolute smoothed class log-count ratio. It fits a linear ridge classifier and precomputes fragment contributions for known words. Its full-data score was 816/816, up from 805/816. This includes training data. The 144 questions from the two previous evaluations are now development cases.
5. The runner wrote the selected operators, model digest and training module before loading [120 synthetic English requests](fresh.json), authored separately with knowledge of prior examples. Each request ran in both orders over a warmup and ten timed passes. Measurements cover local, in-memory classification only. They exclude startup, research and fitting. The [verification run](verification.json) rebuilt identical weights and answers. Timing varies with hardware and load. Reserve new examples before adapting to these results.

## Run locally

From an installed checkout with NumPy, use a new output directory per command. Rebuilding the classifier requires no GPU, API account or provider calls.

```sh
E=examples/inference/docs-assistant
python "$E/research_loop.py" replay-p5 --replay
python "$E/research_loop.py" offline-p5
python "$E/research_loop.py" search-p5 --library --public
```

The first command verifies the recorded candidate. The second repeats selection using the bundled notes. The third also searches the local reading library and sends generic method phrases to public paper search. Search results and timing can change the ranking. The original run supplied the previous archive through `--weights`. Omitting it rebuilds the P3 model and checks every baseline answer. No external text is interpreted as Python. Review any local-library titles and links before sharing a report.

For the smaller desktop workflow see [Research alternatives](../../../../docs/desktop-classifier.md#research-alternatives). That path reuses validation data for exploration. The CLI study reserves a separate final set.
