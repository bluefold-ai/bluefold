# How many test prompts reuse a training template?

[Explore the 40 test messages in Loopomi Labs](https://bluefold-ai.github.io/bluefold/labs/template-overlap/) or reproduce the counts locally. Run this from the repository root with Python 3.11 or later. The audit uses the standard library and needs no network, model, or GPU.

```sh
python3 examples/template-overlap/audit.py
```

| Split | Messages | Distinct templates |
| --- | ---: | ---: |
| Training | 220 | 20 |
| Test | 40 | 17 |

**0/40** test prompts appear verbatim in training. **40/40** match a training template after masking the product. For example, “Please refund the rain jacket.” in training and “Please refund the travel mug.” in the test set both become “Please refund {item}.”

The audit reads the [bundled splits](../../bluefold/engine/samples/) and the product list in the [generator](../../checks/make_sample.py). It counts each test row once, even if several training examples match. It ignores the routing labels and the separate practice split. These counts describe the questions. They cannot tell you whether a model memorized answers or can handle new wording.

## Audit your own data

Put three UTF-8 files in a folder named `my-splits`. The two JSONL files need a text `prompt` on each line. Additional fields are ignored.

**train.jsonl**

```json
{"prompt":"Please refund the lamp."}
```

**test.jsonl**

```json
{"prompt":"Please refund the mug."}
{"prompt":"Can I get my money back for the mug?"}
```

**items.txt**

```text
the lamp
the mug
```

```sh
python3 examples/template-overlap/audit.py --data my-splits
```

Expect 0/2 exact matches and 1/2 template matches. Matching is literal and case-sensitive. Use one product name per line, including any article you want to mask. Each prompt must contain exactly one listed name, once. Avoid overlapping names such as `mug` and `travel mug`. Punctuation and spacing outside the product remain significant. Paraphrases need separate review.

## Run this on your own model

1. Pick a few messages and write fresh versions that preserve their intent. Have someone check the expected routing labels. Keep these examples out of training and freeze them before scoring.
2. Run one checkpoint on both sets with identical instructions and decoding settings. Keep each original and rewrite under separate IDs. Record the reference in `expected` and the model's actual reply in `response`.
3. In Loopomi, choose **Home → Import agent results**. [Import the results](../../docs/eval.md#start-with-your-own-results) for each set and compare their pass rates. Inspect pairs where the original passed and the rewrite failed. To compare checkpoints, keep IDs and prompts fixed across versions.

To refresh the website after a bundled data change, run `python3 examples/template-overlap/audit.py --write-sample`. It writes [sample.js](../../site/labs/template-overlap/sample.js) using only the public sample.
