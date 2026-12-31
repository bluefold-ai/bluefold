# Does longer fine-tuning improve ticket routing?

**Keep the 6-step reference for this comparison.** The 24-step adapter answered 25 more tickets correctly overall, but 3 earlier passes failed and generation used 32 additional tokens. Neither candidate earned a test on the independent split. The model is experimental.

Yoomi trained six separate SmolLM2-135M-Instruct LoRA adapters on an Apple M4 Pro with MLX-LM 0.32.2. Each fit began from the same weights. The learning-rate schedule spans the requested step count, so each row is a new fit. Each search used the [same engine](../../../yoomi/improvement.py) and a budget of two challenger fits.

| Encoding | Steps | Development hits | Fixed | Lost | Generated tokens |
| --- | ---: | ---: | ---: | ---: | ---: |
| Intent names | 6 | 39/80 | — | — | 255 |
| Intent names | 12 | 49/80 | 21 | 11 | 283 |
| Intent names | 24 | 64/80 | 28 | 3 | 287 |
| Short codes | 6 | 32/80 | — | — | 160 |
| Short codes | 12 | 25/80 | 7 | 14 | 160 |
| Short codes | 24 | 34/80 | 23 | 21 | 160 |

## Why measure the label length?

With [intent names](results.json), the first model never predicted TRANSFER. At 24 steps it used that label 18 times and got 14 transfers right. A TRANSFER reply took five tokens, compared with three for CASH and CARD. Changing the mix of answers affected the token budget. A speed claim would need separate timings.

The [follow-up](control.md) replaced the four names with A, B, C and D in the prompt and training targets. [All replies](control.json) used two tokens each. The 24-step model recovered 23 cases but lost 21 against its own baseline. This comparison reuses development data and changes the learning task. One seed cannot isolate the effect of label length.

## How the comparison works

The [plan](plan.md) fixes the split, search and criteria. We used the English [Banking77 data from PolyAI](https://github.com/PolyAI-LDN/task-specific-datasets/tree/57ec275d8078af65b7731c2a98be812d844a6d6b/banking_data) under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/), selected four intents and remapped their labels. The [runner](../finetune.py) uses 320 training and 80 development tickets. It draws 80 separate tickets from the official test CSV only for a qualifying candidate. Neither search reached that stage.

A winner must gain at least one correct answer without losing a pass or increasing generated tokens. The initial driver also treated 100% accuracy as a prerequisite for validation. The recorded audit implements the written rule, using 100% solely for early stopping. Both original candidates had already failed the regression and token checks. Rescoring the same predictions left every trial decision unchanged.

The records retain per-ticket label pairs, cap flags, token counts and adapter identifiers. A null prediction indicates an answer outside the label set. The short-code record decodes predictions back to their intent names. Training files, prompts, free-form responses and weights stay outside the repository.

## Reproduce

From the checkout root, rescore both recordings offline with Python 3.11 or later.

```sh
python -m examples.improvement.finetune
python -m examples.improvement.finetune --codes
```

To run fresh jobs on Apple silicon with Yoomi’s [MLX setup](../../post-training/banking77/#train-on-apple-silicon), start with a new project directory. The script verifies both CSVs against pinned checksums when used. Each invocation can start up to three local fits. Only a qualifying baseline and winner use the reserved tickets. Rerunning a consumed split is a reproduction check.

```sh
work=$(mktemp -d)
url=https://raw.githubusercontent.com/PolyAI-LDN/task-specific-datasets/57ec275d8078af65b7731c2a98be812d844a6d6b/banking_data
curl -fsSL "$url/train.csv" -o "$work/train.csv"
curl -fsSL "$url/test.csv" -o "$work/test.csv"
uv run python -m examples.improvement.finetune --train "$work" "$work/words"
uv run python -m examples.improvement.finetune --train "$work" "$work/codes" --codes
```

Use fresh reserved tickets for the second study if the first one consumed its validation set.
