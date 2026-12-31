# Choosing a training length for a new intent classifier

**Keep the 6-step reference.** Banking77 history changed which fit went
first. The 9-step adapter answered three more development requests correctly
than the cold choice but lost 27 of the reference’s 29 passes. Neither
challenger qualified for evaluation on the 80 reserved requests.

| Search | Steps | Correct out of 80 | Fixed | Lost | Generated tokens |
| --- | ---: | ---: | ---: | ---: | ---: |
| Reference | 6 | 29 | — | — | 160 |
| Cold | 12 | 15 | 14 | 28 | 160 |
| Transfer | 9 | 18 | 16 | 27 | 160 |

The [Banking77 control](../../improvement/finetune/control.md) rejected
12 and 24 steps. We capped each challenger at 12 steps and registered
12 first, then 9. Each search got one fit. The transfer search put the
untested 9 ahead of the rejected 12. Only the method ranking came from
Banking77. All three LoRA fits started from the same SmolLM2-135M-Instruct
weights on an Apple M4 Pro with MLX-LM 0.32.2. Each fit had its own
learning-rate schedule spanning its step count.

The [plan](plan.md) fixes the splits, labels and checks. We selected four
intents from [CLINC150](https://github.com/clinc/oos-eval/tree/828f8093932c8fe6ca7936c3d2e52903b1c523de)
by [Larson et al. (2019)](https://aclanthology.org/D19-1131/), licensed
under [CC BY 3.0](https://github.com/clinc/oos-eval/blob/828f8093932c8fe6ca7936c3d2e52903b1c523de/LICENSE).
We mapped calendar, weather, music playback and restaurant reservations
to A–D and sampled 320 training and 80 development requests.

The [recording](results.json) contains decoded labels, token counts, cap
flags and adapter identifiers. The 9-step model predicted music playback
on 72 of 80 requests, including 15 of the 20 actual music requests.
The 6-step model never predicted weather. This single-seed comparison
shows how the search handled failures. It provides no held-out evidence
of better classification. No adapter was installed.

## Reproduce

From the repository root, rescore the saved answers and check the source
recording offline on CPU with `python -m examples.transfer.training`.

To train again on Apple silicon, use Yoomi’s [MLX setup](../../post-training/banking77/#train-on-apple-silicon)
and a fresh project directory. The [runner](../training.py) checks the
data checksum and writes project files, adapters and results locally.

```sh
work=$(mktemp -d)
url=https://raw.githubusercontent.com/clinc/oos-eval/828f8093932c8fe6ca7936c3d2e52903b1c523de/data/data_full.json
curl -fsSL "$url" -o "$work/data_full.json"
uv run python -m examples.transfer.training --train "$work/data_full.json" "$work/clinc"
```

A rerun reuses the same development cases. Reserve fresh test requests
for new tuning if a run has already scored the official test sample.
