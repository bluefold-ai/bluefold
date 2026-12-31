# Does a failed training choice transfer to another task?

Frozen before scoring on 2026-12-31 UTC. Give each arm one challenger
fit of up to 12 steps against a shared 6-step fit. Register 12 first
(the first [Banking77 control](../../improvement/finetune/control.md)
challenger) and 9 second (the midpoint). The original 24-step fit exceeds
this budget. Under protocol `smollm2-sft-codes-v1`, transfer uses only the
Banking77 development summary to order methods. It should prefer the
untried 9 to the rejected 12. Freeze both orders before fitting. Keep
all failures and allow no fallback.

- Use the [pinned CLINC150 data](https://github.com/clinc/oos-eval/tree/828f8093932c8fe6ca7936c3d2e52903b1c523de)
  from [Larson et al. (2019)](https://aclanthology.org/D19-1131/) under
  [CC BY 3.0](https://github.com/clinc/oos-eval/blob/828f8093932c8fe6ca7936c3d2e52903b1c523de/LICENSE).
  Map calendar, weather, play_music and restaurant_reservation to A, B, C
  and D respectively. Deduplicate across these intents and splits by
  case-folded alphanumeric text, keeping first occurrences. Start a
  random generator at seed 17 for each official split. Shuffle each
  intent in order, take 80 training, 20 development (`val`) and 20
  reserved (`test`) per intent, then shuffle the combined rows per split.
- Use fresh SmolLM2-135M-Instruct LoRA fits on Metal with MLX-LM,
  revision `12fd25f77366fa6b3b4b768ec3050bf629380bac`, batch 4, seed 42,
  learning rate 0.001, evaluation every 6 steps and three minutes per fit.
  Use the same instruction for training and generation in all fits.

> Classify the request. Reply with one label only. A for checking the calendar, B for weather, C for playing music, D for reserving a restaurant table.

- Generate greedily, one request at a time, with a 32-token cap. Check exact
  codes after trimming. Empty, malformed or capped replies fail. Require
  at least one additional correct answer, no lost pass and no increase in
  total generated tokens versus the reference on each split. Set no
  accuracy target.
- Freeze both decisions on the 80 development requests. Only if either
  candidate qualifies, evaluate the same reference and qualifying adapters
  once on the same 80 reserved requests. Supply no expected labels to the
  model. Report both decisions without retuning or installing an adapter.
