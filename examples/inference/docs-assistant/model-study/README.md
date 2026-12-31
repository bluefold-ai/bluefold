# Can a learned classifier recover the 26 remaining CLI mistakes?

The [previous route](../continuation/) answered 61 of 96 fresh requests correctly. The frozen classifier answered **84 of 96** correctly. It fixed 24 mistakes and introduced one. **Yoomi blocked the candidate.** The example still uses its original default.

## What changed

The old assistant returned a command directly on 13 of the 26 failures. The other 13 went to Qwen2.5. Asking Qwen2.5 about all 26 also missed every one. We let the new models see each question before deciding whether to defer to the old route.

| Development strategy | Correct out of 216 | Fixed | Regressed | Model calls |
| --- | ---: | ---: | ---: | ---: |
| Previous route | 190 | — | — | 27 |
| Qwen2.5 with an action-focused prompt | 118 | 12 | 84 | 216 |
| SmolLM2 LoRA, 57 steps | 59 | 6 | 137 | 216 |
| SmolLM2 LoRA, 171 steps | 159 | 18 | 49 | 216 |
| Qwen2.5 classifier, six folds | 208 | 18 | 0 | 220 |
| Qwen3 + SmolLM2 classifiers, six folds | **211** | **21** | **0** | 436 |
| Same pair after fitting all development rows | 216 | 26 | 0 | 432 |

The [prompt](../action_prompt.py) gave the full catalog without a retrieved hint. Cached and full prefill disagreed on one request. Both guesses were wrong. Yoomi's [automatic training loop](../fit_adapter.py) changed the SmolLM2 training budget from 57 to 171 steps. The two [LoRA runs](adapters.json) used only [228 synthetic examples](practice.json) from the reference, six per command. The longer run gained 107 answers and lost seven relative to the shorter one.

For the [classifier search](../command_head.py), each fold used the same 228 examples **plus 180** of the 216 development questions. The remaining 36 provided predictions for that fold. This gives the classifier more labeled examples than LoRA. We used these folds to choose among 1,386 combinations, including the confidence threshold. The fallback also contains vocabulary learned in prior studies. Treat six-fold accuracy as a development result.

The [selected pair](selection.json) averages two learned linear classifiers on the mean hidden states of question tokens. The underlying Qwen3-Reranker-0.6B and SmolLM2-135M-Instruct weights stay frozen. The training script centers and normalizes the representations, then fits ridge regression against 38 command labels. When the two highest scores differ by less than 0.10, the previous assistant answers. Each encoder and each generative fallback counts as one model call per request.

Five development cases still failed out of fold (`VALID-11`, `VALID-18`, `VALID-27`, `VALID-28` and `VALID-62`). After fitting on all 444 examples, the classifier passed all 216 development questions. That last row measures recall on the training data. We froze the [plan](plan.md), [selection and weight digest](selection.json) before evaluating the new set.

## Where it still fails

The [96 new questions](independent.json) cover the same 24 evaluated commands, four new phrasings each. They were authored separately from the training examples. The measurements apply to synthetic CLI requests.

* The model pair answered 79 of 80 directly. On `MODEL-69`, the user wanted to prepare a job for review before training. The candidate returned `run` instead of the old route's correct `new`. No commands were executed.
* The previous assistant answered five of the 16 deferred requests correctly. Eleven of the twelve remaining mistakes came from that path.
* The old route made 17 model calls and the candidate made 197, including five Qwen2.5 fallbacks. Both used the same [recorded fallback](independent-explicit.json). All 96 token sequences agreed between cached and full prefill, with no truncations. [Review the paired outcomes](report.json).

A [separate latency run](latency.json) on an Apple M4 Pro timed the 216 development questions with warm models. Three alternating passes after one warmup gave a mean of 3.20 ms per answer for the previous route and 22.16 ms for the refit. The respective 95th percentiles were 25.37 and 24.26 ms. The refit never deferred on this workload. These numbers exclude model loading and prefix setup and cannot establish latency on fresh requests.

## Replay without MLX

From the repository root with Yoomi installed, choose a new folder for each replay.

```sh
E=examples/inference/docs-assistant
python "$E/check_model.py" --project cli-replay
python -m yoomi regression --project cli-replay --baseline fresh-router-reuse --candidate fresh-head-reuse --show-case-ids
```

The replay rebuilds Yoomi scorecards for all seven classifier finalists, both prompt modes, both adapters, the refit and the fresh comparison. The regression command exits 1 because the candidate still fails. The new project's `next.jsonl` lists the 12 failures first, followed by 300 other regression cases. It contains only IDs and prompts. Keep `failures.jsonl` separate because it includes labels. Reserve fresh data before tuning again.

## Refit on Apple silicon

Use a disposable checkout for a new run. Training and selection write recordings in this directory. Follow the [MLX setup](../README.md#measure-on-an-apple-silicon-mac) with NumPy 2.6.0. Use Yoomi's installed MLX-LM 0.32.2 training tool. The script uses local SmolLM2 and Qwen3 snapshots at the [pinned revisions](../command_head.py) listed by `yoomi models`. Set `QWEN` to the pinned Qwen2.5 snapshot folder. The two optional commands at the top regenerate the saved prompt and LoRA answers. LoRA training creates a separate project under `.private/CLI Assistant LoRA`.

```sh
E=examples/inference/docs-assistant
export HF_HUB_OFFLINE=1
python "$E/action_prompt.py" --model-dir "$QWEN"
python "$E/fit_adapter.py"
python "$E/command_head.py" cli-features --model-dir "$QWEN"
python "$E/select_model.py" cli-features cli-model --model-dir "$QWEN"
python "$E/ask.py" --variant model-216 --weights cli-model/command-head.npz --model-dir "$QWEN" "How do I inspect a trainer log?"
python "$E/time_head.py" cli-model --model-dir "$QWEN"
```

The interactive example checks the recorded weight digest. The optional `--weights cli-model/command-head.npz --model-dir "$QWEN"` arguments on `check_model.py` verify the frozen decisions and fallback tokens again on Metal. A different fitted model needs a new independent evaluation.

[Follow the cost comparison](../cascade/) for the next 12 mistakes and a new 72-question check.
