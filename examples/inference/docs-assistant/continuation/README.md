# Can the assistant fix the next 17 mistakes?

**All 17 previous failures passed.** A separate check on 72 new questions found three more fixes, no regressions and 26 remaining errors. The candidate failed the all-correct release check. The default assistant did not change.

| Strategy | Known questions | Qwen calls | Independent questions | Qwen calls |
| --- | ---: | ---: | ---: | ---: |
| [Previous search](../autopilot/) | 127/144 | 13 | 43/72 | 21 |
| Always use Qwen | 112/144 | 144 | 34/72 | 72 |
| Selected search | 144/144 | 9 | 46/72 | 18 |

The known set includes the 48 questions held back in the previous study. We used them for development this time. The [72 new questions](validation.json) cover the same 24 commands with different wording. Calls are per pass and exclude Codex planning, warmups and repeated measurement. End-to-end speed was not measured.

## What Yoomi accepted

The [plan](plan.md) kept the model, prompt and 0.5 search cutoff fixed. To avoid treating an ambiguous term as sufficient evidence, Codex could also propose pairs of words. For example, “trainer” alone no longer helps the log reader. “trainer” together with “loss” still can. Exporting loss history to TensorBoard now selects `curves`, and installing a trainer selects `tools`.

| Proposal | Comparisons on 144 questions | Result after screening |
| --- | ---: | --- |
| 1 | 0 | A pair included a stopword. Yoomi rejected the proposal. |
| 2 | 13 | The batch fixed 16 and broke 3. Individual checks retained 12 fixes, reaching 139/144. |
| 3 | 4 | The batch fixed 5 and broke 3. Individual checks retained 3 fixes, reaching 142/144. |
| 4 | 1 | Both remaining job preparation questions passed, reaching 144/144. |

Yoomi accepted 12 of the [18 comparisons](search.json), each against the last accepted version. A candidate with 14 model calls was rejected even though it corrected two mistakes and broke none. We froze the selection before evaluating the independent set.

## Where it still fails

On the fresh set, the new search corrected tool removal, creating a second training job and serving a tuned model through an API. Search answered 54 questions directly and got 41 right. Qwen got 5 of the other 18 right. **All 26 misses were also wrong when Qwen answered every question.** The separate [report](report.json) lists each fix and failure.

The [nine development requests](repair-explicit.json) and [72 independent control responses](unseen-explicit.json) used Qwen2.5-0.5B-Instruct 4-bit on an Apple M4 Pro with MLX. Both search strategies share the same model responses for the independent comparison. Full and cached prefill produced identical token IDs, with no truncated answers. A second Metal run reproduced all 81 token sequences and both decisions.

## Reproduce locally

With Yoomi installed from this checkout, replay the recorded proposals and answers offline from the repository root. Use a new directory for the project. No Codex account or GPU is required.

```sh
python examples/inference/docs-assistant/continue_repair.py --check --project cli-144
python -m yoomi regression --project cli-144 --baseline previous-144 --candidate selected-144
python -m yoomi regression --project cli-144 --baseline blind-router-reuse --candidate blind-repair-reuse --show-case-ids
```

The last command exits 1 because 26 questions remain wrong. The new project's `next.jsonl` contains only IDs and prompts. It starts with 26 failures, then 85 previously failed cases that now pass and 105 controls. Keep these 216 questions for regression and reserve new questions for the next independent check.

Add `--queue /path/to/previous/next.jsonl` to verify the previous project's 144 inputs against the recorded [order](order.json) and [answers](../../../../site/assets/cli-study.json). Use `ask.py --variant repair-144` to try the selected search on one request. Ambiguous inputs require MLX.

With [MLX installed](../README.md#measure-on-an-apple-silicon-mac), replace `--check --project cli-144` with `--remeasure new-directory` to repeat the GPU measurements. For a new search on the original 144 inputs, use `--record new-directory`. This sends the CLI reference, failed development examples, labels, prior conflicts and vocabulary to the configured Codex CLI up to six times and may incur charges. Both measurement modes accept `--model-dir /path/to/snapshot`. The 72 previously independent questions are now public to anyone reading these results and should not be used to select another version.
