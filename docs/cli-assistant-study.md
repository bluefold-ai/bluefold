# Why we kept the original CLI assistant

[Inspect the 144 answers](https://yoomi-labs.github.io/yoomi/cli-assistant/) · [Download the data](../site/assets/cli-study.json) · [Read the release checks](../examples/inference/docs-assistant/autopilot/report.json)

Our assistant answers a question with one Yoomi command name. We wanted to correct 12 mistakes without increasing the number of requests sent to Qwen. The updated search fixed every known mistake. On 48 independent questions it corrected seven answers and broke two. **We kept the original search.** The automated search was an experiment and the desktop default stayed unchanged.

## Verify the decision

With [uv](https://docs.astral.sh/uv/getting-started/installation/) installed, run this from the repository root. The first run may download Python dependencies. With Yoomi installed from this checkout, use the same command without `uv run` for an offline check.

```sh
uv run python examples/inference/docs-assistant/recheck.py
```

The [script](../examples/inference/docs-assistant/recheck.py) imports the recorded answers into temporary Yoomi projects, matches the tasks, scores each command against its reference and runs the regression check against both controls. It exits successfully when it reproduces both decisions, including the rejection. It needs no GPU, weights or account. It only rescores recorded answers.

| Strategy | Known questions | Qwen calls | Fresh questions | Qwen calls |
| --- | ---: | ---: | ---: | ---: |
| Original search with Qwen fallback | 84/96 | 7 | 26/48 | 9 |
| Qwen on every question | 86/96 | 96 | 26/48 | 48 |
| Revised search with Qwen fallback | 96/96 | 5 | 31/48 | 8 |

The [data](../site/assets/cli-study.json) contains the question, the expected command, both versions’ answers, which version called Qwen and the answer Qwen gave when asked directly. Calls count requests that would use Qwen in one pass. They exclude Codex planning, warmups and repeat measurements. We measured first-token latency separately in the initial cache test.

## Two regressions a higher score hid

| Fresh request | Original and expected | Revised | Qwen alone |
| --- | --- | --- | --- |
| [Export loss history for a TensorBoard chart](https://yoomi-labs.github.io/yoomi/cli-assistant/?case=BLIND-10#cases) | `curves` | `log` | `curves` |
| [Install a supported training tool](https://yoomi-labs.github.io/yoomi/cli-assistant/?case=BLIND-25#cases) | `tools` | `log` | `tools` |

The assistant ranks commands by overlap with the question, giving more weight to rare terms. It asks Qwen when the top two scores differ by less than 0.5. Adding “loss”, “history” and “trainer” helped the log reader match training records, but also pushed it ahead on these two requests. Both times the assistant skipped Qwen.

## How the question set grew

1. **12 timing cases.** A [warm prompt cache](../examples/inference/docs-assistant/) cut median time to first token from 109.3 to 12.5 ms after 104.4 ms of setup. Both modes got 9/12 right. A faster response still returned the same three wrong commands.
2. **Two more sets of 24.** We revised the reference and retrieved a relevant command. On the first set, full and cached prefill disagreed on one answer, so we rejected that version. With a clearer instruction, the assistant scored 24/24 on the second set, up from 13/24. [Search alone also got 24/24](../examples/inference/docs-assistant/runs/report.json).
3. **60 known questions and 36 new ones.** Across all 60, search alone scored 59/60. [Codex with and without Yoomi history](../examples/inference/docs-assistant/comparison/decisions.json) chose the same 0.5 cutoff in three paired trials. We saw no decision advantage for either setup. The rule passed 60/60 with one model call, then [24/36 with six](../examples/inference/docs-assistant/comparison/results.json). These 96 questions became development data.
4. **13 comparisons on those 96.** Codex proposed changes to the search vocabulary for existing commands. Yoomi screened them with saved responses from the unchanged model prompt. Every accepted change had to fix at least one mistake, keep every previous pass and use at most seven calls. The first batch fixed all 12 but lost a correct answer about registering a checkpoint. Testing the edits separately brought the score to 94/96. The [second proposal](../examples/inference/docs-assistant/autopilot/search.json) reached 96/96. We froze the vocabulary and verified [the five Qwen requests](../examples/inference/docs-assistant/autopilot/repair-explicit.json) on Metal.
5. **48 independent questions.** We reserved [two new phrasings per command for 24 commands](../examples/inference/docs-assistant/autopilot/unseen.json) before tuning. We used [one shared Qwen recording](../examples/inference/docs-assistant/autopilot/unseen-explicit.json) to compare both search versions and the always-model control. Full and cached prefill produced identical token IDs. We required every answer to pass. The 17 remaining mistakes, including the two regressions, go first in the next 144-question suite. Any future change needs fresh validation.

We ran Qwen2.5-0.5B-Instruct 4-bit with MLX on an Apple M4 Pro. The results describe command selection for this CLI. The assistant never ran the commands. To test changes to your own system, [import saved answers](eval.md#start-with-your-own-results) and [run a regression check in CI](regression.md).
