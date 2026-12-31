# Compare changes across agents, post-training and inference

Pick one thing to improve and state what must stay true. Yoomi tests each candidate on the same development cases, protects every passing case and checks the selected change once on separate data. You provide the experiments and the checks. Yoomi returns a decision for review and leaves deployment to you.

## Run the cross-workload check

Three different workloads used the [same search engine](../../yoomi/improvement.py) unchanged. Each supplies its own actions, measurements and limits. Run the following from the repository root with Python 3.11 or later. It executes the local order workflow and rescores the recorded training and inference evidence. Add `--json` for full reports.

```sh
python -m examples.improvement
```

| Workload | What the search tried | Evidence and decision |
| --- | --- | --- |
| [Multi-step order agent](workflow/) | Four recovery policies for a local shop with simulated timeouts | Checking receipts after uncertain writes raised held-out completions from **2/9 to 7/9**, with no duplicate writes. Calls rose from 26 to 40, within six per order. **Review.** |
| [Model post-training](finetune/) | Six real SmolLM2 adapter fits across two label encodings | With intent names, 24 steps raised development hits from **39/80 to 64/80** but lost 3 passes and used 32 more tokens. Short codes equalized token counts but still lost passes. **Keep the baseline.** Neither search consumed the reserved split. |
| [Inference](serving/) | Two lengths of cached prefix on SmolLM2, Apple M4 Pro | Held-out median warm time to first token fell from **40.331 to 12.1235 ms**. All 24 token sequences matched. Setup took 36.971 ms separately. **Review.** |

A review decision leaves the current system unchanged. These checks show that the same selection rules can work across different tasks. Each policy, training recipe and cache still needs evidence on its intended workload.

[Compare a default first trial with a trial chosen from another project’s history](../transfer/).

## Replay three earlier experiments

Run from the repository root with Python 3.11 or later. The replays read saved answers and timings offline.

```sh
python -m examples.improvement.assistant
python -m examples.improvement.recordings
```

| Change | Objective and limits | Result |
| --- | --- | --- |
| [CLI Assistant search](assistant.py) | Raise accuracy to 100% without more model calls | 84 → 96 correct on 96 development questions. On 48 held out, 26 → 31 with 7 fixes and 2 regressions. **Blocked.** |
| [SmolLM2 training](../post-training/banking77/) | Compare 12 and 24 training steps on the same 80 tickets | 62 → 64 correct, 9 fixes and 7 regressions. **Keep the baseline.** |
| [Qwen2.5 prefix cache](../inference/prefix-cache/) | Minimize warm time to first token with exact token parity and 100% accuracy | On an Apple M4 Pro, the median fell from 142.135 to 13.008 ms over 72 timings per mode. All 24 replies matched. Cache setup cost 141.918 ms separately. **Needs independent validation.** |

The [training and cache adapters](recordings.py) derive the scores from the recorded cases. The [CLI study](../../docs/cli-assistant-study.md) replays one previously selected search change. These recordings cannot establish a gain on a new workload.

To actually refit the CLI Assistant’s lexical classifier on CPU, install the development dependencies and NumPy, then run the following check. It uses saved baseline replies. The candidate fixes all three development misses but trades three old passes for three new ones on 72 reserved questions.

```sh
python -m pytest -q tests/test_improvement_assistant.py -k refit
```

## Use your own evaluator

This small example uses synthetic timings. Replace each callback with a benchmark, a training job or an agent run that returns a `Measurement`. The objective can be any measured number. The engine computes `correct`, `total` and `accuracy` (percent) from boolean case results.

```python
from yoomi.improvement import Goal, Measurement, optimize


def check_winner(name):
    assert name == "batch-2"
    return (
        Measurement({"new-1": True, "new-2": True}, {"p95Ms": 90}),
        Measurement({"new-1": True, "new-2": True}, {"p95Ms": 75}),
    )


report = optimize(
    Measurement({"a": True, "b": True}, {"p95Ms": 100}),
    {
        "batch-4": lambda: Measurement({"a": True, "b": False}, {"p95Ms": 50}),
        "batch-2": lambda: Measurement({"a": True, "b": True}, {"p95Ms": 80}),
    },
    goal=Goal(
        metric="p95Ms", direction="minimize", target=80, minimums={"accuracy": 100}
    ),
    budget=2,
    validate=check_winner,
)
assert report["history"][0]["lost"] == ["b"]
assert report["decision"] == "review"
```

- **Choose a baseline.** Use stable case IDs with identical inputs, references and scoring rules for both arms. Check completeness before building the mapping. The engine rejects missing or unpaired grades. Your adapter must detect duplicates, changed checks and shared inputs under different IDs.
- **Set limits before running.** `minimums` and `maximums` are inclusive. `max_increase_pct={"p95Ms": 5}` allows a 5% increase over the original baseline for that split. The allowance never compounds. Supply each required metric on both arms in consistent units. Use `blockers=("Output tokens changed",)` for extra checks.
- **Select on development data.** Candidates run in order. Each must strictly improve the current objective, preserve all current passes, pass at least one case and meet every hard limit. A target stops the search early and must be met on both splits. The trial budget counts development evaluations. Control timeouts, execution costs and permissions inside the runner.
- **Verify once.** Keep validation data out of builders. Retain the actual selected artifact and evaluate it with the baseline on separate cases. `validate(name)` runs once, after selection closes. A failure ends the experiment. If the results inform another change, reserve a new validation set.

For adaptive proposals, use `Search(baseline, goal=goal, budget=8)`. Check `search.stop` before each job, pass its measurement to `search.consider(name, measurement)` and retain the candidate when the returned entry has `accepted=True`. Call `search.finish(validate)` once. The [desktop rule replay](../../bluefold/auto_improve.py) and [Python strategy selector](../../yoomi/strategies.py) use this development search and retain their own validation checks.

## Read the decision

| Decision | Meaning |
| --- | --- |
| `keep_baseline` | No candidate qualified, or the baseline met the target. |
| `needs_validation` | A development winner is ready for independent evaluation. |
| `blocked` | The development target was missed or the winner failed independent checks. |
| `review` | The winner passed both stages. A person can review the evidence. |

The JSON report includes the goal, budget, stop reason, trial history, selected name and validation evidence. `fixed` and `regressed` compare with the original baseline. `lost` also catches reversals of earlier fixes. Keep the case IDs and any custom rejection reasons private if they identify sensitive data.
