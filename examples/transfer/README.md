# Can one project help choose the next experiment?

Each new project gets one trial in the original order and one trial ordered by another project’s development history. Each arm uses the same target baseline, cases, objective and limits. Only the order changes. No source weights, recipes, prompts or checks are installed in the target.

| Source → target | Default first trial | History first trial | Decision |
| --- | --- | --- | --- |
| [Order processing → queue delivery](agent/) | Retry reads, 3/9 held out, peak 5 calls | Check receipts, 6/9 held out, peak 7 calls | Only the default qualified. Receipt checks exceeded the six-call limit. |
| [Banking77 → CLINC150](training/) | 12 steps, 15/80 on development | 9 steps, 18/80 on development | Keep the 6-step reference at 29/80. Neither fit qualified for the reserved set. |
| [Catalog → booking extraction](serving/) | 16 examples cached, 24.8685 ms | 32 examples cached, 10.400 ms | Both qualified. History reduced median warm time to first token by **58.2%** with all 24 held-out outputs unchanged. |

The cache took an extra 14.126 ms to build. We measured serial requests on one Apple M4 Pro. The queue is a deterministic simulation with injected faults. The model study trained three SmolLM2 adapters on four intents with one seed. The nine-step option was new to the search. The source had rejected twelve steps. These three pairs test a first choice under a tight budget. They do not estimate a general win rate or the best choice after a full sweep.

## Verify the results

From the checkout root with Python 3.11 or later, execute the queue simulation and rescore the model and timing records offline. Add `--json` to see the votes, ordering, decisions and changed case IDs. Each study above links to the frozen plan and live-run instructions.

```sh
python -m examples.transfer
```

[The paired runner](../../yoomi/transfer.py) ranks the same local methods twice before measuring the target. It shares a baseline and measures duplicate choices only once. Both development selections close before the single joint held-out comparison. A failed independent check cannot trigger a second attempt. If a recorded check informs subsequent changes, reserve new cases for those changes.

## Use local history with your own evaluators

Use `yoomi.transfer.optimize` with the same [measurements and checks](../improvement/#use-your-own-evaluator) as the original optimizer. Assign a stable project ID and a versioned protocol for comparable jobs. Register only methods you can run in the current project. A method name must mean the same intervention across projects. Change the protocol when its meaning, metric units, model family, hardware assumptions or scoring rules change.

This example uses synthetic measurements and a temporary directory. Point `memory` at a dedicated local file to retain results across runs.

```python
from pathlib import Path
from tempfile import TemporaryDirectory

from yoomi.improvement import Goal, Measurement
from yoomi.transfer import optimize, plan

goal = Goal(metric="ms", direction="minimize", minimums={"accuracy": 100})


def reading(case, ms):
    return Measurement({case: True}, {"ms": ms})


with TemporaryDirectory() as directory:
    options = dict(
        goal=goal, protocol="prefix-demo-v1", memory=Path(directory) / "trials.json"
    )
    optimize(
        reading("product", 40),
        {
            "short": lambda: reading("product", 25),
            "long": lambda: reading("product", 12),
        },
        project="catalog",
        budget=2,
        **options,
    )
    methods = {"short": lambda: reading("slot", 23), "long": lambda: reading("slot", 11)}
    preview = plan(methods, project="bookings", **options)
    assert preview["transfer"] == ["long", "short"]
    cautious = plan(methods, project="bookings", min_projects=2, **options)
    assert cautious["transfer"] == cautious["cold"]  # Only catalog voted.
    result = optimize(
        reading("slot", 37),
        methods,
        project="bookings",
        budget=1,
        validate=lambda name: (
            reading("new-slot", 36),
            reading("new-slot", {"short": 22, "long": 10}[name]),
        ),
        **options,
    )
    assert result["plan"] == preview
    assert result["decision"] == "review"
```

## What gets remembered

### With project context

For new experiments, supply a `context` mapping to [`History`](../improvement/#when-to-reuse-experience) or to `transfer.optimize`, `transfer.plan` and `transfer.compare_one`. Give every project its own values for the same 1–32 named text attributes, such as task family, input length band or language. Keep information essential to compatibility in the protocol. Only use features available before selection. When importing a trusted report via `transfer.summarize`, include its `context` and pass the original UTC `datetime.date` as `recorded_on` for older experiments. The default date is today.

Version 3 records include the date and hashed context. [Similarity, agreement and recency](../../docs/experiment-memory.md#goal-based-experiments) determine which methods can move forward in the local order. Among qualifying methods, each positive vote adds the source similarity and each rejection subtracts it. Divide this balance by the number of attempts plus two to temper small samples. Ties favor more frequent selection with the same adjustment, then local order. Unqualified methods retain their relative order.

Compare `plan["applicability"]` with the actual `history` of a run. When a recommendation fails or misses its target on development, remaining local alternatives go first. In `experiment.run`, a planner can then propose new methods before the other recommendations resume. The paired runner still uses one prebooked challenger per arm. No validation outcome can change the order.

### Without project context

The original studies and code above use version 2 summaries. Contextual searches ignore undated records. Searches without context ignore version 3 records so they cannot bypass the extra checks. Both modes share the same storage limit and replace a project's previous summary for the same profile. Use a separate file if older installations need to keep reading version 2.

- **Preview.** `plan` reads the same `memory` and `sources` as `optimize` without starting jobs or creating files. The paired experiment `compare_one` also treats memory as read-only. Omit `memory` for no file access. To import one trusted report, pass `sources=[summarize(report, project=..., protocol=...)]`.
- **Match.** Only other projects with the same protocol and full goal contribute. That includes `min_gain`, `max_regressions` and `satisfy`. Each nonempty search replaces its project's previous record for that profile.
- **Vote.** A method earns a positive vote if it qualifies against the original development baseline and meets any target. It can qualify even if a stronger method ran first. An otherwise eligible improvement that misses the target is neutral. A method that fails baseline checks, including hard limits or explicit blockers, earns a negative vote. The selected development winner gets tie-breaking credit only if it qualifies.
- **Rank.** Set `min_projects` on any of the three functions to require more than one project per method. The default is one. Only positive and negative votes count toward this threshold. Methods below it or with evenly split votes rank alongside unseen methods in local order. Otherwise rank by `(accepted − rejected) / (projects + 2)`, then `selected / (projects + 2)`, then local order.
- **Recheck.** A development winner can still fail independent validation. By default each accepted change protects all current passes, so reordering can affect the result even with enough trials to try everything. Review the order before running and reserve fresh cases for subsequent tuning.

The memory file keeps the last 512 records with hashed identifiers and development votes. Identifiers can be guessed, so keep it private. It contains no validation data or raw trial measurements. Version 1 summaries cannot distinguish a missed target from a win or a baseline failure from losing to an earlier candidate. Version 2 keeps old records within the same storage limit and skips their votes. To recover that evidence, replay the original development measurements with the current scorer. If saving fails, keep the report and inspect `memoryWarning` before running further trials.
