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
from yoomi.transfer import optimize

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
    result = optimize(
        reading("slot", 37),
        {"short": lambda: reading("slot", 23), "long": lambda: reading("slot", 11)},
        project="bookings",
        budget=1,
        validate=lambda name: (
            reading("new-slot", 36),
            reading("new-slot", {"short": 22, "long": 10}[name]),
        ),
        **options,
    )
    assert result["plan"]["transfer"] == ["long", "short"]
    assert result["decision"] == "review"
```

## What gets remembered

- **Opt in.** With no `memory` path the optimizer does no history file I/O. For a one-off import, call `summarize(report, project=..., protocol=...)` on a trusted search and pass `sources=[summary]`. Use `plan(methods, ...)` to inspect the proposed order before running any jobs.
- **Match.** Only other projects with the same protocol, objective, direction, target and hard limits contribute. A new nonempty search replaces its project’s previous record for that profile. The file keeps the last 512 records. It stores hashed identifiers and development outcomes. Identifiers can be guessed, so keep this file private. No validation data or raw trial measurements are stored there.
- **Rank.** Count one vote per matching project that tried a method. Rank by `(accepted − rejected) / (projects + 2)`, then by `selected / (projects + 2)`, then by local order. Accepted includes the final development winner. An unseen method scores zero. Two neutral votes reduce the influence of sparse observations. A rejection depends on the incumbent at that point in the original search.
- **Recheck.** A development winner can still fail independent validation. The new project must measure the candidate and pass its own checks. A recommendation never changes a running system. If saving history fails after evaluation, keep the report and inspect `memoryWarning` before running further trials.
