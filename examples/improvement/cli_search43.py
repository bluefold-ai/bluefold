"""Protect all historical decisions while optimizing measured CLI workflow success."""

import argparse
from dataclasses import asdict
from pathlib import Path

from yoomi import protected_search as guard

from . import cli_guard43 as study
from . import cli_ledger43, cli_signals43
from .cli_discovery import _read, _save

PANELS = ("original", "replica")


def _identity(folder):
    here = Path(__file__).parent
    sources = [
        Path(guard.__file__),
        Path(__file__),
        *(
            here / name
            for name in (
                "cli_guard43.py",
                "cli_signals43.py",
                "cli_ledger43.py",
                "cli_reflector.py",
                "cli_review_trial.py",
                "cli_tasks.py",
                "cli_workflows.py",
                "cli_metric_execution.py",
                "cli_replication.py",
                "cli_discovery.py",
                "cli_benchmark.py",
                "cli-benchmark/development.json",
                "cli-benchmark/protocol.json",
                "cli-task-check.json",
                "cli-benchmark/workflows.json",
                "cli_acceptance43.py",
                "cli_check43.py",
            )
        ),
        folder / "measurements.json",
        folder / "signals.json",
    ]
    return dict(
        files={p.name: study.digest(p) for p in sources},
        contract={**asdict(study.CONTRACT), "labels": list(study.CONTRACT.labels)},
        maxRules=study.MAX_RULES,
        maxCostRatio=study.MAX_RATIO,
        order=[
            "completed under both wordings",
            "individual workflow completions",
            "lower routing milliseconds",
        ],
        constraints="Protect every correct answer and every passed workflow on both wordings at each round.",
        acceptance="One paired execution on independent tasks. No losses, within budget, strictly better workflows or equal completions at lower cost.",
    )


def proposals(signals, panels):
    # Only observed model choices enter the proposal. No request text, task ID,
    # source panel or expected answer can be part of an executable rule.
    pairs = {
        (signals[row["id"]]["primary"], signals[row["id"]]["specialist"])
        for p in PANELS
        for row in panels[p]
    }
    return [
        guard.Rule(a, b, source)
        for a, b in sorted(pairs)
        if a != b
        for source in ("specialist", "reviewer")
    ]


def _measure(policy, data, signals, ledger):
    decisions, costs = study.routing(policy, signals)
    answers = {
        r["id"]: decisions[r["id"]] == r["expected"]
        for rows in data.values()
        for r in rows
    }
    workflows = {}
    for panel in PANELS:
        choices = {r["id"].split("/", 1)[1]: decisions[r["id"]] for r in data[panel]}
        executed = ledger.evaluate(panel, choices)
        workflows.update({f"{panel}/{k}": ok for k, ok in executed.items()})
    return dict(answers=answers, workflows=workflows, cost=costs["totalMs"])


def _profile(policy, data, signals, measurement):
    choices, costs = study.routing(policy, signals)
    return dict(
        costs=costs,
        correct={
            p: sum(choices[r["id"]] == r["expected"] for r in rows)
            for p, rows in data.items()
        },
        completed={
            p: sorted(
                k
                for k, ok in measurement["workflows"].items()
                if k.startswith(p + "/") and ok
            )
            for p in PANELS
        },
    )


def optimize(folder, records=None):
    data = study.cases(folder)
    doc = _read(folder / "signals.json")
    signals = cli_signals43.verify(study.requests(data), doc, rules=None)
    archive = _read(folder / "measurements.json")
    for part, rows in archive.items():
        for row in rows:
            signal = signals["legacy/" + part + "-" + row["id"]]
            if (signal["primary"], signal["specialist"], signal["pairs"]) != (
                row["baseline"],
                row["specialist"],
                row["baselinePairs"],
            ):
                raise ValueError(
                    "A historical decision differs from the protected reference."
                )
    groups = {f"{p}/{r['task']}": r["task"] for p in PANELS for r in data[p]}
    ledger = cli_ledger43.Ledger(records=records)
    base = guard.Policy(study.CONTRACT)
    baseline = _measure(base, data, signals, ledger)
    options = proposals(signals, data)

    def evaluate(policy):
        return _measure(policy, data, signals, ledger) if policy.rules else baseline

    result = guard.search(
        study.CONTRACT,
        options,
        evaluate,
        groups=groups,
        max_rules=study.MAX_RULES,
        max_cost=baseline["cost"] * study.MAX_RATIO,
    )
    policy = guard.Policy.load(study.CONTRACT, result["rules"])
    selected = evaluate(policy)
    crosscheck = guard.assess(
        baseline, selected, groups=groups, max_cost=result["maxCost"]
    )
    if (
        crosscheck["baseline"] != result["baseline"]
        or crosscheck["selected"] != result["selected"]
        or crosscheck["changes"] != result["changes"]
        or (policy.rules and crosscheck["decision"] != "improved")
    ):
        raise ValueError(
            "The selected policy did not reproduce the protected comparison."
        )
    return dict(
        search=result,
        proposals=len(options),
        baseline=_profile(base, data, signals, baseline),
        selected=_profile(policy, data, signals, selected),
        acquisition=dict(
            seconds=doc["metadata"]["elapsedSeconds"],
            primary=len(signals),
            specialist=len(signals),
            reviewer=len(doc["records"]),
            tokens=sum(v["tokens"] for v in signals.values()),
        ),
    ), ledger.finish()


def search(folder):
    with (folder / "search.lock").open("x") as lock:
        lock.write(study.digest(folder / "signals.json") + "\n")
    plan = _identity(folder)
    _save(folder / "plan.json", plan)
    result, records = optimize(folder)
    if _identity(folder) != plan:
        raise ValueError("Inputs changed during search.")
    _save(folder / "ledger.json", records)
    _save(folder / "search.json", result)
    _save(
        folder / "frozen.json",
        {
            f: study.digest(folder / f)
            for f in ("plan.json", "search.json", "ledger.json", "search.lock")
        },
    )
    digest = study.digest(folder / "frozen.json")
    verify(folder, digest)
    return digest


def verify(folder, digest):
    if study.digest(folder / "frozen.json") != digest:
        raise ValueError("Expected the original frozen digest.")
    files = _read(folder / "frozen.json")
    if (
        set(files) != {"plan.json", "search.json", "ledger.json", "search.lock"}
        or any(study.digest(folder / f) != value for f, value in files.items())
        or _identity(folder) != _read(folder / "plan.json")
    ):
        raise ValueError("The protected policy, data or evaluation source changed.")
    records = _read(folder / "ledger.json")
    result, replay = optimize(folder, records)
    if records != replay or result != _read(folder / "search.json"):
        raise ValueError("Protected selection differs on replay.")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--folder", type=Path, required=True)
    parser.add_argument("--verify", metavar="FREEZE_SHA")
    args = parser.parse_args()
    if args.verify:
        print(verify(args.folder, args.verify)["search"]["selected"])
    else:
        print("Freeze SHA-256", search(args.folder))
