"""Assess every frozen GEPA winner on task replicas, then replay without a GPU."""

import argparse
import random
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from statistics import fmean

from yoomi import benchmark, metric_validity

from . import cli_benchmark, cli_replication, cli_tasks, cli_workflows
from . import cli_reflection_trial as trial
from . import cli_reflector as lm
from . import cli_review_trial as review
from .cli_discovery import _catalog, _read, _save

PANELS = ("original", "replica")


def inputs():
    train, validation = trial.split()
    original = cli_tasks.requests() + cli_workflows.requests()
    replica = cli_replication.requests()
    splits = benchmark.separation(
        dict(
            training=train,
            validation=validation,
            original=original,
            replica=[dict(r, id="replica-" + r["id"]) for r in replica],
        )
    )
    if splits["nearPairs"] or [r["id"] for r in original] != [r["id"] for r in replica]:
        raise ValueError("Check input overlap and replica alignment.")
    return dict(original=original, replica=replica)


def _references(root, encoder, reranker):
    """Optional secondary check with the existing P28 router and specialist."""
    data, protocol, history, _ = cli_benchmark._load(root)
    models, _ = cli_benchmark._models(data, root, encoder, reranker, protocol)
    cli_benchmark._verify(history["development"][:12], *models[:2])
    routes = {
        panel: {
            r["id"]: [
                models[0](r["input"])["response"],
                models[1](r["input"])["specialist"],
            ]
            for r in rows
        }
        for panel, rows in inputs().items()
    }
    archived = {
        r["id"]: [r["baseline"], r["specialist"]]
        for r in _read(root / "p36/routes.json")
        if not r["id"].startswith("dev-")
    }
    if archived != routes["original"]:
        raise ValueError(
            "P28 and specialist must reproduce the original workflow routes."
        )
    return routes


def _predict(model, instruction, panels):
    return {
        panel: dict(
            zip(
                (r["id"] for r in rows),
                model.predict(instruction, [r["input"] for r in rows]),
                strict=True,
            )
        )
        for panel, rows in panels.items()
    }


def _routes(winners, records, references):
    panels = inputs()
    if records.keys() != {lm._hash(text) for text in winners.values()}:
        raise ValueError("Supply one recording for each distinct frozen instruction.")
    routes = {p: {} for p in panels}
    costs = {}
    for candidate in dict.fromkeys(winners.values()):
        key = lm._hash(candidate)
        model = lm.Local(replay=records[key])
        predicted = _predict(model, candidate, panels)
        costs[key] = model.cost()["route"]
        for p in panels:
            for name, text in winners.items():
                if text == candidate:
                    routes[p][name] = predicted[p]
    if references is not None:
        for p in panels:
            reference = references[p]
            if reference.keys() != routes[p]["initial"].keys() or any(
                len(pair) != 2 or not set(pair) <= _catalog().keys()
                for pair in reference.values()
            ):
                raise ValueError("Invalid reference predictions.")
            for name in winners:
                routes[p]["review-" + name] = {
                    k: base if base == expert else routes[p][name][k]
                    for k, (base, expert) in reference.items()
                }
            routes[p]["p28"] = {k: v[0] for k, v in reference.items()}
    return routes, costs


def _execute(answers):
    # Resolve requests by original fixture ID. The model already saw the chosen wording.
    lookup = {r["input"]: answers[r["id"]] for r in inputs()["original"]}
    return dict(
        work=cli_tasks.run(lookup.__getitem__), wf=cli_workflows.run(lookup.__getitem__)
    )


def _checked(record, answers):
    tasks = review._tasks()
    outcomes = {}
    for name, field in (("work", "cases"), ("wf", "rows")):
        report = record[name]
        rows = report[field]
        if name == "work":
            commands = {
                f"{r['id']}-{i}": s["command"]
                for r in rows
                for i, s in enumerate(r["steps"])
            }
        else:
            commands = {r["id"]: r["predicted"] for r in rows}
        expected = {k: answers[k] for t in tasks[name].values() for k in t}
        passed = {r["id"] for r in rows if r["passed"]}
        if (
            commands != expected
            or len(rows) != report["total"]
            or len(rows) != len(tasks[name])
            or {r["id"] for r in rows} != tasks[name].keys()
            or any(type(r["passed"]) is not bool for r in rows)
            or len(passed) != report["passed"]
            or passed != review._pass(tasks[name], answers)
        ):
            raise ValueError("Workflow command, state or outcome mismatch.")
        outcomes.update({r["id"]: r["passed"] for r in rows})
    return outcomes


def _pairs(panel, first, second):
    """Paired differences. Resample workflows, conditional on these search seeds."""
    tasks = sorted(panel["initial"])
    deltas = [
        fmean(
            int(panel[a][t]) - int(panel[b][t])
            for a, b in zip(first, second, strict=True)
        )
        for t in tasks
    ]
    rng = random.Random(42)
    values = sorted(sum(rng.choices(deltas, k=len(tasks))) for _ in range(3000))
    return dict(meanTasks=sum(deltas), taskInterval95=[values[74], values[2924]])


def _summarize(outcomes):
    robust = {
        k: {t: ok and outcomes["replica"][k][t] for t, ok in row.items()}
        for k, row in outcomes["original"].items()
    }
    result = {}
    for panel, group in {**outcomes, "both": robust}.items():
        counts = {k: sum(row.values()) for k, row in group.items()}
        summary = dict(
            passes=counts,
            totals=len(group["initial"]),
            comparisons={},
            means={},
            changes={},
        )
        for prefix in ["", "review-"] if "p28" in group else [""]:
            gepa, yoomi = [
                [f"{prefix}{arm}-{seed}" for seed in trial.SEEDS]
                for arm in ("gepa", "yoomi")
            ]
            baseline = prefix + "initial"
            for arm, names in (("gepa", gepa), ("yoomi", yoomi)):
                summary["means"][prefix + arm] = fmean(counts[k] for k in names)
                summary["comparisons"][prefix + arm + "-initial"] = _pairs(
                    group, names, [baseline] * len(names)
                )
            summary["comparisons"][prefix + "yoomi-gepa"] = _pairs(group, yoomi, gepa)
            ref = "p28" if prefix else baseline
            for name in [baseline, *gepa, *yoomi]:
                summary["changes"][name] = dict(
                    reference=ref,
                    fixed=sorted(
                        t for t, ok in group[name].items() if ok and not group[ref][t]
                    ),
                    lost=sorted(
                        t for t, ok in group[name].items() if not ok and group[ref][t]
                    ),
                )
        result[panel] = summary
    return result


def _jobs(routes):
    # If two frozen instructions give exactly the same commands on a panel, one
    # execution is enough. They still count separately as paired observations.
    for panel, arms in routes.items():
        unique = {}
        for name, answers in arms.items():
            key = tuple(sorted(answers.items()))
            yield panel, name, unique.setdefault(key, name), answers


def _audit_selection(folder, winners, outcomes):
    """Check generalization only across distinct instructions selected before assessment."""
    aliases = {}
    estimates = {}
    for arm, seed in trial._order():
        name = f"{arm}-{seed}"
        result = _read(folder / f"{name}.json")["result"]
        for key, index in [("initial", 0), (name, result["selected"])]:
            alias = aliases.setdefault(winners[key], key)
            estimates.setdefault(alias, []).append(result["scores"][index])
    scores = {key: fmean(values) for key, values in estimates.items()}
    return metric_validity.audit(
        {"validationAccuracy": scores},
        {k: outcomes[k] for k in scores},
        baseline="initial",
    )


def _report(folder, winners, digest):
    if (folder / "assessment.lock").read_text().strip() != digest:
        raise ValueError("Incorrect assessment lock.")
    settings = _read(folder / "assessment.json")
    if settings["freeze"] != digest or settings["runner"] != trial._digest(
        Path(__file__)
    ):
        raise ValueError("Use the frozen study and its original assessment runner.")
    records = _read(folder / "recordings.json")
    routes, costs = _routes(winners, records, settings["references"])
    outcomes = {p: {} for p in PANELS}
    runs = {}
    for panel, name, unique, answers in _jobs(routes):
        file = folder / "runs" / f"{panel}-{unique}.json"
        runs[file.name] = trial._digest(file)
        outcomes[panel][name] = _checked(_read(file), answers)
    return dict(
        freeze=digest,
        assessment=trial._digest(folder / "assessment.json"),
        recordings=trial._digest(folder / "recordings.json"),
        runs=runs,
        costs=costs,
        outcomes=outcomes,
        selectionAudit=_audit_selection(folder, winners, outcomes["replica"]),
        summary=_summarize(outcomes),
    )


def verify(folder, digest):
    winners = trial.verify(folder, digest)
    report = _report(folder, winners, digest)
    if report != _read(folder / "report.json"):
        raise ValueError("Assessment diverged from recorded results.")
    return report


def assess(folder, digest, server, model, *, reference=None):
    winners = trial.verify(folder, digest)
    panels = inputs()
    lock = folder / "assessment.lock"
    if lock.exists():
        raise FileExistsError("Already assessed. Replay with --verify.")
    references = _references(*reference) if reference else None
    with lock.open("x") as stream:
        stream.write(digest + "\n")
    settings = dict(
        freeze=digest,
        runner=trial._digest(Path(__file__)),
        server=trial._digest(server),
        references=references,
        primary="replica",
        secondary=["original", "both"],
        exploratory="When reference routes are supplied, review only disagreements.",
    )
    _save(folder / "assessment.json", settings)
    records = {}
    with review.local_server(server, model, lm.CONTEXT) as endpoint:
        for text in dict.fromkeys(winners.values()):
            lm.Local(endpoint).predict(text, ["Choose one letter."])
            active = lm.Local(endpoint)
            _predict(active, text, panels)
            records[lm._hash(text)] = active.calls
            print("Recorded", len(records), "unique instructions", flush=True)
    _save(folder / "recordings.json", records)
    routes, _ = _routes(winners, records, references)

    def execute(job):
        panel, _, unique, answers = job
        _save(folder / "runs" / f"{panel}-{unique}.json", _execute(answers))

    with ThreadPoolExecutor(max_workers=3) as pool:
        list(pool.map(execute, (job for job in _jobs(routes) if job[1] == job[2])))
    _save(folder / "report.json", _report(folder, winners, digest))
    return verify(folder, digest)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("folder", "server", "model", "root", "encoder", "reranker"):
        parser.add_argument("--" + key, type=Path, required=key == "folder")
    parser.add_argument("--digest", required=True)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    ref = (args.root, args.encoder, args.reranker)
    if args.verify:
        report = verify(args.folder, args.digest)
    else:
        if not args.server or not args.model or (any(ref) and not all(ref)):
            parser.error(
                "Supply server and model, plus all or none of root, encoder and reranker."
            )
        report = assess(
            args.folder,
            args.digest,
            args.server,
            args.model,
            reference=ref if all(ref) else None,
        )
    for panel, summary in report["summary"].items():
        print(panel, summary["passes"])


if __name__ == "__main__":
    main()
