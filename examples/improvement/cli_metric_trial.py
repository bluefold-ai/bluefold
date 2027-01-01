"""Audit development metrics against two wordings of 34 offline CLI tasks.

Run with --folder NEW --encoder BGE_PATH --cache CACHE --workers 4.
Replay with --folder EXISTING --verify to check archived scores and executions
without inference or subprocesses. The candidate panel, proxy scores and picks
are fixed before workflow inference. No workflow serves as training feedback.
"""

import argparse
import hashlib
import json
import random
from concurrent.futures import ThreadPoolExecutor
from itertools import product
from pathlib import Path

from yoomi import benchmark, metric_validity

from . import cli_benchmark_reader as reader
from . import cli_replication, cli_tasks, cli_workflows, policy_text, semantic_encoder
from . import cli_review_trial as review
from .assistant import training_cases
from .cli_discovery import _catalog, _read, _save

BASE = "baseline"
SEED = 41
PANELS = ("original", "replica")


def _digest(value):
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, allow_nan=False).encode()
    ).hexdigest()


def _sample():
    space = policy_text.SPACE
    options = [dict(zip(space, p, strict=True)) for p in product(*space.values())]
    options.remove(policy_text.BASELINE)
    sample = random.Random(SEED).sample(options, 64)
    return {BASE: policy_text.BASELINE, **{f"p{i:02}": p for i, p in enumerate(sample)}}


def _predict(training, rows, encoder, cache):
    ids = [r["id"] for r in rows]
    predict, _, info = policy_text.build(
        training, [r["input"] for r in rows], _catalog(), encoder, cache
    )
    return dict(
        metadata=info,
        answers={
            k: dict(zip(ids, predict(p), strict=True)) for k, p in _sample().items()
        },
    )


def _validate(rows, answers):
    ids = {r["id"] for r in rows}
    labels = _catalog().keys()
    if (
        len(ids) != len(rows)
        or answers.keys() != _sample().keys()
        or any(
            choices.keys() != ids or not set(choices.values()) <= labels
            for choices in answers.values()
        )
    ):
        raise ValueError("Require one valid command per input and sampled policy.")


def _proxies(rows, answers):
    def rates(items):
        return {
            k: len(review._pass(items, choices)) / len(items)
            for k, choices in answers.items()
        }

    # Every group has equal weight regardless of its size (one to four clauses).
    groups = {}
    for r in rows:
        groups.setdefault(r["group"], {})[r["id"]] = r["expected"]
    metrics = {}
    for kind in ("accuracy", "direct", "contrast"):
        items = {
            r["id"]: {r["id"]: r["expected"]}
            for r in rows
            if kind == "accuracy" or r["kind"] == kind
        }
        metrics[kind] = rates(items)
    metrics["groupAll"] = rates(groups)
    return metrics


def _plan(training, development, dev_record):
    answers = dev_record["answers"]
    _validate(development, answers)
    metrics = _proxies(development, answers)
    # Match metric_validity's tie policy without consulting workflow outcomes.
    winners = {
        k: min(scores, key=lambda c: (-scores[c], c != BASE, c))
        for k, scores in metrics.items()
    }
    sources = [
        Path(m.__file__)
        for m in (
            policy_text,
            metric_validity,
            semantic_encoder,
            reader,
            review,
            cli_replication,
            cli_tasks,
            cli_workflows,
        )
    ] + [Path(__file__)]
    return dict(
        seed=SEED,
        draws=1000,
        source={p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sources},
        data=_digest([training, development, _catalog()]),
        training=len(training),
        development=len(development),
        developmentDigest=_digest(dev_record),
        policies=_sample(),
        metrics=metrics,
        winners=winners,
        primary="accuracy against passing both wordings of each workflow",
        tie="Prefer the baseline, then the lexicographically first candidate ID.",
    )


def _panels(training, development):
    original = cli_tasks.requests() + cli_workflows.requests()
    replica = cli_replication.requests()
    if [r["id"] for r in original] != [r["id"] for r in replica]:
        raise ValueError("Pair alternate requests with the exact original clause IDs.")
    splits = benchmark.separation(
        dict(
            training=training,
            development=development,
            original=original,
            replica=[dict(r, id="replica-" + r["id"]) for r in replica],
        )
    )
    if splits["nearPairs"]:
        raise ValueError("Review lexical overlap before running the trial.")
    return dict(original=original, replica=replica)


def _jobs(plan):
    picks = sorted({BASE, *plan["winners"].values()})
    return product(PANELS, picks)


def _record(folder, panel, key):
    return folder / "runs" / f"{panel}-{key}.json"


def _choices(records, panel, key):
    # Reader dispatches by original ID. Its recorded request strings identify
    # fixtures, while the alternate panel's classifier saw only replica inputs.
    return {
        **records["development"]["answers"][key],
        **records[panel]["answers"][key],
    }


def _check_run(run, tasks, answers):
    """Validate the execution trace against submitted commands and projections."""
    cases = run["original"]["cases"]
    added = run["added"]["rows"]
    commands = {
        f"{r['id']}-{i}": step["command"]
        for r in cases
        for i, step in enumerate(r["steps"])
    }
    commands.update({r["id"]: r["predicted"] for r in added})
    if (
        len(cases) != len(tasks["work"])
        or len(added) != len(tasks["wf"])
        or {r["id"] for r in cases} != tasks["work"].keys()
        or {r["id"] for r in added} != tasks["wf"].keys()
        or commands != {k: v for k, v in answers.items() if k not in tasks["dev"]}
    ):
        raise ValueError("CLI record does not match submitted workflow commands.")
    passed = {k: review._pass(group, answers) for k, group in tasks.items()}
    review._checked(run, passed)
    return passed["work"] | passed["wf"]


def _report(folder):
    training = training_cases(include_validation=False)["training"]
    development = reader._cases()
    plan = _read(folder / "plan.json")
    records = _read(folder / "predictions.json")
    if _plan(training, development, records["development"]) != plan or records[
        "planDigest"
    ] != _digest(plan):
        raise ValueError("The frozen plan, development scores or sources changed.")
    tasks = review._tasks()
    workflows = {**tasks["work"], **tasks["wf"]}
    projected = {}
    for panel, rows in _panels(training, development).items():
        record = records[panel]
        answers = record["answers"]
        _validate(rows, answers)
        if record["inputsDigest"] != _digest(rows):
            raise ValueError("Workflow inputs changed.")
        dev = records["development"]["metadata"]["embeddings"]
        panel_views = record["metadata"]["embeddings"]
        if any(dev[i]["sha256"] != panel_views[i]["sha256"] for i in (0, 2)):
            raise ValueError("Training or command embeddings changed.")
        projected[panel] = {}
        for key, answers_by_id in answers.items():
            passed = review._pass(workflows, answers_by_id)
            projected[panel][key] = {task: task in passed for task in workflows}
    projected["both"] = {
        k: {task: all(projected[p][k][task] for p in PANELS) for task in workflows}
        for k in plan["policies"]
    }
    executions = {panel: {} for panel in PANELS}
    for panel, key in _jobs(plan):
        run = _read(_record(folder, panel, key))
        passed = _check_run(run, tasks, _choices(records, panel, key))
        baseline = {t for t, ok in projected[panel][BASE].items() if ok}
        executions[panel][key] = dict(
            passed=len(passed),
            fixed=sorted(passed - baseline),
            lost=sorted(baseline - passed),
            recordDigest=_digest(run),
        )
    audits = {
        panel: metric_validity.audit(
            plan["metrics"], outcomes, baseline=BASE, seed=SEED, draws=plan["draws"]
        )
        for panel, outcomes in projected.items()
    }
    return dict(
        planDigest=records["planDigest"],
        predictionsDigest=_digest(records),
        scope="All candidates use all-step command projections. Actual isolated CLI executions cover the baseline and each distinct proxy pick on each wording.",
        unit="One workflow. Both requires success on both phrasings of that workflow.",
        projected=projected,
        audits=audits,
        executions=executions,
    )


def verify(folder):
    """Rebuild the saved report using only archived answers and CLI records."""
    report = _report(folder)
    if report != _read(folder / "report.json"):
        raise ValueError("Saved report disagrees with offline replay.")
    return report


def run(folder, encoder, cache, *, workers=1):
    if type(workers) is not int or not 1 <= workers <= 4:
        raise ValueError("Use one to four offline CLI workers.")
    folder.mkdir(parents=True, exist_ok=False)
    training = training_cases(include_validation=False)["training"]
    development = reader._cases()
    dev = _predict(training, development, encoder, cache)
    plan = _plan(training, development, dev)
    _save(folder / "plan.json", plan)
    print("Frozen plan digest", _digest(plan), flush=True)

    records = dict(development=dev, planDigest=_digest(plan))
    for panel, rows in _panels(training, development).items():
        record = _predict(training, rows, encoder, cache)
        _validate(rows, record["answers"])
        records[panel] = dict(record, inputsDigest=_digest(rows))
    _save(folder / "predictions.json", records)

    def execute(job):
        panel, key = job
        answers = _choices(records, panel, key)
        result = reader.evaluate([dict(id=k, prediction=v) for k, v in answers.items()])
        _save(_record(folder, panel, key), result)

    with ThreadPoolExecutor(max_workers=workers) as pool:
        list(pool.map(execute, _jobs(plan)))
    report = _report(folder)
    _save(folder / "report.json", report)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--folder", required=True, type=Path)
    parser.add_argument("--verify", action="store_true")
    parser.add_argument("--encoder", type=Path)
    parser.add_argument("--cache", type=Path)
    parser.add_argument("--workers", type=int, choices=range(1, 5), default=1)
    args = parser.parse_args()
    if args.verify:
        report = verify(args.folder)
    else:
        if not args.encoder or not args.cache:
            parser.error("Supply --encoder and --cache for a new experiment.")
        report = run(args.folder, args.encoder, args.cache, workers=args.workers)
    print(json.dumps(report["audits"], indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
