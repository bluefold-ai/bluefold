"""Cross-check every distinct fixture and command sequence of a metric panel."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from . import cli_metric_trial as trial
from . import cli_review_trial as review
from . import cli_tasks, cli_workflows
from .cli_discovery import _read, _save


def _jobs(folder, report):
    tasks = review._tasks()
    records = _read(folder / "predictions.json")
    jobs = {}
    for panel in trial.PANELS:
        for policy, choices in records[panel]["answers"].items():
            for name in ("work", "wf"):
                for task_id, steps in tasks[name].items():
                    commands = tuple(choices[k] for k in steps)
                    passed = report["projected"][panel][policy][task_id]
                    key = (name, task_id, commands)
                    if jobs.setdefault(key, passed) != passed:
                        raise ValueError("Inconsistent outcomes for the same actions.")
    return jobs


def _execute(job):
    group, task_id, commands = job
    if group == "work":
        task = next(t for t in cli_tasks._tasks() if t["id"] == task_id)
        mapping = dict(zip(task["input"].split(". Then "), commands, strict=True))
        return cli_tasks._task(task, mapping.__getitem__)
    task = next(t for t in cli_workflows._tasks() if t["id"] == task_id)
    return cli_workflows._evaluate(task, commands[0])


def check(folder, *, execute=False):
    """Each task starts from a fresh deterministic fixture. Only decisions vary."""
    report = trial.verify(folder)
    jobs = _jobs(folder, report)
    path = folder / "executions.json"
    if execute:
        if path.exists():
            raise FileExistsError("Use replay for existing records.")
        with ThreadPoolExecutor(max_workers=3) as pool:
            _save(path, list(pool.map(_execute, jobs)))
    rows = _read(path)
    for ((group, task_id, commands), expected), row in zip(
        jobs.items(), rows, strict=True
    ):
        recorded = (
            tuple(step["command"] for step in row["steps"])
            if group == "work"
            else (row["predicted"],)
        )
        if (
            row["id"] != task_id
            or recorded != commands
            or row["passed"] is not expected
        ):
            raise ValueError("Executable workflow disagrees with projected outcome.")
    return len(rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--folder", type=Path, required=True)
    parser.add_argument("--execute", action="store_true")
    args = parser.parse_args()
    print("Verified distinct workflow plans", check(args.folder, execute=args.execute))
