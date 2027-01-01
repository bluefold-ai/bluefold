"""Run each distinct sequence on a fresh CLI fixture and replay its evidence.

Only commands determine behavior. Input wording and candidate identity have
no effect once a sequence is fixed. Keep the ledger digest in the externally
frozen result to detect replacement of both the records and their checksum.
"""

import hashlib
import json
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy

from . import (
    cli_metric_execution,
    cli_replication,
    cli_review_trial,
    cli_tasks,
    cli_workflows,
)
from .cli_discovery import _catalog


def panels():
    """Return the two wordings in identical step order, with scoring metadata."""
    tasks = cli_review_trial._tasks()
    steps = {
        step: (task, command)
        for group in ("work", "wf")
        for task, actions in tasks[group].items()
        for step, command in actions.items()
    }
    sources = dict(
        original=cli_tasks.requests() + cli_workflows.requests(),
        replica=cli_replication.requests(),
    )
    result = {}
    for name, rows in sources.items():
        if len(steps) != 43 or [r["id"] for r in rows] != list(steps):
            raise ValueError("Both panels must cover the same 43 steps in order.")
        result[name] = [
            dict(row, task=task, expected=expected)
            for row, (task, expected) in zip(rows, steps.values(), strict=True)
        ]
    return result


def _digest(value):
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, allow_nan=False).encode()
    ).hexdigest()


def _check(row, job, fixture):
    group, task, commands = job
    if row["id"] != task:
        raise ValueError("Unexpected workflow ID.")
    if group == "wf":
        rejected = fixture["case"] in cli_workflows._REJECTIONS
        expected = fixture["expected"]
        passed = commands[0] == expected
        if (
            row["predicted"] != commands[0]
            or row["expected"] != expected
            or row["rejection"] is not rejected
            or row["stage"] != ("passed" if passed else "routing")
            or "reason" in row
        ):
            raise ValueError("Workflow routing, execution or state check failed.")
        _evidence(row, int(rejected) if passed else None, passed)
    else:
        if row["input"] != fixture["input"] or len(row["steps"]) != len(commands):
            raise ValueError("Workflow steps changed.")
        passed = True
        kind = fixture["fixture"]
        exit_code = cli_tasks._REJECTIONS.get(kind, (int(kind == "agent-loss"),))[0]
        for step, text, command, expected in zip(
            row["steps"],
            fixture["input"].split(". Then "),
            commands,
            fixture["expected"],
            strict=True,
        ):
            if (step["request"], step["command"], step["expected"]) != (
                text,
                command,
                expected,
            ):
                raise ValueError("Recorded step does not match the submitted command.")
            if not passed:
                reason, code = "previous step failed", None
            elif command == expected:
                reason, code = None, exit_code
            elif step["exitCode"] is None:
                reason, code = "unsupported command or missing input", None
            else:
                reason, code = "wrong command", step["exitCode"]
            if step.get("reason") != reason:
                raise ValueError("CLI execution or state check failed.")
            passed = reason is None
            _evidence(step, code, passed)
    if row["passed"] is not passed:
        raise ValueError("Workflow verdict differs from its recorded actions.")
    return row["passed"]


def _evidence(row, code, passed):
    evidence = row["evidence"]
    if (
        row["passed"] is not passed
        or row["exitCode"] != code
        or (code is not None and (type(row["exitCode"]) is not int or code < 0))
        or (passed and (not isinstance(evidence, dict) or not evidence))
        or (not passed and evidence is not None)
    ):
        raise ValueError("Missing or inconsistent CLI evidence.")


class Ledger:
    """Reuse by workflow and command tuple. Replay never invokes a subprocess."""

    def __init__(self, records=None):
        self.panels = panels()
        self.steps = {}
        for row in self.panels["original"]:
            self.steps.setdefault(row["task"], []).append(row["id"])
        self.fixtures = {
            t["id"]: t for t in cli_tasks._tasks() + cli_workflows._tasks()
        }
        if len(self.steps) != 34 or self.fixtures.keys() != self.steps.keys():
            raise ValueError("Require exactly 34 workflows.")
        self.labels = _catalog().keys()
        self.cache = {}
        self.index = 0
        self.replay = records is not None
        if self.replay:
            if (
                not isinstance(records, dict)
                or records.keys() != {"records", "calls", "sha256"}
                or not isinstance(records["records"], list)
                or not isinstance(records["calls"], list)
                or records["sha256"]
                != _digest([self.panels, records["records"], records["calls"]])
            ):
                raise ValueError("Invalid or changed execution ledger.")
            self.rows, self.calls = deepcopy((records["records"], records["calls"]))
        else:
            self.rows, self.calls = [], []

    def evaluate(self, panel, answers):
        if (
            not isinstance(panel, str)
            or panel not in self.panels
            or not isinstance(answers, dict)
            or answers.keys() != {r["id"] for r in self.panels[panel]}
            or not all(type(v) is str and v in self.labels for v in answers.values())
        ):
            raise ValueError("Choose one known command per step on a registered panel.")
        call = dict(panel=panel, answersSHA256=_digest(answers))
        jobs = [
            (task.split("-")[0], task, tuple(answers[k] for k in steps))
            for task, steps in self.steps.items()
        ]
        fresh = [job for job in jobs if job not in self.cache]
        if self.replay:
            if self.index >= len(self.calls) or self.calls[self.index] != call:
                raise ValueError("Missing or misaligned replay call.")
            start = len(self.cache)
            rows = self.rows[start : start + len(fresh)]
        elif fresh:
            with ThreadPoolExecutor(max_workers=3) as pool:
                rows = list(pool.map(cli_metric_execution._execute, fresh))
        else:
            rows = []
        try:
            verified = {
                job: _check(row, job, self.fixtures[job[1]])
                for job, row in zip(fresh, rows, strict=True)
            }
        except (KeyError, IndexError, TypeError) as exc:
            raise ValueError("Malformed CLI record.") from exc
        self.cache.update(verified)
        if not self.replay:
            self.rows.extend(rows)
            self.calls.append(call)
        self.index += 1
        return {job[1]: self.cache[job] for job in jobs}

    def finish(self):
        if (
            not self.index
            or self.index != len(self.calls)
            or len(self.cache) != len(self.rows)
        ):
            raise ValueError("Missing or unused workflow records or calls.")
        return dict(
            records=deepcopy(self.rows),
            calls=deepcopy(self.calls),
            sha256=_digest([self.panels, self.rows, self.calls]),
        )
