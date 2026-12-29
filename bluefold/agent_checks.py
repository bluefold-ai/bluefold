"""Approved Python checks on labelled inputs, without a hand-written workflow.

Only execute trusted code on disk. Keep source paths and launch approvals out
of the project. Results use the same local regression records as Verify.
"""

import secrets
import threading
import time
from dataclasses import dataclass

from . import (
    agent_callable,
    agent_discovery,
    code_files,
    platforms,
    projects,
    traces,
    workflows,
)
from .engine import Problem
from .engine.api import call
from .engine.files import digest


@dataclass(frozen=True)
class _Plan:
    root: str
    entry: str
    function: str
    stamp: str
    project: str | None
    version: str
    cases: list[dict]
    baseline: str | None
    suite: str | None


_lock = threading.Lock()
_pending: dict[str, tuple[float, _Plan]] = {}
_running: dict[str, threading.Event] = {}


def _project(project):
    if project is not None and (not isinstance(project, str) or project not in {p["folder"] for p in projects.listing()}):
        raise Problem("Choose an open Loopomi project.")


def _inspect(root, entry):
    platforms.require_training()
    if not isinstance(entry, str) or not entry.endswith(".py"):
        raise Problem("Choose a Python entry file.")
    source = code_files.snapshot(root, [entry])[entry]
    return agent_callable.functions(source), digest(source)


def _target(root, entry, function):
    options, source = _inspect(root, entry)
    if function not in options:
        raise Problem("Select a Python function that takes one text input.")
    return digest([source, agent_discovery.inspect_agent_project(root)["stamp"], agent_callable.interpreter_stamp(root)])


def _eligible(row):
    # A text comparison cannot replace external state checks or simulated trials.
    return (not row["example"] and not row.get("promptTrial") and row.get("verdict") is None
            and not row.get("capped") and not row.get("check") and not row.get("state") and row["outcome"] in {"pass", "fail"})


@call
def agent_check_options(root, entry, project=None):
    """Read signatures and names of reusable exact-answer suites without executing source."""
    options, _ = _inspect(root, entry)
    _project(project)
    versions = {}
    if project:
        with traces.store(project) as db:
            for row in traces.records(db, "regression", summaries=True):
                version = row["version"]
                versions[version] = versions.get(version, 0) + 1 if _eligible(row) else 13
    return dict(functions=options, versions=[v for v, n in reversed(versions.items()) if 2 <= n <= 12][:30])


def _new_cases(cases):
    if not isinstance(cases, list) or not 2 <= len(cases) <= 12:
        raise Problem("Give 2 to 12 cases, including a behavior to protect.")
    rows, seen = [], set()
    for i, case in enumerate(cases, 1):
        if not isinstance(case, dict) or set(case) != {"prompt", "expected"}:
            raise Problem("Give each case a task and an expected answer.")
        prompt = traces.field(case["prompt"], 16000, "a task", multiline=True)
        key = traces.question(prompt)
        if key in seen:
            raise Problem("Choose a different task for each case.")
        seen.add(key)
        expected = traces.field(case["expected"], 16000, "an expected answer", multiline=True)
        rows.append(dict(name=f"Case {i}", prompt=prompt, expected=expected, example=False))
    return rows


def _validate(db, version, baseline, cases):
    if next(traces.records(db, version=version, summaries=True), None):
        raise Problem("That version already exists. Choose a new one.")
    if baseline is None:
        if db is not None:
            for row in cases:
                traces.check_label(db, dict(id="", name=row["name"], version=version), row["prompt"], "regression")
        return cases, None
    suite = traces.regression(db, baseline)
    if not 2 <= len(suite) <= 12 or not all(_eligible(row) for row in suite.values()):
        raise Problem("Choose 2 to 12 real regression cases graded by exact answer alone.")
    return list(suite.values()), traces.suite_stamp(suite)


@call
def agent_check_preview(root, entry, function, version, project=None, cases=None, baseline=None):
    """Freeze inputs, answers, source and interpreter for a single explicit approval."""
    _project(project)
    version = traces.field(version, 40, "a new version")
    if baseline is not None:
        if not project or cases is not None:
            raise Problem("Use the original project and its saved cases to verify a change.")
        baseline = traces.field(baseline, 40, "a baseline")
    stamp = _target(root, entry, function)
    rows, suite = _new_cases(cases) if baseline is None else None, None
    if project:
        with traces.store(project) as db:
            rows, suite = _validate(db, version, baseline, rows)
    plan = _Plan(root, entry, function, stamp, project, version, rows, baseline, suite)
    token = secrets.token_urlsafe(24)
    now = time.monotonic()
    with _lock:
        while _pending and (len(_pending) >= 16 or next(iter(_pending.values()))[0] <= now):
            del _pending[next(iter(_pending))]
        _pending[token] = (now + 900, plan)
    return dict(id=token, version=version, baseline=baseline, interpreter=agent_callable.interpreter(root),
                cases=[dict(name=r["name"], prompt=r["prompt"], expected=r["expected"]) for r in rows])


@call
def stop_agent_check(id):
    """Drop an unused approval or interrupt a running batch."""
    if not isinstance(id, str):
        raise Problem("Choose a check to stop.")
    with _lock:
        dropped = _pending.pop(id, None)
        if stop := _running.get(id):
            stop.set()
        return dict(stopped=bool(stop or dropped))


def _save(plan, answers, stop):
    _project(plan.project)
    project = plan.project or projects.make("Agent " + secrets.token_hex(4))["folder"]
    checks = []
    with traces.store(project, writing=True) as db:
        _, stamp = _validate(db, plan.version, plan.baseline, plan.cases)
        if stamp != plan.suite:
            raise Problem("The baseline changed. Review its cases again.", "changed")
        for old, answer in zip(plan.cases, answers, strict=True):
            traces.check_label(db, dict(id="", name=old["name"], version=plan.version), old["prompt"], "regression")
            counts = {k + "Reported": k in answer for k in ("toolCalls", "toolErrors")}
            measured = dict({"toolCalls": 0, "toolErrors": 0}, **answer)
            saved = workflows._save(db, old, measured, plan.version, counts)
            checks.append(dict(id=saved["id"], name=old["name"], prompt=old["prompt"], expected=old["expected"],
                               actual=saved["actual"], passed=saved["outcome"] == "pass",
                               before=old.get("actual"), wasPassing=old["outcome"] == "pass" if plan.baseline else None,
                               durationMs=saved["durationMs"], previousMs=old.get("durationMs"),
                               costUsd=saved.get("costUsd"), previousCostUsd=old.get("costUsd")))
        if stop.is_set():
            raise Problem("Checks stopped. No answers were saved.", "cancelled")
    return dict(project=project, version=plan.version, baseline=plan.baseline, checks=checks)


@call
def run_agent_check(id, approved=False):
    """Run a trusted on-disk function once per reviewed input. Never execute a draft."""
    platforms.require_training()
    if approved is not True or not isinstance(id, str):
        raise Problem("Review and approve the Python checks before running.")
    with _lock:
        if _running:
            raise Problem("Another agent check is running.", "busy")
        item = _pending.pop(id, None)
        if item is None or item[0] <= time.monotonic():
            raise Problem("Preview the checks again before running.", "not_ready")
        _, plan = item
        stop = _running[id] = threading.Event()

    def check():
        if stop.is_set():
            raise Problem("Checks stopped. No answers were saved.", "cancelled")

    def unchanged():
        check()
        if _target(plan.root, plan.entry, plan.function) != plan.stamp:
            raise Problem("The source or interpreter changed. Preview the checks again.", "changed")

    try:
        _project(plan.project)
        if plan.project:
            with traces.store(plan.project) as db:
                if _validate(db, plan.version, plan.baseline, plan.cases)[1] != plan.suite:
                    raise Problem("The baseline changed. Review its cases again.", "changed")
        answers = []
        for case in plan.cases:
            unchanged()
            answers.append(agent_callable.run(plan.root, plan.entry, plan.function, case["prompt"], check=check))
        unchanged()
        return _save(plan, answers, stop)
    finally:
        with _lock:
            _running.pop(id, None)
