"""Run a goal-driven comparison with trusted, local prediction functions."""

import json
from collections import Counter
from collections.abc import Mapping
from copy import deepcopy
from dataclasses import dataclass, replace
from inspect import isroutine
from operator import eq
from pathlib import Path
from types import ModuleType

from bluefold.engine import Problem

from . import transfer
from .improvement import Goal, Measurement, Search

_DEFAULT = Goal()


def _guarded(goal):
    # Validation may have required cases even when development has none.
    if not isinstance(goal, Goal):
        raise Problem("Supply a Goal for the experiment.")
    if "requiredFailures" in goal.maximums and goal.maximums["requiredFailures"] != 0:
        raise Problem("Required cases must pass. Omit the requiredFailures limit.")
    return replace(goal, maximums={**goal.maximums, "requiredFailures": 0})


@dataclass(frozen=True)
class Case:
    """Only input is passed to the predictor. A required case must pass."""

    id: str
    input: object
    expected: object
    required: bool = False


@dataclass(frozen=True)
class History:
    """Opt into local method ordering within a versioned evaluation protocol."""

    project: str
    protocol: str
    memory: str | Path
    min_projects: int = 1

    def plan(self, methods, *, goal=_DEFAULT):
        """Preview the order for run() without building candidates or writing files."""
        return transfer.plan(
            methods,
            goal=_guarded(goal),
            project=self.project,
            protocol=self.protocol,
            memory=self.memory,
            min_projects=self.min_projects,
        )


def _cases(rows, ids, inputs):
    try:
        rows = iter(rows)
    except TypeError as exc:
        raise Problem("Supply an iterable of Case objects.") from exc
    cases = []
    for row in rows:
        if (
            not isinstance(row, Case)
            or not isinstance(row.id, str)
            or not row.id.strip()
            or row.id != row.id.strip()
            or type(row.required) is not bool
        ):
            raise Problem(
                "Provide Case objects with stable text IDs and boolean required flags."
            )
        try:
            key = json.dumps(row.input, sort_keys=True, allow_nan=False)
        except (TypeError, ValueError) as exc:
            raise Problem("Use JSON-compatible case inputs.") from exc
        if row.id in ids or key in inputs:
            raise Problem("Use distinct IDs and inputs within and across both splits.")
        ids.add(row.id)
        inputs.add(key)
        cases.append(deepcopy(row))
    if not cases:
        raise Problem("Provide at least one case per evaluation split.")
    return cases


def _measure(predict, cases, check, metrics):
    if not callable(predict):
        raise Problem("Build a callable predictor for each candidate.")
    outcomes, predictions = {}, []
    failed = 0
    for case in cases:
        prediction = predict(deepcopy(case.input))
        if metrics is not None:
            # Some predictors reuse a response buffer. Snapshot each reading
            # before either the grader or the next call can change it.
            predictions.append(deepcopy(prediction))
        passed = check(deepcopy(prediction), deepcopy(case.expected))
        if type(passed) is not bool:
            raise Problem("Return a boolean from the case check.")
        outcomes[case.id] = passed
        failed += case.required and not passed
    values = {} if metrics is None else metrics(tuple(predictions))
    if not isinstance(values, Mapping) or "requiredFailures" in values:
        raise Problem("Return a mapping of metrics. Yoomi computes requiredFailures.")
    return Measurement(outcomes, {**values, "requiredFailures": failed})


def _instance(predict):
    """Recognize a reused callable model or two bound methods of one model."""
    owner = getattr(predict, "__self__", predict)
    if isinstance(owner, (type, ModuleType)) or isroutine(owner):
        return None
    return owner


def _stage(goal, before, measured, rows):
    value = measured.metrics[goal.metric]
    gap = None
    if goal.target is not None:
        gap = 0 if goal._met(measured.metrics) else abs(goal.target - value)
    failed = [row for row in rows if not measured.outcomes[row.id]]
    return dict(
        baseline=before.metrics[goal.metric],
        value=value,
        targetGap=gap,
        limitsMissed=goal._limits(before.metrics, measured.metrics),
        failed=[row.id for row in failed],
        requiredFailed=[row.id for row in failed if row.required],
    )


def run(
    baseline,
    candidates=None,
    *,
    development,
    validation=None,
    goal=_DEFAULT,
    budget=8,
    check=eq,
    metrics=None,
    propose=None,
    history: History | None = None,
):
    """Compare a predictor with zero-argument builders of new predictors.

    Each predictor receives only a copy of a case input. check(prediction,
    expected) returns a bool. metrics(predictions) returns named numbers.
    After the initial list, propose(feedback) may return (name, builder) or None.
    Only a qualifying winner opens validation(), using the original fitted
    predictor. The returned report contains no predictors or raw predictions.
    """
    if not isinstance(goal, Goal) or type(budget) is not int or budget < 1:
        raise Problem("Supply a Goal and a positive integer trial budget.")
    if not (callable(baseline) and callable(check)) or any(
        f is not None and not callable(f) for f in (metrics, validation, propose)
    ):
        raise Problem(
            "Supply callable predictors, checks, metrics, planners and validation loaders."
        )
    if candidates is None:
        candidates = {}
    if not isinstance(candidates, Mapping) or (not candidates and propose is None):
        raise Problem("Provide named candidate builders or a proposal function.")
    builders = dict(candidates)
    if any(
        not isinstance(k, str) or not k.strip() or k.strip() != k or not callable(v)
        for k, v in builders.items()
    ):
        raise Problem("Give each builder a stable text name.")

    order = None
    if history is not None:
        if not isinstance(history, History):
            raise Problem("Use History to opt into local project history.")
        order = history.plan(builders, goal=goal)

    goal = _guarded(goal)
    ids, inputs = set(), set()
    cases = _cases(development, ids, inputs)
    reference = _measure(baseline, cases, check, metrics)
    search = Search(reference, goal=goal, budget=budget)
    current = reference
    winner = None
    pending = iter(order["transfer"] if order else builders)
    while not search.stop:
        name = next(pending, None)
        if name is None:
            proposal = propose(search.feedback()) if propose is not None else None
            if proposal is None:
                break
            if (
                not isinstance(proposal, tuple)
                or len(proposal) != 2
                or not callable(proposal[1])
            ):
                raise Problem("Propose a (name, builder) pair or return None.")
            name, build = proposal
            search._allow(name)
            if name != name.strip():
                raise Problem("Use method names without surrounding whitespace.")
        else:
            build = builders[name]
        predict = build()
        owner = _instance(predict)
        if owner is not None and (
            owner is _instance(baseline) or owner is _instance(winner)
        ):
            raise Problem("Build an independent model for each candidate.")
        del owner
        measured = _measure(predict, cases, check, metrics)
        if search.consider(name, measured)["accepted"]:
            winner, current = predict, measured
        del predict

    verification = None

    def validate(_name):
        nonlocal verification
        held_out = _cases(validation(), ids, inputs)
        before = _measure(baseline, held_out, check, metrics)
        verified = _measure(winner, held_out, check, metrics)
        verification = (before, verified, held_out)
        return before, verified

    report = search.finish(validate if validation is not None else None)
    report["progress"] = dict(
        metric=goal.metric,
        development=_stage(goal, reference, current, cases),
        validation=_stage(goal, *verification) if verification else None,
        rejections=dict(
            Counter(r for row in report["history"] for r in row["reasons"])
        ),
    )
    if history is not None:
        report["plan"] = order
        return transfer._remember(
            report,
            project=history.project,
            protocol=history.protocol,
            memory=history.memory,
        )
    return report
