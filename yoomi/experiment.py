"""Run a goal-driven comparison with trusted, local prediction functions."""

import hashlib
import json
from collections import Counter
from collections.abc import Callable, Mapping
from copy import deepcopy
from dataclasses import dataclass, replace
from inspect import isroutine
from operator import eq
from pathlib import Path
from types import MappingProxyType, ModuleType

from bluefold.engine import Problem

from . import applicability, optimization, transfer
from .improvement import Goal, Measurement, Search
from .study import Session, Study

# The measured-action API shares the development and validation split used by run.
optimize = optimization.run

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
class Repair:
    """Build a fresh model to recover regressions and keep a rejected trial's fixes."""

    name: str
    build: Callable[[], Callable]
    source: str


@dataclass(frozen=True)
class History:
    """Opt into development history for a versioned evaluation protocol.

    Pass comparable context labels on every project for similarity, support,
    age and conflict checks. Without labels, only legacy v2 ordering is used.
    """

    project: str
    protocol: str
    memory: str | Path
    min_projects: int | None = None
    context: Mapping[str, str] | None = None
    min_similarity: float = applicability.MIN_SIMILARITY
    min_agreement: float = applicability.MIN_AGREEMENT
    max_age_days: int = applicability.MAX_AGE_DAYS

    def __post_init__(self):
        if self.context is not None:
            applicability.attributes(self.context)
            object.__setattr__(self, "context", MappingProxyType(dict(self.context)))

    def plan(self, methods, *, goal=_DEFAULT):
        """Preview the order for run() without building candidates or writing files."""
        return transfer.plan(
            methods,
            goal=_guarded(goal),
            project=self.project,
            protocol=self.protocol,
            memory=self.memory,
            min_projects=self.min_projects,
            context=self.context,
            min_similarity=self.min_similarity,
            min_agreement=self.min_agreement,
            max_age_days=self.max_age_days,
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


def _measure(predict, cases, check, metrics, *, pilot=None):
    if not callable(predict):
        raise Problem("Build a callable predictor for each candidate.")
    outcomes, predictions = {}, {}
    failed = 0

    def record(case):
        nonlocal failed
        prediction = predict(deepcopy(case.input))
        if metrics is not None:
            # Some predictors reuse a response buffer. Snapshot each reading
            # before either the grader or the next call can change it.
            predictions[case.id] = deepcopy(prediction)
        passed = check(deepcopy(prediction), deepcopy(case.expected))
        if type(passed) is not bool:
            raise Problem("Return a boolean from the case check.")
        outcomes[case.id] = passed
        failed += case.required and not passed

    if pilot is not None:
        sample, expand = pilot
        for case in sample:
            record(case)
        if not expand(outcomes):
            return None
    for case in cases:
        if case.id not in outcomes:
            record(case)
    values = {} if metrics is None else metrics(tuple(predictions[c.id] for c in cases))
    if not isinstance(values, Mapping) or "requiredFailures" in values:
        raise Problem("Return a mapping of metrics. Yoomi computes requiredFailures.")
    return Measurement(outcomes, {**values, "requiredFailures": failed})


def _fingerprint(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def _development_key(cases):
    rows = sorted((c.id, c.input, c.required, c.expected) for c in cases)
    try:
        return _fingerprint(rows)
    except (TypeError, ValueError):
        # Custom graders may use arbitrary, non-JSON reference objects.
        return _fingerprint([row[:3] for row in rows])


def _validation_keys(cases):
    return {
        _fingerprint((field, getattr(c, field)))
        for c in cases
        for field in ("id", "input")
    }


def _historical_reference(anchor, cases, goal):
    # Only these local, opaque keys and measurements travel between rounds.
    # Neither the proposal function nor project history receives the anchor.
    if not isinstance(anchor, Mapping) or anchor.get("cases") != _development_key(
        cases
    ):
        raise Problem(
            "Repeat the same regression cases, references and required flags.",
            "changed",
        )
    keys = {_fingerprint(("id", row.id)): row.id for row in cases}
    passes = anchor.get("passed")
    if not isinstance(passes, list) or any(
        not isinstance(k, str) or k not in keys for k in passes
    ):
        raise Problem("Use the original regression outcomes.")
    passed = set(passes)
    result = Measurement(
        {name: key in passed for key, name in keys.items()}, anchor.get("readings")
    )
    goal._check(result, baseline=True)
    return result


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
    on_trial=None,
    expected_plan=None,
    study: Study | None = None,
):
    """Compare a predictor with zero-argument builders of new predictors.

    Each predictor receives only a copy of a case input. check(prediction,
    expected) returns a bool. metrics(predictions) returns named numbers.
    After the initial list, propose(feedback) may return (name, builder),
    Repair(name, builder, source), or None. A repair spends one trial and
    must keep the source's fixes and recover all baseline passes.
    When local evidence contradicts history, remaining recommendations wait
    until other builders and fresh proposals have had a chance.
    on_trial receives a snapshot of each development decision after selection,
    so a runner can update progress and release superseded models.
    Supply the reviewed history.plan(...) as expected_plan to stop if the
    available evidence has changed before the experiment starts.
    Only a qualifying winner opens validation(), using the original fitted
    predictor. The returned report contains no predictors or raw predictions.
    With a Study, predictors must support independent inputs in any order.
    Screened trials spend budget but never become complete history entries.
    """
    if not isinstance(goal, Goal) or type(budget) is not int or budget < 1:
        raise Problem("Supply a Goal and a positive integer trial budget.")
    if not (callable(baseline) and callable(check)) or any(
        f is not None and not callable(f)
        for f in (metrics, validation, propose, on_trial)
    ):
        raise Problem(
            "Supply callable predictors, checks, metrics, planners, observers and validation loaders."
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

    session = Session(study, check) if study is not None else None
    if session and study.work_budget is not None and propose is not None:
        raise Problem("Use estimated work budgets with a fixed list of builders.")
    order = None
    if history is not None:
        if not isinstance(history, History):
            raise Problem("Use History to opt into local project history.")
        order = history.plan(builders, goal=goal)
    if expected_plan is not None and expected_plan != order:
        raise Problem(
            "The trial plan changed. Review it again before running.", "changed"
        )

    goal = _guarded(goal)
    ids, inputs = set(), set()
    cases = _cases(development, ids, inputs)
    splits = dict(development=_development_key(cases), validation=[])
    reference = _measure(baseline, cases, check, metrics)
    search = Search(reference, goal=goal, budget=budget)
    current = reference
    winner = None
    planned = order or dict(cold=list(builders), transfer=list(builders))
    if session:
        queue = session.prepare(goal, cases, reference, check, planned["transfer"])
        planned = dict(planned, transfer=queue, cold=study.order(planned["cold"]))
    schedule = applicability.Schedule(planned, goal)
    while not search.stop:
        repair_of = None
        name = schedule.next(allow_deferred=propose is None)
        if name is None and propose is not None:
            feedback = search.feedback()
            if session:
                feedback["study"] = dict(
                    session.brief(), trials=deepcopy(session.trials)
                )
            proposal = propose(feedback)
            if proposal is None:
                propose = None
                continue
            if isinstance(proposal, Repair):
                # Reject an invalid source before invoking an expensive builder.
                search._repair_source(proposal.source)
                repair_of = proposal.source
                proposal = (proposal.name, proposal.build)
            if (
                not isinstance(proposal, tuple)
                or len(proposal) != 2
                or not callable(proposal[1])
            ):
                raise Problem("Propose a (name, builder) pair, a Repair or None.")
            name, build = proposal
            search._allow(name)
            if name in builders or name != name.strip():
                raise Problem("Use a new method name without surrounding whitespace.")
        elif name is None:
            break
        else:
            build = builders[name]
        if session and not session.admit(name, current):
            # A generated proposal cannot be priced or route-only. Only the
            # global score ceiling can prevent it, so never request a retry.
            if name not in builders:
                break
            continue
        predict = build()
        owner = _instance(predict)
        if owner is not None and (
            owner is _instance(baseline) or owner is _instance(winner)
        ):
            raise Problem("Build an independent model for each candidate.")
        del owner
        pilot = (
            session.screen(
                name,
                current,
                keep_repairs=(
                    propose is not None
                    and not repair_of
                    and study._plan is None
                    and search._remaining() > 1
                ),
            )
            if session
            else None
        )
        measured = _measure(predict, cases, check, metrics, pilot=pilot)
        if measured is None:
            search._screen_out(name)
            trial = dict(
                name=name,
                accepted=False,
                screened=True,
                reasons=[session.trials[-1]["reason"]],
            )
        else:
            trial = search.consider(name, measured, repair_of=repair_of)
        schedule.observe(trial)
        if trial["accepted"]:
            winner, current = predict, measured
        if on_trial is not None:
            on_trial(trial)
        del predict

    verification = None

    def protect(_name):
        rows = _cases(study.regression(), ids, inputs)
        splits["regression"] = sorted(_validation_keys(rows))
        anchor = study._anchor
        original = (
            _historical_reference(anchor, rows, goal) if anchor is not None else None
        )
        before = _measure(baseline, rows, check, metrics)
        after = _measure(winner, rows, check, metrics)
        goal._check(before, baseline=True)
        goal._check(after)
        session.predictions += 2 * len(rows)
        splits["regressionAnchor"] = (
            anchor
            if anchor is not None
            else dict(
                cases=_development_key(rows),
                passed=sorted(
                    _fingerprint(("id", k)) for k, ok in before.outcomes.items() if ok
                ),
                readings={
                    k: v
                    for k, v in before.metrics.items()
                    if k not in ("total", "correct", "accuracy")
                },
            )
        )
        return session.protect(before, after, original)

    def validate(_name):
        nonlocal verification
        if validation is None or winner is None:
            raise Problem(
                "Validation requires a selected predictor and independent cases."
            )
        held_out = _cases(validation(), ids, inputs)
        splits["validation"] = sorted(_validation_keys(held_out))
        before = _measure(baseline, held_out, check, metrics)
        verified = _measure(winner, held_out, check, metrics)
        if session:
            session.predictions += 2 * len(held_out)
        verification = (before, verified, held_out)
        return before, verified

    report = search.finish(
        validate if validation is not None else None,
        protect=protect if session and study.regression is not None else None,
    )
    report["splits"] = splits
    report["progress"] = dict(
        metric=goal.metric,
        development=_stage(goal, reference, current, cases),
        validation=_stage(goal, *verification) if verification else None,
        rejections=dict(
            Counter(r for row in report["history"] for r in row["reasons"])
        ),
    )
    if session:
        session.finish(report)
    if history is not None:
        report["plan"] = order
        if schedule.fallback:
            report["fallback"] = schedule.fallback
        if session and not report["history"]:
            return report
        return transfer._remember(
            report,
            project=history.project,
            protocol=history.protocol,
            memory=history.memory,
            context=history.context,
        )
    return report
