"""Budgeted selection on development cases, followed by one independent check.

Adapters own the workload, measurements and artifacts. This module has no model,
project or CLI dependencies and never installs a selected change.
"""

from collections.abc import Callable, Iterable, Mapping
from copy import deepcopy
from dataclasses import dataclass, field
from decimal import Decimal
from math import isfinite
from types import MappingProxyType

from bluefold.engine import Problem

Number = int | float
Metrics = Mapping[str, Number]
_BUILTINS = {"accuracy", "total", "correct"}


def _name(value):
    return isinstance(value, str) and bool(value.strip())


def _finite(value):
    return (
        type(value) is int
        and abs(value) < 2**53
        or type(value) is float
        and isfinite(value)
    )


def _numbers(values):
    if not isinstance(values, Mapping) or not all(
        _name(k) and _finite(v) for k, v in values.items()
    ):
        raise Problem("Use named metrics with finite numeric values.")
    return MappingProxyType(dict(values))


@dataclass(frozen=True)
class Measurement:
    """Complete per-case checks keyed by stable IDs, plus optional measurements.

    Give a case the same ID only when its input, reference and check are identical.
    Use blockers for workload-specific objections such as a changed token sequence.
    """

    outcomes: Mapping[str, bool]
    metrics: Metrics = field(default_factory=dict)
    blockers: tuple[str, ...] = ()

    def __post_init__(self):
        if (
            not isinstance(self.outcomes, Mapping)
            or not self.outcomes
            or not all(_name(k) and type(v) is bool for k, v in self.outcomes.items())
        ):
            raise Problem(
                "Supply a pass or fail for every case using distinct text IDs."
            )
        metrics = _numbers(self.metrics)
        if _BUILTINS.intersection(metrics):
            raise Problem(
                "Yoomi computes correct, total and accuracy from case outcomes."
            )
        if not isinstance(self.blockers, tuple) or not all(map(_name, self.blockers)):
            raise Problem("Provide a tuple of nonempty reasons for blocking the trial.")
        outcomes = MappingProxyType(dict(self.outcomes))
        correct = sum(outcomes.values())
        total = len(outcomes)
        object.__setattr__(self, "outcomes", outcomes)
        object.__setattr__(
            self,
            "metrics",
            MappingProxyType(
                dict(
                    metrics,
                    total=total,
                    correct=correct,
                    accuracy=100 * correct / total,
                )
            ),
        )


@dataclass(frozen=True)
class Goal:
    """A strict objective, optional stopping target and hard metric limits.

    Percentage limits always use the original baseline for the current split.
    Absolute limits apply to candidates even if the baseline already misses them.
    """

    metric: str = "accuracy"
    direction: str = "maximize"
    target: Number | None = None
    minimums: Metrics = field(default_factory=dict)
    maximums: Metrics = field(default_factory=dict)
    max_increase_pct: Metrics = field(default_factory=dict)

    def __post_init__(self):
        if (
            not _name(self.metric)
            or self.metric == "total"
            or self.direction not in ("maximize", "minimize")
        ):
            raise Problem("Choose a metric to maximize or minimize on the same cases.")
        if self.target is not None and not _finite(self.target):
            raise Problem("Supply a finite target.")
        for key in ("minimums", "maximums", "max_increase_pct"):
            object.__setattr__(self, key, _numbers(getattr(self, key)))
        if any(
            self.minimums[k] > self.maximums[k]
            for k in self.minimums.keys() & self.maximums.keys()
        ):
            raise Problem("A minimum cannot exceed the maximum for the same metric.")
        if any(v < 0 for v in self.max_increase_pct.values()):
            raise Problem("Choose a nonnegative percentage allowance.")

    def _limits(self, base, trial):
        reasons = []
        for name, minimum in self.minimums.items():
            if trial[name] < minimum:
                reasons.append(f"{name} below minimum")
        for name, maximum in self.maximums.items():
            if trial[name] > maximum:
                reasons.append(f"{name} above maximum")
        for name, percent in self.max_increase_pct.items():
            # Compare the reported decimal values. 100 * 1.15 rounds below 115.
            limit = Decimal(str(base[name])) * (1 + Decimal(str(percent)) / 100)
            if Decimal(str(trial[name])) > limit:
                reasons.append(f"{name} exceeded percentage allowance")
        return reasons

    def _reached(self, current):
        if self.target is None:
            return False
        value = current.metrics[self.metric]
        return (
            value >= self.target
            if self.direction == "maximize"
            else value <= self.target
        )

    def _check(self, measurement, *, baseline=False):
        if not isinstance(measurement, Measurement):
            raise Problem("Each evaluation must return a Measurement.")
        required = {self.metric, *self.minimums, *self.maximums, *self.max_increase_pct}
        missing = required.difference(measurement.metrics)
        if missing:
            raise Problem("Missing measurement for " + ", ".join(sorted(missing)) + ".")
        if any(measurement.metrics[k] < 0 for k in self.max_increase_pct):
            raise Problem("Use nonnegative measurements for percentage limits.")
        if baseline and measurement.blockers:
            raise Problem("Resolve the baseline blockers before comparing candidates.")


def _compare(goal, baseline, incumbent, name, trial):
    goal._check(trial)
    if baseline.outcomes.keys() != trial.outcomes.keys():
        raise Problem("Evaluate both versions on exactly the same case IDs.")
    fixed = sorted(
        k for k, ok in trial.outcomes.items() if ok and not baseline.outcomes[k]
    )
    lost = sorted(
        k for k, ok in incumbent.outcomes.items() if ok and not trial.outcomes[k]
    )
    regressed = [k for k in lost if baseline.outcomes[k]]
    reasons = list(trial.blockers)
    if lost:
        reasons.append("Lost passing cases")
    if not trial.metrics["correct"]:
        reasons.append("No passing cases")
    before, after = incumbent.metrics[goal.metric], trial.metrics[goal.metric]
    improved = after > before if goal.direction == "maximize" else after < before
    if not improved:
        reasons.append("No strict improvement")
    reasons.extend(goal._limits(baseline.metrics, trial.metrics))
    return dict(
        name=name,
        metrics=dict(trial.metrics),
        fixed=fixed,
        lost=lost,
        regressed=regressed,
        accepted=not reasons,
        reasons=reasons,
    )


Evaluator = Callable[[], Measurement]
Validator = Callable[[str], tuple[Measurement, Measurement]]


class Search:
    """Incremental development search for adaptive proposals or native job runners.

    Check stop before planning a job. Call consider with its observed results and
    retain the corresponding artifact only when accepted. Finish closes selection
    before validation starts, including when an independent check raises.
    """

    def __init__(self, baseline: Measurement, *, goal: Goal, budget: int = 8):
        if not isinstance(goal, Goal) or type(budget) is not int or budget < 1:
            raise Problem("Supply a Goal and a positive integer trial budget.")
        goal._check(baseline, baseline=True)
        self._goal = goal
        self._budget = budget
        self._baseline = self._current = baseline
        self._selected = None
        self._history = {}
        self._closed = False

    @property
    def stop(self) -> str | None:
        if self._goal._reached(self._current) and not self._goal._limits(
            self._baseline.metrics, self._current.metrics
        ):
            return "goal"
        if len(self._history) >= self._budget:
            return "budget"
        return "exhausted" if self._closed else None

    def _allow(self, name):
        if self.stop:
            raise Problem("This search has stopped.")
        if not _name(name) or name in self._history:
            raise Problem("Supply unique candidate names.")

    def consider(self, name: str, trial: Measurement) -> dict:
        """Return a development comparison, protecting every previous pass."""
        self._allow(name)
        entry = _compare(self._goal, self._baseline, self._current, name, trial)
        self._history[name] = entry
        if entry["accepted"]:
            self._current, self._selected = trial, name
        return deepcopy(entry)

    def finish(self, validate: Validator | None = None) -> dict:
        """Freeze selection. Only the winner may receive one independent check."""
        if self._closed:
            raise Problem("This search has already finished.")
        if validate is not None and not callable(validate):
            raise Problem("Supply a callable validator.")
        self._closed = True
        goal, selected, baseline = self._goal, self._selected, self._baseline
        check = None
        reasons = []
        if selected is None:
            decision = "keep_baseline"
        elif goal.target is not None and not goal._reached(self._current):
            decision = "blocked"
            reasons.append("Development target missed")
        elif validate is None:
            decision = "needs_validation"
        else:
            pair = validate(selected)
            if not isinstance(pair, (tuple, list)) or len(pair) != 2:
                raise Problem(
                    "Return both the baseline and candidate validation measurements."
                )
            before, after = pair
            goal._check(before, baseline=True)
            if before.outcomes.keys() & baseline.outcomes.keys():
                raise Problem("Keep validation case IDs separate from development.")
            check = _compare(goal, before, before, selected, after)
            check["baseline"] = dict(before.metrics)
            if goal.target is not None and not goal._reached(after):
                check["reasons"].append("Validation target missed")
                check["accepted"] = False
            reasons.extend(check["reasons"])
            decision = "blocked" if reasons else "review"
        return dict(
            goal=dict(
                metric=goal.metric,
                direction=goal.direction,
                target=goal.target,
                minimums=dict(goal.minimums),
                maximums=dict(goal.maximums),
                maxIncreasePct=dict(goal.max_increase_pct),
            ),
            budget=self._budget,
            baseline=dict(baseline.metrics),
            history=list(self._history.values()),
            selected=selected,
            stop=self.stop,
            validation=check,
            decision=decision,
            reasons=reasons,
        )


def optimize(
    baseline: Measurement,
    candidates: Mapping[str, Evaluator] | Iterable[tuple[str, Evaluator]],
    *,
    goal: Goal,
    budget: int = 8,
    validate: Validator | None = None,
) -> dict:
    """Run trusted callbacks in order and return a JSON-compatible decision record.

    Candidates see no validation data. Neither the next proposal nor its evaluator
    is requested after the goal or budget is reached.
    """
    search = Search(baseline, goal=goal, budget=budget)
    if validate is not None and not callable(validate):
        raise Problem("Supply a callable validator.")
    source = candidates.items() if isinstance(candidates, Mapping) else candidates
    if not isinstance(source, Iterable):
        raise Problem("Supply named candidate evaluators.")
    trials = iter(source)
    while not search.stop:
        try:
            item = next(trials)
        except StopIteration:
            break
        if (
            not isinstance(item, (tuple, list))
            or len(item) != 2
            or not callable(item[1])
        ):
            raise Problem("Supply each candidate as a name and a callable evaluator.")
        name, evaluate = item
        search._allow(name)
        search.consider(name, evaluate())
    return search.finish(validate)
