"""Budgeted selection on development cases, followed by one independent check.

Adapters own the workload, measurements and artifacts. This module has no model,
project or CLI dependencies and never installs a selected change.
"""

from collections.abc import Callable, Iterable, Mapping
from copy import deepcopy
from dataclasses import dataclass, field
from fractions import Fraction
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


def _exact(metrics, name):
    # Recover the original fraction before applying any relative limit.
    if name == "accuracy":
        return Fraction(100 * metrics["correct"], metrics["total"])
    return Fraction(str(metrics[name]))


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
    """A metric to improve or a target to satisfy under hard limits.

    Percentage limits, minimum gain and any explicit regression allowance use
    the original baseline for each split. By default protect every current pass.
    """

    metric: str = "accuracy"
    direction: str = "maximize"
    target: Number | None = None
    minimums: Metrics = field(default_factory=dict)
    maximums: Metrics = field(default_factory=dict)
    max_increase_pct: Metrics = field(default_factory=dict)
    min_gain: Number = 0
    max_regressions: int = 0
    satisfy: bool = False

    def __post_init__(self):
        if (
            not _name(self.metric)
            or self.metric == "total"
            or self.direction not in ("maximize", "minimize")
        ):
            raise Problem("Choose a metric to maximize or minimize on the same cases.")
        if self.target is not None and not _finite(self.target):
            raise Problem("Supply a finite target.")
        if not _finite(self.min_gain) or self.min_gain < 0:
            raise Problem("Supply a nonnegative minimum gain in the metric's units.")
        if self.metric == "accuracy" and self.min_gain > 100:
            raise Problem("Accuracy can improve by at most 100 percentage points.")
        if type(self.max_regressions) is not int or self.max_regressions < 0:
            raise Problem("Choose a nonnegative whole number of allowed regressions.")
        if type(self.satisfy) is not bool or (
            self.satisfy and (self.target is None or self.min_gain)
        ):
            raise Problem("To satisfy a goal, set a target and omit minimum gain.")
        for key in ("minimums", "maximums", "max_increase_pct"):
            object.__setattr__(self, key, _numbers(getattr(self, key)))
        if any(
            self.minimums[k] > self.maximums[k]
            for k in self.minimums.keys() & self.maximums.keys()
        ):
            raise Problem("A minimum cannot exceed the maximum for the same metric.")
        if any(v < 0 for v in self.max_increase_pct.values()):
            raise Problem("Choose a nonnegative percentage allowance.")
        if self.target is not None:
            upper = self.maximums.get(self.metric)
            lower = self.minimums.get(self.metric)
            if (
                self.direction == "maximize"
                and upper is not None
                and self.target > upper
                or self.direction == "minimize"
                and lower is not None
                and self.target < lower
            ):
                raise Problem("The target conflicts with a hard limit.")
        for bound in (self.minimums, self.maximums, {self.metric: self.target}):
            accuracy = bound.get("accuracy")
            if accuracy is not None and not 0 <= accuracy <= 100:
                raise Problem("Use an accuracy percentage from 0 to 100.")

    def _spec(self):
        # Preserve reports produced before these optional policies were added.
        spec = dict(
            metric=self.metric,
            direction=self.direction,
            target=self.target,
            minimums=dict(self.minimums),
            maximums=dict(self.maximums),
            maxIncreasePct=dict(self.max_increase_pct),
        )
        if self.min_gain:
            spec["minGain"] = self.min_gain
        if self.max_regressions:
            spec["maxRegressions"] = self.max_regressions
        if self.satisfy:
            spec["satisfy"] = True
        return spec

    def _limits(self, base, trial):
        reasons = []
        for name, minimum in self.minimums.items():
            if trial[name] < minimum:
                reasons.append(f"{name} below minimum")
        for name, maximum in self.maximums.items():
            if trial[name] > maximum:
                reasons.append(f"{name} above maximum")
        for name, percent in self.max_increase_pct.items():
            # Exact decimal inputs, independent of the caller's decimal context.
            limit = _exact(base, name) * (100 + Fraction(str(percent)))
            if 100 * _exact(trial, name) > limit:
                reasons.append(f"{name} exceeded percentage allowance")
        return reasons

    def _met(self, metrics):
        if self.target is None:
            return False
        value = metrics[self.metric]
        return (
            value >= self.target
            if self.direction == "maximize"
            else value <= self.target
        )

    def _improves(self, before, after):
        a, b = before[self.metric], after[self.metric]
        return b > a if self.direction == "maximize" else b < a

    def _enough_gain(self, base, trial):
        gain = _exact(trial, self.metric) - _exact(base, self.metric)
        return abs(gain) >= Fraction(str(self.min_gain))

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


def _repair(source, fixed, regressed):
    # Both trials used the same baseline and case set. Their deltas suffice.
    gains, losses = set(source["fixed"]), set(source["regressed"])
    return dict(
        source=source["name"],
        recovered=sorted(losses.difference(regressed)),
        unresolved=sorted(losses.intersection(regressed)),
        retained=sorted(gains.intersection(fixed)),
        dropped=sorted(gains.difference(fixed)),
        introduced=sorted(set(regressed) - losses),
    )


def _compare(goal, baseline, incumbent, name, trial, *, repair_source=None):
    goal._check(trial)
    if baseline.outcomes.keys() != trial.outcomes.keys():
        raise Problem("Evaluate both versions on exactly the same case IDs.")
    fixed = sorted(
        k for k, ok in trial.outcomes.items() if ok and not baseline.outcomes[k]
    )
    lost = sorted(
        k for k, ok in incumbent.outcomes.items() if ok and not trial.outcomes[k]
    )
    regressed = sorted(
        k for k, ok in baseline.outcomes.items() if ok and not trial.outcomes[k]
    )
    repair = _repair(repair_source, fixed, regressed) if repair_source else None

    def objections(reference, missing):
        reasons = list(trial.blockers)
        if repair:
            if repair["dropped"]:
                reasons.append("Repair lost previous fixes")
            if repair["unresolved"]:
                reasons.append("Repair left regressions unresolved")
            if repair["introduced"]:
                reasons.append("Repair introduced new regressions")
        if not goal.max_regressions and missing:
            reasons.append("Lost passing cases")
        elif len(regressed) > goal.max_regressions:
            reasons.append("Too many baseline regressions")
        if not trial.metrics["correct"]:
            reasons.append("No passing cases")
        if goal.satisfy:
            if not goal._met(trial.metrics):
                reasons.append("Target missed")
        elif not goal._improves(reference.metrics, trial.metrics):
            reasons.append("No strict improvement")
        elif goal.min_gain and not goal._enough_gain(baseline.metrics, trial.metrics):
            reasons.append("Below minimum gain")
        reasons.extend(goal._limits(baseline.metrics, trial.metrics))
        return reasons

    reasons = objections(incumbent, lost)
    result = dict(
        name=name,
        metrics=dict(trial.metrics),
        fixed=fixed,
        lost=lost,
        regressed=regressed,
        accepted=not reasons,
        reasons=reasons,
    )
    if repair:
        result["repair"] = repair
    # A trial can lose to an earlier fix yet be useful in isolation. Reuse the
    # exact same checks against the original reference for transfer evidence.
    if reasons and incumbent is not baseline and not objections(baseline, regressed):
        result["eligible"] = True
    return result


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
        self._screened = set()
        self._closed = False

    @property
    def stop(self) -> str | None:
        if (
            self._current.metrics["correct"]
            and (self._selected is not None or not self._goal.min_gain)
            and self._goal._met(self._current.metrics)
            and not self._goal._limits(self._baseline.metrics, self._current.metrics)
        ):
            return "goal"
        if self._remaining() == 0:
            return "budget"
        return "exhausted" if self._closed else None

    def _remaining(self):
        return self._budget - len(self._history) - len(self._screened)

    def _screen_out(self, name):
        """Charge a partial trial without fabricating a complete Measurement."""
        self._allow(name)
        self._screened.add(name)

    def feedback(self) -> dict:
        """Snapshot development evidence for a planner without opening validation."""
        return dict(
            goal=self._goal._spec(),
            remaining=self._remaining(),
            baseline=dict(self._baseline.metrics),
            current=dict(self._current.metrics),
            selected=self._selected,
            failed=sorted(k for k, ok in self._current.outcomes.items() if not ok),
            history=deepcopy(list(self._history.values())),
        )

    def _allow(self, name):
        if self.stop:
            raise Problem("This search has stopped.")
        if not _name(name) or name in self._history or name in self._screened:
            raise Problem("Supply unique candidate names.")

    def _repair_source(self, name):
        source = self._history.get(name) if _name(name) else None
        if (
            not source
            or source["accepted"]
            or "repair" in source
            or not source["fixed"]
            or not source["regressed"]
        ):
            raise Problem(
                "Choose an earlier rejected trial with fixes and regressions as the repair source. "
                "A repair cannot itself be a source."
            )
        return source

    def consider(
        self, name: str, trial: Measurement, *, repair_of: str | None = None
    ) -> dict:
        """Score a development trial. A repair must preserve every source fix
        and every baseline pass in addition to satisfying the ordinary policy.
        """
        self._allow(name)
        source = self._repair_source(repair_of) if repair_of is not None else None
        entry = _compare(
            self._goal, self._baseline, self._current, name, trial, repair_source=source
        )
        self._history[name] = entry
        if entry["accepted"]:
            self._current, self._selected = trial, name
        return deepcopy(entry)

    def finish(self, validate: Validator | None = None, *, protect=None) -> dict:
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
        elif goal.target is not None and not goal._met(self._current.metrics):
            decision = "blocked"
            reasons.append("Development target missed")
        elif protect is not None and (veto := protect(selected)):
            decision = "blocked"
            reasons.extend(veto)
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
            if (
                goal.target is not None
                and not goal.satisfy
                and not goal._met(after.metrics)
            ):
                check["reasons"].append("Validation target missed")
                check["accepted"] = False
            reasons.extend(check["reasons"])
            decision = "blocked" if reasons else "review"
        return dict(
            goal=goal._spec(),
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
            or not isinstance(item[0], str)
            or not callable(item[1])
        ):
            raise Problem("Supply each candidate as a name and a callable evaluator.")
        name, evaluate = item
        search._allow(name)
        search.consider(name, evaluate())
    return search.finish(validate)
