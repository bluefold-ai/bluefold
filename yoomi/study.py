"""Research and stage trusted experiments without consulting validation data."""

from collections.abc import Callable, Mapping
from copy import deepcopy
from dataclasses import dataclass, field
from fractions import Fraction
from sys import float_info
from types import MappingProxyType

from bluefold.engine import Problem

from . import evaluation_audit, plateau, research_ideas, study_cost
from .improvement import _exact, _finite, _name

_LAYERS = {
    "agent": ["workflow", "inference"],
    "training": ["representation", "training"],
    "inference": ["inference", "systems"],
    "systems": ["systems", "inference"],
}


@dataclass(frozen=True)
class Estimate:
    """Comparable benefit if successful, estimated work and chance of success."""

    benefit: float
    cost: float
    probability: float = 1

    def __post_init__(self):
        if (
            not all(_finite(x) for x in (self.benefit, self.cost, self.probability))
            or self.cost <= 0
            or self.benefit < 0
            or not 0 <= self.probability <= 1
        ):
            raise Problem(
                "Use nonnegative benefits, positive costs and probabilities from zero to one."
            )

    @property
    def priority(self):
        return (
            Fraction(str(self.benefit))
            * Fraction(str(self.probability))
            / Fraction(str(self.cost))
        )


@dataclass(frozen=True)
class Study:
    """Optional development-only policy for experiment.run.

    arms maps method names to recorded predictions keyed by development ID.
    Only methods explicitly marked route_only are limited to these answers.
    Estimates are planning units, never a substitute for measured charges.
    """

    area: str = "agent"
    pilot_size: int = 16
    controls: tuple = ()
    regression: Callable | None = None
    arms: Mapping = field(default_factory=dict)
    route_only: tuple[str, ...] = ()
    estimates: Mapping[str, Estimate] = field(default_factory=dict)
    work_budget: float | None = None
    cost_meter: Callable | None = None
    cost_unit: str | None = None
    library: bool = False
    # auto_research supplies its own development-only discovery step. Execute
    # it inside the meter instead of performing a second, unrelated lookup.
    _plan: Callable | None = field(default=None, repr=False, compare=False)
    _anchor: Mapping | None = field(default=None, repr=False, compare=False)

    def __post_init__(self):
        if (
            not isinstance(self.area, str)
            or self.area not in _LAYERS
            or type(self.pilot_size) is not int
            or self.pilot_size < 2
        ):
            raise Problem(
                "Specify an experiment area and a pilot of at least two cases."
            )
        if (
            type(self.library) is not bool
            or self.regression is not None
            and not callable(self.regression)
        ):
            raise Problem(
                "Use an explicit library setting and a callable regression loader."
            )
        if (
            not isinstance(self.arms, Mapping)
            or not isinstance(self.route_only, (tuple, list))
            or any(not _name(x) for x in self.route_only)
            or self.route_only
            and not self.arms
        ):
            raise Problem("Supply development predictions for routing experiments.")
        if not isinstance(self.estimates, Mapping) or any(
            not _name(k) or not isinstance(v, Estimate)
            for k, v in self.estimates.items()
        ):
            raise Problem("Map each method to an Estimate.")
        if self.work_budget is not None and (
            not _finite(self.work_budget) or self.work_budget <= 0
        ):
            raise Problem("Choose a positive planning budget.")
        if sum(Fraction(str(v.cost)) for v in self.estimates.values()) > float_info.max:
            raise Problem("Use estimates whose combined cost is finite.")
        object.__setattr__(self, "estimates", MappingProxyType(dict(self.estimates)))
        object.__setattr__(self, "route_only", tuple(self.route_only))

    def order(self, names):
        """Rank fixed methods, retaining the supplied order for ties."""
        queue = list(names)
        if (self.estimates and set(queue) != self.estimates.keys()) or not set(
            self.route_only
        ) <= set(queue):
            raise Problem("Match the declared methods to the initial builders.")
        if self.work_budget is not None and (not queue or not self.estimates):
            raise Problem("Estimate every candidate before setting a work budget.")
        if self.estimates:
            queue.sort(key=lambda k: self.estimates[k].priority, reverse=True)
        return queue


def _bound(goal, base, current, correct):
    """Even with every other case correct, could the candidate still qualify?"""
    if goal.metric not in ("accuracy", "correct") or goal.direction != "maximize":
        return False
    best = (
        correct
        if goal.metric == "correct"
        else Fraction(100 * correct, base.metrics["total"])
    )
    if goal.satisfy:
        return not goal._met({goal.metric: float(best)})
    return best <= _exact(current.metrics, goal.metric) or best - _exact(
        base.metrics, goal.metric
    ) < Fraction(str(goal.min_gain))


def _pilot(cases, current, size):
    # Include both failures and counterexamples, with required rows first
    # within each group. No model or expected label chooses its own test.
    if len(cases) <= size:
        return cases
    ordered = sorted(cases, key=lambda x: (not x.required, x.id))
    failures = [x for x in ordered if not current.outcomes[x.id]]
    passes = [x for x in ordered if current.outcomes[x.id]]
    n = min(len(failures), max((size + 1) // 2, size - len(passes)))
    return failures[:n] + passes[: size - n]


class Session:
    def __init__(self, spec, check):
        if not isinstance(spec, Study):
            raise Problem("Use Study to request staged evaluation.")
        self.spec = spec
        self.meter = study_cost.Meter(
            cost_meter=spec.cost_meter, cost_unit=spec.cost_unit
        )
        self.grader = evaluation_audit.check_grader(check, spec.controls)
        if self.grader["status"] == "failed":
            raise Problem(self.grader["reason"])
        self.spent = Fraction(0)
        self.predictions = 0
        self.trials = []
        self.skipped = []
        self.verification = None

    def prepare(self, goal, cases, base, check, names):
        self.goal, self.cases, self.base = goal, cases, base
        self.predictions = len(cases)
        spec = self.spec
        self.queue = spec.order(names)
        self.ceiling = None
        if spec.arms:
            if any(
                not isinstance(arm, Mapping) or arm.keys() != base.outcomes.keys()
                for arm in spec.arms.values()
            ):
                raise Problem(
                    "Each recorded arm must cover exactly the development IDs."
                )
            self.ceiling = plateau.ceiling(
                [
                    dict(
                        id=r.id,
                        passed=base.outcomes[r.id],
                        arms={
                            k: check(deepcopy(v[r.id]), deepcopy(r.expected))
                            for k, v in spec.arms.items()
                        },
                    )
                    for r in cases
                ]
            )
        quality = (
            goal.metric in ("accuracy", "correct") and goal.direction == "maximize"
        )
        missed = len(cases) - base.metrics["correct"]
        layers = list(_LAYERS[spec.area])
        reason = f"The baseline missed {missed} of {len(cases)} development cases. Test failures alongside current passes."
        if self.ceiling:
            n = len(self.ceiling["recoverable"])
            reason = f"Choosing among recorded answers can recover at most {n} of {missed} misses."
            if quality:
                layers = (
                    ["inference", "workflow"] if n else ["workflow", "representation"]
                )
        elif not quality:
            reason = f"Measure {goal.metric} on the same workload and protect previously passing cases."
        self.research = (
            spec._plan()
            if spec._plan is not None
            else research_ideas.discover(layers, library=spec.library, limit=2)
        )
        self.question = f"Can we {goal.direction} {goal.metric} for {spec.area} within the agreed limits?"
        self.reason = reason
        self.size = min(spec.pilot_size, len(cases))
        return list(self.queue)

    def brief(self):
        metrics = self.base.metrics
        # Separate failures the intervention could address from the controls
        # it must protect. An unknown routing bound must stay unknown.
        misses = metrics["total"] - metrics["correct"]
        recoverable = len(self.ceiling["recoverable"]) if self.ceiling else None
        return dict(
            question=self.question,
            reason=self.reason,
            breakdown=dict(
                passes=metrics["correct"],
                requiredMisses=metrics["requiredFailures"],
                otherMisses=misses - metrics["requiredFailures"],
                routableMisses=recoverable,
                needNewAnswers=misses - recoverable
                if recoverable is not None
                else None,
                limitsMissed=self.goal._limits(metrics, metrics),
            ),
            hypotheses=deepcopy(self.research["proposals"]),
        )

    def admit(self, name, current):
        spec = self.spec
        price = spec.estimates.get(name)
        reason = None
        if _bound(self.goal, self.base, current, len(self.cases)):
            reason = "Even a perfect score cannot provide the required gain."
        elif name in spec.route_only and _bound(
            self.goal, self.base, current, self.ceiling["ceiling"]
        ):
            reason = "Even perfect routing cannot provide the required gain."
        if (
            price
            and spec.work_budget is not None
            and self.spent + Fraction(str(price.cost)) > Fraction(str(spec.work_budget))
        ):
            reason = "Estimated work exceeds the remaining budget."
        if reason:
            self.skipped.append(dict(name=name, reason=reason))
            return False
        if price:
            self.spent += Fraction(str(price.cost))
        return True

    def screen(self, name, current, *, keep_repairs=False):
        """Return a probe and a decision callback. Reuse every checked row."""
        sample = _pilot(self.cases, current, self.size)

        def decide(outcomes):
            failed = {k for k, ok in outcomes.items() if not ok}
            reason = None
            if any(r.required and r.id in failed for r in sample):
                reason = "A required case failed."
            elif not self.goal.max_regressions and any(
                current.outcomes[k] for k in failed
            ):
                reason = "A protected pass was lost."
            elif sum(self.base.outcomes[k] for k in failed) > self.goal.max_regressions:
                reason = "The regression allowance was exceeded."
            elif _bound(self.goal, self.base, current, len(self.cases) - len(failed)):
                reason = "Even a perfect remainder cannot meet the improvement rule."
            # A full rejection can still supply useful fixes for a repair.
            if (
                reason
                and keep_repairs
                and any(
                    not ok and outcomes.get(k, True)
                    for k, ok in self.base.outcomes.items()
                )
            ):
                reason = None
            expanded = not reason or len(sample) == len(self.cases)
            checked = len(self.cases) if expanded else len(sample)
            self.predictions += checked
            self.trials.append(
                dict(
                    name=name,
                    checked=checked,
                    total=len(self.cases),
                    expanded=expanded,
                    pilotCorrect=sum(outcomes.values()),
                    pilotPasses=sum(current.outcomes[k] for k in outcomes),
                    pilotRequired=sum(r.required for r in sample),
                    reason="Full development check." if expanded else reason,
                )
            )
            return expanded

        return sample, decide

    def protect(self, before, after, original=None):
        # Historical outcomes veto promotion but cannot select a replacement.
        # Also compare to the first historical baseline. A rejected candidate
        # can seed further research but cannot lower the acceptance standard.
        reasons = []
        lost = 0
        for reference in (before, original):
            if reference is None:
                continue
            reasons.extend(self.goal._limits(reference.metrics, after.metrics))
            lost = max(
                lost,
                sum(
                    ok and not after.outcomes[k] for k, ok in reference.outcomes.items()
                ),
            )
            if self.goal._improves(after.metrics, reference.metrics):
                reasons.append("Primary metric worsened")
        if lost > self.goal.max_regressions:
            reasons.append("Regression allowance exceeded")
        if not after.metrics["correct"]:
            reasons.append("No passing cases")
        reasons = list(dict.fromkeys(reasons))
        self.verification = dict(
            status="failed" if reasons else "passed",
            total=len(before.outcomes),
            lost=lost,
            reason=", ".join(reasons)
            if reasons
            else "Protected cases and limits held.",
        )
        return ["Regression check: " + r for r in reasons]

    def finish(self, report):
        check = report["validation"]
        improved = report["decision"] == "review" and self.goal._improves(
            check["baseline"], check["metrics"]
        )
        report["study"] = dict(
            self.brief(),
            area=self.spec.area,
            grader=self.grader,
            opportunity=self.ceiling,
            order=self.queue,
            estimates={
                name: dict(benefit=e.benefit, cost=e.cost, probability=e.probability)
                for name, e in self.spec.estimates.items()
            },
            estimatedWork=float(self.spent),
            workBudget=self.spec.work_budget,
            skipped=self.skipped,
            trials=self.trials,
            pilotSize=self.size,
            savedPredictions=sum(t["total"] - t["checked"] for t in self.trials),
            sources={k: v for k, v in self.research.items() if k != "proposals"},
            efficiency=self.meter.finish(
                improved=improved, predictions=self.predictions
            ),
        )
        if self.verification:
            report["study"]["verification"] = self.verification
