"""Search local routing decisions while preserving individual answers and workflows.

The host owns the goal, output vocabulary, models and executable task checks.
A candidate can only change who resolves one observed pair of model decisions.
"""

import math
from dataclasses import asdict, dataclass
from types import MappingProxyType

from bluefold.engine import Problem


def _name(value):
    return isinstance(value, str) and bool(value.strip())


def _amount(value):
    return type(value) in (int, float) and 0 <= value < math.inf


@dataclass(frozen=True)
class Contract:
    goal: str
    output_format: str
    labels: tuple[str, ...]

    def __post_init__(self):
        if not (
            _name(self.goal)
            and _name(self.output_format)
            and isinstance(self.labels, tuple)
            and len(self.labels) >= 2
            and all(map(_name, self.labels))
            and len(set(self.labels)) == len(self.labels)
        ):
            raise Problem("Freeze a goal, output format and distinct text labels.")


@dataclass(frozen=True, order=True)
class Rule:
    primary: str
    specialist: str
    action: str

    def __post_init__(self):
        if (
            not _name(self.primary)
            or not _name(self.specialist)
            or self.primary == self.specialist
            or self.action not in ("specialist", "reviewer")
        ):
            raise Problem("A rule must handle a disagreement with a supported action.")


@dataclass(frozen=True)
class Policy:
    contract: Contract
    rules: tuple[Rule, ...] = ()

    def __post_init__(self):
        if not isinstance(self.contract, Contract) or not isinstance(self.rules, tuple):
            raise Problem("Use a fixed contract and an immutable sequence of rules.")
        lookup = {}
        for r in self.rules:
            if (
                not isinstance(r, Rule)
                or r.primary not in self.contract.labels
                or r.specialist not in self.contract.labels
                or (r.primary, r.specialist) in lookup
            ):
                raise Problem("Use exactly one allowed action for each listed pair.")
            lookup[r.primary, r.specialist] = r.action
        object.__setattr__(self, "_lookup", MappingProxyType(lookup))
        object.__setattr__(self, "_targets", frozenset(r.primary for r in self.rules))

    def export(self):
        return [asdict(r) for r in self.rules]

    @classmethod
    def load(cls, contract, data):
        if not isinstance(data, list) or any(
            not isinstance(r, dict) or r.keys() != {"primary", "specialist", "action"}
            for r in data
        ):
            raise Problem("Only routing rules are editable.")
        return cls(contract, tuple(Rule(**r) for r in data))

    def decide(self, primary, specialist, reviewer):
        """Return (label, deepest stage). Call the two suppliers only on demand."""

        def checked(value):
            if not _name(value) or value not in self.contract.labels:
                raise Problem("Prediction violates the fixed output vocabulary.")
            return value

        if checked(primary) not in self._targets:
            return primary, "primary"
        other = checked(specialist())
        action = self._lookup.get((primary, other))
        if action == "reviewer":
            return checked(reviewer()), "reviewer"
        return other if action == "specialist" else primary, "specialist"


def _snapshot(result):
    if not isinstance(result, dict) or not _amount(result.get("cost")):
        raise Problem("Measure a finite nonnegative compute cost.")
    fields = {}
    for key in ("answers", "workflows"):
        raw = result.get(key)
        if (
            not isinstance(raw, dict)
            or not raw
            or not all(_name(k) and type(v) is bool for k, v in raw.items())
        ):
            raise Problem("Report an explicit boolean for every answer and workflow.")
        fields[key] = dict(raw)
    return dict(fields, cost=result["cost"])


def _changes(before, after):
    changes = {}
    for key in ("answers", "workflows"):
        a, b = before[key], after[key]
        if a.keys() != b.keys():
            raise Problem("A candidate cannot change the set of cases or workflows.")
        changes[key] = dict(
            fixed=sorted(k for k in a if not a[k] and b[k]),
            lost=sorted(k for k in a if a[k] and not b[k]),
        )
    return changes


def _summary(row, groups):
    passed = row["workflows"]
    complete = {groups[k] for k in passed} - {
        groups[k] for k in passed if not passed[k]
    }
    return dict(
        answers=sum(row["answers"].values()),
        workflows=sum(passed.values()),
        complete=len(complete),
        cost=row["cost"],
    )


def _rank(summary):
    return summary["complete"], summary["workflows"], -summary["cost"]


def _groups(row, groups):
    keys = row["workflows"].keys()
    if groups is None:
        return {k: k for k in keys}
    if (
        not isinstance(groups, dict)
        or groups.keys() != keys
        or not all(map(_name, groups.values()))
    ):
        raise Problem("Group every workflow, keeping alternate wordings together.")
    return dict(groups)


def _reason(changes, cost, cap):
    if any(v["lost"] for v in changes.values()):
        return "regression"
    if cap is not None and cost > cap:
        return "over_budget"
    return None


def search(contract, proposals, evaluate, *, max_rules, groups=None, max_cost=None):
    """Greedily add one change per round. Earlier accepted fixes stay protected.

    The evaluator returns {answers: {id: bool}, workflows: {id: bool}, cost: number}.
    Supply absolute compute cost in the same unit for every policy. Every accepted
    step must strictly improve completed groups, workflow passes or (on ties) cost.
    """
    if (
        type(max_rules) is not int
        or max_rules < 1
        or (max_cost is not None and not _amount(max_cost))
    ):
        raise Problem("Set a positive rule limit and a valid optional compute limit.")
    policy = Policy(contract)
    options = tuple(proposals)
    for r in options:
        Policy(contract, (r,))
    options = sorted(set(options))
    base = current = _snapshot(evaluate(policy))
    groups = _groups(current, groups)
    if max_cost is not None and base["cost"] > max_cost:
        raise Problem("The fallback must fit the compute budget.")
    first = best = _summary(current, groups)
    journal = []
    for step in range(max_rules):
        winner = None
        for rule in options:
            if (rule.primary, rule.specialist) in policy._lookup:
                continue
            child = Policy(contract, (*policy.rules, rule))
            observed = _snapshot(evaluate(child))
            changes = _changes(current, observed)
            stats = _summary(observed, groups)
            decision = _reason(changes, observed["cost"], max_cost)
            entry = dict(
                round=step + 1,
                rule=asdict(rule),
                score=stats,
                changes=changes,
                status=decision or "not_selected",
            )
            journal.append(entry)
            if not decision and _rank(stats) > _rank(best):
                best = stats
                winner = child, observed, entry
        if winner is None:
            break
        policy, current, accepted = winner
        accepted["status"] = "accepted"
    return dict(
        baseline=first,
        selected=best,
        rules=policy.export(),
        changes=_changes(base, current),
        trials=journal,
        maxCost=max_cost,
    )


def assess(baseline, selected, *, max_cost=None, groups=None):
    """One paired check, outside search. Equal quality at higher cost cannot win."""
    if max_cost is not None and not _amount(max_cost):
        raise Problem("Use a valid optional compute limit.")
    a, b = _snapshot(baseline), _snapshot(selected)
    groups = _groups(a, groups)
    diff = _changes(a, b)
    before, after = _summary(a, groups), _summary(b, groups)
    reason = _reason(diff, b["cost"], max_cost)
    return dict(
        baseline=before,
        selected=after,
        changes=diff,
        decision=reason or ("improved" if _rank(after) > _rank(before) else "no_gain"),
    )
