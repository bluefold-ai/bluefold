"""Grade frozen CLI submissions on pairs differing in one intent field."""

import math
import sys
from collections import defaultdict

from yoomi import protected_search as guard

from .cli_discovery import _catalog
from .cli_guard43 import MAX_RATIO

ARMS = ("baseline", "previous", "selected")
AXES = ("action", "object", "state", "goal")
_STATIC = ("expected", "source", "group", "axis", "expectedExit")
_FIELDS = {*_STATIC, "prediction", "exitCode", "passed", "stage"}


def _text(value):
    return isinstance(value, str) and bool(value.strip())


def _validate(row, choice, menu):
    if (
        not isinstance(row, dict)
        or row.keys() != _FIELDS
        or not _text(choice)
        or choice not in menu
        or row["prediction"] != choice
        or not _text(row["expected"])
        or row["expected"] not in menu
        or not _text(row["group"])
        or not _text(row["source"])
        or row["axis"] not in AXES
        or type(row["passed"]) is not bool
        or type(row["expectedExit"]) is not int
        or row["expectedExit"] not in (0, 1, 2, 3)
    ):
        raise ValueError("Malformed CLI choice or task evidence.")
    code = row["exitCode"]
    if choice != row["expected"]:
        if code is not None or row["passed"] or row["stage"] != "routing":
            raise ValueError("A routing miss cannot execute or pass.")
    elif (
        type(code) is not int
        or not 0 <= code <= 255
        or row["stage"] != ("passed" if row["passed"] else "verification")
        or (row["passed"] and code != row["expectedExit"])
    ):
        raise ValueError("The CLI verdict requires consistent execution evidence.")


def _measure(routes, costs, evidence):
    for table in (routes, costs, evidence):
        if not isinstance(table, dict) or table.keys() != set(ARMS):
            raise ValueError("Require all three frozen submissions.")
    menu = _catalog()
    reference = routes["baseline"]
    if (
        not isinstance(reference, dict)
        or not reference
        or not all(map(_text, reference))
    ):
        raise ValueError("Require nonempty CLI task identifiers.")
    observed = {}
    for name in ARMS:
        choices, rows, cost = routes[name], evidence[name], costs[name]
        if any(
            not isinstance(x, dict) or x.keys() != reference.keys()
            for x in (choices, rows)
        ):
            raise ValueError("Every submission must cover exactly the same task IDs.")
        if (
            not isinstance(cost, dict)
            or type(cost.get("totalMs")) not in (int, float)
            or not 0 <= cost["totalMs"] < math.inf
        ):
            raise ValueError("Require a finite nonnegative routing cost.")
        answers, workflows = {}, {}
        for key, prediction in choices.items():
            row = rows[key]
            _validate(row, prediction, menu)
            if any(row[k] != evidence["baseline"][key][k] for k in _STATIC):
                raise ValueError("Task definitions changed between submissions.")
            answers[key] = prediction == row["expected"]
            workflows[key] = row["passed"]
        observed[name] = dict(
            answers=answers, workflows=workflows, cost=cost["totalMs"]
        )
    return observed


def _summarize(pairs, observed):
    keys = [k for ids in pairs.values() for k in ids]
    scores = {}
    for name, obs in observed.items():
        passed = obs["workflows"]
        failed = sorted(
            g for g, ids in pairs.items() if not all(passed[k] for k in ids)
        )
        scores[name] = dict(
            answers=sum(obs["answers"][k] for k in keys),
            workflows=sum(passed[k] for k in keys),
            complete=len(pairs) - len(failed),
            failedGroups=failed,
        )
    return dict(groups=len(pairs), workflows=len(keys), scores=scores)


def report(routes, costs, evidence):
    """Protect every prior correct decision and pass, including expected refusals."""
    observed = _measure(routes, costs, evidence)
    cases = evidence["baseline"]
    groups = {k: v["group"] for k, v in cases.items()}
    pairs = defaultdict(list)
    for key, group in groups.items():
        pairs[group].append(key)
    slices = defaultdict(dict)
    for group, ids in pairs.items():
        if (
            len(ids) != 2
            or len({cases[k]["expected"] for k in ids}) != 2
            or len({cases[k]["axis"] for k in ids}) != 1
        ):
            raise ValueError(
                "Require two distinct command goals on one axis per group."
            )
        slices[cases[ids[0]]["axis"]][group] = ids
    totals = _summarize(pairs, observed)
    scores = totals.pop("scores")
    for name in ARMS:
        scores[name]["cost"] = observed[name]["cost"]
    if scores["baseline"]["cost"] > sys.float_info.max / MAX_RATIO:
        raise ValueError("The routing time limit must be finite.")
    cap = scores["baseline"]["cost"] * MAX_RATIO
    changes = {}
    for name in ("baseline", "previous"):
        paired = guard.assess(observed[name], observed["selected"], groups=groups)
        failed = set(scores[name]["failedGroups"])
        after = set(scores["selected"]["failedGroups"])
        changes[name] = dict(
            paired["changes"],
            groups=dict(fixed=sorted(failed - after), lost=sorted(after - failed)),
            changed=sorted(
                k for k, v in routes[name].items() if routes["selected"][k] != v
            ),
        )

    if any(c[k]["lost"] for c in changes.values() for k in ("answers", "workflows")):
        decision = "regression"
        reason = "A previously correct answer or successful workflow was lost."
    elif scores["selected"]["cost"] > cap:
        decision = "over_budget"
        reason = "The candidate exceeded the baseline routing time allowance."
    elif scores["selected"]["complete"] <= scores["baseline"]["complete"]:
        decision = "no_group_gain"
        reason = "The number of fully successful pairs did not increase."
    else:
        decision = "improved"
        reason = "More pairs succeeded within budget, with no individual losses."
    return dict(
        totals=totals,
        scores=scores,
        changes=changes,
        byAxis={k: _summarize(v, observed) for k, v in sorted(slices.items())},
        costs=costs,
        maxCost=cap,
        decision=decision,
        reason=reason,
        disposition="independent_gain" if decision == "improved" else "keep_baseline",
        deployed=False,
    )
