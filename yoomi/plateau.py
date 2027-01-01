"""Detect when choosing among recorded answers can no longer improve quality.

Call diagnose on development outcomes only. Pass a benchmark fingerprint that
covers the IDs, inputs, references and grading protocol for each round. Historical
and independent checks can be audited separately with ceiling after selection.
"""

from collections.abc import Mapping

from bluefold.engine import Problem

from .improvement import _finite, _name, _numbers


def _rows(rows):
    if (
        not isinstance(rows, (list, tuple))
        or not rows
        or not all(isinstance(row, Mapping) for row in rows)
    ):
        raise Problem("Provide a nonempty sequence of records.")


def _ids(values):
    if (
        not isinstance(values, (list, tuple))
        or not all(map(_name, values))
        or len(set(values)) != len(values)
    ):
        raise Problem("Use distinct nonempty text IDs.")
    return set(values)


def _overlap(failed, errors):
    return {
        name: dict(
            failed=len(missed),
            shared=len(missed & failed),
            fixes=len(failed - missed),
            losses=len(missed - failed),
            sharedByArm={key: len(other & missed) for key, other in errors.items()},
        )
        for name, missed in errors.items()
    }


def ceiling(cases):
    """Upper bound with perfect per-case routing, ignoring costs and constraints.

    Each row contains id, passed and arms, a common mapping of method to top-one
    pass. Optional expected and candidates describe the union of available labels.
    A label appearing in a list does not count as a correct answer.
    """
    _rows(cases)
    ids = _ids([case.get("id") for case in cases])
    failed, errors = set(), {}
    evidence = dict(absent=[], ranking=[], unknown=[], untrained=[])
    for case in cases:
        key, arms = case["id"], case.get("arms")
        if (
            type(case.get("passed")) is not bool
            or not isinstance(arms, Mapping)
            or not arms
            or not all(_name(k) and type(v) is bool for k, v in arms.items())
            or errors
            and arms.keys() != errors.keys()
        ):
            raise Problem(
                "Record boolean outcomes for the current route and the same named arms on every case."
            )
        if "expected" in case or "candidates" in case:
            choices = case.get("candidates")
            if (
                not _name(case.get("expected"))
                or not isinstance(choices, (list, tuple))
                or not all(map(_name, choices))
            ):
                raise Problem(
                    "Supply an expected label and the combined list of candidate labels."
                )
        if "trainingCount" in case and (
            type(case["trainingCount"]) is not int or case["trainingCount"] < 0
        ):
            raise Problem("Supply a nonnegative training count.")
        if not errors:
            errors = {name: set() for name in arms}
        for name, passed in arms.items():
            if not passed:
                errors[name].add(key)
        if not case["passed"]:
            failed.add(key)
            if not any(arms.values()):
                if case.get("trainingCount") == 0:
                    evidence["untrained"].append(key)
                if "candidates" not in case:
                    evidence["unknown"].append(key)
                elif case["expected"] in case["candidates"]:
                    evidence["ranking"].append(key)
                else:
                    evidence["absent"].append(key)

    uncovered = failed.intersection(*errors.values())
    recoverable = failed - uncovered
    # Suggested experiments, not causal attribution. Never infer a system
    # constraint from a quality miss or from a nonbinding timing measurement.
    layers = []
    if recoverable and len(recoverable) >= len(uncovered):
        layers.extend(["inference", "workflow"])
    if evidence["untrained"]:
        layers.append("training")
    if evidence["absent"]:
        layers.extend(["representation", "workflow"])
    if uncovered:
        layers.extend(["model", "training", "representation"])
    if recoverable:
        layers.append("inference")
    return dict(
        correct=len(ids) - len(failed),
        total=len(ids),
        ceiling=len(ids) - len(uncovered),
        recoverable=sorted(recoverable),
        uncovered=sorted(uncovered),
        overlap=_overlap(failed, errors),
        evidence={name: sorted(values) for name, values in evidence.items()},
        layers=list(dict.fromkeys(layers)),
    )


def _history(rounds, cases):
    _rows(rounds)
    _ids([r.get("name") for r in rounds])
    fingerprint = rounds[0].get("fingerprint")
    ids = {case["id"] for case in cases}
    persistent = ids
    best = -1
    stale = 0
    for row in rounds:
        failed = _ids(row.get("failed"))
        if (
            not _name(fingerprint)
            or row.get("fingerprint") != fingerprint
            or type(row.get("total")) is not int
            or row["total"] != len(ids)
            or type(row.get("correct")) is not int
            or row["correct"] != len(ids) - len(failed)
            or not failed <= ids
            or "ids" in row
            and _ids(row["ids"]) != ids
        ):
            raise Problem(
                "Compare the same benchmark and grading protocol with matching case IDs and scores."
            )
        persistent = persistent & failed
        if row["correct"] > best:
            best, stale = row["correct"], 0
        else:
            stale += 1
    if failed != {case["id"] for case in cases if not case["passed"]}:
        raise Problem("Reproduce the last round's exact failures.")
    return sorted(persistent), stale, best


def diagnose(
    rounds, cases, *, patience=3, min_gain=1, remaining_trials=1, trial_cost=None
):
    """Decide whether to try another router, change methods or stop.

    min_gain counts additional passes. staleRounds counts rounds since the
    all-time best first appeared. Optional metrics and maximums on the latest
    development round record resource constraints. trial_cost is per trial in
    the caller's units. A historical pace scenario is not a forecast.
    """
    if (
        type(patience) is not int
        or patience < 1
        or type(min_gain) is not int
        or min_gain < 1
        or type(remaining_trials) is not int
        or remaining_trials < 0
        or not _finite(remaining_trials)
        or trial_cost is not None
        and (
            not _finite(trial_cost)
            or trial_cost < 0
            or not _finite(trial_cost * remaining_trials)
        )
    ):
        raise Problem(
            "Use positive integer patience and minimum gain, a nonnegative trial budget and finite nonnegative cost."
        )
    stats = ceiling(cases)
    persistent, stale, best = _history(rounds, cases)
    current = rounds[-1]
    limits = _numbers(current.get("maximums", {}))
    metrics = _numbers(current.get("metrics", {}))
    if not limits.keys() <= metrics.keys():
        raise Problem("Report a measurement for every resource limit.")
    missed = sorted(k for k in limits if metrics[k] > limits[k])
    available = len(stats["recoverable"])
    if missed:
        stats["layers"] = list(
            dict.fromkeys(["inference", "systems", *stats["layers"]])
        )
    if not remaining_trials:
        action, reason = "stop", "No trial budget remains."
    elif missed:
        action, reason = (
            "escalate",
            "Measure the stages contributing to the exceeded resource limits.",
        )
    elif stats["correct"] == stats["total"]:
        action, reason = (
            "stop",
            "All development cases pass within the recorded limits.",
        )
    elif available < min_gain:
        action, reason = (
            "escalate",
            "Even perfect selection among recorded answers cannot meet the minimum gain.",
        )
    elif stale >= patience:
        action, reason = (
            "escalate",
            "Development has stalled despite recoverable errors. Test a different way to select answers.",
        )
    else:
        action, reason = (
            "continue",
            "Recorded alternatives cover enough misses to test another selection rule.",
        )

    pace = (
        (best - rounds[0]["correct"]) / (len(rounds) - 1) if len(rounds) > 1 else None
    )
    return dict(
        **stats,
        persistent=persistent,
        staleRounds=stale,
        patience=patience,
        minGain=min_gain,
        limitsMissed=missed,
        action=action,
        reason=reason,
        budget=dict(
            remainingTrials=remaining_trials,
            trialCost=trial_cost,
            estimatedCost=trial_cost * remaining_trials
            if trial_cost is not None
            else None,
            maxAdditionalPasses=available if remaining_trials else 0,
            atHistoricalPace=min(available, pace * remaining_trials)
            if pace is not None
            else None,
            uncertainty="The bound assumes perfect selection among recorded answers. Past gains may not repeat. New methods may exceed this bound.",
        ),
    )
