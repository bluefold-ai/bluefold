"""Feasibility of single-reviewer policies under multiple regression guards.

Each row has one correct action. Only development rows may justify switches
and earn credit. Other known rows can veto a switch, never earn a repair.
"""

import math
from collections import defaultdict
from itertools import combinations

from .post_training import _amount, _check, _members, _text, apply, compare


def _correct(expected, records):
    return {k for k, row in records.items() if row["label"] == expected[k]}


def _pairs(pairs):
    return [dict(source=s, target=t) for s, t in sorted(pairs)]


def _validate(expected, models, *, reviewers=False):
    if not isinstance(models, dict):
        raise ValueError("Provide named model records.")
    for name, rows in models.items():
        if not _text(name) or not isinstance(rows, dict):
            raise ValueError("Provide named model records.")
        _check(expected, rows)
        if reviewers and not all("margin" in r for r in rows.values()):
            raise ValueError("Every reviewer prediction needs a margin.")


def diagnose(expected, groups, references, *, budget, limit=8, baseline=None):
    """Bound the switches each starting point needs, before calling a reviewer."""
    if (
        not isinstance(expected, dict)
        or not isinstance(groups, dict)
        or not groups
        or not groups.keys() <= expected.keys()
        or not references
        or not _amount(budget)
        or type(limit) is not int
        or limit < 0
    ):
        raise ValueError("Require development groups, references and valid limits.")
    _members(groups)
    _validate(expected, references)
    if baseline is not None and (not _text(baseline) or baseline not in references):
        raise ValueError("Unknown baseline.")
    protected = set().union(*(_correct(expected, r) for r in references.values()))
    starts = {}
    for name, rows in sorted(references.items()):
        missing = protected - _correct(expected, rows)
        required = {(rows[k]["label"], expected[k]) for k in missing}
        proposed = {(rows[k]["label"], expected[k]) for k in groups}
        ms = math.fsum(rows[k]["ms"] for k in groups)
        reasons = []
        if required - proposed:
            reasons.append("unsupported_switch")
        if len(required) > limit or limit == 0:
            reasons.append("rule_limit")
        if ms > budget:
            reasons.append("over_budget")
        starts[name] = dict(
            requiredIds=sorted(missing),
            requiredRules=len(required),
            missingRules=_pairs(required - proposed),
            sources=sorted({s for s, _ in required}),
            primaryMs=ms,
            reasons=reasons,
        )
    return starts


def _extra(costs, primary, model, records, keys):
    override = costs.get((primary, model))
    if (primary, model) not in costs:
        return {k: row["ms"] for k, row in records.items()}
    if not isinstance(override, dict) or not set(keys) <= override.keys():
        raise ValueError("Include incremental costs for every development row.")
    if any(
        not _amount(v)
        or (keys and k not in records)
        or (k in records and v > records[k]["ms"])
        for k, v in override.items()
    ):
        raise ValueError("Incremental costs must lie within standalone costs.")
    return {k: override.get(k, row["ms"]) for k, row in records.items()}


def replay(policy, references, candidates, *, extra_costs=None):
    """Run a frozen policy without labels. Reviewers may supply just active rows."""
    primary, model = policy["primary"], policy["model"]
    rows = references[primary]
    calls = {}
    if policy["mode"] == "direct":
        calls = candidates[model]
    elif policy["mode"] == "selective":
        active = {r["source"] for r in policy["rules"]}
        reviewer = candidates[model]
        charges = _extra(extra_costs or {}, primary, model, reviewer, ())
        calls = {
            k: dict(r, ms=charges[k])
            for k, r in reviewer.items()
            if k in rows and rows[k]["label"] in active
        }
    out = apply(policy, rows, calls)
    return {k: dict(label=r["label"], ms=r["ms"]) for k, r in out.items()}


def _safe_switches(expected, groups, primary, reviewer, margins):
    # Within a transition the lowest safe cutoff dominates higher ones.
    # It covers a superset of repairs, with identical scheduled calls.
    risk = defaultdict(lambda: -1)
    repairs = defaultdict(dict)
    for k, row in reviewer.items():
        pair = primary[k]["label"], row["label"]
        if pair[0] == pair[1]:
            continue
        if pair[0] == expected[k]:
            risk[pair] = max(risk[pair], row["margin"])
        if pair[1] == expected[k]:
            repairs[pair][k] = row["margin"]
    switches = {}
    for pair, values in repairs.items():
        cutoff = next((m for m in margins if m > risk[pair]), None)
        if cutoff is None:
            continue
        fixed = {k for k, value in values.items() if value >= cutoff}
        if fixed.intersection(groups):
            switches[pair] = (cutoff, fixed)
    return switches


def search(
    expected,
    groups,
    references,
    candidates,
    *,
    budget,
    baseline=None,
    limit=8,
    margins=(0.0, 1.0, 2.0, 4.0),
    extra_costs=None,
    max_trials=10000,
    objective="quality",
    selective_only=(),
):
    """Find improvements under an absolute development budget in milliseconds.

    The first reference is the default baseline. Quality requires more complete
    workflows. Cost requires strictly less time and at least as many workflows.
    Both protect the union of reference successes, including historical ones.
    Optional extra_costs[(primary, reviewer)] maps development IDs to marginal
    call times when inference work is shared. Direct use pays standalone costs.
    Names in selective_only remain available as reviewers, never standalone.

    trials counts selective combinations only. Exhaustion proves the optimum
    (or infeasibility) within this rule family and cutoff grid. A truncated
    search with no winner is undetermined.
    """
    starts = diagnose(
        expected, groups, references, budget=budget, limit=limit, baseline=baseline
    )
    _validate(expected, candidates, reviewers=True)
    if (
        objective not in ("quality", "cost")
        or type(max_trials) is not int
        or max_trials < 1
        or not isinstance(margins, (tuple, list))
        or not margins
        or not all(_amount(m) for m in margins)
    ):
        raise ValueError("Specify a valid objective, margin grid and trial cap.")
    if not isinstance(selective_only, (tuple, list, set, frozenset)) or not all(
        _text(name) and name in candidates for name in selective_only
    ):
        raise ValueError("Require known reviewer names in selective_only.")
    grid = sorted(set(margins))
    costs = {} if extra_costs is None else extra_costs
    if not isinstance(costs, dict) or not all(
        isinstance(k, tuple)
        and len(k) == 2
        and k[0] in references
        and k[1] in candidates
        for k in costs
    ):
        raise ValueError("Key incremental costs by (primary, reviewer).")
    baseline = baseline or next(iter(references))
    protected = set().union(*(_correct(expected, r) for r in references.values()))
    workflows = [set(g) for g in _members(groups).values()]
    truth = {k: expected[k] for k in groups}
    dev = {k: references[baseline][k] for k in groups}
    reference = compare(truth, groups, dev, dev)
    cost_first = objective == "cost"
    best = None
    winner = None

    def assess(ok, ms, policy, calls):
        nonlocal winner, best
        complete = sum(g <= ok for g in workflows)
        correct = len(ok.intersection(groups))
        if not protected <= ok:
            return "regression"
        if ms > budget:
            return "over_budget"
        if cost_first:
            if complete < reference["complete"] or ms >= reference["ms"]:
                return "no_cost_gain"
            rank = -ms, complete, correct
        else:
            if complete <= reference["complete"]:
                return "no_workflow_gain"
            rank = complete, correct, -ms
        rank = (*rank, -len(policy["rules"]))
        if best is None or rank > best:
            winner = dict(policy=policy, devCalls=calls)
            best = rank
        return "eligible"

    direct = {}
    for name, rows in sorted(candidates.items()):
        ok = _correct(expected, rows)
        ms = math.fsum(rows[k]["ms"] for k in groups)
        policy = dict(primary=baseline, model=name, mode="direct", rules=[])
        direct[name] = dict(
            missingIds=sorted(protected - ok),
            ms=ms,
            status="selective_only"
            if name in selective_only
            else assess(ok, ms, policy, len(groups)),
        )

    trials = 0
    exhaustive = True
    for name, start in starts.items():
        primary = references[name]
        ok = _correct(expected, primary)
        policy = dict(primary=name, model=None, mode="baseline", rules=[])
        start["status"] = assess(ok, start["primaryMs"], policy, 0)
        start["reviewers"] = {}
        required = {(primary[k]["label"], expected[k]) for k in start["requiredIds"]}
        sources = set(start["sources"])
        for model, reviewer in sorted(candidates.items()):
            charges = _extra(costs, name, model, reviewer, groups)
            mandatory = {k for k in groups if primary[k]["label"] in sources}
            minimum = math.fsum(charges[k] for k in mandatory)
            floor = math.fsum(
                primary[k]["ms"] + (charges[k] if k in mandatory else 0) for k in groups
            )
            missing = sorted(
                k for k in start["requiredIds"] if reviewer[k]["label"] != expected[k]
            )
            reasons = list(start["reasons"])
            if missing:
                reasons.append("missing_coverage")
            if floor > budget and "over_budget" not in reasons:
                reasons.append("over_budget")
            if cost_first and floor >= reference["ms"]:
                reasons.append("no_cost_gain")
            route = dict(
                missingIds=missing,
                minimumExtraMs=minimum,
                minimumMs=floor,
                reasons=reasons,
                trials=0,
            )
            start["reviewers"][model] = route
            if reasons:
                continue
            switches = _safe_switches(expected, groups, primary, reviewer, grid)
            possible = ok.union(*(v[1] for v in switches.values()))
            if not protected <= possible:
                route["unsafeIds"] = sorted(protected - possible)
                reasons.append("unsafe_or_unsupported_margin")
                continue
            if (
                not cost_first
                and sum(g <= possible for g in workflows) <= reference["complete"]
            ):
                reasons.append("no_workflow_gain")
                continue
            optional = sorted(switches.keys() - required)
            for size in range(
                int(not required), min(len(optional), limit - len(required)) + 1
            ):
                for extra in combinations(optional, size):
                    if trials >= max_trials:
                        exhaustive = False
                        route["truncated"] = True
                        break
                    trials += 1
                    route["trials"] += 1
                    selected = sorted(required) + list(extra)
                    active = sources.union(s for s, _ in extra)
                    calls = {k for k in groups if primary[k]["label"] in active}
                    ms = math.fsum(
                        primary[k]["ms"] + (charges[k] if k in calls else 0)
                        for k in groups
                    )
                    if ms > budget:
                        continue
                    rules = [
                        dict(source=s, target=t, margin=switches[s, t][0])
                        for s, t in selected
                    ]
                    policy = dict(
                        primary=name, model=model, mode="selective", rules=rules
                    )
                    assess(
                        ok.union(*(switches[p][1] for p in selected)),
                        ms,
                        policy,
                        len(calls),
                    )
                if not exhaustive:
                    break

    if winner:
        out = replay(winner["policy"], references, candidates, extra_costs=costs)
        score = compare(truth, groups, {k: out[k] for k in groups}, dev)
        if not protected <= _correct(expected, out) or score["ms"] > budget:
            raise RuntimeError("Replay diverged from the selected policy.")
        winner["score"] = score
    return dict(
        status="improved" if winner else "infeasible" if exhaustive else "undetermined",
        baseline=baseline,
        reference=reference,
        budget=budget,
        objective=objective,
        starts=starts,
        direct=direct,
        winner=winner,
        exhaustive=exhaustive,
        trials=trials,
    )
