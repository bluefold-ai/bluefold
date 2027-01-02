"""Bounded optimization of discrete actions with development-only research probes."""

import math
from collections.abc import Callable
from dataclasses import dataclass

from . import feasibility, post_training, research_ideas


@dataclass(frozen=True)
class Proposal:
    """One trusted local experiment.

    A fixed probe already gives the exact development predictions. Such a
    candidate can be vetoed before paying to collect the historical rows.

    probe is a cheap observation on the development IDs, such as a different
    model or prompt, or the starting point for training. build() supplies the
    full measurements, including historical guards. Units are reserved before
    running and can represent GPU minutes, tokens or a fixed number of trials.
    """

    layer: str
    probe: dict
    build: Callable[[], dict]
    units: int = 1
    selective_only: bool = False
    fixed: bool = False


def _dev(rows, groups):
    return {k: rows[k] for k in groups}


def _plan(
    expected,
    groups,
    references,
    starts,
    proposals,
    baseline,
    objective,
    budget,
    settings,
):
    truth = _dev(expected, groups)
    initial = _dev(references[baseline], groups)
    protected = {
        k for k in groups if any(r[k]["label"] == truth[k] for r in references.values())
    }
    viable = [name for name, info in starts.items() if not info["reasons"]]
    before = post_training.compare(truth, groups, initial, initial)
    plans = []
    for name, p in proposals.items():
        if (
            not isinstance(name, str)
            or not name.strip()
            or name in references
            or not isinstance(p, Proposal)
            or not callable(p.build)
            or type(p.units) is not int
            or p.units <= 0
            or type(p.selective_only) is not bool
            or type(p.fixed) is not bool
        ):
            raise ValueError("Supply unique named proposals with positive trial costs.")
        score = post_training.compare(truth, groups, p.probe, initial)
        ok = {k for k in groups if p.probe[k]["label"] == truth[k]}
        # An optimistic bound for a selective reviewer, not a forecast. A
        # pilot can identify a useful training direction even if unsafe alone.
        recover = len(ok - protected)
        cover = max(
            (sum(k in ok for k in starts[n]["requiredIds"]) for n in viable), default=0
        )
        loss = len(protected - ok)
        delta = score["complete"] - before["complete"]
        saving = before["ms"] - score["ms"]
        gain = saving if objective == "cost" else recover + cover + max(0, delta)
        reason = "no_viable_start" if p.selective_only and not viable else None
        if objective == "quality" and before["correct"] == len(groups):
            reason = "ceiling"
        diagnostic = None
        if p.fixed and not reason:
            pilot = feasibility.search(
                truth,
                groups,
                {n: _dev(r, groups) for n, r in references.items()},
                {name: p.probe},
                baseline=baseline,
                objective=objective,
                budget=budget,
                selective_only=[name] if p.selective_only else [],
                **settings,
            )
            diagnostic = dict(
                direct=pilot["direct"][name]["status"],
                selective={
                    n: info["reviewers"][name]["reasons"]
                    for n, info in pilot["starts"].items()
                },
            )
            # A baseline winner says nothing about whether the candidate
            # could clear additional history guards. Only prune proven failures.
            if pilot["status"] == "infeasible":
                reason = "failed_probe"
        plans.append(
            dict(
                name=name,
                diagnostic=diagnostic,
                layer=p.layer,
                units=p.units,
                probe=score,
                exclusive=recover,
                covered=cover,
                protectedLosses=loss,
                overBudget=score["ms"] > budget,
                priority=gain / p.units,
                skipped=reason,
            )
        )
    plans.sort(
        key=lambda r: (
            -r["priority"],
            r["protectedLosses"],
            r["probe"]["ms"],
            r["name"],
        )
    )
    return plans


def run(
    expected,
    groups,
    references,
    proposals,
    *,
    budget,
    units,
    baseline=None,
    objective="quality",
    limit=8,
    margins=(0.0, 1.0, 2.0, 4.0),
    max_trials=10000,
    cached=None,
    library=False,
    public=False,
    methods=None,
):
    """Choose research, invoke bounded builders and search once across all arms.

    methods maps research idea IDs to trusted local Proposal instances.
    Discovery may enable these adapters but can never supply executable code.
    No acceptance inputs are taken here. IDs outside groups are veto-only.
    Existing measurements cost zero new build units but pay full inference
    costs. Probes are caller-supplied development observations. Builders must
    enforce their own resource limits and must never interpret research text
    as code. Returns a serializable plan and the complete search report.
    """
    if type(units) is not int or units < 0:
        raise ValueError("Use a nonnegative research budget.")
    starts = feasibility.diagnose(
        expected, groups, references, budget=budget, limit=limit, baseline=baseline
    )
    if objective not in ("quality", "cost"):
        raise ValueError("Unknown objective.")
    baseline = baseline or next(iter(references))
    candidates = dict(cached or {})
    # Validate the contract before any candidate builder can consume budget.
    settings = dict(limit=limit, margins=margins, max_trials=max_trials)
    feasibility.search(
        expected,
        groups,
        references,
        {},
        budget=budget,
        baseline=baseline,
        objective=objective,
        **settings,
    )
    feasibility._validate(expected, candidates, reviewers=True)
    methods = dict(methods or {})
    if methods.keys() & (references.keys() | proposals.keys() | candidates.keys()):
        raise ValueError("Duplicate research method.")
    if not all(isinstance(p, Proposal) for p in methods.values()):
        raise ValueError("Supply trusted local research adapters.")
    if candidates.keys() & (references.keys() | proposals.keys()):
        raise ValueError("Duplicate candidate name.")
    plan = _plan(
        expected,
        groups,
        references,
        starts,
        proposals,
        baseline,
        objective,
        budget,
        settings,
    )
    layers = list(
        dict.fromkeys(row["layer"] for row in plan if row["skipped"] != "ceiling")
    )
    if methods and (layers or not proposals):
        layers.extend(p.layer for p in methods.values() if p.layer not in layers)
    research = research_ideas.discover(layers, library=library, public=public)
    enabled = {
        r["method"]: methods[r["method"]]
        for r in research["proposals"]
        if r["method"] in methods and methods[r["method"]].layer == r["layer"]
    }
    research["available"] = sorted(enabled)
    if enabled:
        proposals = {**proposals, **enabled}
        plan = _plan(
            expected,
            groups,
            references,
            starts,
            proposals,
            baseline,
            objective,
            budget,
            settings,
        )
    remaining = units
    for row in plan:
        if row["skipped"]:
            continue
        if row["units"] > remaining:
            row["skipped"] = "budget"
            continue
        remaining -= row["units"]
        p = proposals[row["name"]]
        records = p.build()
        feasibility._validate(expected, {row["name"]: records}, reviewers=True)
        if p.fixed and _dev(records, groups) != p.probe:
            raise ValueError("A fixed development observation changed.")
        candidates[row["name"]] = records
    result = feasibility.search(
        expected,
        groups,
        references,
        candidates,
        budget=budget,
        baseline=baseline,
        objective=objective,
        **settings,
        selective_only={
            n for n, p in proposals.items() if p.selective_only and n in candidates
        },
    )
    return dict(
        plan=plan,
        research=research,
        reserved=units - remaining,
        units=units,
        search=result,
        deployed=False,
    )


def assess(
    groups, outcomes, costs, *, baseline, selected, ratio=1.1, objective="quality"
):
    """Independently evaluate complete groups, actual outcomes and full costs.

    All other arms are references. A higher total never erases a regression.
    """
    if (
        not groups
        or outcomes.keys() != costs.keys()
        or baseline == selected
        or {baseline, selected} - outcomes.keys()
        or objective not in ("quality", "cost")
        or type(ratio) not in (int, float)
        or not 0 < ratio < math.inf
    ):
        raise ValueError("Invalid independent evaluation contract.")
    members = post_training._members(groups)
    scores = {}
    for name, rows in outcomes.items():
        if (
            rows.keys() != groups.keys()
            or not all(type(v) is bool for v in rows.values())
            or not post_training._amount(costs[name])
        ):
            raise ValueError("Missing outcomes or invalid cost.")
        scores[name] = dict(
            correct=sum(rows.values()),
            complete=sum(all(rows[k] for k in keys) for keys in members.values()),
            cost=costs[name],
        )
    lost = {
        n: sorted(k for k in groups if r[k] and not outcomes[selected][k])
        for n, r in outcomes.items()
        if n != selected
    }
    fixed = sorted(
        k for k in groups if outcomes[selected][k] and not outcomes[baseline][k]
    )
    gain = scores[selected]["complete"] - scores[baseline]["complete"]
    if any(lost.values()):
        decision = "regression"
    elif costs[selected] > ratio * costs[baseline]:
        decision = "over_budget"
    elif objective == "quality" and gain <= 0:
        decision = "no_workflow_gain"
    elif objective == "cost" and costs[selected] >= costs[baseline]:
        decision = "no_cost_gain"
    else:
        decision = "improved"
    return dict(
        decision=decision,
        scores=scores,
        fixed=fixed,
        lost=lost,
        groupGain=gain,
        groups=len(members),
        cases=len(groups),
        objective=objective,
        deployed=False,
    )
