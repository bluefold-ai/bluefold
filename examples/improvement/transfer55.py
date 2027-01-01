"""Replay two public workloads through the same optimizer on CPU.

The public splits have already been studied. Neither comparison is a new
acceptance test. Pass/fail is only available after execution, so the optimizer
can choose whole policies only. No request is routed using its own outcome.
"""

import json
import math
from statistics import mean

from yoomi import optimization

from . import refund_env, serving


def _record(passed, cost):
    # The optimizer's ms slot carries tool attempts for the refund workload.
    return dict(label="pass" if passed else "fail", ms=cost, margin=0)


def _cost(rows):
    return math.fsum(row["ms"] for row in rows.values())


def _choose(arms, baseline, checks, *, budget, objective):
    groups = {k: k for k in arms[baseline]}
    cached = {
        name: rows
        for name, rows in arms.items()
        if name != baseline and not checks[name]["blocked"]
    }
    result = optimization.run(
        dict.fromkeys(groups, "pass"),
        groups,
        {baseline: arms[baseline]},
        {},
        cached=cached,
        units=0,
        limit=0,
        budget=budget,
        objective=objective,
    )["search"]
    winner = result["winner"]
    scores = {}
    for name, rows in arms.items():
        scores[name] = dict(
            correct=sum(r["label"] == "pass" for r in rows.values()),
            cost=_cost(rows),
            **checks[name],
        )
        if name in cached:
            scores[name]["status"] = result["direct"][name]["status"]
    return dict(
        selected=winner["policy"]["model"] if winner else None,
        cases=len(groups),
        scores=scores,
        objective=objective,
        budget=budget,
        status=result["status"],
        selectiveTrials=result["trials"],
    )


def _assess(arms, baseline, selected, checks, *, budget, objective):
    costs = {name: _cost(rows) for name, rows in arms.items()}
    report = optimization.assess(
        {k: k for k in arms[baseline]},
        {
            name: {k: r["label"] == "pass" for k, r in rows.items()}
            for name, rows in arms.items()
        },
        costs,
        baseline=baseline,
        selected=selected,
        ratio=budget / costs[baseline],
        objective=objective,
    )
    for name, guard in checks.items():
        report["scores"][name].update(guard)
    if checks[selected]["blocked"]:
        report["decision"] = "blocked"
    return report


def _orders(split, policies):
    arms, checks = {}, {}
    for name, policy in policies.items():
        cases = refund_env.evaluate(policy, split)
        arms[name] = {r["id"]: _record(r["passed"], r["cost"]) for r in cases}
        critical = sum(r["critical"] for r in cases)
        checks[name] = dict(critical=critical, blocked=critical > 0)
    return arms, checks


def _refund():
    guarded = dict(refund_env.BASELINE, eligibility="policy", reconcile="if_stale")
    read_back = dict(guarded, retry="read_back")
    resilient = dict(read_back, lookup="thrice")
    policies = {
        "baseline": refund_env.BASELINE,
        "guarded": guarded,
        "same-key": dict(guarded, retry="same_key"),
        "read-back": read_back,
        "resilient": resilient,
        "verified": dict(resilient, reply="verify"),
    }
    arms, checks = _orders("development", policies)
    development = _choose(
        arms,
        "baseline",
        checks,
        budget=refund_env.MAX_CALLS * len(arms["baseline"]),
        objective="quality",
    )
    selected = development["selected"]
    holdout = None
    if selected:
        arms, checks = _orders(
            "holdout", {name: policies[name] for name in ("baseline", selected)}
        )
        holdout = _assess(
            arms,
            "baseline",
            selected,
            checks,
            budget=refund_env.MAX_CALLS * len(arms["baseline"]),
            objective="quality",
        )
    return dict(
        costUnit="tool calls",
        maxCallsPerOrder=refund_env.MAX_CALLS,
        selected=selected,
        policies=policies,
        development=development,
        holdout=holdout,
    )


def _batch(data, split, caches):
    # Reuse the original frozen item, arm, timing and token checks. A batch is
    # 24 products, each represented by its mean over repeated timing samples.
    measure = serving.evaluator(data, None, serving._item)
    fresh, cached = measure(split, caches)
    arms, checks = {}, {}
    for name, measurement in {"fresh": fresh, **cached}.items():
        metrics = measurement.metrics
        build = metrics["cacheBuildMs"]
        p95 = metrics["p95TtftMs"]
        rows = data[split]
        arms[name] = {
            row["prompt"]: _record(
                measurement.outcomes[row["prompt"]]
                and row[name]["tokens"] == row["fresh"]["tokens"],
                mean(row[name]["ms"]) + (build if i == 0 else 0),
            )
            for i, row in enumerate(rows)
        }
        checks[name] = dict(
            buildMs=build,
            p95WarmMs=p95,
            sameTokens=metrics["sameTokens"],
            blocked=(
                not all(measurement.outcomes.values())
                or metrics["sameTokens"] != len(rows)
                or p95 > fresh.metrics["p95TtftMs"]
            ),
        )
    return arms, checks


def _serving():
    source = serving.HERE / "results.json"
    data = json.loads(source.read_text(encoding="utf-8"))
    arms, checks = _batch(data, "development", serving.CANDIDATES)
    development = _choose(
        arms, "fresh", checks, budget=_cost(arms["fresh"]), objective="cost"
    )
    selected = development["selected"]
    validation = None
    if selected:
        # Only the original winner has validation timings in this archive.
        arms, checks = _batch(data, "validation", (selected,))
        validation = _assess(
            arms,
            "fresh",
            selected,
            checks,
            budget=_cost(arms["fresh"]),
            objective="cost",
        )
    serving.replay(source)  # Check the archived plan and report after selection.
    return dict(
        source="examples/improvement/serving/results.json",
        chip=data["chip"],
        model=data["model"],
        costUnit="ms",
        accounting="Sum of mean first-token times plus one cache build per standalone batch.",
        selected=selected,
        development=development,
        validation=validation,
    )


def run():
    """Replay existing scenarios and measurements without training or deployment."""
    return dict(
        evidence="historical_replay",
        deployed=False,
        refund=_refund(),
        serving=_serving(),
    )


if __name__ == "__main__":
    print(json.dumps(run(), indent=2, allow_nan=False))
