"""Escalate a stalled development search to evidence-backed local trials."""

import re
from collections import Counter
from collections.abc import Mapping
from operator import eq

from bluefold.engine import Problem

from . import experiment, research_ideas
from .improvement import Goal


def _evidence(state):
    # Accept either Search.feedback() or experiment.run(). Whitelist development
    # fields so a completed validation (including its verdict) cannot steer a search.
    goal, history = state["goal"], state["history"]
    selected = next((row for row in reversed(history) if row["accepted"]), None)
    current = selected["metrics"] if selected else state["baseline"]
    failed = (
        state["failed"]
        if "failed" in state
        else state["progress"]["development"]["failed"]
    )
    if (
        len(set(failed)) != len(failed)
        or len(failed) != current["total"] - current["correct"]
        or state["selected"] != (selected["name"] if selected else None)
    ):
        raise Problem(
            "Development outcomes and selection do not match the trial history."
        )
    return goal, history, current, set(failed)


def _goal(spec):
    return Goal(
        spec["metric"],
        spec["direction"],
        spec["target"],
        minimums=spec["minimums"],
        maximums=spec["maximums"],
        max_increase_pct=spec["maxIncreasePct"],
        min_gain=spec.get("minGain", 0),
        max_regressions=spec.get("maxRegressions", 0),
        satisfy=spec.get("satisfy", False),
    )


def diagnose(state, *, patience=3, exhausted=False):
    """Explain a plateau without assigning a causal bottleneck from scores alone.

    Recoverable counts misses passed by at least one other development arm,
    including the original baseline. It is an upper bound for routing, not a gain.
    """
    if type(patience) is not int or patience < 1 or type(exhausted) is not bool:
        raise Problem("Choose a positive number of consecutive rejected trials.")
    try:
        spec, history, current, failed = _evidence(state)
        goal = _goal(spec)
        stale = []
        covered = set()
        for row in history:
            covered.update(row["fixed"])
            if row["accepted"]:
                stale.clear()
                covered.update(row["regressed"])
            else:
                stale.append(row)
        missed = goal._limits(state["baseline"], current)
        met = (
            current["correct"]
            and (state["selected"] is not None or not goal.min_gain)
            and goal._met(current)
            and not missed
        )
        blocks = Counter(reason for row in stale for reason in row["reasons"])
    except (KeyError, TypeError, AttributeError, ValueError) as exc:
        raise Problem(
            "Provide development feedback or a complete experiment report."
        ) from exc
    overlap = len(covered & failed)
    result = dict(
        staleTrials=len(stale),
        patience=patience,
        unresolved=len(failed),
        recoverable=overlap,
        uncovered=len(failed) - overlap,
        layers=[],
        limitsMissed=missed,
        rejections=dict(blocks),
    )
    if met or (
        not missed
        and not failed
        and goal.direction == "maximize"
        and goal.metric in ("accuracy", "correct")
    ):
        return dict(
            result,
            status="stop",
            reason="Development meets the goal or passes every case within limits.",
        )
    if len(stale) < patience and not (exhausted or state.get("stop") == "exhausted"):
        return dict(
            result,
            status="continue",
            reason="Try the remaining local adjustments before widening the search.",
        )

    # Only infer a resource constraint from the objective or a *binding* limit.
    # Merely reporting a time reading is not evidence of a hardware bottleneck.
    limits = [*blocks, *missed]
    metrics = set(goal.minimums) | set(goal.maximums) | set(goal.max_increase_pct)
    binding = {key for key in metrics if any(r.startswith(key + " ") for r in limits)}
    performance = any(
        key.endswith("Ms")
        or re.search(r"(?:^|[\d_ -])ms$", key, re.I)
        or any(
            word in key.casefold()
            for word in (
                "latency",
                "time",
                "memory",
                "bytes",
                "cost",
                "calls",
                "tokens",
                "throughput",
                "power",
                "energy",
            )
        )
        for key in binding | {goal.metric}
    )
    if performance:
        layers = ["inference", "systems", "workflow", "model"]
        reason = "A resource objective or limit is binding. Measure the slow or expensive stages before changing hardware."
    elif overlap and overlap >= len(failed) / 2:
        layers = ["inference", "workflow", "representation", "training", "model"]
        reason = "Other trials passed at least half the remaining misses. Test routing or reranking while protecting previous passes."
    else:
        layers = ["representation", "training", "model", "workflow", "inference"]
        reason = (
            "Most remaining errors persisted across trials. Test new features, training or a different model."
            if failed
            else "The primary objective still has room to improve. Test a different representation or training strategy."
        )
    return dict(result, status="research", reason=reason, layers=layers)


def plan(
    state,
    *,
    enabled=True,
    patience=3,
    exhausted=False,
    library=False,
    public=False,
    tried=(),
):
    """Retrieve ideas only after a plateau. Never submit project data to a search service."""
    if any(type(v) is not bool for v in (enabled, library, public)):
        raise Problem("Choose explicit research and source settings.")
    diagnosis = diagnose(state, patience=patience, exhausted=exhausted)
    result = dict(
        enabled=enabled,
        diagnosis=diagnosis,
        proposals=[],
        warnings=[],
        queries=[],
        librarySearch=[],
        publicSearch=[],
    )
    if enabled and diagnosis["status"] == "research":
        result.update(
            research_ideas.discover(
                diagnosis["layers"], tried=tried, library=library, public=public
            )
        )
    return result


def run(
    baseline,
    builders,
    *,
    previous,
    development,
    validation=None,
    budget=4,
    check=eq,
    metrics=None,
    patience=3,
    library=False,
    public=False,
    tried=(),
    on_trial=None,
):
    """Run a new bounded research round against a previous development incumbent.

    Reuse its objective and constraints. The mapping gives the allowed methods
    and their execution order, e.g. cheap controls before expensive experiments.
    Only the caller's zero-argument builders can run. Use the same cases and
    protocol, and provide a *fresh* independent validation loader.
    """
    if not isinstance(builders, Mapping) or any(
        not isinstance(k, str) or not callable(v) for k, v in builders.items()
    ):
        raise Problem("Map research methods to trusted local builders.")
    if validation is not None and not callable(validation):
        raise Problem("Supply a callable validation loader.")
    if not isinstance(previous, Mapping):
        raise Problem("Provide development feedback or a complete experiment report.")
    cases = experiment._cases(development, set(), set())
    splits = previous.get("splits", {})
    if not isinstance(splits, Mapping) or (
        "splits" in previous
        and (
            not isinstance(splits.get("validation"), list)
            or not all(
                isinstance(k, str) and re.fullmatch("[0-9a-f]{64}", k)
                for k in [splits.get("development"), *splits["validation"]]
            )
        )
    ):
        raise Problem("Provide the original experiment split fingerprints.")
    if (
        "development" in splits
        and experiment._development_key(cases) != splits["development"]
    ):
        raise Problem(
            "Reproduce the same development cases and grading references.", "changed"
        )
    seen = set(splits.get("validation", ()))
    if previous.get("validation") is not None and not seen:
        raise Problem(
            "The previous validation has no split information. Start a new independent study."
        )
    earlier = previous.get("research", {})
    if (
        not isinstance(earlier, Mapping)
        or not isinstance(earlier.get("tried", []), list)
        or not all(isinstance(method, str) for method in earlier.get("tried", []))
        or not isinstance(earlier.get("proposals", []), list)
        or not all(
            isinstance(p, Mapping) and isinstance(p.get("method"), str)
            for p in earlier.get("proposals", [])
        )
    ):
        raise Problem("Provide the original research report.")
    if not isinstance(tried, (list, tuple, set, frozenset)) or not all(
        isinstance(t, str) for t in tried
    ):
        raise Problem("Provide previously tried method IDs.")
    attempted = set(tried) | set(earlier.get("tried", []))
    attempted.update(p["method"] for p in earlier.get("proposals", []) if "trial" in p)
    research = plan(
        previous,
        patience=patience,
        library=library,
        public=public,
        tried=sorted(attempted),
    )
    research["tried"] = sorted(attempted)
    spec, _, current, failed = _evidence(previous)
    proposals = {p["method"]: p for p in research["proposals"]}
    queue = iter(
        (name, builder) for name, builder in builders.items() if name in proposals
    )
    if proposals and not proposals.keys() & builders.keys():
        research["warnings"].append(
            "No local builder is registered for the proposed methods."
        )

    def verify(before, misses):
        if (
            before["total"] != current["total"]
            or set(misses) != failed
            or before["requiredFailures"] != current.get("requiredFailures", 0)
        ):
            raise Problem(
                "Reproduce the previous development outcome before researching changes.",
                "changed",
            )

    def propose(feedback):
        if not feedback["history"]:
            verify(feedback["baseline"], feedback["failed"])
        item = next(queue, None)
        if item:
            name, build = item
            proposals[name]["trial"] = name
            return name, build
        return None

    def fresh():
        rows = experiment._cases(validation(), set(), set())
        if seen & experiment._validation_keys(rows):
            raise Problem(
                "Use fresh validation cases. A previous check used this ID or input."
            )
        return rows

    report = experiment.run(
        baseline,
        development=cases,
        validation=fresh if validation is not None else None,
        budget=budget,
        check=check,
        metrics=metrics,
        goal=_goal(spec),
        propose=propose,
        on_trial=on_trial,
    )
    if not report["history"]:
        verify(report["baseline"], report["progress"]["development"]["failed"])
    report["splits"]["validation"] = sorted(seen.union(report["splits"]["validation"]))
    report["research"] = research
    return report


def plan_experiments(
    diagnosis, *, generate=None, budget=12, public=False, library=False
):
    """Turn a development plateau into bounded numerical experiment designs.

    Pass only the result of plateau.diagnose, not a validation report. The
    optional local generator returns JSON. No model-supplied code is executed.
    Hardware bottlenecks and recoverable routing errors get plans only.
    """
    from . import research_synthesis

    if (
        not isinstance(diagnosis, Mapping)
        or diagnosis.get("action") not in ("stop", "continue", "escalate")
        or generate is not None
        and not callable(generate)
        or type(budget) is not int
        or not 1 <= budget <= 32
    ):
        raise Problem(
            "Use a development plateau diagnosis, a callable planner and 1–32 experiments."
        )
    evidence = research_synthesis.discover(diagnosis, public=public, library=library)
    designs = research_synthesis.design(
        diagnosis, evidence, generate=generate, budget=budget
    )
    return dict(evidence=evidence, designs=designs)
