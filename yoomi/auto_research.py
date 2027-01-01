"""Escalate a stalled development search to evidence-backed local trials."""

import re
from collections import Counter
from collections.abc import Mapping
from copy import deepcopy
from dataclasses import replace
from operator import eq

from bluefold.engine import Problem

from . import experiment, research_ideas, study_cost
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


def _screened_since_selection(state):
    # Pilot exits use trial budget, but supply no per-case coverage evidence.
    trials = state.get("study", {}).get("trials")
    if trials is None:
        return 0
    seen, complete, screened = set(), [], 0
    for row in trials:
        name, expanded = row["name"], row["expanded"]
        if (
            not isinstance(name, str)
            or not name.strip()
            or name in seen
            or type(expanded) is not bool
        ):
            raise Problem(
                "Provide distinct study trials with their expansion decisions."
            )
        seen.add(name)
        if expanded:
            complete.append(name)
            if name == state["selected"]:
                screened = 0
        else:
            screened += 1
    if complete != [row["name"] for row in state["history"]]:
        raise Problem("Study trials do not match the complete development history.")
    return screened


def diagnose(state, *, patience=3, exhausted=False):
    """Explain a plateau without assigning a causal bottleneck from scores alone.

    Recoverable counts misses passed by at least one other development arm,
    including the original baseline. Early pilot exits count toward patience
    but never establish whether an arm could recover an individual miss.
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
        screened = _screened_since_selection(state)
    except (KeyError, TypeError, AttributeError, ValueError) as exc:
        raise Problem(
            "Provide development feedback or a complete experiment report."
        ) from exc
    overlap = len(covered & failed)
    result = dict(
        staleTrials=len(stale) + screened,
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
    if result["staleTrials"] < patience and not (
        exhausted or state.get("stop") == "exhausted"
    ):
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
        if screened:
            reason = "Pilot checks ruled out proposed changes before every case was scored. Test new features, training or a different model."
        elif failed:
            reason = "Test new features, training or a different model on the remaining errors."
        else:
            reason = "The primary objective still has room to improve. Test a different representation or training strategy."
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
    study: experiment.Study | None = None,
):
    """Run a new bounded research round against a previous development incumbent.

    Reuse its objective and constraints. The mapping gives the allowed methods
    and their execution order, e.g. cheap controls before expensive experiments.
    Only the caller's zero-argument builders can run. Use the same cases and
    protocol, and provide a *fresh* independent validation loader. A Study can
    add pilots and reusable regression checks. Keep fixed-builder options
    (route_only, estimates and work_budget) for experiment.run().
    """
    if not isinstance(builders, Mapping) or any(
        not isinstance(k, str) or not callable(v) for k, v in builders.items()
    ):
        raise Problem("Map research methods to trusted local builders.")
    if validation is not None and not callable(validation):
        raise Problem("Supply a callable validation loader.")
    if study is not None and not isinstance(study, experiment.Study):
        raise Problem("Use Study to request staged evaluation.")
    if study and (study.route_only or study.estimates or study.work_budget is not None):
        raise Problem(
            "Use experiment.run with fixed builders to estimate work or limit routing."
        )
    if not isinstance(previous, Mapping):
        raise Problem("Provide development feedback or a complete experiment report.")
    splits = previous.get("splits", {})
    if not isinstance(splits, Mapping) or (
        "splits" in previous
        and (
            not isinstance(splits.get("validation"), list)
            or not isinstance(splits.get("regression", []), list)
            or not all(
                isinstance(k, str) and re.fullmatch("[0-9a-f]{64}", k)
                for k in [
                    splits.get("development"),
                    *splits["validation"],
                    *splits.get("regression", []),
                ]
            )
        )
    ):
        raise Problem("Provide the original experiment split fingerprints.")

    def anchored_cases():
        # In a staged round the caller may pay to load a lazy dataset. Read it
        # inside experiment.run's meter, before baseline evaluation or discovery.
        cases = experiment._cases(development, set(), set())
        if (
            "development" in splits
            and experiment._development_key(cases) != splits["development"]
        ):
            raise Problem(
                "Reproduce the same development cases and grading references.",
                "changed",
            )
        yield from cases

    seen = set(splits.get("validation", ()))
    known = set(splits.get("regression", ()))
    anchor = deepcopy(splits.get("regressionAnchor"))
    if previous.get("validation") is not None and not seen:
        raise Problem(
            "The previous validation has no split information. Start a new independent study."
        )
    prior_study = previous.get("study", {})
    if (
        not isinstance(prior_study, Mapping)
        or seen & known
        or bool(known) != bool(anchor)
        or anchor is not None
        and not isinstance(anchor, Mapping)
        or (prior_study.get("verification") is not None and not known)
    ):
        raise Problem(
            "Provide distinct fingerprints for prior regression and validation checks."
        )
    if known and validation is not None and (study is None or study.regression is None):
        raise Problem(
            "Repeat the previous regression checks before opening new validation cases."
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
    try:
        spec, _, current, failed = _evidence(previous)
        goal = _goal(spec)
    except (KeyError, TypeError, AttributeError, ValueError) as exc:
        raise Problem(
            "Provide development feedback or a complete experiment report."
        ) from exc
    research, proposals = {}, {}

    def discover():
        research.update(
            plan(
                previous,
                patience=patience,
                library=library,
                public=public,
                tried=sorted(attempted),
            )
        )
        research["tried"] = sorted(attempted)
        proposals.update({p["method"]: p for p in research["proposals"]})
        if proposals and not proposals.keys() & builders.keys():
            research["warnings"].append(
                "No local builder is registered for the proposed methods."
            )
        return research

    if study is None:
        cases = list(anchored_cases())
        discover()
    else:
        cases = anchored_cases()
        study = replace(study, _plan=discover, _anchor=anchor)
    queue = ((name, builder) for name, builder in builders.items() if name in proposals)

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

    def checked(loader, excluded, split):
        rows = experiment._cases(loader(), set(), set())
        if excluded & experiment._validation_keys(rows):
            raise Problem(
                f"Use different {split} cases. A previous check used this ID or input."
            )
        return rows

    def fresh():
        return checked(validation, seen | known, "validation")

    if study is not None and study.regression is not None:
        regression = study.regression
        study = replace(
            study, regression=lambda: checked(regression, seen, "regression")
        )

    report = experiment.run(
        baseline,
        development=cases,
        validation=fresh if validation is not None else None,
        budget=budget,
        check=check,
        metrics=metrics,
        goal=goal,
        propose=propose,
        on_trial=on_trial,
        study=study,
    )
    if not report["history"]:
        verify(report["baseline"], report["progress"]["development"]["failed"])
    report["splits"]["validation"] = sorted(seen.union(report["splits"]["validation"]))
    if known:
        report["splits"]["regressionAnchor"] = anchor
        report["splits"]["regression"] = sorted(
            known.union(report["splits"].get("regression", ()))
        )
    report["research"] = research
    if study is not None:
        # This chain has one fixed objective, matching development fingerprints
        # and disjoint independent checks. Never use its cost to select a trial.
        result = report["study"]
        past = prior_study.get("cumulative", prior_study.get("efficiency"))
        if past is not None and not prior_study.get("replay"):
            try:
                result["cumulative"] = study_cost.aggregate(
                    [past, result["efficiency"]]
                )
            except (Problem, OverflowError):
                result["accountingWarning"] = (
                    "Could not combine earlier study measurements."
                )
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
