"""Use other projects' development outcomes to order local trials.

Only method priorities cross the project boundary. The target supplies every
evaluator, baseline, constraint and independent check.
"""

import re
from collections.abc import Iterable, Mapping
from contextlib import nullcontext
from datetime import date
from fractions import Fraction
from pathlib import Path

from bluefold.engine import Problem
from bluefold.engine.files import digest, locked, read_json, write_json

from . import applicability
from .improvement import Goal, Search

_LEGACY = "yoomi-transfer-v1"
_SCHEMA = "yoomi-transfer-v2"
_HASH = re.compile("[0-9a-f]{64}")
_STATES = ("selected", "accepted", "rejected", "neutral")


def _id(kind, name):
    if not isinstance(name, str) or not name.strip() or name != name.strip():
        raise Problem(f"Provide a stable {kind} name without surrounding whitespace.")
    return digest([_SCHEMA, kind, name])


def _normalize(value):
    # JSON may encode the same numeric limit as 5 or 5.0.
    if isinstance(value, dict):
        return {k: _normalize(v) for k, v in value.items()}
    return int(value) if isinstance(value, float) and value.is_integer() else value


def _profile(protocol, goal):
    if not isinstance(goal, Goal):
        raise Problem("Supply a Goal for the target project.")
    return digest([_id("protocol", protocol), _normalize(goal._spec())])


def _report_goal(spec):
    try:
        return Goal(
            metric=spec["metric"],
            direction=spec["direction"],
            target=spec["target"],
            minimums=spec["minimums"],
            maximums=spec["maximums"],
            max_increase_pct=spec["maxIncreasePct"],
            max_regressions=spec.get("maxRegressions", 0),
            min_gain=spec.get("minGain", 0),
            satisfy=spec.get("satisfy", False),
        )
    except (KeyError, TypeError) as exc:
        raise Problem("Expected a complete search goal.") from exc


def _vote(goal, trial):
    # Only eligibility against the original baseline transfers. A later trial
    # can lose to the incumbent and still qualify in isolation.
    accepted = trial["accepted"]
    eligible = trial.get("eligible", accepted)
    if type(eligible) is not bool or (accepted and not eligible):
        raise Problem("Inconsistent development eligibility.")
    if not eligible:
        return "rejected"
    regressed = trial.get("regressed")
    if not isinstance(regressed, list) or len(regressed) > goal.max_regressions:
        raise Problem("Expected baseline regressions within the declared allowance.")
    if accepted and (
        trial.get("reasons") or (not goal.max_regressions and trial.get("lost"))
    ):
        raise Problem("An accepted development trial has conflicting evidence.")
    try:
        if goal.target is not None and not goal._met(trial["metrics"]):
            return "neutral"
    except (KeyError, TypeError) as exc:
        raise Problem("Expected a development measurement for the target.") from exc
    return "accepted"


def summarize(report, *, project, protocol, context=None, recorded_on=None):
    """Extract one JSON-safe source record without consulting validation."""
    if not isinstance(report, dict) or not isinstance(report.get("history"), list):
        raise Problem("Supply a completed development search.")
    goal = _report_goal(report.get("goal"))
    profile = _profile(protocol, goal)
    votes = {}
    selected = None
    for trial in report["history"]:
        if not isinstance(trial, dict) or type(trial.get("accepted")) is not bool:
            raise Problem("Expected a development decision for every trial.")
        name = trial.get("name")
        key = _id("method", name)
        if key in votes:
            raise Problem("Expected distinct development methods.")
        votes[key] = _vote(goal, trial)
        if trial["accepted"]:
            selected = name
    if "selected" not in report or selected != report["selected"]:
        raise Problem("Source selection disagrees with development history.")
    if selected is not None:
        key = _id("method", selected)
        if votes[key] == "accepted":
            votes[key] = "selected"
    row = dict(
        schema=_SCHEMA, project=_id("project", project), profile=profile, votes=votes
    )
    if context is not None:
        if recorded_on is None:
            recorded_on = applicability.today()
        if type(recorded_on) is not date:
            raise Problem("Supply the UTC date of the development experiment.")
        row.update(
            schema=applicability.SCHEMA,
            context=applicability.attributes(context),
            recordedOn=recorded_on.isoformat(),
        )
    elif recorded_on is not None:
        raise Problem("Supply context to record a dated experiment.")
    return row


def _check(source):
    fields = {"schema", "profile", "project", "votes"}
    contextual = (
        isinstance(source, dict) and source.get("schema") == applicability.SCHEMA
    )
    if contextual:
        fields.update(("context", "recordedOn"))
    if (
        not isinstance(source, dict)
        or set(source) != fields
        or source["schema"] not in (_SCHEMA, _LEGACY, applicability.SCHEMA)
        or (contextual and not applicability.valid_record(source, _HASH))
        or not isinstance(source["votes"], dict)
        or any(
            not isinstance(s, str) or not _HASH.fullmatch(s)
            for s in (source["profile"], source["project"], *source["votes"])
        )
        or any(v not in _STATES for v in source["votes"].values())
    ):
        raise Problem(
            "Invalid transfer summary. Use summarize() on a trusted search report."
        )
    votes = list(source["votes"].values())
    winners = votes.count("selected")
    # An eligible trial may meet the target while the incumbent falls short.
    if winners > 1 or ("accepted" in votes and not winners and "neutral" not in votes):
        raise Problem("Inconsistent development winner in transfer summary.")


def _memory(path, new=None):
    """Merge after the run under a short lock. A project gets one vote per profile."""
    path = Path(path)
    lock = path.with_name(path.name + ".lock")
    if path.is_symlink() or lock.is_symlink():
        raise Problem("Use a local file for transfer memory.")
    # Readers see complete snapshots via write_json's atomic replacement.
    # Previewing a missing file should create neither a directory nor a lock.
    with locked(lock) if new is not None else nullcontext():
        try:
            data = read_json(path, {"schema": _SCHEMA, "records": []})
        except ValueError as exc:
            raise Problem("Cannot read transfer memory.") from exc
        if (
            not isinstance(data, dict)
            or set(data) != {"schema", "records"}
            or data["schema"] not in (_SCHEMA, _LEGACY, applicability.SCHEMA)
            or not isinstance(data["records"], list)
        ):
            raise Problem("Expected a Yoomi transfer memory file.")
        records = data["records"]
        for row in records:
            _check(row)
        if new is not None and new["votes"]:
            records[:] = [
                r
                for r in records
                if r["project"] != new["project"] or r["profile"] != new["profile"]
            ]
            records.append(new)
            del records[:-512]
            schema = (
                applicability.SCHEMA
                if any(r["schema"] == applicability.SCHEMA for r in records)
                else _SCHEMA
            )
            write_json(path, dict(schema=schema, records=records))
        return records


def plan(
    methods,
    *,
    goal,
    project,
    protocol,
    sources=(),
    memory=None,
    min_projects=None,
    context=None,
    min_similarity=applicability.MIN_SIMILARITY,
    min_agreement=applicability.MIN_AGREEMENT,
    max_age_days=applicability.MAX_AGE_DAYS,
):
    """Preview priorities without running evaluators or writing history.

    Supply comparable categorical context on both source and target to use
    dated evidence from similar projects. Omitting it keeps the v2 protocol.
    """
    if min_projects is None:
        min_projects = 2 if context is not None else 1
    if type(min_projects) is not int or min_projects < 1:
        raise Problem("Choose a positive integer minimum number of projects.")
    profile, target = _profile(protocol, goal), _id("project", project)
    if not isinstance(methods, Iterable) or isinstance(
        methods, (str, bytes, set, frozenset)
    ):
        raise Problem("Give the local methods in their default order.")
    names = list(methods)
    keys = {_id("method", name): name for name in names}
    if len(keys) != len(names):
        raise Problem("Choose distinct local candidates.")
    sources = list(sources)
    for source in sources:
        _check(source)
    if memory is not None:
        sources.extend(_memory(memory))
    if context is not None:
        return applicability.assess(
            keys,
            sources,
            profile=profile,
            target=target,
            context=context,
            min_projects=min_projects,
            min_similarity=min_similarity,
            min_agreement=min_agreement,
            max_age_days=max_age_days,
        )
    if (min_similarity, min_agreement, max_age_days) != (
        applicability.MIN_SIMILARITY,
        applicability.MIN_AGREEMENT,
        applicability.MAX_AGE_DAYS,
    ):
        raise Problem(
            "Supply project context to filter experience by similarity, agreement or age."
        )
    matched = {}
    for source in sources:
        # Never bypass v3 applicability checks by reading its votes as v2.
        if source["schema"] != _SCHEMA:
            continue
        origin = source["project"]
        if origin == target or source["profile"] != profile:
            continue
        votes = source["votes"]
        if votes != matched.setdefault(origin, votes):
            raise Problem("Use a single summary per source project and protocol.")
    evidence = {}
    for key, name in keys.items():
        states = [votes[key] for votes in matched.values() if key in votes]
        rejected = states.count("rejected")
        neutral = states.count("neutral")
        evidence[name] = dict(
            projects=len(states) - neutral,
            accepted=len(states) - neutral - rejected,
            selected=states.count("selected"),
            rejected=rejected,
        )
        if neutral:
            evidence[name]["neutral"] = neutral

    def priority(name):
        e = evidence[name]
        # A neutral prior shrinks sparse evidence toward the untried position.
        net = e["accepted"] - e["rejected"]
        if not net or e["projects"] < min_projects:
            return 0, 0
        return Fraction(net, e["projects"] + 2), Fraction(
            e["selected"], e["projects"] + 2
        )

    order = dict(
        cold=names,
        transfer=sorted(names, key=priority, reverse=True),
        evidence=evidence,
    )
    if min_projects != 1:
        order["minProjects"] = min_projects
    return order


def optimize(
    baseline,
    candidates,
    *,
    goal,
    project,
    protocol,
    sources=(),
    memory=None,
    min_projects=None,
    context=None,
    min_similarity=applicability.MIN_SIMILARITY,
    min_agreement=applicability.MIN_AGREEMENT,
    max_age_days=applicability.MAX_AGE_DAYS,
    budget=8,
    validate=None,
):
    """Reorder local evaluators and apply normal selection and verification.

    Omitting memory disables all file access here. Pass a dedicated file to
    recall other projects and save a compact development summary on completion.
    """
    if not isinstance(candidates, Mapping) or not candidates:
        raise Problem("Provide a local mapping of method names to evaluators.")
    if validate is not None and not callable(validate):
        raise Problem("Supply a callable validator.")
    if isinstance(context, Mapping):
        context = dict(context)
    candidates = dict(candidates)
    order = plan(
        candidates,
        goal=goal,
        project=project,
        protocol=protocol,
        sources=sources,
        memory=memory,
        min_projects=min_projects,
        context=context,
        min_similarity=min_similarity,
        min_agreement=min_agreement,
        max_age_days=max_age_days,
    )
    search = Search(baseline, goal=goal, budget=budget)
    schedule = applicability.Schedule(order, goal)
    while not search.stop:
        name = schedule.next()
        if name is None:
            break
        evaluate = candidates[name]
        if not callable(evaluate):
            raise Problem("Supply each candidate as a name and a callable evaluator.")
        schedule.observe(search.consider(name, evaluate()))
    result = search.finish(validate)
    if schedule.fallback:
        result["fallback"] = schedule.fallback
    return _remember(
        dict(result, plan=order),
        project=project,
        protocol=protocol,
        memory=memory,
        context=context,
    )


def _remember(result, *, project, protocol, memory, context=None):
    """Save the completed development summary without risking a repeated check."""
    if memory is not None:
        # Never lose a completed independent check to a storage error.
        try:
            _memory(
                memory,
                summarize(result, project=project, protocol=protocol, context=context),
            )
        except (OSError, Problem):
            result["memoryWarning"] = (
                "Could not save transfer memory. Keep this report without repeating validation."
            )
    return result


def compare_one(
    evaluate,
    methods,
    *,
    goal,
    project,
    protocol,
    sources=(),
    memory=None,
    min_projects=None,
    context=None,
    min_similarity=applicability.MIN_SIMILARITY,
    min_agreement=applicability.MIN_AGREEMENT,
    max_age_days=applicability.MAX_AGE_DAYS,
):
    """Paired experiment with one challenger per arm and a shared reference.

    evaluate(split, names) returns a baseline Measurement and named Measurements
    on the same cases. Freeze both choices before opening either validation arm.
    These are prebooked measurements for both arms, including if the baseline
    meets a target. Use optimize() to stop before launching an unnecessary job.
    """
    order = plan(
        methods,
        goal=goal,
        project=project,
        protocol=protocol,
        sources=sources,
        memory=memory,
        min_projects=min_projects,
        context=context,
        min_similarity=min_similarity,
        min_agreement=min_agreement,
        max_age_days=max_age_days,
    )
    if not order["cold"]:
        raise Problem("Provide at least one method for the paired experiment.")
    chosen = {arm: order[arm][0] for arm in ("cold", "transfer")}

    def batch(split, names):
        wanted = tuple(dict.fromkeys(names))
        base, trials = evaluate(split, wanted)
        if not isinstance(trials, Mapping) or trials.keys() != set(wanted):
            raise Problem("Evaluate exactly the requested target candidates.")
        return base, dict(trials)

    base, trials = batch("development", chosen.values())
    searches = {}
    eligible = []
    for arm, name in chosen.items():
        search = searches[arm] = Search(base, goal=goal, budget=1)
        if search.stop:
            # Shared, interleaved benchmarks already paid for these measurements.
            order.setdefault("measuredWithoutSelection", {})[arm] = name
        elif search.consider(name, trials[name])["accepted"]:
            if goal.target is None or search.stop == "goal":
                eligible.append(name)

    if not eligible:
        return dict(plan=order, **{arm: s.finish() for arm, s in searches.items()})
    reference, checks = batch("validation", eligible)
    return dict(
        plan=order,
        **{
            arm: s.finish(lambda name: (reference, checks[name]))
            for arm, s in searches.items()
        },
    )
