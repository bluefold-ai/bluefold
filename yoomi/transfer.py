"""Use other projects' development outcomes to order local trials.

Only method priorities cross the project boundary. The target supplies every
evaluator, baseline, constraint and independent check.
"""

import re
from collections.abc import Iterable, Mapping
from fractions import Fraction
from pathlib import Path

from bluefold.engine import Problem
from bluefold.engine.files import digest, locked, read_json, write_json

from .improvement import Goal, Search
from .improvement import optimize as _optimize

_SCHEMA = "yoomi-transfer-v1"
_HASH = re.compile("[0-9a-f]{64}")
_STATES = ("selected", "accepted", "rejected")


def _id(kind, name):
    if not isinstance(name, str) or not name.strip() or name != name.strip():
        raise Problem(f"Provide a stable {kind} name without surrounding whitespace.")
    return digest([_SCHEMA, kind, name])


def _number(value):
    # JSON may encode the same numeric limit as 5 or 5.0.
    return int(value) if isinstance(value, float) and value.is_integer() else value


def _profile(protocol, goal):
    if not isinstance(goal, Goal):
        raise Problem("Supply a Goal for the target project.")
    return digest(
        [
            _id("protocol", protocol),
            goal.metric,
            goal.direction,
            _number(goal.target),
            *(
                {k: _number(v) for k, v in bounds.items()}
                for bounds in (goal.minimums, goal.maximums, goal.max_increase_pct)
            ),
        ]
    )


def _report_goal(spec):
    try:
        return Goal(
            metric=spec["metric"],
            direction=spec["direction"],
            target=spec["target"],
            minimums=spec["minimums"],
            maximums=spec["maximums"],
            max_increase_pct=spec["maxIncreasePct"],
        )
    except (KeyError, TypeError) as exc:
        raise Problem("Expected a complete search goal.") from exc


def summarize(report, *, project, protocol):
    """Extract one JSON-safe source record without consulting validation."""
    if not isinstance(report, dict) or not isinstance(report.get("history"), list):
        raise Problem("Supply a completed development search.")
    profile = _profile(protocol, _report_goal(report.get("goal")))
    votes = {}
    selected = None
    for trial in report["history"]:
        if not isinstance(trial, dict) or type(trial.get("accepted")) is not bool:
            raise Problem("Expected a development decision for every trial.")
        name = trial.get("name")
        key = _id("method", name)
        if key in votes:
            raise Problem("Expected distinct development methods.")
        if trial["accepted"]:
            if trial.get("lost") or trial.get("regressed") or trial.get("reasons"):
                raise Problem("An accepted development trial has conflicting evidence.")
            selected = name
        votes[key] = "accepted" if trial["accepted"] else "rejected"
    if "selected" not in report or selected != report["selected"]:
        raise Problem("Source selection disagrees with development history.")
    if selected is not None:
        votes[_id("method", selected)] = "selected"
    return dict(
        schema=_SCHEMA, project=_id("project", project), profile=profile, votes=votes
    )


def _check(source):
    if (
        not isinstance(source, dict)
        or set(source) != {"schema", "profile", "project", "votes"}
        or source["schema"] != _SCHEMA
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
    if winners > 1 or ("accepted" in votes and not winners):
        raise Problem("Inconsistent development winner in transfer summary.")


def _memory(path, new=None):
    """Merge after the run under a short lock. A project gets one vote per profile."""
    path = Path(path)
    lock = path.with_name(path.name + ".lock")
    if path.is_symlink() or lock.is_symlink():
        raise Problem("Use a local file for transfer memory.")
    with locked(lock):
        try:
            data = read_json(path, {"schema": _SCHEMA, "records": []})
        except ValueError as exc:
            raise Problem("Cannot read transfer memory.") from exc
        if (
            not isinstance(data, dict)
            or set(data) != {"schema", "records"}
            or data["schema"] != _SCHEMA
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
            write_json(path, data)
        return records


def plan(methods, *, goal, project, protocol, sources=()):
    """Rank a fixed local menu. Matching requires the entire goal and protocol."""
    profile, target = _profile(protocol, goal), _id("project", project)
    if not isinstance(methods, Iterable) or isinstance(
        methods, (str, bytes, set, frozenset)
    ):
        raise Problem("Give the local methods in their default order.")
    names = list(methods)
    keys = {_id("method", name): name for name in names}
    if not names or len(keys) != len(names):
        raise Problem("Choose distinct local candidates.")
    matched = {}
    for source in sources:
        _check(source)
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
        evidence[name] = dict(
            projects=len(states),
            accepted=len(states) - rejected,
            selected=states.count("selected"),
            rejected=rejected,
        )

    def priority(name):
        e = evidence[name]
        # A neutral prior shrinks sparse evidence toward the untried position.
        net = e["accepted"] - e["rejected"]
        return Fraction(net, e["projects"] + 2), Fraction(
            e["selected"], e["projects"] + 2
        )

    return dict(
        cold=names,
        transfer=sorted(names, key=priority, reverse=True),
        evidence=evidence,
    )


def optimize(
    baseline,
    candidates,
    *,
    goal,
    project,
    protocol,
    sources=(),
    memory=None,
    budget=8,
    validate=None,
):
    """Reorder local evaluators and apply normal selection and verification.

    Omitting memory disables all file access here. Pass a dedicated file to
    recall other projects and save a compact development summary on completion.
    """
    if not isinstance(candidates, Mapping):
        raise Problem("Provide a local mapping of method names to evaluators.")
    if memory is not None:
        sources = [*sources, *_memory(memory)]
    order = plan(
        candidates, goal=goal, project=project, protocol=protocol, sources=sources
    )
    ranked = {key: candidates[key] for key in order["transfer"]}
    result = _optimize(baseline, ranked, goal=goal, budget=budget, validate=validate)
    if memory is not None:
        # Never lose a completed independent check to a storage error.
        try:
            _memory(memory, summarize(result, project=project, protocol=protocol))
        except (OSError, Problem):
            result["memoryWarning"] = (
                "Could not save transfer memory. Keep this report without repeating validation."
            )
    return dict(result, plan=order)


def compare_one(evaluate, methods, *, goal, project, protocol, sources):
    """Paired experiment with one challenger per arm and a shared reference.

    evaluate(split, names) returns a baseline Measurement and named Measurements
    on the same cases. Freeze both choices before opening either validation arm.
    These are prebooked measurements for both arms, including if the baseline
    meets a target. Use optimize() to stop before launching an unnecessary job.
    """
    order = plan(
        methods, goal=goal, project=project, protocol=protocol, sources=sources
    )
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
