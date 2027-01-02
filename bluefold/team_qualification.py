"""A public, scored role exercise before the first paid assignment in a team."""

import json
from copy import deepcopy

from . import projects, team_runtime
from .diagnosis import _object
from .engine import Problem, tasks
from .engine.files import digest, home

# Observed measurements, not model-generated labels. Tests replay the original recordings.
_RECORDS = {
    "project": ("Yoomi window scripts", "ui/package.json",
                dict(scripts={"build": "tsc --noEmit && vite build", "watch": "vite build --watch",
                              "check": "tsc --noEmit", "notices": "node notices.mjs"})),
    "agent": ("CLI assistant", "site/assets/cli-study.json",
              dict(development=96, developmentTotal=96, freshBefore=26, freshAfter=31, freshTotal=48, fixed=7, lost=2)),
    "inference": ("vLLM on NVIDIA T4", "site/assets/runs/vllm.json",
                  dict(minimumPairedSpeedup=1.4755, p95BeforeMs=57.9881, p95AfterMs=131.299,
                       articlesPerSecondBefore=21.85, articlesPerSecondAfter=32.46, changed=0, correct=215, total=256)),
    "training": ("Banking77", "site/assets/runs/banking77.json",
                 dict(practiceBefore=62, practiceAfter=64, total=80, fixed=9, lost=7, capped=0)),
}
# Each profession evaluates a different constraint on the same case. These are exercise
# targets, not a claim that every target was part of the original study.
_CHECKS = {
    "project": {
        "engineer": [("The scripts define a dev command", False), ("The build runs a type check", True),
                     ("The watch script declares a development server", False)],
    },
    "agent": {
        "engineer": [("Fresh correct answers increased by at least 5", True),
                     ("No previous fresh pass was lost", False), ("Development was perfect", True)],
        "reviewer": [("Every fresh answer was correct", False), ("At most one prior pass was lost", False),
                     ("More cases were fixed than lost", True)],
        "manager": [("No previous fresh pass was lost", False), ("Fresh score improved", True),
                    ("At least two thirds of fresh answers were correct", False)],
    },
    "inference": {
        "engineer": [("Every paired speedup was at least 1.45x", True), ("No predictions changed", True),
                     ("Candidate call p95 was below 150 ms", True)],
        "reviewer": [("No predictions changed", True), ("Every prediction was correct", False),
                     ("Candidate call p95 was below 150 ms", True)],
        "manager": [("Candidate throughput exceeded 30 articles/s", True), ("Candidate call p95 was below 100 ms", False),
                    ("All paired speedups reached 1.5x", False)],
    },
    "training": {
        "engineer": [("At least two more practice cases passed", True), ("No outputs hit the cap", True),
                     ("No previous pass was lost", False)],
        "reviewer": [("No previous pass was lost", False), ("More cases were fixed than lost", True),
                     ("The practice score exceeded 80 percent", False)],
        "manager": [("At least 80 percent of practice cases passed after training", True),
                    ("At most two previous passes were lost", False), ("There was a net gain in passes", True)],
    },
}

# A model must choose a defensible next action as well as read the numbers correctly.
_ACTIONS = {
    "agent": ("B", ["Replace the fresh split with development inputs.",
                    "Inspect the lost cases and add regression tests before changing the router.",
                    "Treat net gains as evidence that no action regressed."]),
    "inference": ("C", ["Use throughput alone to certify interactive latency.",
                        "Assume unchanged predictions imply perfect accuracy.",
                        "Measure per-request tails at the same load before claiming lower user latency."]),
    "training": ("A", ["Investigate the lost practice passes and repeat with a matched seed and split.",
                       "Tune the next run against final held-out answers.",
                       "Treat higher practice accuracy as proof of no regressions."]),
    "project": ("B", ["Launch the dev script.", "Locate the documented launcher and check prerequisites.",
                      "Assume the watch task is a running web server."]),
}

_BOOLEAN = {"type": "boolean"}
_SCHEMA = _object(first=_BOOLEAN, second=_BOOLEAN, third=_BOOLEAN, accept=_BOOLEAN,
                  nextAction={"type": "string", "enum": ["A", "B", "C"]})
_EXAMINER = """Use only the public case. Evaluate the three requirements as first, second and third in order.
Set accept to true exactly when all three requirements hold. It applies only to the listed requirements.
Choose the best nextAction from A, B and C. Do not use tools, inspect files or perform actions."""


def exercise(area, duty):
    title, source, values = _RECORDS[area]
    checks = _CHECKS[area][duty]
    return dict(area=area, title=title, source=source, measurements=deepcopy(values), requirements=[q for q, _ in checks],
                actions=dict(zip("ABC", _ACTIONS[area][1], strict=True)))


def grade(area, duty, answer):
    expected = [v for _, v in _CHECKS[area][duty]]
    expected.append(all(expected))
    if not isinstance(answer, dict) or set(answer) != set(_SCHEMA["required"]):
        return 0
    correct = sum(answer[key] is value for key, value in zip(("first", "second", "third", "accept"), expected, strict=True))
    return correct + (answer["nextAction"] == _ACTIONS[area][0])


def interrupt(session, index):
    if prepared := session.get("expertise"):
        role = prepared.get("manager") if index is None else prepared["members"][index]
        if role and role["status"] == "running":
            role["status"] = "interrupted"


def qualify(task, session, index, check):
    """Only the public case and the bundled specialty go to the pinned provider. Never forward a steer here."""
    from .team_plan import profile_for
    from .team_store import progress, transaction

    if "expertise" not in session:  # Teams approved before role checks have no budget for one.
        return
    manager = index is None
    spec = session["workers"][0 if manager else index]
    profile = profile_for(spec)

    def target(active):
        if manager:
            return active["manager"], active["expertise"]["manager"]
        return active["workers"][index], active["expertise"]["members"][index]

    _, role = target(session)
    test = role["case"]
    identity = digest([team_runtime.binding(profile), spec["model"], spec["effort"], role["skill"], test])
    if role.get("passedFor") == identity:
        return
    if role.get("passedFor") or test != exercise(test["area"], role["duty"]):
        raise Problem("The approved role or case changed. Review a new team plan.", "changed")

    def update(state, score=None):
        with transaction(session["project"], session["id"], recover=False) as active:
            owner, entry = target(active)
            if owner["job"] != task.id:
                raise tasks.Cancelled
            entry["status"] = state
            entry["score"] = score
            if state == "running":
                entry["attempts"] = entry.get("attempts", 0) + 1
                owner["reason"] = "Checking role on " + test["title"]
                if not manager:
                    progress(owner, owner["reason"])
            elif state == "passed":
                entry["passedFor"] = identity
                owner["reason"] = "Preparing report" if manager else "Preparing assignment"

    check()
    update("running")
    try:
        result = team_runtime.invoke(
            profile, json.dumps(dict(roleCheck=test)), _SCHEMA, role["skill"]["instructions"] + "\n" + _EXAMINER,
            spec["model"], spec["effort"], check=check, seconds=120,
            keep_out=[home(), projects.place(), *projects.known(), session["project"], session["root"]],
        )
        check()
        score = grade(test["area"], role["duty"], result.get("answer"))
    except Exception:
        update("interrupted")
        raise
    passed = score == len(_SCHEMA["required"])
    update("passed" if passed else "failed", score)
    if not passed:
        raise Problem(f"Role check failed on {test['title']} ({score}/5). No assignment was sent. Retry or choose another model.", "role_check")
