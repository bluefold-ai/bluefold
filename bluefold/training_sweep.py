"""Review small, single-factor grids against a saved training job. No trainer is launched."""

import json
import math
from pathlib import Path

from . import (
    diagnosis,
    platforms,
    traces,
    training_optimization,
    training_trial,
    training_workflow,
)
from .engine import Problem
from .engine.api import call
from .engine.files import digest
from .engine.project import Project

_GOALS = {
    "quality": "Increase matched practice accuracy without losing a previously correct answer.",
    "stability": "Complete the planned schedule with finite loss and stable gradients.",
    "memory": "Lower peak GPU memory at comparable sequence lengths without a quality regression.",
    "speed": "Increase training tokens per second at comparable lengths without a quality regression.",
}
_AXES = ("learningRate", "batch", "maxSteps")
_GUIDE = """Write explanations in English. Preserve source text, identifiers and values.
Choose one controlled post-training experiment by candidate number. Use only the evidence below.
Cite a measurement or concrete missing signal. Distinguish correlation from cause. A shorter schedule
or different batch changes the training budget. History contains prior attempts on matching settings.
If evidence is insufficient, an existing trial should be evaluated first or the goal is already met,
choose 0 and specify the measurement needed. Never invent a value or assume missing outcomes.
Return choice, observation, hypothesis, check and stop as JSON. Give a measurable verification check
and a rejection criterion. Do not propose tuning to the final test or issue commands."""


def _proposals(report, memory, current, setting, values):
    if setting not in ("auto", *_AXES):
        raise Problem("Choose learning rate, rows per step or steps.")
    if values is not None:
        if setting == "auto" or not isinstance(values, list) or not 1 <= len(values) <= 8:
            raise Problem("Choose one setting and enter one to eight values.")
        for value in values:
            if type(value) not in (int, float) or not 0 < value < 2**53 or not math.isfinite(value):
                raise Problem("Use positive numbers for the sweep.")
            yield setting, value
        return
    for trial in (memory["trial"], report.get("trial")):
        if trial and setting in ("auto", trial["setting"]):
            yield trial["setting"], trial["after"]
    for key in _AXES:
        if setting not in (key, "auto"):
            continue
        for factor in ((.75, 1.25) if key == "maxSteps" else (.5, 2)):
            n = current[key] * factor
            yield key, float(f"{n:.8g}") if key == "learningRate" else max(1, round(n))


@call
def training_sweep(project, run, setting="auto", values=None, goal="quality"):
    """Plan at most eight one-change trials. Existing matching attempts stay reserved."""
    if not isinstance(goal, str) or goal not in _GOALS:
        raise Problem("Choose a training objective.")
    report = training_workflow.training_workflow(project, run)
    options = report.get("trialOptions")
    if not options or report["comparison"]:
        raise Problem("Choose a completed local baseline. Review paired answers before continuing from a linked run.", "not_supported")
    p = Project(project)
    rows = p.runs()
    base = next(r for r in rows if r["run"] == run)
    if training_trial.options(project, base) != options:
        raise Problem("The baseline changed. Refresh its training report.", "not_ready")
    existing = {(axis, row["settings"][axis]): row["run"]
                for row, axis in training_optimization.related_trials(p, base, rows)}
    memory = training_optimization.training_optimization(project, run)
    current = options["values"]
    choices, excluded, seen = [], [], set()
    for field, n in _proposals(report, memory, current, setting, values):
        if (field, n) in seen:
            continue
        seen.add((field, n))
        if current[field] == n or (field, n) in existing:
            excluded.append(dict(setting=field, value=n, run=existing.get((field, n), run)))
            continue
        trial = training_trial.offer(project, base, [{"change": {field: n}}])
        if not trial:
            if values is not None:
                raise Problem("A value is outside the trainer limits. Steps and batch size must be whole numbers.")
            continue
        point = {**current, field: trial["after"]}
        choices.append(dict(choice=len(choices) + 1, setting=field, before=trial["before"], after=trial["after"],
                            steps=point["maxSteps"], batch=point["batch"]))
    history = [{k: attempt[k] for k in ("setting", "after", "status", "paired", "fixed", "regressed", "delta", "readings") if k in attempt}
               for attempt in memory["attempts"]]
    facts = dict(goal=_GOALS[goal], baseline=training_workflow.agent_facts(report), attempts=history,
                 olderAttempts=memory["omitted"], candidates=choices)
    message = _GUIDE + "\n\n" + json.dumps(facts, allow_nan=False, indent=2)
    stamp = digest([options["stamp"], message, sorted(existing.items()), excluded])
    return dict(stamp=stamp, sourceStamp=options["stamp"], candidates=choices, excluded=excluded, values=current, goal=_GOALS[goal],
                attempts=len(existing), message=message)


def _review(project, run, stamp, setting, values, goal, approved):
    if approved is not True:
        raise Problem("Review and approve this experiment plan first.", "needs_permission")
    plan = training_sweep(project, run, setting, values, goal)
    if not plan["candidates"] or plan["stamp"] != stamp:
        raise Problem("The evidence or grid changed. Preview the plan again.", "not_ready")
    return plan


@call
def recommend_training_trial(project, run, stamp, agent, setting="auto", values=None, goal="quality",
                             model=None, effort=None, approved=False):
    """The model can select a number or abstain. It cannot supply settings, commands or a run ID."""
    plan = _review(project, run, stamp, setting, values, goal, approved)
    fields = ("observation", "hypothesis", "check", "stop")
    schema = diagnosis._object(choice=dict(type="integer", enum=list(range(len(plan["candidates"]) + 1))),
                               **dict.fromkeys(fields, diagnosis.TEXT))
    reply = diagnosis._request(Path(project).resolve(), plan, stamp, plan["message"], agent, model, effort, schema, "analysis")
    choice = reply["choice"]
    if type(choice) is not int or not 0 <= choice <= len(plan["candidates"]):
        raise Problem("The agent must select a listed experiment or abstain.", "agent_reply")
    return dict(choice=choice, **{k: traces.field(reply[k], 900, "a short explanation", multiline=True) for k in fields})


@call
def draft_training_sweep(project, run, stamp, choices, setting="auto", values=None, goal="quality", approved=False):
    """Draft only checked rows. Reuse the native trial path and its idempotent job tags."""
    platforms.require_training()
    plan = _review(project, run, stamp, setting, values, goal, approved)
    if (not isinstance(choices, list) or not 1 <= len(choices) <= len(plan["candidates"])
            or any(type(i) is not int or i < 1 or i > len(plan["candidates"]) for i in choices)
            or len(set(choices)) != len(choices)):
        raise Problem("Select one or more distinct candidates from the reviewed grid.")
    results = []
    for i in choices:
        candidate = plan["candidates"][i - 1]
        change = {candidate["setting"]: candidate["after"]}
        try:
            draft = training_trial.draft(project, run, plan["sourceStamp"], True, change)
        except Problem as exc:
            if not results:
                raise
            return dict(drafts=results, error=str(exc))
        results.append(dict(draft, choice=i))
    return dict(drafts=results, error=None)
