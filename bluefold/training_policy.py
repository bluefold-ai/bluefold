"""Choose a single controlled change and judge its measured practice and hardware results."""

import json
import math
from collections import defaultdict
from itertools import pairwise
from statistics import median

from . import (
    training_comparison,
    training_hardware,
    training_metrics,
    training_optimization,
    training_sweep,
    training_workflow,
)
from .engine import Problem, job
from .engine.evidence import clean
from .engine.project import Project
from .verdict import luck

_MIN_SAMPLES = 3
_MIN_GAIN = .02
_GOALS = {
    "quality": "Fix as many practice answers as possible without losing any previously correct answer. Fewer than five fixes can be luck.",
    "speed": "Raise median token throughput by at least 2% with no practice regression.",
    "memory": "Lower peak sampled GPU memory by at least 2% with no practice regression.",
}
_COUNTERS = {
    "speed": (("tokensPerSecond", "Median token rate", "tok/s"),
              ("tokensPerGpuSecond", "Median per-GPU token rate", "tok/s/GPU"),
              ("intervalRate", "Median token rate from elapsed intervals", "tok/s")),
    "memory": (("memoryUsedGiB", "Peak sampled VRAM", "GiB"),
               ("memoryPct", "Peak sampled VRAM", "%"),
               ("peakAllocatedGiB", "Peak allocated GPU memory", "GiB")),
}


def _measurements(p, row):
    """Use full-resolution measurements. Never infer tokens from batch size or VRAM from host memory."""
    path = p.folder(row["run"]) / "metrics.jsonl"
    series, counters = defaultdict(list), {}
    try:
        training_comparison._plain(p.root, path)
        for item in training_comparison._rows(path):
            step = item.get("step")
            if type(step) is not int or not 0 <= step <= row["settings"]["maxSteps"]:
                continue
            for key, value in item.items():
                series[key].append((step, value))
            tokens, seconds = item.get("tokens"), item.get("seconds")
            if "loss" in item and all(type(x) in (float, int) and 0 <= x < 2**53 for x in (tokens, seconds)):
                counters[step] = tokens, seconds
    except training_comparison._INVALID:
        return {}
    values, ambiguous, _ = training_hardware.measurements(training_metrics.readings(series))
    if "memoryPct" in ambiguous:
        # Conflicting device-wide counters make both units unreliable.
        values.pop("memoryUsedGiB", None)
    # A counter delta measures an interval. Its two endpoints must be the same in both jobs.
    if "tokensPerSecond" not in values and "tokensPerSecond" not in ambiguous:
        rates = {}
        for (a, (n, t)), (b, (m, u)) in pairwise(sorted(counters.items())):
            if n >= m or t >= u:
                break
            rate = (m - n) / (u - t)
            if math.isfinite(rate):
                rates[a, b] = rate
        else:
            values["intervalRate"] = rates
    return values


def _objective(goal, first, second):
    """Only compare matching units and optimizer steps. An unmatched peak cannot be ignored."""
    capacities = {n for run in (first, second) for n in run.get("memoryTotalGiB", {}).values()}
    if len(capacities) > 1:
        return None
    for key, label, unit in _COUNTERS[goal]:
        a, b = first.get(key, {}), second.get(key, {})
        common = a.keys() & b.keys()
        if len(common) < _MIN_SAMPLES:
            continue
        if min(a.values()) <= 0 or min(b.values()) <= 0:
            continue
        aggregate = max if goal == "memory" else median
        before, after = (aggregate(points[s] for s in common) for points in (a, b))
        if goal == "memory" and (max(a.values()) != before or max(b.values()) != after):
            return None
        return dict(label=label, unit=unit, samples=len(common), before=before, after=after)


def assess(project, baseline, candidate, goal, setting):
    """A promotion requires two finished schedules and all practice answers verified by provenance."""
    p = Project(project)
    rows = {r["run"]: r for r in p.runs()}
    base, trial = rows[baseline], rows[candidate]
    facts = dict(fixed=0, regressed=0, paired=0, before=None, after=None, samples=0, unit="", label="")
    if trial["state"] in ("failed", "stopped"):
        why = trial.get("endedBy")
        failures = training_optimization._FAILURES
        return dict(**facts, status="failed", code=why if why in failures else "other",
                    reason=failures.get(why, "Training did not finish."))
    if not all(r["state"] == "finished" and r.get("endedBy") == "done"
               and r.get("step") == r["settings"]["maxSteps"] for r in (base, trial)):
        return dict(**facts, status="inconclusive", reason="Both jobs must finish their planned steps.")
    destinations = {e["run"]: (e["to"], e.get("target")) for e in p.events() if e["event"] == "sent"}
    if destinations.get(baseline) != destinations.get(candidate):
        return dict(**facts, status="inconclusive", reason="Repeat on the same computer and GPU.")
    report = training_comparison.training_comparison(project, candidate, baseline)
    scores = report["practice"]
    facts.update({k: scores[k] for k in ("fixed", "regressed", "paired")})
    if not report["comparable"]:
        return dict(**facts, status="inconclusive", reason=report["recommendation"]["detail"])
    changes = {item["key"] for item in report["changes"]} - {"timeLimitMinutes"}
    if changes != {setting} or training_optimization._axis(base, trial) != setting:
        return dict(**facts, status="inconclusive", reason="Repeat with only the selected setting changed.")
    if goal == "quality":
        facts.update(label="Correct practice answers", unit="correct", samples=scores["paired"],
                     before=scores["before"], after=scores["after"])
    else:
        reading = _objective(goal, _measurements(p, base), _measurements(p, trial))
        if reading:
            facts.update(reading)
    if scores["regressed"]:
        return dict(**facts, status="regressed", reason="At least one previously correct practice answer regressed.")
    if goal == "quality":
        if fixed := scores["fixed"]:
            status, chance = clean(scores["paired"], fixed)
            reason = f"{fixed} more practice answer{'s' * (fixed != 1)} right and none lost. {luck(chance)}."
            return dict(**facts, status=status, reason=reason)
        return dict(**facts, status="unchanged", reason="No change in the paired practice answers.")
    if not facts["samples"]:
        return dict(**facts, status="inconclusive", reason="Need at least three matched hardware readings and comparable peaks.")
    gain = (facts["after"] - facts["before"]) * (-1 if goal == "memory" else 1)
    threshold = _MIN_GAIN * facts["before"]
    if abs(gain) < threshold and not math.isclose(abs(gain), threshold):
        return dict(**facts, status="unchanged", reason="The measured difference was below 2%.")
    if gain < 0:
        return dict(**facts, status="regressed", reason="The hardware objective worsened by at least 2%.")
    return dict(**facts, status="improved", reason="The hardware objective improved by at least 2% without a practice regression.")


def _suggestions(report, current, goal, setting, values, attempts, tried, oom):
    """Explicit grids stay in order. In automatic mode, prefer measured tradeoffs and diagnoses."""
    batch = current["batch"]
    if values is not None:
        for field, value in training_sweep._proposals({}, {}, current, setting, values):
            yield field, value, "Compare this reviewed value with the reference."
        return
    if oom:
        yield "batch", max(1, min(batch, oom) // 2), "Reduce the batch after an out-of-memory failure."
    if goal == "quality" and attempts:
        action, _, change, _ = training_optimization._plan(attempts, tried)
        if action == "probe":
            field, value = next(iter(change.items()))
            yield field, value, "Test a smaller change after a previous trial fixed some answers but lost others."
    for finding in report.get("findings", []):
        if finding.get("change"):
            field, value = next(iter(finding["change"].items()))
            if goal == "quality" or field == "batch" and (goal == "speed" or value < batch):
                yield field, value, finding["detail"]
    if goal != "quality":
        if goal == "speed":
            yield "batch", batch * 2, "Test whether a larger batch increases token throughput."
        for n in (2, 4, 8):
            if batch > 1:
                yield "batch", max(1, batch // n), "Check whether a smaller batch lowers memory pressure."
        if setting in ("auto", "batch"):
            return
    for field, value in training_sweep._proposals({}, {"trial": None}, current, setting, None):
        yield field, value, "Test a neighboring value against the same reference and practice cases."


def _rounds(rounds):
    """Never forward agent prose or any free-text field from the recorded session."""
    for record in rounds:
        result = record.get("result") or {}
        for key, value in (record.get("changed") or {}).items():
            if key not in training_sweep._AXES or type(value) not in (int, float):
                continue
            item = dict(setting=key, value=value)
            if result.get("status") in ("failed", "improved", "candidate", "unchanged", "regressed", "inconclusive"):
                item["status"] = result["status"]
            if result.get("code") in training_optimization._FAILURES:
                item["failure"] = result["code"]
            item.update({k: result[k] for k in ("fixed", "regressed", "paired", "before", "after", "samples")
                         if type(result.get(k)) in (int, float)})
            if result.get("unit") in ("correct", "%", "GiB", "tok/s", "tok/s/GPU"):
                item["unit"] = result["unit"]
            yield item


def proposal(project, baseline, goal, setting, values, rounds, *, fresh=False, reading_draft=None):
    """Recompute eligible choices. With fresh=True the destination has no measured reference yet."""
    p = Project(project)
    rows = p.runs()
    base = next(row for row in rows if row["run"] == baseline)
    current = base["settings"]
    report = training_workflow.training_workflow(project, baseline)
    facts = training_workflow.agent_facts(report)
    history, tried, attempts, failures = [], set(), [], []
    diagnosis = notice = ""
    if fresh:
        facts = {k: facts[k] for k in ("method", "tuning", "settings", "rows")}
        report = {}
    else:
        related = training_optimization.related_trials(p, base, rows)
        # The first approved reading trial is already a ready job in this project.
        tried = {(field, row["settings"][field]) for row, field in related if row["run"] != reading_draft}
        failures = [r["settings"]["batch"] for r, _ in related if r.get("endedBy") == "out_of_memory"]
        attempts = training_optimization.training_optimization(project, baseline)["attempts"] if related else []
        history = [{k: a[k] for k in ("setting", "after", "status", "fixed", "regressed", "paired", "readings") if k in a}
                   for a in attempts]
        if goal != "quality":
            measurements = _measurements(p, base)
            observed = _objective(goal, measurements, measurements)
            if observed:
                facts["referenceObjective"] = {k: observed[k] for k in ("label", "before", "unit", "samples")}
            else:
                name = "training token rates" if goal == "speed" else "GPU memory readings"
                diagnosis = f"Collect at least three {name} on the reference before spending another run."
        else:
            practice = facts["practice"].get("practice", {})
            wrong = practice.get("rows", 0) - practice.get("matches", 0)
            if practice.get("rows") and practice.get("matches") == practice["rows"]:
                # The loop verifies trained answer provenance before asking for a plan.
                diagnosis = "All verified practice answers are correct. Use a more challenging practice set."
            elif wrong > 0 and clean(practice["rows"], wrong)[0] != "improved":
                # Even fixing all of them can be luck. The trials stay open, because a candidate can still help.
                notice = (f" Only {wrong} practice answer{'s are' if wrong > 1 else ' is'} still wrong, so this loop can find a "
                          "candidate but no clear gain. A clear gain needs a larger or harder practice set.")
    recent = list(_rounds(rounds))
    for item in recent:
        tried.add((item["setting"], item["value"]))
        if item.get("failure") == "out_of_memory":
            failures.append(item["value"] if item["setting"] == "batch" else current["batch"])
    oom = min(failures, default=None)
    recovering = bool(recent and recent[-1].get("failure") == "out_of_memory")
    choices = []
    if not diagnosis:
        for field, value, reason in _suggestions(report, current, goal, setting, values, attempts, tried, oom):
            if field not in training_sweep._AXES or setting not in ("auto", field):
                continue
            if recovering and field != "batch":
                continue
            if field == "batch" and oom and value >= oom:
                continue
            if value == current[field] or (field, value) in tried or value <= 0:
                continue
            try:
                checked = job.checked({**current, field: value})[field]
            except (Problem, OverflowError):
                if values is not None:
                    raise Problem("A sweep value is outside the trainer limits.") from None
                continue
            choices.append(dict(choice=len(choices) + 1, setting=field, before=current[field], after=checked, reason=reason))
            tried.add((field, value))
            if len(choices) == 8:
                break
        diagnosis = choices[0]["reason"] if choices else "No untried setting remains within these limits."
        if recovering and not choices:
            diagnosis = "Training ran out of memory. No smaller batch is available within the approved choices."
        if fresh and choices:
            diagnosis = "Measure a new reference on the selected GPU before choosing a change."
    packet = dict(goal=_GOALS[goal], baseline=facts, practiceHistory=history, rounds=recent, candidates=choices)
    message = training_sweep._GUIDE + "\n\n" + json.dumps(packet, indent=2, allow_nan=False)
    # The window compares the start of the diagnosis with the first suggestion, so the notice comes last.
    return dict(candidates=choices, message=message, diagnosis=f"{diagnosis} {_GOALS[goal]}{notice if choices else ''}")
