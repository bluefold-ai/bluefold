"""Rebuild local experiment memory from the current project. No held-out scoring or remote calls."""

import hashlib
import json
import math
from collections import defaultdict

from . import (
    computers,
    plan,
    training_comparison,
    training_hardware,
    training_metrics,
    training_trial,
)
from .engine import Problem
from .engine.api import call
from .engine.evidence import clean
from .engine.files import digest
from .engine.project import Project

_AXES = ("maxSteps", "batch", "learningRate")
_CONTEXT = ("origin", "model", "revision", "method", "tool", "toolVersion", "device", "thinking", "set", "testSet")
_FAILURES = {"out_of_memory": "Out of memory", "time_limit": "Time limit", "not_a_number": "Nonfinite loss",
             "killed": "Worker terminated", "you": "Stopped by user"}
_LIMIT = 12


def _axis(base, other):
    if any(base.get(k) != other.get(k) for k in _CONTEXT):
        return None
    a, b = base["settings"], other.get("settings") or {}
    # The automatic training session has a decreasing wall-clock allowance.
    # Consider completed schedules only. Never treat reaching a deadline as a success.
    changed = [k for k in a.keys() | b.keys() if k != "timeLimitMinutes" and a.get(k) != b.get(k)]
    if len(changed) == 1 and changed[0] in _AXES:
        key = changed[0]
        if all(type(v) in (int, float) and 0 < v <= 1e12 for v in (a.get(key), b.get(key))):
            return key


def _job_context(p, run, hashes):
    # System text and the chat template are absent from the history row.
    # Check the original manifest without opening any datasets or answer files.
    try:
        path = p.folder(run) / "job.json"
        training_comparison._plain(p.root, path)
        if not path.is_file() or path.stat().st_size > 4 * 1024 * 1024:
            return None
        raw = path.read_bytes()
        if hashlib.sha256(raw).hexdigest() != hashes.get(run):
            return None
        spec = json.loads(raw)
        files = spec["files"]
        return (spec["systemPrompt"] or "", files["chat_template.jinja"], spec.get("dtype"),
                files["requirements.lock"], files.get("engine.py"), files["answer.py"])
    except (OSError, Problem, ValueError, TypeError, KeyError, AttributeError, RecursionError):
        return None


def related_trials(p, base, rows):
    events = p.events()
    targets = {e["run"]: (e["to"], e.get("target")) for e in events if e["event"] == "sent"}
    candidates = [(row, key) for row in rows if targets.get(row["run"]) == targets.get(base["run"])
                  and (key := _axis(base, row))]
    if not candidates:
        return []
    hashes = {e["run"]: e.get("jobSha") for e in events if e["event"] == "created"}
    context = _job_context(p, base["run"], hashes)
    return [(row, key) for row, key in candidates if context and _job_context(p, row["run"], hashes) == context]


def _hardware(p, row):
    """Only explicit training counters. No host queries, test data or estimates from tokens per batch."""
    path = p.folder(row["run"]) / "metrics.jsonl"
    if not path.is_file():
        return {}
    series = defaultdict(list)
    try:
        training_comparison._plain(p.root, path)
        for point in training_comparison._rows(path):
            for key, value in point.items():
                if key != "step":
                    series[key].append((point.get("step"), value))
        readings = list(training_metrics.readings(series))
        data = training_hardware.analyze(readings, row["settings"])
    except (OSError, Problem, ValueError, TypeError, KeyError, AttributeError, OverflowError, RecursionError):
        return {}
    return {m["key"]: m for m in data["metrics"] if m["count"] >= 3}


def _readings(before, after):
    result = []
    for key, field, label in (("memoryPct", "max", "Highest sampled VRAM"),
                              ("tokensPerSecond", "last", "Last token rate"),
                              ("tokensPerGpuSecond", "last", "Last token rate per GPU"),
                              ("stepSeconds", "last", "Last step time"),
                              ("communicationPct", "last", "Last communication share")):
        if key in before and key in after:
            result.append(dict(label=label, unit=before[key]["unit"], before=before[key][field], after=after[key][field]))
    return result


def _entry(project, base, row, key):
    run = row["run"]
    item = dict(run=run, setting=key, before=base["settings"][key], after=row["settings"][key],
                status="incomplete", reason="No complete paired practice evidence.")
    if row["state"] in ("ready", "running", "waiting", "stalled"):
        return dict(item, status="pending", reason="Already planned or in progress."), None
    if row["state"] in ("failed", "stopped"):
        return dict(item, status="failed", reason=_FAILURES.get(row.get("endedBy"), "Training did not finish.")), None
    if not all(r["state"] == "finished" and r.get("endedBy") == "done" and
               r.get("step") == r["settings"]["maxSteps"] for r in (base, row)):
        return item, None
    report = training_comparison.training_comparison(project, run, base["run"])
    if not report["comparable"] or {c["key"] for c in report["changes"]} - {"timeLimitMinutes"} != {key}:
        return item, report["stamp"]
    p = report["practice"]
    item.update(fixed=p["fixed"], regressed=p["regressed"], paired=p["paired"], delta=p["after"] - p["before"])
    if p["regressed"]:
        item.update(status="mixed" if p["fixed"] else "regressed", reason="Lost previously correct answers.")
    elif p["fixed"]:
        item.update(status=clean(p["paired"], p["fixed"])[0], reason="More correct practice answers with no regressions.")
    else:
        item.update(status="unchanged", reason="No change in exact matches.")
    return item, report["stamp"]


def _midpoint(key, a, b):
    if key == "learningRate":
        return plan.tidy(math.sqrt(a * b))
    return int((a + b) // 2)


def _plan(attempts, tried):
    grouped = defaultdict(list)
    for row in attempts:
        grouped[row["setting"], row["after"]].append(row)
    # A favorable repeat cannot erase a contradictory result at the same setting.
    unbroken = [group for group in grouped.values() if all(r["status"] in ("improved", "candidate") for r in group)]
    if unbroken:
        winner = max(unbroken, key=lambda group: (min(r["delta"] for r in group), len(group)))[0]
        return "verify", winner["run"], None, "Verify the strongest regression-free result on fresh cases before adoption."
    if any(r["status"] == "pending" for r in attempts):
        return "wait", None, None, "Finish or review the pending trial before planning another change."
    for row in sorted(attempts, key=lambda r: (r.get("regressed", 0), -r.get("fixed", 0))):
        if row["status"] != "mixed":
            continue
        key, start, stop = row["setting"], row["before"], row["after"]
        # Stay on the baseline side of the nearest prior trial. Never repeat a
        # draft, a failed value or an unsupported point from an older window.
        bounds = [v for field, v in tried if field == key and min(start, stop) <= v <= max(start, stop)]
        edge = min(bounds, key=lambda v: abs(v - start))
        value = _midpoint(key, start, edge)
        if min(start, edge) < value < max(start, edge) and (key, value) not in tried:
            detail = (f"{row['run']} fixed {row['fixed']} but lost {row['regressed']} practice answers. "
                      f"Probe the untried interval between {start:g} and {edge:g}. Keep every baseline pass.")
            return "probe", row["run"], {key: value}, detail
    return "inspect", None, None, "No supported untried interval. Inspect failures or collect paired practice answers."


@call
def training_optimization(project, run):
    """Summarize recent one-change trials. Recheck current source data before proposing a draft."""
    p = Project(project)
    p.made(run)
    rows = p.runs()
    base = next(r for r in rows if r["run"] == run)
    hosts = computers.sent(p)
    empty = dict(baseline=run, attempts=[], omitted=0, action="inspect", focus=None, reason="", trial=None)
    if base.get("origin") != "made here" or not base.get("settings") or base["state"] != "finished":
        return empty
    related = related_trials(p, base, reversed(rows))
    if not related:
        return empty
    tried = {(key, row["settings"][key]) for row, key in related}
    attempts, proofs = [], []
    baseline_metrics = _hardware(p, base)
    for row, key in related[:_LIMIT]:
        item, stamp = _entry(project, base, row, key)
        if baseline_metrics and "paired" in item:
            item["readings"] = _readings(baseline_metrics, _hardware(p, row))
        attempts.append(item)
        proofs.append(stamp)
    action, focus, change, reason = _plan(attempts, tried)
    output = dict(empty, action=action, reason=reason, focus=focus, attempts=attempts, omitted=len(related) - len(attempts))
    if change and not hosts.get(run) and not computers.exports(base["tool"]):
        proposal = dict(change=change, evidence=digest([proofs, sorted(tried), output]))
        output["trial"] = training_trial.offer(project, base, [proposal])
    return output


@call
def draft_training_optimization(project, run, stamp, approved=False):
    """Revalidate the whole comparison window and create exactly one unstarted job."""
    if approved is not True:
        raise Problem("Review the proposed experiment before creating a draft.")
    memory = training_optimization(project, run)
    trial = memory["trial"]
    if not trial or stamp != trial["stamp"]:
        raise Problem("Training history changed. Review the proposed experiment again.", "not_ready")
    from .training_workflow import training_workflow

    options = training_workflow(project, run).get("trialOptions")
    if not options or options["values"][trial["setting"]] != trial["before"]:
        raise Problem("Refresh the baseline before creating a draft.", "not_ready")
    return training_trial.draft(project, run, options["stamp"], True, {trial["setting"]: trial["after"]})
