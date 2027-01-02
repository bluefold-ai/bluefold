"""Link an explicit training log to reviewed sources and remember local observations."""

import math
import secrets
from pathlib import Path
from statistics import median

import yaml

from . import (
    code_files,
    project_scan,
    project_scan_signals,
    projects,
    training_discovery,
    training_metrics,
)
from .engine import Problem
from .engine.api import call
from .engine.files import digest, home, locked, now, read_json, write_json
from .project_overview import project_overview
from .training_workflow import _read


def _containing_project(folder):
    # Match paths by component. Display names and database labels are not roots.
    matches = []
    for project in list(projects.known())[-32:]:
        report = project_overview(project)
        if not report or report["source"]["kind"] != "local":
            continue
        root = Path(report["source"]["path"])
        if folder.is_relative_to(root):
            matches.append((len(root.parts), report))
    if matches:
        depth = max(n for n, _ in matches)
        nearest = [r for n, r in matches if n == depth]
        if len(nearest) == 1:
            return nearest[0]
    return None


@call
def inference_sources_for_capture(project=None, framework=None):
    """Prefer an explicit source. Offer a single matching scan as a hypothesis only."""
    current = project_overview(project) if project else None
    if current and current.get("modules"):
        return dict(report=current, match="selected")
    if not isinstance(framework, str) or not framework or len(framework) > 96:
        return dict(report=None, match="none")
    match = None
    for folder in list(projects.known())[-32:]:
        report = project_overview(folder)
        if not report or not any(
            c["kind"] == "inference" and c["label"].casefold() == framework.casefold()
            for module in report.get("modules", []) for c in module.get("components", [])
        ):
            continue
        if match:
            return dict(report=None, match="ambiguous")
        match = report
    return dict(report=match, match="framework" if match else "none")


@call
def training_sources_for_log(path, run=None):
    """Find scanned sources in the nearest project or inspect eligible sibling recipes only."""
    kind, raw = _read(path)
    if run is not None and (not isinstance(run, str) or run not in raw):
        raise Problem("Reopen the current training run.", "not_found")
    if any(db in (kind or "") for db in ("Trackio", "MLflow")):
        return None
    try:
        root, parts, single = training_discovery._location(Path(path).expanduser().absolute(), run)
        folder = root.joinpath(*parts)
        candidates = training_discovery._candidates(root, parts, single, set())
    except (OSError, ValueError):
        return None
    names = {name for name, _ in candidates if name.lower() != "trainer_state.json" and project_scan.source_file(name)}
    report = _containing_project(folder)
    if report:
        parent = Path(report["source"]["path"])
        nearby = {(folder / name).relative_to(parent).as_posix() for name in names}
        return dict(report=report, nearby=sorted(nearby & {m["path"] for m in report.get("modules", [])}))
    # No separate project import, broad directory walk or unreviewed restore.
    rows = []
    for name in sorted(names):
        try:
            text = code_files.snapshot(str(folder), [name])[name]
            rows.append(project_scan_signals.inspect(name, text, names))
        except (Problem, OSError, SyntaxError, RecursionError, ValueError, OverflowError, AttributeError, TypeError, yaml.YAMLError):
            continue
    if not rows:
        return None
    return dict(report=dict(name=folder.name, project="", revision="", watchRoot=True,
                            source=dict(kind="local", path=str(folder)), modules=project_scan._modules(rows)),
                nearby=[r.path for r in rows])


_INFERENCE = {"ttftP95Ms", "tpotP95Ms", "itlP95Ms", "queueP95Ms", "prefillP95Ms", "decodeP95Ms",
              "outputTokensPerSecond", "requestMeanMs", "inferencesPerSecond", "powerWatts", "usedMemoryMiB"}
_TRAINING = {"loss", "evalLoss", "reward", "trainThroughput", "stepTime", "peakMemory", "memoryGiB"}
_HIGHER = {"outputTokensPerSecond", "inferencesPerSecond", "reward", "trainThroughput"}
_STAGES = {"queue", "prefill", "kv", "decode", "links", "power"}
_PHASES = {"data", "recipe", "train", "validate", "verify"}
_KNOBS = {"tensorParallel", "maxSequences", "maxBatchedTokens", "maxModelLen", "gpuMemoryUtilization",
          "blockSize", "maxPrefillTokens", "pipelineParallel"}
_TRAIN_SETTINGS = {"learningRate", "batch", "maxSteps", "epochs", "loraR", "loraAlpha", "maxLength",
                   "evalEvery", "accumulation"}
_TRAFFIC = {"load": "load", "inputSize": "inputMix", "outputSize": "outputMix"}
_COUNTERS = (*_TRAFFIC, "preemptions", "failures")
_TRAIN_TAGS = {
    "loss": {"loss"}, "evalLoss": {"loss"}, "reward": {"reward"}, "stepTime": {"step_time"},
    "memoryGiB": {"gpu/memory_gib"}, "peakMemory": {"perf/max_memory_allocated_gb"},
    "trainThroughput": {"tokens_per_second", "train_tokens_per_second"},
}


def _numbers(values, size):
    if not isinstance(values, list) or len(values) != size or any(
        type(v) not in (float, int) or abs(v) > 1e30 or not math.isfinite(v) for v in values
    ):
        raise Problem("Choose complete, finite measurements.")
    return values


def _measure(record):
    if not isinstance(record, dict):
        raise Problem("Choose an observation.")
    metric, action = record.get("metric"), record.get("action")
    if not isinstance(metric, str) or metric not in _INFERENCE | _TRAINING:
        raise Problem("Choose a supported metric.")
    if not isinstance(action, str) or action not in (_STAGES if metric in _INFERENCE else _PHASES):
        raise Problem("Choose a supported metric and stage.")
    return metric, action


def _change(metric, key, values):
    if not isinstance(key, str) or key not in (_KNOBS if metric in _INFERENCE else _TRAIN_SETTINGS):
        raise Problem("Choose a supported setting.")
    before, after = _numbers(values, 2)
    if before == after or min(before, after) <= 0:
        raise Problem("Choose two different positive values.")
    if key == "gpuMemoryUtilization":
        if max(before, after) > 1:
            raise Problem("Use a GPU memory fraction up to one.")
    elif key in _KNOBS and any(int(n) != n for n in values):
        raise Problem("Choose whole numbers for this parameter.")
    return dict(setting=key, before=before, after=after)


def _goal(record):
    goal, = _numbers([record.get("goal", 0)], 1)
    if not 0 <= goal <= 100:
        raise Problem("Choose a minimum improvement from 0 to 100 percent.")
    return goal


def _traffic(record, result):
    flags = []
    for key, reason in _TRAFFIC.items():
        if record.get(key) is None:
            if key == "load":
                flags.append("unmatched")
            continue
        values = _numbers(record[key], 6)
        first, last = median(values[:3]), median(values[3:])
        result[key] = [first, last]
        if min(values) < 0 or (key == "load" and min(values) == 0) or abs(last - first) > .2 * first:
            flags.append(reason)
    if record.get("preemptions") is not None:
        rates = _numbers(record["preemptions"], 6)
        result["preemptions"] = [median(rates[:3]), median(rates[3:])]
        if result["preemptions"][1] > result["preemptions"][0]:
            flags.insert(0, "preemptions")
    if record.get("lostCounter") is True:
        flags.append("lostCounter")
    return flags


def _observation(record):
    metric, action = _measure(record)
    before, after = (_numbers(record.get(k), 3) for k in ("before", "after"))
    times = _numbers(record.get("times"), 6)
    paired = record.get("paired") is True
    if paired and (metric not in _TRAINING or times[:3] != times[3:]):
        raise Problem("Match the same training steps in both logs.")
    window = times[:3] if paired else times
    if any(x >= y for x, y in zip(window, window[1:], strict=False)):
        raise Problem("Choose two distinct, ordered windows.")
    a, b = median(before), median(after)
    gain = (b - a) if metric in _HIGHER else (a - b)
    goal = _goal(record)
    result = dict(metric=metric, action=action, before=a, after=b, gain=gain,
                  samples=[before, after], times=times, goal=goal)
    flags = []
    failed = record.get("failed") is True
    if metric in _INFERENCE and record.get("failures") is not None:
        rates = _numbers(record["failures"], 6)
        result["peakFailures"] = [max(rates[:3]), max(rates[3:])]
        failed |= result["peakFailures"][1] > 0
    if failed:
        flags.append("failed")
    if record.get("mismatch") is True:
        flags.append("mismatch")
    if paired:
        result.update(paired=True, steps=window)
        if record.get("validation") is not None:
            validation = _numbers(record["validation"], 2)
            result.update(validation=validation)
            if validation[1] > validation[0] and metric != "evalLoss":
                flags.append("quality")
    if metric in _INFERENCE:
        flags.extend(_traffic(record, result))
    if goal and a == 0:
        flags.append("zero")
    outcome = "regressed" if gain < 0 else "flat" if gain == 0 else "improved"
    if goal and gain > 0 and gain * 100 < goal * abs(a) and not math.isclose(gain * 100, goal * abs(a)):
        outcome = "below"
    result.update(outcome=flags[0] if flags else outcome, flags=flags)
    if record.get("setting") is not None:
        c = _change(metric, record["setting"], record.get("values"))
        result.update(setting=c["setting"], values=[c["before"], c["after"]])
    return dict(**result, id=digest(result), at=now())


def _store(scope):
    if not isinstance(scope, str) or not 1 <= len(scope) <= 16384:
        raise Problem("Choose a workload.")
    path = home() / "observations" / (digest(scope) + ".json")
    data = read_json(path, [])
    # Older clients wrote an array. Commit the result and retire its pending
    # check together in a single atomic write.
    return path, dict(rows=data, plan=None) if isinstance(data, list) else data


def _point(item):
    if not isinstance(item, dict):
        raise Problem("Choose a complete measurement.")
    point = {}
    for key in ("at", "value", *_COUNTERS):
        if key in ("at", "value") or item.get(key) is not None:
            point[key], = _numbers([item.get(key)], 1)
    if point["at"] < 0:
        raise Problem("Choose a valid step or timestamp.")
    return point


def _start(plan, anchor):
    start = _point(anchor)
    if start["at"] < plan["baseline"][-1]["at"]:
        raise Problem("The current series predates the saved baseline.")
    plan.update(start=start["at"], startValue=start["value"])


def _plan(create):
    metric, action = _measure(create)
    points = create.get("baseline")
    if not isinstance(points, list) or len(points) != 3:
        raise Problem("Choose three complete baseline readings.")
    base = [_point(p) for p in points]
    mode = create.get("mode")
    if mode not in ("saved", "now", "setting"):
        raise Problem("Choose how to start verification.")
    plan = dict(id=secrets.token_hex(16), at=now(), action=action, metric=metric, baseline=base,
                goal=_goal(create), mode=mode)
    if metric in _TRAINING:
        source = create.get("source")
        field = training_metrics.field(source) if isinstance(source, str) and len(source) <= 64 else None
        if not field or field[1] not in _TRAIN_TAGS[metric] or (field[0] == "validate") != (metric == "evalLoss"):
            raise Problem("Choose a recognized training signal.")
        plan.update(source=source.strip())
    else:
        interval, = _numbers([create.get("interval")], 1)
        if not 0 < interval <= 3600:
            raise Problem("Choose the monitoring interval.")
        plan.update(interval=interval)
        if any(p.get("failed") is True for p in points) or any(p.get("failures", 0) > 0 for p in base):
            raise Problem("Choose a baseline without failed requests.")
        settings = create.get("settings", {})
        if not isinstance(settings, dict):
            raise Problem("Choose a valid configuration.")
        plan["settings"] = {k: _numbers([v], 1)[0] for k, v in settings.items() if k in _KNOBS}
    for p, q in zip(base, base[1:], strict=False):
        gap = q["at"] - p["at"]
        if gap <= 0 or ("interval" in plan and gap > plan["interval"] * 3000):
            raise Problem("Choose a continuous baseline.")
    if mode != "saved":
        _start(plan, create.get("anchor"))
    if mode == "setting" or create.get("change") is not None:
        c = create.get("change")
        if metric not in _INFERENCE or not isinstance(c, dict) or mode == "saved":
            raise Problem("Select a numeric runtime setting.")
        change = _change(metric, c.get("setting"), [c.get("before"), c.get("after")])
        if plan["settings"].get(change["setting"]) != change["before"]:
            raise Problem("Check the setting against the baseline.")
        plan.update(change=change)
    return plan


@call
def verification_plan(scope, create=None, cancel=None, resume=None, anchor=None):
    """Read, prepare, restart or cancel one local check. Never contacts the monitored target."""
    if create is None and cancel is None and resume is None:
        return _store(scope)[1]["plan"]
    if sum(x is not None for x in (create, cancel, resume)) != 1:
        raise Problem("Choose one verification action.")
    with locked(home() / ".observations.lock"):
        path, data = _store(scope)
        plan = data["plan"]
        if create is not None:
            if plan:
                raise Problem("A check already exists. Reload this workload before replacing it.")
            data["plan"] = _plan(create)
        elif not plan or plan["id"] != (resume if resume is not None else cancel):
            raise Problem("This check has changed. Reopen verification.")
        elif cancel is not None:
            data["plan"] = None
        else:
            _start(plan, anchor)
            if plan["mode"] == "saved" and plan["metric"] in _INFERENCE:
                base, current = plan["settings"], anchor.get("settings", {})
                if not isinstance(current, dict):
                    raise Problem("Choose a valid configuration.")
                changed = [k for k in _KNOBS if base.get(k) != current.get(k)]
                if len(changed) == 1 and (key := changed[0]) in base and key in current:
                    plan["change"] = _change(plan["metric"], key, [base[key], current[key]])
            plan.update(id=secrets.token_hex(16), mode="now")
        write_json(path, data)
        return data["plan"]


def _finish(plan, token, record):
    if not plan or token != plan["id"] or plan["mode"] == "saved":
        raise Problem("The check expired or was cancelled. Reopen verification.")
    metric, action = _measure(record)
    times = _numbers(record.get("times"), 6)
    if (metric != plan["metric"] or action != plan["action"] or record.get("paired") or
            times[:3] != [p["at"] for p in plan["baseline"]] or times[3] <= plan["start"]):
        raise Problem("Check the baseline and candidate windows.")
    if "interval" in plan:
        gaps = [times[4] - times[3], times[5] - times[4]]
        if plan["mode"] == "now":
            gaps.append(times[3] - plan["start"])
        if max(gaps) > plan["interval"] * 3000:
            raise Problem("A poll was missed. Restart verification.")
    record = dict(record, before=[p["value"] for p in plan["baseline"]], goal=plan["goal"], setting=None)
    for name in _COUNTERS:
        if record.get(name) is not None:
            values = _numbers(record[name], 6)
            if values[:3] != [p.get(name) for p in plan["baseline"]]:
                raise Problem("A baseline counter changed.")
        elif all(name in p for p in plan["baseline"]):
            record.update(lostCounter=True)
    if c := plan.get("change"):
        if _numbers(record.get("observed"), 3) != [c["after"]] * 3:
            raise Problem("The target setting was not observed throughout the candidate window.")
        record.update(setting=c["setting"], values=[c["before"], c["after"]])
    return record


@call
def observation_history(scope, record=None, plan=None):
    """Read or append a bounded window comparison. No file, prompt or connection text is stored."""
    if record is None:
        return _store(scope)[1]["rows"]
    with locked(home() / ".observations.lock"):
        path, data = _store(scope)
        if plan is not None:
            record = _finish(data["plan"], plan, record)
            data["plan"] = None
        row = _observation(record)
        rows = data["rows"]
        if not any(item["id"] == row["id"] for item in rows):
            data["rows"] = [row, *rows[:39]]
        write_json(path, data)
        return data["rows"]
