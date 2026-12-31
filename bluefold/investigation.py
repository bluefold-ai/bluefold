"""Link an explicit training log to reviewed sources and remember local observations."""

import math
from pathlib import Path
from statistics import median

import yaml

from . import (
    code_files,
    project_scan,
    project_scan_signals,
    projects,
    training_discovery,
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
_SETTINGS = {"learningRate", "batch", "maxSteps", "tensorParallel", "maxSequences", "maxBatchedTokens",
             "maxModelLen", "gpuMemoryUtilization", "blockSize", "maxPrefillTokens", "pipelineParallel",
             "epochs", "loraR", "loraAlpha", "maxLength", "evalEvery", "accumulation"}


def _numbers(values, size):
    if not isinstance(values, list) or len(values) != size or any(
        type(v) not in (float, int) or abs(v) > 1e30 or not math.isfinite(v) for v in values
    ):
        raise Problem("Choose complete, finite measurements.")
    return values


def _observation(record):
    if not isinstance(record, dict):
        raise Problem("Choose an observation.")
    metric, action = record.get("metric"), record.get("action")
    if not isinstance(metric, str) or metric not in _INFERENCE | _TRAINING:
        raise Problem("Choose a supported metric.")
    if not isinstance(action, str) or action not in (_STAGES if metric in _INFERENCE else _PHASES):
        raise Problem("Choose a supported metric and stage.")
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
    # A descriptive screen only. Control for load when the same counter exists
    # throughout both windows. A zero baseline cannot yield a percentage.
    result = dict(metric=metric, action=action, before=a, after=b, gain=gain,
                  outcome="improved" if gain > 0 else "regressed" if gain < 0 else "flat")
    if paired:
        result.update(paired=True, steps=window)
        if record.get("mismatch") is True:
            result.update(outcome="mismatch")
        if record.get("validation") is not None:
            validation = _numbers(record["validation"], 2)
            result.update(validation=validation)
            if validation[1] > validation[0] and metric != "evalLoss":
                result.update(outcome="quality")
    if metric in _INFERENCE:
        if record.get("load") is None:
            result.update(outcome="unmatched")
        else:
            load = _numbers(record["load"], 6)
            first, last = median(load[:3]), median(load[3:])
            result.update(load=[first, last])
            if min(first, last) <= 0 or abs(last - first) > .2 * first:
                result.update(outcome="load")
        if record.get("preemptions") is not None:
            rates = _numbers(record["preemptions"], 6)
            if median(rates[3:]) > median(rates[:3]):
                result.update(outcome="preemptions")
    if record.get("failed") is True:
        result.update(outcome="failed")
    setting = record.get("setting")
    if setting is not None:
        if not isinstance(setting, str) or setting not in _SETTINGS:
            raise Problem("Choose a supported setting.")
        result.update(setting=setting, values=_numbers(record.get("values"), 2))
    return dict(**result, id=digest([result, times]), at=now())


@call
def observation_history(scope, record=None):
    """Read or append a bounded window comparison. No file, prompt or connection text is stored."""
    if not isinstance(scope, str) or not 1 <= len(scope) <= 16384:
        raise Problem("Choose a workload.")
    path = home() / "observations" / (digest(scope) + ".json")
    if record is None:
        return read_json(path, [])
    row = _observation(record)
    with locked(home() / ".observations.lock"):
        rows = read_json(path, [])
        if not any(item["id"] == row["id"] for item in rows):
            rows = [row, *rows[:39]]
            write_json(path, rows)
        return rows
