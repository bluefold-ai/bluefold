"""Local applicability checks for reading experiments. No imports or execution of user code."""

import ast
import datetime
import difflib
import json
import math
import re
import tomllib
from pathlib import Path

import yaml

from . import (
    benchmarks,
    code_files,
    optimization,
    platforms,
    reading_inference,
    reading_training,
    traces,
    training_trial,
)
from .engine import Problem
from .engine.api import call
from .engine.project import Project
from .repeats import judge

_KEYS = {
    "agent": ("max_retries", "maxRetries", "retry_limit", "retryLimit", "limit_retries"),
    "inference": ("concurrency", "max_concurrency", "maxConcurrency", "max_concurrent_requests"),
    "training": ("maxSteps", "max_steps", "max_train_steps"),
}


def _amount(value):
    return value if type(value) in (int, float) and 0 <= value < 1e20 else None


def _agent(project, baseline, value):
    optimization.validate_patch(dict(schema=1, op="limit_retries", value=value))
    with traces.store(project) as db:
        case = traces.read(db, baseline)
        if case.get("changeKind") or judge(case["outcome"], case.get("verdict")) != "fail":
            raise Problem("Select an unplanned failed case.")
        optimization.resolve(case, "retry", "limit_retries")
        cases = traces.regression(db, case["version"], summaries=True)
    if any(row["example"] != case["example"] for row in cases.values()):
        raise Problem("Keep sample and real cases separate.")
    costs = [_amount(t.get("costUsd")) for t in cases.values()]
    estimate = math.fsum(costs) if not case["example"] and None not in costs else None
    return dict(before=None, estimatedUsd=estimate,
                fit="A retry followed an error. Confirm the tool is a retryable read and the error was transient.",
                work=f"{len(cases)} workflow calls per suite attempt. Tool and model calls can vary.",
                basis="Cost per attempt assumes the same usage and rates as the baseline suite.")


def _inference(project, baseline, value):
    project = benchmarks._project(project)
    with traces.store(project) as db:
        record = benchmarks.get(db, baseline)
        _, config, preview = reading_inference._prepare(project, record, value, None)
    original = reading_inference._original(record)
    measured = record.get("summary") or next((r["summary"] for r in record.get("optimization", {}).get("levels", [])
                                              if r["level"] == original), {})
    before = measured.get("before", {})
    price = _amount(config["before"]["outputPrice"])
    total = _amount(before.get("totalCostUsd"))
    count = len(record["names"]) * config["repeats"]
    estimate = None
    if total is not None and before.get("count") == before.get("costCount") == count and not config["before"].get("hourlyPrice"):
        estimate = total / count * preview["requests"]
    return dict(before=original, estimatedUsd=estimate,
                outputUsd=price * preview["maxOutputTokens"] / 1_000_000 if price is not None else None,
                fit="Both loads fit the saved workload. Confirm the endpoint accepts the higher concurrency.",
                work=f"{preview['requests']} requests across both loads, including warmups. Up to {preview['maxOutputTokens']:,} output tokens.",
                basis="Estimated at the baseline cost per request, including warmups at the same rate.")


def _training(project, baseline, value):
    p = Project(project)
    row = next((row for row, _ in reading_training._baselines(p) if row["run"] == baseline), None)
    if not row or type(value) is not int or not 1 <= value <= 10_000_000:
        raise Problem("Choose a finished local run and a supported step limit.")
    trial = training_trial.offer(p.root, row, [dict(change=dict(maxSteps=value))])
    if not trial:
        raise Problem("Choose a step limit different from the baseline.")
    seconds = None
    if _amount(row.get("step")):
        try:
            duration = datetime.datetime.fromisoformat(row["endedAt"]) - datetime.datetime.fromisoformat(row["startedAt"])
            seconds = _amount(duration.total_seconds() * value / row["step"])
        except (KeyError, ValueError, TypeError):
            pass
    return dict(before=trial["before"], estimatedUsd=None, estimatedSeconds=seconds or None,
                fit="The local trainer supports this step limit. Compare practice results before using held-out data.",
                work=f"Up to {value:,} step{'s' if value != 1 else ''} ({value / trial['before']:.2f}× the previous limit), "
                     f"with batch size {row['settings']['batch']}.",
                basis="Time assumes the same elapsed time per completed step, including setup and evaluation.")


def _diff(key, before, after):
    # A one-setting projection, never a full source line: comments, credentials,
    # neighboring keys, paths and untrusted text must stay out of the response.
    old = [] if before is None else [f"{key} = {before}"]
    return "\n".join(difflib.unified_diff(old, [f"{key} = {after}"], "baseline/settings", "proposed/settings", lineterm="", n=0))


def _pairs(entries):
    result = dict(entries)
    if len(result) != len(entries):
        raise ValueError
    return result


def _values(text, suffix, keys):
    """Only numeric literals. Resolve neither imports, calls, interpolations nor aliases."""
    if suffix == ".py":
        for node in ast.parse(text).body:
            if isinstance(node, ast.Assign) and len(node.targets) == 1:
                target = node.targets[0]
            elif isinstance(node, ast.AnnAssign):
                target = node.target
            else:
                continue
            if isinstance(target, ast.Name) and target.id in keys:
                yield target.id, node.value.value if isinstance(node.value, ast.Constant) else None
        return
    if suffix == ".json":
        root = json.loads(text, object_pairs_hook=_pairs)
    elif suffix == ".toml":
        root = tomllib.loads(text)
    else:
        # Restrict YAML to plain, unique keys. Skip application-specific tags
        # and anchors rather than following references through the document.
        if any(isinstance(t, (yaml.tokens.AnchorToken, yaml.tokens.AliasToken, yaml.tokens.TagToken)) for t in yaml.scan(text)):
            raise ValueError
        root = yaml.compose(text, Loader=yaml.SafeLoader)
    todo = [root]
    while todo:
        item = todo.pop()
        if isinstance(item, yaml.MappingNode):
            item = _pairs([(k.value, v) for k, v in item.value])
        elif isinstance(item, yaml.SequenceNode):
            item = item.value
        if isinstance(item, list):
            todo.extend(item)
        elif isinstance(item, dict):
            for key, value in item.items():
                if key in keys:
                    if isinstance(value, yaml.ScalarNode) and value.style is None and re.fullmatch("0|[1-9][0-9]*", value.value):
                        value = int(value.value)
                    yield key, value
                todo.append(value)


def _file(root, path, lane, before, value):
    platforms.require_training()
    if not isinstance(root, str) or not isinstance(path, str) or Path(path).suffix.lower() not in (".py", ".json", ".toml", ".yaml", ".yml"):
        raise Problem("Choose a Python, JSON, TOML or YAML file.")
    text = code_files.snapshot(root, [path])[path].removeprefix("\ufeff")
    keys = _KEYS[lane]
    if path.lower().endswith(".py"):
        keys = (*keys, *(key.upper() for key in keys))
    try:
        matches = list(_values(text, Path(path).suffix.lower(), keys))
    except (SyntaxError, ValueError, TypeError, RecursionError, yaml.YAMLError):
        return dict(status="unsupported")
    if len(matches) != 1:
        return dict(status="ambiguous" if matches else "missing")
    key, current = matches[0]
    if type(current) is not int or not 0 <= current <= 10_000_000:
        return dict(status="unsupported")
    status = "same" if current == value else "different" if before is not None and before != current else "found"
    return dict(status=status, setting=key, current=current, diff=_diff(key, current, value))


@call
def reading_analysis(project, lane, baseline, value, root=None, path=None):
    """Estimate a single local experiment. Only inspect an explicitly selected source file."""
    if not isinstance(lane, str) or lane not in _KEYS or not isinstance(baseline, str):
        raise Problem("Choose a project area and a saved baseline.")
    analyze = {"agent": _agent, "inference": _inference, "training": _training}[lane]
    result = analyze(project, baseline, value)
    result.update(setting=_KEYS[lane][0], after=value, diff=_diff(_KEYS[lane][0], result["before"], value))
    if root is not None or path is not None:
        result["file"] = _file(root, path, lane, result["before"], value)
    return result
