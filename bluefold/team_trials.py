"""Plan numeric changes to reviewed source and judge matched local measurements."""

import json
import math
import re
from itertools import islice

from . import team_git, traces
from .engine import Problem
from .engine.api import call
from .engine.files import digest
from .team_plan import profile_for
from .team_store import idle, member, transaction

LOWER = {"p95_ms", "loss", "memory_mb", "cost"}
REPEATS = 3  # fresh runs of each side. By luck alone, all of one side beat all of the other in 1 of 20 experiments
METRICS = LOWER | {"pass_rate", "accuracy", "throughput", "score"}
# Replace one number, never an expression or interpolated shell fragment.
_SCALAR = re.compile(
    r"""(?m)(?:^[ \t]*|(?<=[{,])[ \t]*(?=["']))(?P<quote>["']?)(?P<name>[a-zA-Z_][\w.-]{0,63})(?P=quote)"""
    r"[ \t]*[:=][ \t]*(?P<number>(?:0|[1-9]\d*)(?:\.\d+)?(?:[eE][+-]?\d+)?)"
    r"(?=[ \t]*(?:[,}]|#|//|\r?$))"
)
_MAX = 10**12


def _number(value):
    return type(value) in (int, float) and -_MAX <= value <= _MAX and math.isfinite(value)


def options(sources):
    for path, text in sources.items():
        for match in _SCALAR.finditer(text):
            raw = match["number"]
            if len(raw) > 36:
                continue
            value = json.loads(raw)
            if not _number(value):
                continue
            key = digest([path, match.start(), text])
            line = text.count("\n", 0, match.start("number")) + 1
            yield dict(key=key, path=path, line=line, name=match["name"], value=value), match.span("number")


def _available(row, files):
    if not row["edit"]:
        raise Problem("Choose a worker with editing enabled to test a setting.")
    sources = team_git.read(row["tree"], files)
    return sources, list(islice(options(sources), 100))


@call
def team_settings(project, id, worker):
    with transaction(project, id, update=False) as session:
        row = member(session, worker)
        return [setting for setting, _ in _available(row, session["files"])[1]]


def _limits(config):
    fields = {"setting", "metric", "command", "values", "trials", "seconds", "retries", "advisor"}
    if not isinstance(config, dict) or set(config) != fields:
        raise Problem("Choose a setting, metric, check command and experiment limits.")
    for key, minimum, maximum in (("trials", 1, 8), ("seconds", 5, 1800), ("retries", 0, 2)):
        if type(config[key]) is not int or not minimum <= config[key] <= maximum:
            raise Problem(f"Choose {minimum} to {maximum} for {key}.")
    if type(config["advisor"]) is not bool or not isinstance(config["metric"], str) or config["metric"] not in METRICS:
        raise Problem("Choose how to propose and measure each trial.")
    values = config["values"]
    if (not isinstance(values, list) or not config["trials"] <= len(values) <= 16
            or not all(_number(v) and v >= 0 for v in values) or len(set(values)) != len(values)):
        raise Problem("List distinct nonnegative numbers for all trials, up to 16 choices.")
    command = traces.field(config["command"], 2000, "a repeatable local command", multiline=True)
    return dict(config, command=command)


def prepare(session, row, config):
    config = _limits(config)
    if config["advisor"]:
        profile_for(row)
    snap = team_git.diff(row["tree"], session["head"])
    sources, available = _available(row, session["files"])
    selected = next((item for item in available if item[0]["key"] == config["setting"]), None)
    if not selected:
        raise Problem("This setting changed. Reload the available settings.", "changed")
    setting, (start, end) = selected
    if setting["value"] in config["values"]:
        raise Problem("Leave the current value out of the candidate list. Yoomi measures it first.")
    patch = team_git.read(row["tree"], snap["files"])
    if team_git.diff(row["tree"], session["head"]) != snap:
        raise Problem("The worktree changed. Review the experiment again.", "changed")
    path = setting["path"]
    text = sources[path]
    if path in patch and patch[path] != text:
        raise Problem("The setting changed. Review the experiment again.", "changed")
    if len(set(patch) | {path}) > 8:
        raise Problem("Limit the worktree patch to eight files including the chosen setting.")
    stamp = digest(["team-loop-v2", session["id"], row["id"], row["binding"], session["head"], snap["stamp"], config, setting])
    plan = dict(config=config, setting=setting, stamp=stamp, maxRuns=config["trials"] + 1 + 2 * REPEATS + config["retries"],
                maxRequests=config["trials"] if config["advisor"] else 0)
    versions = {value: text[:start] + json.dumps(value) + text[end:] for value in config["values"]}
    return plan, snap, patch, versions


@call
def team_loop_preview(project, id, worker, config):
    with transaction(project, id, update=False) as session:
        row = member(session, worker)
        idle(row)
        plan, snap, _, _ = prepare(session, row, config)
        return dict(**plan, diff=snap["diff"])


def _unique(items):
    if len(items) != len(dict(items)):
        raise ValueError("Duplicate field")
    return dict(items)


def _report(output):
    """Read one validated, case-level observation from a command's final line."""
    try:
        payload = json.loads(output.strip().splitlines()[-1], object_pairs_hook=_unique)
    except (IndexError, ValueError, RecursionError):
        raise Problem("Print a JSON object on the final line of the check.", "measurement") from None
    cases = payload.get("cases") if isinstance(payload, dict) else None
    if (not isinstance(cases, dict) or not 1 <= len(cases) <= 500 or
            not all(0 < len(k) <= 128 and k.strip() and k.isprintable() and type(v) is bool for k, v in cases.items())):
        raise Problem("Report 1–500 named cases as true or false on the final line.", "measurement")
    return payload


def _value(payload, metric):
    cases = payload["cases"]
    value = sum(cases.values()) / len(cases) if metric == "pass_rate" else payload.get(metric)
    if (not _number(value) or (value < 0 and metric != "score") or (metric == "accuracy" and value > 1)):
        raise Problem(f"Report a valid numeric {metric} on the final line.", "measurement")
    return value


def result(output, metric):
    """Require the check to name its cases. The pass rate is derived, never self-reported."""
    report = _report(output)
    return _value(report, metric), report["cases"]


def verdict(metric, baseline, candidate):
    if candidate["cases"].keys() != baseline["cases"].keys():
        return "inconclusive"
    if any(ok and not candidate["cases"][key] for key, ok in baseline["cases"].items()):
        return "regression"
    if not any(candidate["cases"].values()):
        return "inconclusive"
    if candidate["value"] == baseline["value"]:
        return "unchanged"
    better = candidate["value"] < baseline["value"] if metric in LOWER else candidate["value"] > baseline["value"]
    return "improved" if better else "worse"


def paired_evidence(baseline, candidate):
    """Local-only, one paired observation. Never turn a successful exit into a measured gain."""
    if baseline["code"] or candidate["code"]:
        return None
    try:
        before, after = _report(baseline["output"]), _report(candidate["output"])
        left, right = before["cases"], after["cases"]
    except Problem:
        return None
    if left.keys() != right.keys():
        return dict(verdict="inconclusive", reason="The case IDs differ. Replay the same cases.")
    # Compare any workload manifest IDs exactly. Keep only the match flag.
    workload = before.get("workload")
    identified = "workload" in before or "workload" in after
    if identified and (not isinstance(workload, str) or not workload.strip() or len(workload) > 256
                       or not workload.isprintable() or workload != after.get("workload")):
        return dict(verdict="inconclusive", reason="Workload identifiers differ or are invalid. Repeat under the same load.")
    lost = [key for key, passed in left.items() if passed and not right[key]]
    metrics = []
    for name in sorted((METRICS - {"pass_rate"}) | {"ttft_ms"}):
        try:
            old, new = _value(before, name), _value(after, name)
        except Problem:
            continue
        metrics.append(dict(name=name, before=old, after=new, lower=name in LOWER or name == "ttft_ms"))
    accuracy_drop = any(m["name"] == "accuracy" and m["after"] < m["before"] for m in metrics)
    return dict(verdict="regression" if lost or accuracy_drop else "matched" if any(right.values()) else "inconclusive",
                workloadMatched=identified, total=len(left), passed=sum(left.values()), candidatePassed=sum(right.values()),
                lost=len(lost), lostCases=lost[:8], metrics=metrics)
