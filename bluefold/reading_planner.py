"""Pick one reviewable numeric experiment locally. Only fixed text and aggregates leave this module."""

import re

from . import (
    benchmark_optimization,
    benchmarks,
    harness,
    optimization,
    reading_inference,
    reading_training,
    traces,
    training_trial,
)
from .engine import Problem
from .engine.api import call
from .engine.files import digest
from .engine.project import Project
from .reading_experiments import checked_passage
from .repeats import judge

# Recognize direction, never parse instructions, amounts, code or paths out of external content.
_CUES = {
    "agent": (
        r"\bretr(?:y|ies|ying)\b|\u91cd\u8bd5",
        r"\b(?:limit|cap|fewer|reduce|lower)\b[^.!?]{0,48}\bretr(?:ies|y)\b|retry once|\u51cf\u5c11\u91cd\u8bd5|\u9650\u5236.{0,6}\u91cd\u8bd5|\u91cd\u8bd5\u4e00\u6b21",
        r"\b(?:more|increase|additional) (?:tool )?retries\b|retry twice|\u589e\u52a0\u91cd\u8bd5|\u91cd\u8bd5\u4e24\u6b21",
    ),
    "inference": (
        r"\bconcurren(?:cy|t)\b|\u5e76\u53d1",
        r"\b(?:less|lower|low|decreas\w*|reduc\w*|limit) (?:request )?concurren|(?:\u51cf\u5c11|\u964d\u4f4e|\u9650\u5236)\u5e76\u53d1",
        r"\b(?:more|higher|high|increas\w*|rais\w*|doubl\w*) (?:request )?concurren|(?:\u589e\u52a0|\u63d0\u9ad8|\u63d0\u5347)\u5e76\u53d1",
    ),
    "training": (
        r"\b(?:training|steps?|early stopping|fine[- ]?tun\w*)\b|\u8bad\u7ec3|\u6b65\u6570|\u65e9\u505c",
        r"\b(?:fewer|less|shorter|reduce|lower) (?:training )?(?:steps|training|step budget)\b|(?:\u51cf\u5c11|\u964d\u4f4e|\u7f29\u77ed)(?:\u8bad\u7ec3)?\u6b65\u6570",
        r"\b(?:more|extra|increase|additional) (?:training )?steps\b|train(?:ing)? longer|(?:\u589e\u52a0|\u63d0\u9ad8)(?:\u8bad\u7ec3)?\u6b65\u6570",
    ),
}
_EARLY = r"early[- ]stopping|stop(?:ping)? (?:training|runs?)\b[^.!?]{0,48}\bearly\b|\u65e9\u505c|\u63d0\u524d\u505c\u6b62\u8bad\u7ec3"
_DISABLE = r"\b(?:no|zero|disable|avoid|without) (?:tool )?retries\b|never retry|(?:\u4e0d\u518d|\u5173\u95ed|\u7981\u7528)\u91cd\u8bd5"


def _direction(lane, quote):
    text = " ".join(quote.lower().split())
    subject, less, more = _CUES[lane]
    if lane == "training" and re.search(_EARLY, text):
        down = "early"
    elif lane == "agent" and re.search(_DISABLE, text):
        down = "disable"
    elif lane == "agent" and re.search(r"retry once|\u91cd\u8bd5\u4e00\u6b21", text):
        down = "once"
    else:
        down = "down" if re.search(less, text) else None
    up = bool(re.search(more, text))
    if not re.search(subject, text) and (any(re.search(rule[0], text) for rule in _CUES.values())
                                        or re.search(r"quantiz|quantis|precision|rerank|learning rate|\u91cf\u5316|\u5b66\u4e60\u7387", text)):
        return None, "The passage describes a different change. This alternative uses the baseline alone. "
    if down and up or re.search(r"\b(?:not|never|avoid) (?:increas|decreas|limit|reduc|rais|lower)|\u4e0d\u8981(?:\u589e\u52a0|\u51cf\u5c11|\u964d\u4f4e|\u63d0\u9ad8)", text):
        return None, "The direction is unclear. This alternative uses the baseline alone. "
    if down or up:
        return down or "up", ""
    return None, "No clear direction for this setting was found. This alternative uses the baseline alone. "


def _recovery_depth(row):
    """Follow matching ordered calls only. This is evidence of behavior, never a configured limit."""
    events = row["events"]
    depth, recovered = {}, 0
    for pair in row.get("harness", {}).get("repeats", []):
        previous, step = pair["previous"], pair["step"]
        if pair["ordered"] and events[previous]["status"] == "error":
            depth[step] = depth.get(previous, 0) + 1
            if events[step]["status"] == "ok":
                recovered = max(recovered, depth[step])
    return recovered


def _agent(project, baseline, direction):
    with traces.store(project) as db:
        case = traces.read(db, baseline)
        if case.get("changeKind") or judge(case["outcome"], case.get("verdict")) != "fail":
            raise Problem("Choose an unplanned failed regression case with recorded retries.")
        optimization.resolve(case, "retry", "limit_retries")
        suite = traces.regression(db, case["version"])
    if any(row["example"] != case["example"] for row in suite.values()):
        raise Problem("Keep sample cases separate from real cases.")
    protected = [row for row in suite.values() if judge(row["outcome"], row.get("verdict")) == "pass"]
    depths = [_recovery_depth(row) for row in protected]
    longest = max(depths, default=0)
    recovered = sum(n > 0 for n in depths)
    metrics = harness.diagnose(case)["metrics"]
    retries, failed = metrics["retries"], metrics["failedRetries"]
    facts = [f"Selected failure · Retries observed {retries}, failed again {failed}, unresolved {metrics['unknownRetries']}.",
             f"Baseline passes · {len(protected)} of {len(suite)}. Passes with a successful retry · {recovered}.",
             "The configured limit is unknown. The experiment caps transient read retries and keeps the existing fallback."]
    if case["example"]:
        facts.append("These are sample cases. Verify the result on independent cases.")
    if longest > 1:
        value = min(3, longest)
        facts.append(f"Longest recovery in a passing case · {longest} retries.")
        reason = ("Even the largest supported limit could break a prior pass. Inspect that recovery before running." if longest > 3 else
                  "A passing case recovered after multiple retries. Test a cap that preserves that opportunity.")
    elif direction == "up":
        value, reason = 2, "Try a two-retry cap on transient read errors. Check whether the second retry helps."
    elif recovered:
        value, reason = 1, "Disabling retries could lose a previous pass. Keep one retry available for transient read errors."
    elif direction == "once":
        value, reason = 1, "Test one retry on transient read errors and then use the existing fallback."
    elif direction == "disable" or failed == retries:
        value, reason = 0, "Test the existing fallback immediately after a failed read. No passing case showed a successful retry."
    else:
        value, reason = 1, "Test one retry on transient read errors before falling back. The recorded retries did not all fail."
    target = (f"Fix the selected failure and preserve every pass. Require at least {len(protected) + 1} of {len(suite)} passes "
              "on the same cases and checks. Leave writes unchanged.")
    return dict(value=value, choices=[0, 1, 2, 3], facts=facts, rationale=reason, target=target), traces.suite_stamp(suite)


def _number(value):
    return value if type(value) in (int, float) and 0 <= value <= 1e15 else None


def _metric(value, unit):
    return "unavailable" if value is None else f"{value:.4g} {unit}"


def _inference(project, baseline, direction):
    with traces.store(project) as db:
        record = benchmarks.get(db, baseline)
        current = reading_inference._original(record)
        if type(current) is not int or not 1 <= current <= 8:
            raise Problem("Choose a benchmark with a supported concurrency.")
        choices = reading_inference._levels(record)
        method, config, preview = reading_inference._prepare(project, record, choices[0], None)
    summary = record.get("summary") or next((row["summary"] for row in record.get("optimization", {}).get("levels", [])
                                             if row["level"] == current), {})
    point = summary.get("before", {})
    expected = len(record["names"]) * config["repeats"]
    counts = [point.get(key) for key in ("passed", "failed", "error", "capped", "ungraded")]
    if point.get("count") != expected or any(type(n) is not int or n < 0 for n in counts) or sum(counts) != expected:
        raise Problem("Choose a benchmark with complete baseline measurements.")
    passed, failed, errors, capped, _ = counts
    graded = passed + failed
    rate, latency = _number(point.get("requestsPerSecond")), _number(point.get("p95Ms"))
    options = config["optimization"]
    facts = [f"Concurrency {current} · {graded} of {expected} requests graded. Passed {passed}, capped {capped}, errors {errors}.",
             f"Throughput · {_metric(rate, 'requests/s')}. P95 latency · {_metric(latency, 'ms')}.",
             f"Paired test · {preview['requests']} requests including warmups. Timeout · {config['timeout']} seconds."]
    # P95 includes capped replies, but excludes request errors. Keep 20% headroom under the request timeout.
    under_pressure = errors > 0 or latency is None or latency >= config["timeout"] * 800
    for key, (name, metric, minimum) in benchmark_optimization._LIMITS.items():
        if (limit := options.get(key)) is not None:
            actual = _number(point.get(metric))
            if minimum:
                facts.append(f"Minimum throughput · {limit:g} requests/s.")
            else:
                facts.append(f"{name} limit · {limit:g} ms.")
                under_pressure |= actual is None or actual >= limit
    if under_pressure and current > 1:
        value = current - 1
        reason = "Request errors or limited latency headroom make a lower load the safer first test."
    elif under_pressure:
        value = 2
        reason = "The baseline is already at minimum load. Resolve errors or latency pressure before testing the next level."
    elif direction == "down" and current == 1:
        value = 2
        reason = "The requested decrease is impossible at minimum load. The nearest comparison tests a higher load instead."
    elif direction == "down" or current > max(choices) or direction is None and options["goal"] == "latency" and current > 1:
        value = current - 1
        reason = ("The workload is already at its highest allowed load. " if current > max(choices) else "") + (
            "Try one level lower and check whether latency improves without losing throughput.")
    else:
        value = min(max(choices), current * 2) if direction == "up" else current + 1
        reason = "Test a higher load on the same endpoint. Compare throughput and P95 latency to check for saturation."
    if capped:
        reason = ("Raise the output limit and rerun the baseline before interpreting load. "
                  "Capped replies can distort throughput and leave quality unverified.")
    elif not graded:
        reason = "Resolve ungraded replies before comparing loads."
    elif not passed or 100 * passed < options["minPassRate"] * expected:
        reason = "Baseline quality is below target. Check missed cases and rerun the baseline before tuning concurrency."
    objective = {"throughput": "Increase throughput", "latency": "Reduce P95 latency", "cost": "Lower cost per pass",
                 "goodput": "Increase in-budget passes per second"}[options["goal"]]
    target = (f"{objective}. Keep every previous pass, reach at least {options['minPassRate']:g}% passes "
              "and meet the serving limits without request errors.")
    review = bool(capped or errors or not passed or 100 * passed < options["minPassRate"] * expected)
    return dict(value=value, choices=choices, facts=facts, rationale=reason, target=target, reviewBaseline=review), digest([method["id"], point])


def _training(project, baseline, direction):
    from . import training_comparison
    from .engine import answers
    from .engine.judge import ENOUGH

    p = Project(project)
    item = next((entry for entry in reading_training._baselines(p) if entry[0]["run"] == baseline), None)
    if not item:
        raise Problem("Choose a finished local training run made in this project.")
    row, source = item
    steps, completed, practice = source["values"]["maxSteps"], row.get("step"), row.get("rows", {}).get("practice")
    if (type(steps) is not int or not 1 <= steps <= 10_000_000 or type(practice) is not int or practice < 1
            or completed is not None and (type(completed) is not int or not 1 <= completed <= steps)):
        raise Problem("Choose a local run with a valid step budget and practice set.")
    before, after = _number(row.get("practiceLossBefore")), _number(row.get("practiceLossAfter"))
    facts = [f"Step limit · {steps}. Completed steps · {completed or 'unreported'}. Practice cases · {practice}.",
             f"Practice loss · {before:.4g} → {after:.4g}." if None not in (before, after) else "Practice loss change unavailable."]
    # Grade the trained baseline alone. No separate pre-training answers are required.
    events, evidence = p.events(), []
    passed = graded = capped = 0
    if any(e.get("run") == baseline and e["event"] == "answered" and e.get("part") == "practice" for e in events):
        reasons = []
        side = training_comparison._snapshot(p, baseline, events, reasons)
        if not reasons and len(side["rows"]) == practice:
            try:
                records = training_comparison._records(p, side, False, evidence)
            except Problem:
                # An incomplete or changed file cannot establish any previous passes.
                evidence.clear()
            else:
                capped = sum(a["capped"] for a in records)
                graded = practice - capped
                passed = sum(answers.same(q, a) for q, a in zip(side["rows"], records, strict=True))
    score = f"{passed}/{graded} ({passed / graded:.1%})" if graded else "unavailable"
    facts.append(f"Practice passes {score}. {graded} of {practice} graded, capped {capped}, unverified {practice - graded - capped}.")
    # Offer only small, prevalidated alternatives. Keep the half-budget manual default available.
    half = max(1, steps // 2)
    options = {half, max(1, steps * 3 // 4), steps + max(1, steps // 10), steps + max(1, steps // 4)}
    if completed and completed < steps:
        options.add(max(1, completed * 3 // 4))
    choices = sorted(n for n in options if n <= 10_000_000 and training_trial.offer(project, row, [dict(change=dict(maxSteps=n))]))
    if not choices:
        raise Problem("Choose a training run that supports a different step limit.")
    smaller = [n for n in choices if n < (completed or steps)]
    larger = [n for n in choices if n > steps]
    if not smaller:
        value = min(choices)
        reason = ("One step is the minimum. The nearest available comparison increases the step budget." if steps == 1 else
                  "The run stopped after one step. Check why it stopped before comparing fixed budgets.")
    elif completed and completed < steps:
        value = max(smaller)
        reason = "The run stopped before its limit. Test a budget below the observed step count and check why it stopped."
    elif None not in (before, after) and after >= before:
        value = half
        reason = "Practice loss did not improve. Halve the budget to check whether a shorter run preserves accuracy."
    elif direction == "up" and larger:
        value = min(larger)
        reason = "Test a small extension. Check whether the additional training improves practice accuracy."
    else:
        value = max(smaller) if direction not in ("early", "down") else half
        reason = "Test a shorter run to see how much training is needed to preserve practice accuracy."
        if direction == "up":
            reason = "The step limit leaves no room for the proposed increase. Compare a shorter run instead."
    if direction == "early":
        reason = "This tests a fixed step budget. Adaptive early stopping would require a separate stopping rule. " + reason
    if capped:
        reason = "Capped answers are excluded. Raise the answer limit and rescore both runs equally before comparing accuracy. " + reason
    elif not graded:
        reason = "Score the trained baseline on the practice set and verify its answers before comparing accuracy. " + reason
    elif graded < ENOUGH:
        reason = f"Treat these scores as exploratory until at least {ENOUGH} practice cases are graded. " + reason
    target = "Match or improve accuracy on the same practice cases without losing previous passes. Keep the held-out test set untouched."
    return dict(value=value, choices=choices, facts=facts, rationale=reason, target=target), digest([source["stamp"], before, after, evidence])


@call
def reading_plan(project, lane, baseline, excerpt):
    """No execution, provider requests or writes. The normal draft preview still validates any chosen value."""
    planners = {"agent": _agent, "inference": _inference, "training": _training}
    if (not isinstance(lane, str) or lane not in planners or not isinstance(baseline, str)
            or not 1 <= len(baseline) <= 128 or not baseline.isprintable()):
        raise Problem("Choose a project area and a saved baseline.")
    project = benchmarks._project(project)
    selected = checked_passage(excerpt)
    direction, qualifier = _direction(lane, selected["quote"])
    plan, evidence = planners[lane](project, baseline, direction)
    plan["rationale"] = qualifier + plan["rationale"]
    return dict(plan, stamp=digest(["reading-plan-v1", project, lane, baseline, selected, evidence, plan]))
