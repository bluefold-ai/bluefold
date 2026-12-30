"""Describe one reading trial from local evidence. Only fixed text and aggregates can leave the project."""

import json
import math

from . import (
    benchmark_metrics,
    benchmark_optimization,
    benchmarks,
    decision_report,
    reading_inference,
    reading_loop,
    reading_retry,
    reading_retry_loop,
    reading_reuse,
    reading_training,
    traces,
    training_comparison,
)
from .engine import Problem
from .engine.api import call
from .engine.evidence import ENOUGH, clean
from .engine.files import digest, read_lines
from .engine.project import Project

_INVALID = (Problem, KeyError, TypeError, ValueError, AttributeError, IndexError, ArithmeticError)


def _result(value, proof, status, summary, next_step, *facts):
    return dict(value=value, status=status, summary=summary, nextStep=next_step, facts=list(facts), stamp=proof)


def _changes(fixed, lost, *, first_round=False):
    counts = f"{fixed} fixed · " + (f"{lost} regressed" if lost else "No regressions")
    return counts + " in round 1" if first_round else counts


def _retry_result(value, proof, card, *, adaptive=False):
    n, before, after = card["cases"], card["before"]["pass"], card["after"]["pass"]
    fixed, lost = card["fixed"], card["regressed"]
    if (any(type(i) is not int or not 0 <= i <= n for i in (n, before, after, fixed, lost))
            or not n or before + fixed - lost != after or card["goal"]["status"] == "incomplete"
            or card["unknown"] or card["excluded"] or card.get("evidenceGaps")):
        return _retry_gap(value)
    label = "First round · Retry limit" if adaptive else "Retry limit"
    facts = (f"{label} {value}", f"Passed {before}/{n} → {after}/{n} · Target {before + 1}/{n}",
             _changes(fixed, lost, first_round=adaptive))
    if lost:
        return _result(value, proof, "regressed", "A previous pass failed at this retry limit.",
                       "Keep the baseline and inspect the new failures before changing the limit.", *facts)
    if card["goal"]["status"] != "met":
        return _result(value, proof, "review", "The selected failure still needs a fix.",
                       "Inspect the failing tool call and test a different limit on the same cases.", *facts)
    if card["evidence"]["status"] != "review" or n < 2:
        return _result(value, proof, "review", "The selected case passed. Verification is still open.",
                       "Review the comparison and repeat on real cases with known passes.", *facts)
    return _result(value, proof, "improved", "The retry limit fixed the selected case and preserved prior passes.",
                   "Repeat the workflow to check consistency before adopting the change.", *facts)


def _retry_gap(value):
    return _result(value, None, "inconclusive", "The retry comparison is incomplete or out of date.",
                   "Review the baseline and rerun the same cases with matching checks.")


_RETRY_STOPS = {
    "A previously passing case regressed.": "A previously passing case regressed.",
    "A grade or check is incomplete or no longer comparable.": "A grade or check was incomplete.",
    "Time budget reached.": "Time budget reached.",
    "No lower approved limit remains.": "No lower approved limit remains.",
    "No higher approved limit remains.": "No higher approved limit remains.",
    "Round limit reached.": "Round limit reached.",
}


def _retry_rounds(report, card, result):
    # Only the saved limit retains individual receipts. Check that the aggregate
    # exploration starts with this exact scorecard, then show partial coverage.
    rows, n, value = report["rounds"], card["cases"], result["value"]
    stop = _RETRY_STOPS.get(report["stop"])
    if (not stop or result["status"] == "inconclusive" or not 1 <= len(rows) <= 4 or report["cases"] != n
            or rows[0]["limit"] != value or rows[0]["checked"] != n or rows[0]["passed"] != card["after"]["pass"]
            or len({row["limit"] for row in rows}) != len(rows)):
        return _retry_gap(value)
    facts = result["facts"]
    for i, row in enumerate(rows, 1):
        limit, passed, checked = row["limit"], row["passed"], row["checked"]
        if (not reading_reuse._valid("agent", limit) or type(passed) is not int or type(checked) is not int
                or type(row["met"]) is not bool or not 0 <= passed <= checked <= n or i < len(rows) and checked < n):
            return _retry_gap(value)
        if i > 1:
            coverage = f"{passed}/{checked} passed" if checked else "No completed checks"
            if checked and checked < n:
                coverage += f" · {checked}/{n} checked"
            facts.append(f"Round {i} · Retry limit {limit} · {coverage}")
    if report["calls"] - sum(r["checked"] for r in rows) not in (0, 1):
        return _retry_gap(value)
    facts.append(f"Stopped · {stop}")
    if len(rows) > 1 and stop == "A previously passing case regressed.":
        if checked == passed:
            return _retry_gap(value)
        result.update(status="review", summary=f"Retry limit {limit} lost a previous pass in round {i}.",
                      nextStep=f"Avoid limit {limit}. Review the lost pass and recheck limit {value} on real cases.")
    elif len(rows) > 1 and (checked < n or not rows[-1]["met"]) and result["status"] == "improved":
        result.update(status="review", summary="The last round did not establish that the retry target was met.",
                      nextStep="Check the later round before choosing a retry limit.")
    return result


def _agent(project, key):
    with traces.store(project) as db:
        source = traces.read(db, key)
        if not source.get("changeReading"):
            # Recording a decision clears the live plan and advances its revision.
            if source.get("changeKind") or not db.execute(
                    "SELECT 1 FROM sqlite_master WHERE type='table' AND name='iterations'").fetchone():
                return
            row = db.execute("SELECT record FROM iterations WHERE source=? ORDER BY rowid DESC LIMIT 1", (key,)).fetchone()
            if row:
                entry = json.loads(row[0])
                if entry.get("reading") and entry["source"]["id"] == key:
                    records = traces.records(db, "regression", summaries=True)
                    verified = reading_reuse._agent(project, entry, records)
                    if verified:
                        return _retry_result(verified["value"], verified["stamp"], entry["suite"])
            return
        patch = source["changeHarness"]["patch"]
        value = patch["value"]
        if (not reading_reuse._valid("agent", value) or patch != dict(schema=1, op="limit_retries", value=value)
                or source["changeMetric"] != "correctness"):
            return
        reports = reading_retry_loop.reading_retry_results(project, key, source["revision"])
        if reports:
            report = reports[0]
            version = report.get("version")
            if not version:
                if (not report.get("stale") and report["stop"] == "A previously passing case regressed."
                        and report["rounds"][0]["limit"] == value
                        and source["changeReading"]["baseline"] == traces.reading_baseline(
                            traces.records(db, "regression", source["version"]))):
                    return _result(value, digest(report), "regressed", "A regression stopped the first round.",
                                   "Keep the baseline. Inspect the failed case before retrying.", f"Retry limit {value}")
                return _retry_gap(value)
        else:
            # The same plan may have been tested once through the standard workflow.
            version = reading_retry.workflow_version(db, key, source["revision"])
            if not version:
                return
        pairs, plan = traces.comparison(db, source["version"], version, key)
        context = decision_report.workflow_context(db, pairs, plan)
        if context[0] or any(not p["after"] or not p["after"].get("harnessApplied")
                             or p["after"].get("trialSource") != key
                             or reports and p["after"].get("workflowId") != reports[0]["id"] for p in pairs):
            return _retry_gap(value)
        card = decision_report.assessed_scorecard(pairs, plan, context, None, None, False)
        result = _retry_result(value, digest([card["stamp"], reports[:1]]), card, adaptive=bool(reports))
        return _retry_rounds(reports[0], card, result) if reports else result


def _measured(db, run, method):
    """Replay adaptive decisions from regraded pairs, never from the saved free-text reasons."""
    original = benchmarks.get(db, method["baseline"])
    saved, result = reading_inference._load(db, method["id"])
    cases = benchmarks._current(db, run)
    value = method["concurrency"]
    config = benchmarks._settings(reading_inference._config(original, value))
    if (not cases or original["source"] != run["source"] or original["before"] != run["before"]
            or run["after"] != run["before"] or config != run["config"] or saved != method or result != run["id"]
            or method != reading_inference._method(original, value, method["excerpt"])):
        return
    repeats = config["repeats"]
    required = 2 * (len(cases) * repeats + config["warmup"])
    loop = run.get("readingLoop")
    if not loop:
        if run["done"] == run["total"] == required:
            if pair := _pair(db, run["id"], cases, config, run["summary"], 0):
                return cases, [pair], None
        return
    rounds, settings = loop["rounds"], loop["settings"]
    if (not 1 <= len(rounds) <= settings["rounds"] <= 7 or run["done"] != required * len(rounds)
            or rounds[0]["summary"] != run["summary"] or not 1 <= len(settings["levels"]) <= 7
            or any(not reading_reuse._valid("inference", level) for level in settings["levels"])):
        return
    replay = dict(settings=settings, rounds=[], best=None)
    expected, stop = value, None
    for index, row in enumerate(rounds):
        if stop or row["level"] != expected or not reading_reuse._valid("inference", row["level"]):
            return
        fresh = _pair(db, run["id"], cases, config, row["summary"], index)
        if not fresh:
            return
        replay["rounds"].append(dict(level=expected, summary=fresh))
        expected, stop = reading_loop._next(replay, method["original"], config["optimization"])
    if not stop:
        if len(rounds) == settings["rounds"]:
            stop = "Round limit reached."
        elif loop["stop"] == "Time budget reached. No further requests were sent.":
            stop = "Time budget reached."
        else:
            return
    return cases, [r["summary"] for r in replay["rounds"]], stop


def _pair(db, key, cases, config, old, index):
    repeats = config["repeats"]
    start = index * repeats
    if any(type(old[s]["activeSeconds"]) not in (int, float) for s in ("before", "after")):
        return
    rows = []
    verbose = {"before": 0, "after": 0}
    for item, attempt, side, raw in db.execute(
            "SELECT item,attempt,side,answer FROM benchmark_answers WHERE benchmark=? AND attempt>=? AND attempt<?",
            (key, start, start + repeats)):
        attempt -= start
        answer = json.loads(raw)
        if (not 0 <= item < len(cases) or answer.get("error") or answer.get("capped")
                or not 0 < answer["elapsedMs"] <= old[side]["activeSeconds"] * 1000 + 1e-6
                or answer["status"] != ("passed" if answer["response"].strip() == cases[item]["expected"] else "failed")):
            return
        # Identify exact-match format failures without exposing answers to an agent.
        if len(cases[item]["expected"].split()) == 1 and len(answer["response"].split(maxsplit=1)) > 1:
            verbose[side] += 1
        rows.append(dict(case=item, attempt=attempt, side=side, **{
            k: answer.get(k) for k in ("status", "elapsedMs", "ttftMs", "inputTokens", "outputTokens", "costUsd")
        }))
    options = config["optimization"]
    hourly = config["before"]["hourlyPrice"]
    fresh = benchmark_metrics.summarize(rows, len(cases), repeats, old["before"]["activeSeconds"], old["after"]["activeSeconds"],
                                        before_hourly=hourly, after_hourly=hourly, options=options)
    if fresh["paired"] != fresh["expected"]:
        return
    for side in ("before", "after"):
        point = fresh[side]
        if (not point["requestsPerSecond"] or not math.isfinite(point["requestsPerSecond"])
                or any(point[k] != old[side][k] for k in ("passed", "failed", "p95Ms", "requestsPerSecond",
                                                          benchmark_optimization.OBJECTIVES[options["goal"]]))):
            return
    return dict(fresh, verbose=verbose)


def _number(value):
    if not math.isfinite(value):
        raise ValueError
    return f"{value:.4g}"


def _inference(project, key):
    with traces.store(project) as db:
        run = benchmarks.get(db, key)
        method = run.get("readingMethod")
        if not method or run["state"] not in ("done", "failed", "cancelled") or not run.get("summary"):
            return
        value = method["concurrency"]
        if not reading_reuse._valid("inference", value) or not reading_reuse._valid("inference", method["original"]):
            return
        try:
            measured = _measured(db, run, method) if run["state"] == "done" else None
        except _INVALID:
            measured = None
    if not measured:
        return _result(value, None, "inconclusive", "The benchmark is incomplete or its baseline changed.",
                       "Check the workload, request errors and output limit. Repeat the full pair.")
    cases, summaries, stop = measured
    proof = digest([method, summaries])
    result = _load_result(run, cases, summaries[0], proof)
    if not stop:
        return result
    facts = result["facts"]
    for i, summary in enumerate(summaries[1:], 2):
        level = run["readingLoop"]["rounds"][i-1]["level"]
        a, b = summary["before"], summary["after"]
        facts.append(f"Round {i} · Concurrency {level} · Passed {a['passed']} → {b['passed']} of {summary['paired']} · "
                     f"{_number(a['requestsPerSecond'])} → {_number(b['requestsPerSecond'])} requests/s · "
                     f"P95 {_number(a['p95Ms'])} → {_number(b['p95Ms'])} ms")
        if summary["regressed"] or stop == "A previously improved case regressed." and i == len(summaries):
            result.update(status="review", summary=f"Concurrency {level} lost a previous pass in round {i}.",
                          nextStep=f"Avoid concurrency {level}. Inspect the regressed cases before changing the load.")
        elif summary["unstable"] or stop == "Baseline answers changed across rounds.":
            result.update(status="inconclusive", summary="Grades varied across rounds.",
                          nextStep="Repeat the baseline under the same load before comparing concurrency.")
        elif result["status"] == "improved":
            result.update(status="review", summary="The first load improved. The follow-up needs verification.",
                          nextStep="Review throughput and P95 latency for each load, then repeat the preferred pair.")
    facts.append(f"Stopped · {stop}")
    return result


def _load_result(run, cases, summary, proof):
    method = run["readingMethod"]
    value = method["concurrency"]
    before, after, n = summary["before"], summary["after"], summary["paired"]
    options, repeats = run["config"]["optimization"], run["config"]["repeats"]
    label = "First round · Concurrency" if run.get("readingLoop") else "Concurrency"
    coverage = f"{len(cases)} cases × {repeats} attempts" if repeats > 1 else f"{len(cases)} cases · One attempt"
    facts = [f"{label} {method['original']} → {value} · {coverage}",
             f"Throughput {_number(before['requestsPerSecond'])} → {_number(after['requestsPerSecond'])} requests/s",
             f"P95 latency {_number(before['p95Ms'])} → {_number(after['p95Ms'])} ms",
             f"Passed {before['passed']}/{n} → {after['passed']}/{n} · Target {_number(options['minPassRate'])}%",
             _changes(summary["fixed"], summary["regressed"], first_round=bool(run.get("readingLoop")))]
    verbose = summary["verbose"]
    if any(verbose.values()):
        facts.insert(-1, f"Multi-word replies to single-word references · {verbose['before']} → {verbose['after']}")
    if summary["regressed"]:
        return _result(value, proof, "regressed", "The new load lost baseline passes.",
                       "Inspect the regressed pairs before trading quality for speed.", *facts)
    if summary["unstable"]:
        return _result(value, proof, "inconclusive", "Grades varied across repeated requests.",
                       "Inspect the unstable cases and rerun both loads with identical inputs.", *facts)
    if not after["passed"]:
        if verbose["after"] == n:
            return _result(value, proof, "review", "Every candidate reply exceeded the one-word reference format.",
                           "Check the output format on one case, then rerun the baseline before tuning speed.", *facts)
        return _result(value, proof, "review", "No candidate answer passed.",
                       "Check the reference answers and model settings before tuning speed.", *facts)
    if 100 * after["passed"] < options["minPassRate"] * n:
        return _result(value, proof, "review", "The candidate missed the quality target.",
                       "Check failed answers against the references and meet the pass target before tuning speed.", *facts)
    if benchmark_optimization._reasons(dict(after, lost=[]), n, options):
        return _result(value, proof, "review", "The new load did not clear every serving limit.",
                       "Inspect the limits and try a smaller change in concurrency.", *facts)
    goal = options["goal"]
    metric = benchmark_optimization.OBJECTIVES[goal]
    a, b = before[metric], after[metric]
    if a is None or b is None:
        return _result(value, proof, "inconclusive", "The selected goal could not be measured.",
                       "Check timing, usage and pricing on both sides and rerun the pair.", *facts)
    if goal in ("cost", "goodput"):
        label = "USD per pass" if goal == "cost" else "On-time passes/s"
        facts.append(f"{label} {_number(a)} → {_number(b)}")
    if after["p95Ms"] > before["p95Ms"] and after["requestsPerSecond"] > before["requestsPerSecond"]:
        return _result(value, proof, "review", "Higher throughput came with higher P95 latency.",
                       "Check the latency budget and compare a smaller concurrency change.", *facts)
    if not (b > a if goal in benchmark_optimization.MAXIMIZE else b < a):
        return _result(value, proof, "review", "The new load did not improve the selected metric.",
                       "Keep the baseline and try a different concurrency on the same workload.", *facts)
    if (not run["config"]["version"] or any(row.get("sample") for row in cases) or run["config"]["repeats"] < 2
            or len(cases) < ENOUGH or len({row["prompt"] for row in cases}) != len(cases)):
        return _result(value, proof, "review", "The measured gain needs wider coverage.",
                       f"Repeat both loads at least twice on {ENOUGH} or more distinct real cases.", *facts)
    return _result(value, proof, "improved", "The selected metric improved without losing a baseline pass.",
                   "Verify the gain under representative traffic before changing the serving configuration.", *facts)


def _training(project, key):
    from .begin import SAMPLES

    method = reading_training.reading_training_source(project, key)
    if not method or not all(reading_reuse._valid("training", method[k]) for k in ("before", "after")):
        return
    before, value = method["before"], method["after"]
    runs = {row["run"]: row for row in Project(project).runs()}
    if runs[key]["state"] != "finished":
        return
    baseline = method["baseline"]
    try:
        report = training_comparison.training_comparison(project, key, baseline)
        exact = all(runs[run].get("endedBy") == "done" and runs[run]["step"] == steps
                    for run, steps in ((key, value), (baseline, before)))
        axes = [(c["key"], c["before"], c["after"]) for c in report["changes"] if c["key"] != "timeLimitMinutes"]
        matched = exact and axes == [("maxSteps", before, value)] and not report["reasons"]
    except _INVALID:
        matched = False
    if not matched:
        return _result(value, None, "inconclusive", "The step comparison lacks matching practice evidence.",
                       f"Check both completed schedules and collect uncapped answers for at least {ENOUGH} distinct practice cases.")
    scores, loss = report["practice"], report["loss"]
    n = scores["paired"]
    proof = report["stamp"]
    facts = [f"Steps {before} → {value}"]
    if n:
        facts += [f"Practice passes {scores['before']}/{n} → {scores['after']}/{n}",
                  _changes(scores["fixed"], scores["regressed"])]
    if not report["comparable"]:
        facts.insert(1, f"{n}/{scores['total']} pairs graded · {scores['capped']} capped · {scores['unverified']} unverified")
        if scores["unverified"]:
            return _result(value, proof, "inconclusive", "Some practice inputs or answer groups differ.",
                           "Repeat with identical tokenization and one question at a time.", *facts)
        if scores["capped"]:
            return _result(value, proof, "inconclusive", "The token limit cut some practice answers short.",
                           "Raise the answer token limit equally on both sides and repeat.", *facts)
        return _result(value, proof, "inconclusive", "There are too few matched practice cases.",
                       f"Collect at least {ENOUGH} distinct practice pairs before drawing conclusions.", *facts)
    if loss:
        facts.append(f"Practice loss {_number(loss['before'])} → {_number(loss['after'])}")
    if scores["regressed"]:
        next_step = "Review the regressions before another trial. Keep the test set untouched."
        middle = report["recommendation"].get("change", {}).get("maxSteps")
        if type(middle) is int and value < middle < before:
            next_step = f"Review the regressions, then test {middle} steps on the same practice cases."
        return _result(value, proof, "regressed", "The new step count broke previously correct practice answers.",
                       next_step, *facts)
    if not scores["fixed"]:
        return _result(value, proof, "review", "Practice accuracy did not improve.",
                       "Inspect remaining mistakes before changing the step count again.", *facts)
    sample = {row["prompt"] for row in read_lines(SAMPLES / "practice.jsonl")}
    if any(isinstance(row.question, str) and row.question in sample for row in Project(project).part(key, "practice")):
        return _result(value, proof, "review", "The practice gain includes sample cases.",
                       "Repeat the comparison with independent examples from your project.", *facts)
    if clean(n, scores["fixed"])[0] == "candidate":
        return _result(value, proof, "review", "The practice gain can still be luck.",
                       "Compare both runs on fresh questions before adopting the candidate.", *facts)
    return _result(value, proof, "improved", "More practice answers passed without regressions.",
                   "Verify the candidate on independent held-out cases before adopting it.", *facts)


@call
def reading_outcome(project, lane, id):
    """Read a project-local result. The digest is for rechecking consent, never part of the prompt."""
    if not isinstance(id, str) or lane not in ("agent", "inference", "training"):
        return
    project = Project(project).root.resolve()
    try:
        result = {"agent": _agent, "inference": _inference, "training": _training}[lane](project, id)
    except _INVALID:
        return  # Absent, unrelated or malformed evidence must never become a recommendation.
    if result:
        result["stamp"] = digest([str(project), lane, id, result])
    return result
