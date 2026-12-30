"""Read one local benchmark for Ask Yoomi. No prompts, replies, profiles or project labels."""

from pathlib import Path

from . import benchmarks, projects
from .benchmark_example import benchmark_example
from .benchmark_optimization import OBJECTIVES, SIDES
from .engine import Problem
from .trace_review import _number

_LIMITS = ("minPassRate", "maxP95Ms", "maxTtftMs", "maxTpotMs", "minRequestsPerSecond")
_METRICS = ("p95Ms", "p95TtftMs", "p95TpotMs", "requestsPerSecond", "costPerPass", "goodputPerSecond", "latePasses")
_INVALID = "Choose a completed benchmark with unchanged cases and valid measurements."


def _count(value, maximum, minimum=0):
    if type(value) is not int or not minimum <= value <= maximum:
        raise Problem(_INVALID, "not_ready")
    return value


def answer_regression(rows):
    candidates = [r for r in rows if r["endpoint"] == "candidate"]
    if candidates and all(r["lost"] for r in candidates):
        return "The candidate lost a correct baseline answer at every tested load."
    if any(row["lost"] for row in rows):
        return "At least one setting lost a correct baseline answer."


def _insights(rows, expected, suggested, paired_rounds):
    notes = []
    if paired_rounds:
        notes.append("Each round repeats the original load. Compare each candidate with the baseline immediately above it.")
    if any(row["passed"] + row["failed"] != expected for row in rows):
        notes.append("Some attempts lack grades. Check errors and truncation before comparing quality.")
    if risk := answer_regression(rows):
        notes.append(risk)
    if any(row["latePasses"] for row in rows):
        notes.append("Some correct replies missed a timing limit. Compare on-time correct replies per second.")
    if suggested:
        notes.append(f"Concurrency {suggested} is an untested midpoint. Keep the workload fixed when testing it.")
    return notes[:3]


def _report(result, simulated):
    report = result.get("optimization")
    method = result.get("readingMethod")
    loop = result.get("readingLoop")
    if report:
        levels = report["levels"]
        settings = report["settings"]
        if (not report["complete"] or not 2 <= len(levels) <= 8
                or [p["level"] for p in levels] != settings["levels"] or settings["goal"] not in OBJECTIVES):
            raise Problem(_INVALID, "not_ready")
        recommended = report.get("recommendation")
        suggested = _number(report.get("refinement", {}).get("level"))
    else:
        # A research-linked benchmark can change the candidate's concurrency alone.
        config = result["config"]
        settings = config.get("optimization", {})
        if loop is not None:
            # The top-level summary only represents the first pair. Keep both sides of every round.
            levels = loop["rounds"]
            if (not method or not 1 <= len(levels) <= 7
                    or any(not p.get("summary") or p["level"] == method["original"] for p in levels)):
                raise Problem("Open the full benchmark to check the recorded rounds and their loads.", "not_ready")
        else:
            load = method["concurrency"] if method else config["concurrency"]
            levels = [dict(level=load, summary=result["summary"])]
        recommended = suggested = None

    # Re-ranked sweeps have per-case summaries but no identifying benchmark metadata.
    first = levels[0]["summary"]
    cases = _count(len(first["cases"]), 100, 1)
    expected = _count(first["expected"], 500, 1)
    repeats = _count(expected // cases, 5, 1)
    rows = []
    for point in levels:
        summary = point["summary"]
        if summary["expected"] != cases * repeats or len(summary["cases"]) != cases:
            raise Problem(_INVALID, "not_ready")
        for side in SIDES:
            metrics = summary[side]
            if loop is not None and metrics.get("count") != expected:
                raise Problem("Open the full benchmark to review the incomplete round.", "not_ready")
            passed = _count(metrics["passed"], expected)
            failed = _count(metrics["failed"], expected - passed)
            if report:
                lost = len(metrics["lost"])
            else:
                lost = 0 if side == "before" else summary["regressed"]
            load = method["original"] if method and side == "before" else point["level"]
            rows.append(dict(endpoint="baseline" if side == "before" else "candidate",
                             concurrency=_count(load, 8, 1), passed=passed, failed=failed,
                             lost=_count(lost, failed), recommended=recommended == dict(side=side, level=load),
                             **{key: _number(metrics.get(key)) for key in _METRICS}))
    return dict(simulated=simulated, cases=cases, repeats=repeats, goal=settings["goal"] if report else None,
                limits={key: _number(settings.get(key)) for key in _LIMITS}, suggestedLoad=suggested,
                rows=rows, insights=_insights(rows, expected, suggested, loop is not None))


def inference_report(run_id: str, project=None, *, goal=None, refine=False) -> dict:
    """Use the benchmark screen's reviewed results, including recalculated per-request budgets."""
    if goal is not None and (not isinstance(goal, str) or goal not in OBJECTIVES):
        raise Problem("Choose cost, latency, throughput or goodput.")
    if type(refine) is not bool or (refine and run_id != "example"):
        raise Problem("An extra simulated concurrency level is available only in the example.")
    if run_id == "example":
        return dict(_report(benchmark_example(limits={"goal": goal} if goal else None, refine=refine), True), priced=True)
    if not isinstance(project, (str, Path)) or str(project) not in projects.known():
        raise Problem("Open the project containing this benchmark first.", "not_found")
    if not Path(project).is_absolute() or Path(project).is_symlink():
        raise Problem("Choose an existing project outside linked folders.")
    try:
        if goal:
            sweep = benchmarks.review_optimization(project, run_id, {"goal": goal})
            return _report(dict(optimization=sweep), False)
        result = benchmarks.benchmark_result(project, run_id)
        if result["state"] != "done" or result["stale"] or (not result.get("readingLoop") and result["done"] != result["total"]):
            raise Problem(_INVALID, "not_ready")
        priced = all(result["config"][side].get("hourlyPrice") is not None or
                     result["config"][side].get("inputPrice") is not None for side in SIDES)
        return dict(_report(result, False), priced=priced)
    except (AttributeError, IndexError, KeyError, TypeError, ValueError, ArithmeticError) as exc:
        raise Problem(_INVALID, "not_ready") from exc
