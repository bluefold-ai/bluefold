"""Read-only benchmark evidence and host-side verdicts for a single approved snapshot."""

from .benchmark_optimization import OBJECTIVES, rank
from .engine import Problem
from .home_inference import inference_report

_UNITS = {"latency": "ms P95", "throughput": "requests/s", "goodput": "on-time passes/s", "cost": "USD/pass"}


def snapshot(run, project=None):
    """Use the same redaction, freshness checks and recorded goal as the benchmark screen."""
    if not isinstance(run, str) or not run or (run == "example") != (project is None):
        raise Problem("Choose one saved benchmark or the simulated example.")
    return inference_report(run, project)


def tools(snapshot):
    available = {
        "quality": "Check grades and lost baseline passes at each load.",
        "performance": "Compare latency, throughput, cost and recorded limits.",
    }
    if snapshot["goal"]:
        available["ranking"] = f"Find the best measured setting for {snapshot['goal']} under the saved limits."
    return available


def _rows(snapshot, *fields):
    return [{key: row[key] for key in ("endpoint", "concurrency", *fields)} for row in snapshot["rows"]]


def _quality(snapshot):
    rows = _rows(snapshot, "passed", "failed", "lost")
    expected = snapshot["cases"] * snapshot["repeats"]
    candidates = rows[1::2]
    losses = sum(row["lost"] > 0 for row in candidates)
    if losses and len(candidates) == 1:
        summary = "The candidate lost at least one correct baseline answer."
    elif losses:
        summary = f"The candidate lost baseline passes at {losses} of {len(candidates)} tested loads."
    elif any(row["passed"] + row["failed"] != expected for row in rows):
        summary = "Some answers have no grade. Check the missing pairs before comparing settings."
    else:
        summary = f"No lost baseline passes across {expected} graded attempts per setting."
    # Sweeps protect the first load's passing answers. Plain benchmarks compare each paired round.
    reference = "first baseline" if snapshot["goal"] else "paired baseline"
    return summary, dict(cases=snapshot["cases"], repeats=snapshot["repeats"], rows=rows,
                         lossReference=reference, minPassRate=snapshot["limits"]["minPassRate"])


def _performance(snapshot):
    rows = _rows(snapshot, "p95Ms", "p95TtftMs", "p95TpotMs", "requestsPerSecond",
                 "goodputPerSecond", "costPerPass", "latePasses")
    limits = {k: v for k, v in snapshot["limits"].items() if k != "minPassRate"}
    candidates = rows[1::2]
    if any(r["p95Ms"] is None for r in candidates):
        summary = "Candidate P95 is missing for at least one load."
    else:
        peak = max(candidates, key=lambda r: r["p95Ms"])
        summary = f"Highest candidate P95 was {peak['p95Ms']:.5g} ms at concurrency {peak['concurrency']}."
    if limits["maxP95Ms"] is not None:
        summary += f" The P95 limit is {limits['maxP95Ms']:.5g} ms."
    return summary, dict(limits=limits, rows=rows)


def _ranking(snapshot):
    """Recheck the saved choice without treating a suggested midpoint as a measurement."""
    goal = snapshot["goal"]
    field = OBJECTIVES[goal]
    rows = snapshot["rows"]
    expected = snapshot["cases"] * snapshot["repeats"]
    unavailable = dict(goal=goal, choice=None)
    if any(r["passed"] + r["failed"] != expected for r in rows):
        return "Complete grades are required for every setting.", unavailable
    # benchmark_verification.review clears goodput if per-request records are missing
    # or inconsistent, even when an old aggregate can still be displayed.
    if any(r["goodputPerSecond"] is None or r["p95Ms"] is None or r[field] is None for r in rows):
        return "Some grades, timings or goal measurements could not be verified.", unavailable
    if snapshot["limits"]["minPassRate"] is None or goal == "cost" and not snapshot["priced"]:
        return "Check the recorded pass target and prices before ranking.", unavailable
    levels = [
        dict(level=a["concurrency"], summary=dict(expected=expected, paired=expected, before=a.copy(), after=b.copy()))
        for a, b in zip(rows[::2], rows[1::2], strict=True)
    ]
    settings = dict(snapshot["limits"], goal=goal, levels=[level["level"] for level in levels])
    result = rank(settings, levels, complete=True)
    if not (choice := result["recommendation"]):
        return result["reason"], unavailable
    endpoint = "baseline" if choice["side"] == "before" else "candidate"
    saved = [r for r in rows if r["recommended"]]
    if len(saved) != 1 or saved[0]["endpoint"] != endpoint or saved[0]["concurrency"] != choice["level"]:
        return "The measured ranking differs from the saved recommendation. Review the benchmark.", unavailable
    value = saved[0][field]
    selection = dict(endpoint=endpoint, concurrency=choice["level"], **{field: value})
    summary = f"{endpoint.capitalize()} at concurrency {choice['level']} ranked first at {value:.5g} {_UNITS[goal]}."
    return summary, dict(goal=goal, choice=selection)


def read(snapshot, name):
    if not isinstance(name, str) or name not in tools(snapshot):
        raise Problem("Choose an available benchmark check.", "agent_reply")
    summary, data = {"quality": _quality, "performance": _performance, "ranking": _ranking}[name](snapshot)
    return dict(summary=summary, data=dict(simulated=snapshot["simulated"], **data))


def verify(snapshot, evidence, verdict):
    """Only conclusions supported by the checks actually performed may be accepted."""
    available = tools(snapshot)
    if any(name not in available or result != read(snapshot, name) for name, result in evidence.items()):
        return dict(accepted=False, summary="The evidence does not match the reviewed benchmark.")
    if "quality" not in evidence:
        return dict(accepted=False, summary="Check quality before making a recommendation.")
    quality = evidence["quality"]["data"]
    if all(r["lost"] for r in quality["rows"][1::2]):
        return dict(accepted=verdict == "keep_baseline",
                    summary="Keep the baseline. The candidate lost a baseline pass at every tested load.")
    if any(r["passed"] + r["failed"] != quality["cases"] * quality["repeats"] for r in quality["rows"]):
        return dict(accepted=verdict == "insufficient", summary="Grades are incomplete. Repeat the missing comparisons.")
    if missing := [name for name in available if name not in evidence]:
        return dict(accepted=False, summary=f"Check {' and '.join(missing)} before deciding.")
    if "ranking" not in evidence:
        return dict(accepted=verdict == "insufficient",
                    summary="No optimization goal was recorded. Compare a sweep with a goal and limits.")
    ranking = evidence["ranking"]
    if not (choice := ranking["data"]["choice"]):
        return dict(accepted=verdict == "insufficient", summary=ranking["summary"])
    candidate = choice["endpoint"] == "candidate"
    decision = "Consider the candidate for a repeat check." if candidate else "Keep the baseline."
    return dict(accepted=verdict == ("consider_candidate" if candidate else "keep_baseline"),
                summary=f"{decision} {ranking['summary']}")
