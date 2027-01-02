"""Optional, read-only review of the numerical evidence in a completed serving sweep."""

import json
from pathlib import Path

from . import benchmarks, diagnosis, metric_advisor, traces
from .benchmark_example import benchmark_example
from .benchmark_optimization import SIDES
from .engine import Problem
from .engine.api import call
from .engine.files import digest, home
from .trace_review import _number

_QUESTIONS = {
    "goodput": "Why does higher throughput stop helping?",
    "latency": "Where does latency start to rise under load?",
    "quality": "Which settings lose correct answers and how can I isolate the cause?",
    "cost": "Can I lower cost per correct answer within these limits?",
}
_GUIDE = """Write explanations in English. Preserve source text, identifiers and values.
Use only the supplied sweep. Check whether the question's premise holds.
Compare the same workloads across loads and endpoints. Cite 1 to 3 distinct row numbers in evidence.
Use measured values in your observation. Give a tentative hypothesis and a competing explanation.
Propose one experiment changing one variable, holding the workload fixed. Give measurable verification
criteria that preserve all baseline passes and respect the limits. Null means unknown or unset.
Late counts correct replies outside an individual timing budget. Goodput is on-time correct replies/s.
Lost counts passes at the first baseline load now failing. Costs are estimated USD per correct reply.
Do not infer a hardware cause from timing alone. Flag weak or simulated evidence. Never claim to have
run a test or changed a setting. Use plain text without commands, up to 900 characters per field."""
_FIXED = {"levels", "stream", "gpu"}
_LIMITS = ("minPassRate", "maxP95Ms", "maxTtftMs", "maxTpotMs", "minRequestsPerSecond")
_METRICS = ("passed", "failed", "latePasses", "inBudgetPasses", "p95Ms", "p95TtftMs", "p95TpotMs",
            "requestsPerSecond", "goodputPerSecond", "costPerPass")


@call
def benchmark_advisor_preview(project, id, settings, question="goodput"):
    """Recalculate the displayed limits locally. Never accept user-supplied measurements or labels."""
    if not isinstance(question, str) or question not in _QUESTIONS:
        raise Problem("Choose a question about this sweep.")
    if (not isinstance(settings, dict) or not isinstance(settings.get("levels"), list)
            or any(type(n) is not int for n in settings["levels"])):
        raise Problem("Use the settings from the completed sweep.")
    limits = {k: v for k, v in settings.items() if k not in _FIXED}
    if id == "example":
        report = benchmark_example(limits, refine=3 in settings["levels"])["optimization"]
    else:
        report = benchmarks.review_optimization(project, id, limits)
    plan = report["settings"]
    if not report["complete"] or any(settings.get(k) != plan[k] for k in _FIXED):
        raise Problem("Review a completed sweep with the original loads and sampling settings.", "not_ready")
    rows = []
    for point in report["levels"]:
        summary = point["summary"]
        for side in SIDES:
            m = summary[side]
            rows.append(dict(row=len(rows) + 1, endpoint="baseline" if side == "before" else "candidate",
                             load=_number(point["level"]), expected=_number(summary["expected"]),
                             lost=len(m["lost"]), eligible=not m["reasons"],
                             recommended=report["recommendation"] == dict(side=side, level=point["level"]),
                             **{key: _number(m.get(key)) for key in _METRICS}))
    facts = dict(simulated=id == "example", goal=plan["goal"], limits={k: _number(plan.get(k)) for k in _LIMITS},
                 suggestedLoad=_number(report.get("refinement", {}).get("level")), rows=rows)
    message = _QUESTIONS[question] + "\n" + _GUIDE + "\n\n" + json.dumps(facts, allow_nan=False)
    # Bind the full local report and its origin without sharing identifiers with the agent.
    return dict(message=message, stamp=digest([str(project), id, report, message]), rows=rows)


@call
def review_benchmark(project, id, settings, stamp, preview, agent, question="goodput", model=None, effort=None, approved=False):
    """Send only the approved request. Evidence must cite rows that were in this preview."""
    if approved is not True:
        raise Problem("Review and approve the sweep summary before sending it.")
    packet = benchmark_advisor_preview(project, id, settings, question)
    folder = home() if id == "example" else Path(project).resolve()
    reply = diagnosis._request(folder, packet, stamp, preview, agent, model, effort, metric_advisor._SCHEMA, "analysis")
    refs = reply["evidence"]
    if (not isinstance(refs, list) or not 1 <= len(refs) <= 3
            or any(type(n) is not int or not 1 <= n <= len(packet["rows"]) for n in refs) or len(set(refs)) != len(refs)):
        raise Problem("The agent must cite one to three different rows from this sweep.", "agent_reply")
    try:
        advice = {k: traces.field(reply[k], 900, "a short explanation", multiline=True) for k in metric_advisor._FIELDS}
    except Problem as error:
        raise Problem(f"The agent returned an invalid explanation. {error}", "agent_reply") from None
    return dict(**advice, evidence=refs)
