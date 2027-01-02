"""Automatic read-only dispatch to Yoomi's own MCP tools, before approving a team."""

import re

from . import mcp_server

# Each policy is positive. An unknown tool or role never inherits read access.
_METRICS = {
    "engineer": ("count", "passed", "error", "p95Ms", "p95TtftMs", "p95TpotMs", "requestsPerSecond",
                 "outputTokensPerSecond", "goodputPerSecond", "costPerPass"),
    "reviewer": ("count", "passed", "failed", "error", "p95Ms", "p95TtftMs", "requestsPerSecond", "goodputPerSecond"),
    "manager": ("passed", "p95Ms", "costPerPass"),
}
_MATCH = {
    "inference": ("compare_benchmark", r"benchmark|measure|speed|gpu|batch|inference|serving|latency|ttft|p\d\d|token|throughput|cost|slow|kernel"),
    "agent": ("agent_regressions", r"agent|prompt|tool|case|eval|grader|pass|fail|routing|regress|retry|accuracy"),
    "training": ("training_practice", r"train|practice|model|loss|validation|correct|pass|data|label|regress|accuracy|sft|dpo|lora"),
}


def allowed(area, duty, query):
    if area not in _MATCH or duty not in _METRICS:
        return ()
    name, pattern = _MATCH[area]
    return ("experiment_summary", name) if re.search(pattern, query, re.I) else ("experiment_summary",)


def _project(area, duty, name, result):
    if name == "experiment_summary":
        return dict(workspace=area, count=result["counts"].get(area, 0), states=result.get("states", {}).get(area, {}))
    if name == "compare_benchmark":
        output = {k: result[k] for k in ("paired", "fixed", "regressed") if k in result}
        for arm in ("before", "after"):
            output[arm] = {k: result[arm][k] for k in _METRICS[duty] if k in result[arm]}
        return output
    fields = ("total", "paired", "fixed", "regressed", "unverified")
    if duty != "manager":
        fields += ("before", "after", "capped")
    return {k: result[k] for k in fields if k in result}


def collect(project, area, requests):
    """Resolve only matched handlers once and filter the response separately for each assignment."""
    grants = {key: allowed(area, duty, query) for key, (duty, query) in requests.items()}
    selected = {name for names in grants.values() for name in names}
    if not selected:
        return {}, []
    handlers = mcp_server.project_tools(project)
    results, unavailable = {}, []
    for name in sorted(selected, key=lambda item: item != "experiment_summary"):
        if name not in handlers:
            unavailable.append(name)
            continue
        args = {}
        if name == "compare_benchmark":
            summary = results.get("experiment_summary", {})
            ref = next((r["reference"] for r in summary.get("benchmarks", [])
                        if r["status"] in ("verified", "completed", "review", "ready", "attention")), None)
            if not ref:
                continue
            args["reference"] = ref
        result = handlers[name](**args)
        if "error" in result:
            unavailable.append(name)
        elif result:
            results[name] = result
    return {key: [dict(name=name, access="read-only", result=_project(area, requests[key][0], name, results[name]))
                  for name in names if name in results] for key, names in grants.items()}, unavailable
