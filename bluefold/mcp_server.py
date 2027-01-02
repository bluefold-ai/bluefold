"""Share one Yoomi project with coding assistants through a read-only MCP server."""

import argparse
import math
from collections import Counter
from pathlib import Path

from . import api
from .engine.files import digest

_WORKSPACES = ("inference", "training", "agent")
_STATES = ("running", "planned", "review", "attention", "stale", "verified", "ready", "completed", "decided")
_VALUES = ("count", "passed", "failed", "error", "p95Ms", "p95TtftMs", "p95TpotMs", "requestsPerSecond",
           "outputTokensPerSecond", "goodputPerSecond", "costPerPass")


def _measurements(source):
    return {key: n for key in _VALUES if type(n := source.get(key)) in (int, float) and abs(n) < 2**53 and math.isfinite(n)}


def _ref(item):
    return digest([item["id"], item["stamp"]])[:24]


def _active(project):
    return [row for row in api.project_experiments(project) if not row["archived"] and row["workspace"] in _WORKSPACES]


def evidence(project, reference=None):
    records = _active(project)
    if reference is None:
        states = {area: dict(Counter(r["status"] if r["status"] in _STATES else "unknown"
                                     for r in records if r["workspace"] == area)) for area in _WORKSPACES}
        result = dict(counts=dict(Counter(r["workspace"] for r in records)), benchmarks=[
            dict(reference=_ref(row), status=row["status"] if row["status"] in _STATES else "unknown")
            for row in records if row["kind"] == "benchmark" and row["workspace"] == "inference"
        ][:50])
        if records:
            result["states"] = states
        return result
    item = next((r for r in records if r["kind"] == "benchmark" and r["workspace"] == "inference" and _ref(r) == reference), None)
    if not item:
        return dict(error="Unknown or changed benchmark. Refresh the experiment summary.")
    record = api.benchmark_result(project, item["ref"]["benchmarkId"])
    if record.get("state") != "done" or not record.get("summary") or record.get("stale"):
        return dict(error="Benchmark is stale or incomplete.")
    summary = record["summary"]
    return {key: _measurements(summary.get(key, {})) for key in ("before", "after")} | {
        key: n for key in ("paired", "fixed", "regressed") if type(n := summary.get(key)) is int
    }


def _quality(project, area):
    kind = "training_review" if area == "training" else "prompt"
    item = next((r for r in _active(project) if r["workspace"] == area and r["kind"] == kind
                 and r["status"] in ("decided", "review", "attention")), None)
    if not item:
        return {}
    if area == "training":
        record = api.training_review(project, item["ref"]["reviewId"])
        if record.get("stale") is not False:
            return dict(error="Training review is stale.")
        scores = record["comparison"]["practice"]
        fields = ("paired", "total", "before", "after", "fixed", "regressed", "unverified", "capped")
    else:
        record = api.experiment_result(project, item["ref"]["experimentId"])
        if record.get("canVerify") is not True:
            return dict(error="Agent comparison is stale.")
        scores = dict(total=len(record["rows"]), before=record["controlPass"], after=record["candidatePass"],
                      fixed=record["fixed"], regressed=record["regressed"],
                      unverified=sum(row["change"] == "unknown" for row in record["rows"]))
        fields = ("total", "before", "after", "fixed", "regressed", "unverified")
    return {k: n for k in fields if type(n := scores.get(k)) is int and 0 <= n < 2**53}


def project_tools(project):
    """Bind the same read-only handlers for the desktop and public stdio server.

    The desktop uses local dispatch so managed teams do not need a separate
    MCP installation, transport, subprocess or provider permissions.
    """
    def read(handler, *args):
        try:
            return handler(project, *args)
        except Exception:
            # Never serialize a local database error or filesystem path to the calling model.
            return dict(error="Project evidence is unavailable.")

    def experiment_summary() -> dict:
        """Count active project records by workspace and list up to 50 benchmark references in project order."""
        return read(evidence)

    def compare_benchmark(reference: str) -> dict:
        """Get paired outcomes and numeric baseline and candidate metrics for a reference in experiment_summary."""
        return read(evidence, reference)

    def training_practice() -> dict:
        """Return practice counts from the first active training review in project order, if available."""
        return read(_quality, "training")

    def agent_regressions() -> dict:
        """Return pass and regression counts from the first current prompt comparison in project order."""
        return read(_quality, "agent")

    return {tool.__name__: tool for tool in (experiment_summary, compare_benchmark, training_practice, agent_regressions)}


def create_server(project):
    from mcp.server.fastmcp import FastMCP
    from mcp.types import ToolAnnotations

    server = FastMCP("Yoomi")
    readonly = ToolAnnotations(readOnlyHint=True, destructiveHint=False, openWorldHint=False)
    for handler in project_tools(project).values():
        server.tool(annotations=readonly)(handler)
    return server


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", type=Path, required=True)
    options = parser.parse_args()
    root = options.project.expanduser().resolve()
    if not root.is_dir() or root == root.parent:
        parser.error("Choose one existing Yoomi project folder.")
    try:
        server = create_server(str(root))
    except ImportError:
        parser.error("Install the optional yoomi[mcp] extra in this Python environment.")
    server.run(transport="stdio")


if __name__ == "__main__":
    main()
