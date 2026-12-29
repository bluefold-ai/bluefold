"""Share one Loopomi project with coding assistants through a read-only MCP server."""

import argparse
import math
from collections import Counter
from pathlib import Path

from . import api
from .engine.files import digest

_WORKSPACES = ("inference", "training", "agent")
_STATES = ("running", "planned", "review", "attention", "stale", "verified", "ready", "completed")
_VALUES = ("count", "passed", "failed", "error", "p95Ms", "p95TtftMs", "p95TpotMs", "requestsPerSecond",
           "outputTokensPerSecond", "goodputPerSecond", "costPerPass")


def _measurements(source):
    return {key: n for key in _VALUES if type(n := source.get(key)) in (int, float) and abs(n) < 2**53 and math.isfinite(n)}


def _ref(item):
    return digest([item["id"], item["stamp"]])[:24]


def evidence(project, reference=None):
    records = [row for row in api.project_experiments(project) if not row["archived"] and row["workspace"] in _WORKSPACES]
    if reference is None:
        return dict(counts=dict(Counter(r["workspace"] for r in records)), benchmarks=[
            dict(reference=_ref(row), status=row["status"] if row["status"] in _STATES else "unknown")
            for row in records if row["kind"] == "benchmark" and row["workspace"] == "inference"
        ][:50])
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


def create_server(project):
    from mcp.server.fastmcp import FastMCP
    from mcp.types import ToolAnnotations

    server = FastMCP("Loopomi")
    readonly = ToolAnnotations(readOnlyHint=True, destructiveHint=False, openWorldHint=False)

    def read(reference=None):
        try:
            return evidence(project, reference)
        except Exception:
            # Never serialize a local database error or filesystem path to the calling model.
            return dict(error="Project evidence is unavailable.")

    @server.tool(annotations=readonly)
    def experiment_summary() -> dict:
        """Count active project records by workspace and list up to 50 benchmark references in project order."""
        return read()

    @server.tool(annotations=readonly)
    def compare_benchmark(reference: str) -> dict:
        """Get paired outcomes and numeric baseline and candidate metrics for a reference in experiment_summary."""
        return read(reference)

    return server


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", type=Path, required=True)
    options = parser.parse_args()
    root = options.project.expanduser().resolve()
    if not root.is_dir() or root == root.parent:
        parser.error("Choose one existing Loopomi project folder.")
    try:
        server = create_server(str(root))
    except ImportError:
        parser.error("Install the optional loopomi[mcp] extra in this Python environment.")
    server.run(transport="stdio")


if __name__ == "__main__":
    main()
