"""Optional engines stay outside the basic desktop install."""

import asyncio
import json
import os
import sys
from pathlib import Path

import pytest

from bluefold import api, mcp_server, profile_reader
from bluefold.engine import Problem


@pytest.fixture
def reader(tmp_path, monkeypatch):
    folder = tmp_path / "bin"
    folder.mkdir()
    monkeypatch.setenv("PATH", str(folder))
    for name in ("nsys", "ncu", "trace_processor_shell"):
        binary = folder / (name + ".exe" if os.name == "nt" else name)
        binary.write_text("dummy")
        binary.chmod(0o700)
    return folder


@pytest.mark.parametrize(("suffix", "program", "header"), [
    (".ncu-rep", "ncu", '"ID","Kernel Name"'),
    (".nsys-rep", "nsys", '"Total Time (ns)","Instances"'),
    (".pftrace", "trace_processor_shell", "symbol,calls,total_ns,max_ns"),
])
def test_reader_uses_private_copy_and_fixed_argv(reader, tmp_path, monkeypatch, suffix, program, header):
    report = tmp_path / ("--arbitrary path" + suffix)
    report.write_bytes(b"source")
    paths = []

    def run(command, out, seconds, cwd):
        paths.append(Path(cwd))
        assert Path(command[0]).stem == program and Path(command[0]).parent == reader and seconds == 90
        assert command[1:] == plan["arguments"]
        assert str(report) not in str(command)
        copied = Path(cwd) / ("capture" + suffix)
        assert copied.read_bytes() == b"source"
        copied.write_bytes(b"edited")
        body = header + "\n67656D6D,2,100,60\n" if suffix == ".pftrace" else "Progress\n" + header + "\n"
        out.write(body.encode())
        return 0, b"", b""

    monkeypatch.setattr(profile_reader.programs, "run", run)
    plan = api.profile_reader_preview(str(report))
    assert plan["program"] == program
    with pytest.raises(Problem, match="Approve"):
        api.read_profile(str(report), plan["stamp"], approved=1)
    assert not paths
    data = api.read_profile(str(report), plan["stamp"], approved=True)
    assert report.read_bytes() == b"source" and not paths[0].exists()
    if suffix == ".pftrace":
        assert data["slices"] == [dict(name="gemm", calls=2, totalNs=100, longestNs=60)]
    else:
        assert data["csv"] == header
    report.write_bytes(b"changed")
    with pytest.raises(Problem, match="changed"):
        api.read_profile(str(report), plan["stamp"], approved=True)
    assert len(paths) == 1


def test_reader_invalid_inputs_and_replaced_reader(reader, tmp_path):
    for path in ("", "relative.ncu-rep", str(tmp_path), None, []):
        with pytest.raises(Problem):
            api.profile_reader_preview(path)
    report = tmp_path / "demo.perfetto-trace"
    report.write_bytes(b"data")
    plan = api.profile_reader_preview(str(report))
    Path(plan["binary"]).write_bytes(b"replacement")
    with pytest.raises(Problem, match="changed"):
        api.read_profile(str(report), plan["stamp"], approved=True)
    for row in ("", "x,0,2,2", "ff,1,1,1", "61,1,1,2", "61,1,-1,-2", "61,1"):
        with pytest.raises(Problem):
            profile_reader._slices("symbol,calls,total_ns,max_ns\n" + row)


def test_trial_limits_and_missing_dependency(monkeypatch):
    sample = dict(setting=1, score=4, state="COMPLETE")
    for updates in ({"score": float("inf")}, {"setting": False}, {"state": "UNKNOWN"}, {"score": None}, {"setting": 3}):
        with pytest.raises(Problem):
            api.suggest_trial([sample | updates], [1, 2], "minimize")
    for grid in ([1], [1, 1], [1, True], [1, "2"], [1, float("nan")], list(range(257))):
        with pytest.raises(Problem):
            api.suggest_trial([sample], grid, "maximize")
    with pytest.raises(Problem, match="already"):
        api.suggest_trial([sample, dict(setting=2, state="FAIL")], [1, 2], "maximize")
    monkeypatch.setitem(sys.modules, "optuna", None)
    with pytest.raises(Problem, match="optional"):
        api.suggest_trial([sample], [1, 2], "maximize")


def test_real_optuna_reserves_every_recorded_choice():
    pytest.importorskip("optuna")
    trials = [dict(state=state, setting=i, score=10-i) for i, state in
              enumerate(("COMPLETE", "COMPLETE", "PRUNED", "FAIL", "WAITING", "RUNNING"))]
    for direction in ("minimize", "maximize"):
        result = api.suggest_trial(trials, list(range(7)), direction)
        assert result["setting"] == 6
        assert result["method"]


def test_mcp_hides_archives_and_rejects_stale_references(monkeypatch):
    record = dict(id="PRIVATE_id", stamp="PRIVATE_stamp", archived=False, workspace="inference",
                  kind="benchmark", status="review", ref={"benchmarkId": "PRIVATE_id"})
    rows = [record, record | dict(archived=True), record | dict(workspace="training", kind="run")]
    monkeypatch.setattr(api, "project_experiments", lambda project: rows)
    summary = mcp_server.evidence("PRIVATE_project")
    assert "PRIVATE" not in json.dumps(summary)
    assert summary["counts"] == {"inference": 1, "training": 1}
    ref, = summary["benchmarks"]
    details = dict(state="done", summary=dict(paired=3, fixed=1, regressed=0, before={"p95Ms": 10, "text": "PRIVATE"},
                                              after={"p95Ms": 6, "passed": True, "p95TpotMs": float("inf")}))
    monkeypatch.setattr(api, "benchmark_result", lambda project, key: details)
    assert mcp_server.evidence("PRIVATE_project", ref["reference"]) == dict(
        before={"p95Ms": 10}, after={"p95Ms": 6}, paired=3, fixed=1, regressed=0)
    details["stale"] = True
    assert "error" in mcp_server.evidence("PRIVATE_project", ref["reference"])
    record["archived"] = True
    assert "error" in mcp_server.evidence("PRIVATE_project", ref["reference"])


def test_stdio_mcp_handshake(tmp_path):
    pytest.importorskip("mcp")
    from mcp import ClientSession, StdioServerParameters
    from mcp.client.stdio import stdio_client

    async def verify():
        server = StdioServerParameters(command=sys.executable, args=["-m", "bluefold.mcp_server", "--project", str(tmp_path)],
                                       env={"PYTHONPATH": os.environ.get("PYTHONPATH", ""), "BLUEFOLD_HOME": str(tmp_path / "home")})
        async with stdio_client(server) as streams, ClientSession(*streams) as session:
            await session.initialize()
            options = (await session.list_tools()).tools
            assert {tool.name for tool in options} == {
                "experiment_summary", "compare_benchmark", "training_practice", "agent_regressions",
            }
            assert all(tool.annotations.readOnlyHint for tool in options)
            result = await session.call_tool("experiment_summary", {})
            assert json.loads(result.content[0].text) == {"counts": {}, "benchmarks": []}
            for name in ("training_practice", "agent_regressions"):
                result = await session.call_tool(name, {})
                assert json.loads(result.content[0].text) == {}
            result = await session.call_tool("compare_benchmark", {"reference": "unknown"})
            assert "error" in json.loads(result.content[0].text)
    asyncio.run(asyncio.wait_for(verify(), timeout=30))
