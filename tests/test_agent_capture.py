"""All network traffic stays on an ephemeral local port. No model or user app."""

import contextlib
import http.client
import json
import time
from pathlib import Path
from urllib.parse import urlsplit

import pytest

from bluefold import agent_capture as capture
from bluefold import api
from bluefold.agent_ingest import Exports, Probe
from bluefold.engine import Problem
from bluefold.trace_readers import parse_trace

from .test_trace_readers import SECRET, otlp, span


@pytest.fixture
def app(tmp_path, monkeypatch):
    root = tmp_path / "source"
    root.mkdir()
    monkeypatch.setenv("BLUEFOLD_HOME", str(tmp_path / "home"))
    monkeypatch.setattr(capture.projects, "place", lambda: tmp_path / "projects")
    (root / "main.py").write_text('print("PRIVATE_RAW_DATA")')
    monkeypatch.setattr(capture, "_current", None)
    yield root
    if (run := api.agent_capture()) and run["phase"] != "finished":
        api.stop_agent_capture(run["id"])


def launch(root):
    report = api.inspect_agent_project(str(root))
    args = dict(
        path=str(root),
        entry="main.py",
        stamp=report["stamp"],
        adapter=report["detected"],
    )
    return dict(**args, approval=api.capture_preview(**args)["approval"])


def wait():
    for _ in range(200):
        run = api.agent_capture()
        if run["phase"] == "finished":
            return run
        time.sleep(0.05)
    pytest.fail("Capture did not finish")


def post(receiver, data, status=200, binary=False, **headers):
    url = urlsplit(receiver["url"])
    with contextlib.closing(
        http.client.HTTPConnection(url.hostname, url.port, timeout=5)
    ) as conn:
        headers.setdefault("Authorization", "Bearer " + receiver["key"])
        headers.setdefault(
            "Content-Type", "application/x-protobuf" if binary else "application/json"
        )
        conn.request("POST", url.path, data, headers)
        response = conn.getresponse()
        assert response.status == status
        return response.read()


def test_launch_approval_and_structural_save(app, monkeypatch):
    keys = ["BLUEFOLD_GPU_KEY", "YOOMI_GPU_KEY", "POMI_GPU_KEY", "LOOPOMI_GPU_KEY"]
    for key in keys:
        monkeypatch.setenv(key, "private")
    (app / "main.py").write_text(f'import os\nassert not set({keys!r}).intersection(os.environ)\nprint("PRIVATE_RAW_DATA")')
    opts = launch(app)
    with pytest.raises(Problem):
        api.run_agent_capture(**opts)
    with pytest.raises(Problem):
        api.run_agent_capture(**dict(opts, adapter="langchain"), approved=True)
    assert not api.agent_capture()
    api.run_agent_capture(**opts, approved=True)
    result = wait()
    assert result["problem"] is None and len(result["saved"]) == 1
    stored = api.trace(result["project"], result["saved"][0])
    assert stored["status"] == "ok" and stored["outcome"] == "unknown"
    assert stored["events"][0]["label"] == "Python process"
    assert stored["notes"] and SECRET not in json.dumps(stored)
    assert not (app / "__pycache__").exists()


def test_changed_after_preview_and_after_preparation(app, monkeypatch):
    opts = launch(app)
    script = app / "main.py"
    script.write_text("import langgraph")
    with pytest.raises(Problem):
        api.run_agent_capture(**opts, approved=True)

    def changed(self, command, cwd, env, limit):
        assert "-c" in command
        script.write_text("raise Exception()")
        return 0

    monkeypatch.setattr(capture._Capture, "execute", changed)
    api.run_agent_capture(**launch(app), approved=True)
    result = wait()
    assert not result["saved"] and "changed" in result["problem"]


def test_stop_preserves_unknown(app):
    (app / "main.py").write_text("import time\ntime.sleep(120)")
    run = api.run_agent_capture(**launch(app), approved=True)
    for _ in range(100):
        if api.agent_capture()["snapshot"]:
            break
        time.sleep(0.05)
    stopped = api.stop_agent_capture(run["id"])
    assert stopped["phase"] == "finished"
    assert stopped["snapshot"]["status"] == "unknown"
    assert all(not e.get("running") for e in stopped["snapshot"]["events"])


def test_split_retry_rejection_and_isolation(app):
    with pytest.raises(Problem):
        api.receive_agent_traces()
    receiver = api.receive_agent_traces(approved=True)
    with pytest.raises(Problem):
        api.receive_agent_traces(approved=True)
    with pytest.raises(Problem):
        api.stop_agent_capture("wrong")
    post(receiver, b"{}", 403, Authorization="Bearer incorrect")
    post(receiver, b"{}", 403, Origin="http://localhost")
    post(receiver, b"{}", 415, **{"Content-Type": "text/plain"})
    post(receiver, b"not json", 400)
    a = span(1, operation="invoke_agent", end=10)
    b = span(2, parentSpanId=a["spanId"], status=2, start=3, end=9)
    c = dict(a, traceId="ca" * 16)
    assert post(receiver, otlp([b, c])) == b"{}"
    post(receiver, otlp([a]))
    post(receiver, otlp([a]))
    post(receiver, otlp([dict(a, status={"code": 2})]), 400)
    state = api.agent_capture()
    assert state["traceCount"] == 2 and state["rejected"] == 2
    assert state["snapshot"]["events"][1]["parent"] == 0
    assert SECRET not in json.dumps(state)
    result = api.stop_agent_capture(receiver["id"])
    assert "key" not in result and len(result["saved"]) == 2
    assert api.stop_agent_capture(receiver["id"]) == result
    assert len(api.traces(result["project"])) == 2
    saved = api.trace(result["project"], result["saved"][1])
    assert saved["toolErrors"] == 1
    assert any("rejected" in note for note in saved["notes"])
    assert (
        SECRET.encode()
        not in (Path(result["project"]) / "eval/traces.sqlite3").read_bytes()
    )


def test_protobuf_export(app):
    from opentelemetry.proto.collector.trace.v1.trace_service_pb2 import (
        ExportTraceServiceRequest,
    )

    request = ExportTraceServiceRequest()
    step = request.resource_spans.add().scope_spans.add().spans.add()
    step.trace_id = bytes.fromhex("ab" * 16)
    step.span_id = bytes.fromhex("bc" * 8)
    step.name = SECRET
    step.start_time_unix_nano, step.end_time_unix_nano = 1, 10001
    step.attributes.add(key="openinference.span.kind").value.string_value = "LLM"
    step.attributes.add(key="llm.token_count.prompt").value.int_value = 100
    step.attributes.add(key="llm.token_count.completion").value.int_value = 15
    receiver = api.receive_agent_traces(approved=True)
    assert receiver["binary"]
    assert post(receiver, request.SerializeToString(), binary=True) == b""
    snapshot = api.stop_agent_capture(receiver["id"])["snapshot"]
    assert (snapshot["inputTokens"], snapshot["outputTokens"]) == (100, 15)
    assert snapshot["events"][0]["kind"] == "model"
    assert SECRET not in json.dumps(snapshot)


def test_openinference_file_and_redaction():
    t = span(5)
    t["attributes"] = [
        dict(key=k, value={"stringValue": v})
        for k, v in (
            ("tool.name", SECRET),
            ("openinference.span.kind", "TOOL"),
            ("input.value", SECRET),
        )
    ]
    result = parse_trace(otlp([t]))
    assert result["events"][0]["kind"] == "tool"
    assert SECRET not in json.dumps(result)
    t["attributes"].append(
        dict(key="gen_ai.operation.name", value={"stringValue": "chat"})
    )
    result = parse_trace(otlp([t]))
    assert result["events"][0]["kind"] == "other" and result["notes"]


def test_invalid_links_and_reporting():
    probe = Probe()

    def packet(key, parent):
        return json.dumps(
            dict(
                type="span",
                row=dict(
                    id=key,
                    parent=parent,
                    kind="tool",
                    status="error",
                    startMs=1,
                    durationMs=1,
                    running=False,
                    alias=SECRET,
                ),
            )
        )

    probe.receive(packet("2", "3"))
    with pytest.raises(ValueError):
        probe.receive(packet("3", "2"))
    assert SECRET not in json.dumps(probe.snapshot())
    receiver = Exports()
    raw = otlp([span(1)]).encode()
    receiver.receive(raw)
    receiver.receive(raw)
    assert receiver.size == len(raw)


def test_missing_destination_is_not_recreated(app):
    project = capture.projects.make("Test")["folder"]
    receiver = api.receive_agent_traces(project=project, approved=True)
    post(receiver, otlp([span(1)]))
    Path(project).rename(Path(project).with_name("Moved"))
    result = api.stop_agent_capture(receiver["id"])
    assert result["problem"] and not result["saved"]
    assert not Path(project).exists()


def test_source_names_are_opt_in_and_ephemeral(app):
    (app / "main.py").write_text("def private_lookup(): pass\nprivate_lookup()")
    opts = launch(app)
    with pytest.raises(Problem):
        api.run_agent_capture(**opts, approved=True, local_names=True)
    opts.pop("approval")
    plan = api.capture_preview(**opts, local_names=True)
    assert "private_lookup" not in json.dumps(plan)
    start = api.run_agent_capture(
        **opts, local_names=True, approval=plan["approval"], approved=True
    )
    assert start["symbols"] == {"1": "private_lookup"}
    result = wait()
    assert "private_lookup" not in json.dumps(result)
    assert (
        b"private_lookup"
        not in (Path(result["project"]) / "eval/traces.sqlite3").read_bytes()
    )


def test_probe_keeps_source_lines_out_of_snapshots():
    probe = Probe()
    probe.receive(
        json.dumps(
            dict(
                type="graph",
                nodes=[dict(id="2", label="Node 2", definition=14)],
                edges=[],
            )
        )
    )
    probe.receive(
        json.dumps(
            dict(
                type="span",
                row=dict(
                    id="2",
                    parent="1",
                    kind="tool",
                    status="error",
                    startMs=1,
                    durationMs=1,
                    running=False,
                    alias="Tool 1",
                    definition=27,
                ),
            )
        )
    )
    assert probe.lines == {"Node 2": 14, "Tool 1": 27}
    assert "definition" not in json.dumps(probe.snapshot(final=True))
