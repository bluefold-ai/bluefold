"""The research worker handles trusted local templates, never remote code."""

import json
import sys

import pytest

from bluefold.engine import Problem
from yoomi import research_worker as worker

isolated = pytest.mark.skipif(
    not worker.supported(), reason="Requires the macOS research sandbox"
)
ECHO = "def run(row): return row"


def test_no_unisolated_fallback(monkeypatch):
    monkeypatch.setattr(sys, "platform", "unsupported")
    monkeypatch.setattr(
        worker.subprocess, "Popen", lambda *a, **k: pytest.fail("No fallback")
    )
    assert not worker.supported()
    with pytest.raises(Problem, match="sandbox"):
        worker._run(ECHO, {})


@pytest.mark.parametrize("value", [0, True, -1, 61, float("nan"), None])
def test_timeout_must_be_bounded(value):
    with pytest.raises(Problem, match="timeout"):
        worker._run(ECHO, {}, timeout=value)


def test_input_is_bounded_before_launch(monkeypatch):
    monkeypatch.setattr(worker, "_IO_LIMIT", 256)
    with pytest.raises(Problem, match="input"):
        worker._run(ECHO, {"text": "x" * 256})
    with pytest.raises(Problem, match="short"):
        worker._run("✓" * (worker._SOURCE_LIMIT // 2), {})
    with pytest.raises(Problem, match="object"):
        worker._run(ECHO, [])
    with pytest.raises(Problem, match="finite"):
        worker._run(ECHO, {"score": float("inf")})


@isolated
def test_large_unicode_packet_runs_in_fresh_python(monkeypatch):
    monkeypatch.setenv("EXPERIMENT_SECRET", "private")
    rows = ["Hello ✓", "fake code'); raise RuntimeError()", "x" * 100_000]
    program = """
def run(data):
    import os, sys
    return dict(rows=data["rows"], answer=math.sqrt(4),
                isolated=sys.flags.isolated, noSite=sys.flags.no_site,
                env=dict(os.environ))
"""
    assert worker._run(program, {"rows": rows}) == dict(
        rows=rows, answer=2, isolated=1, noSite=1, env={}
    )


@isolated
def test_kernel_denies_reads_writes_and_network(tmp_path, monkeypatch):
    # Preload socket for this test only. A missing module should not count as
    # evidence that the sandbox prevents opening a socket.
    monkeypatch.setattr(worker, "_BOOT", "import socket\n" + worker._BOOT)
    source = tmp_path / "source"
    source.write_text("private")
    destination = tmp_path / "destination"
    program = """
def run(row):
    import socket
    denied = []
    for action in [lambda: open(row["source"]), lambda: open(row["dest"], "w"),
                   lambda: socket.socket().bind(("127.0.0.1", 0))]:
        try:
            action()
        except PermissionError:
            denied.append(True)
    return {"denied": len(denied)}
"""
    data = {"source": str(source), "dest": str(destination)}
    assert worker._run(program, data) == {"denied": 3}
    assert not destination.exists()


@isolated
def test_worker_rejects_failed_or_invalid_output():
    for body in (
        "raise RuntimeError(row)",
        "return []",
        'return {"x": math.nan}',
        "print(row); return row",
    ):
        with pytest.raises(Problem) as caught:
            worker._run("def run(row): " + body, {"name": "private"})
        assert "private" not in json.dumps(caught.value.as_dict())


@isolated
def test_sandbox_failure_disallows_execution(monkeypatch):
    monkeypatch.setattr(
        worker, "_BOOT", worker._BOOT.replace("(version 1)", "(version 99)")
    )
    with pytest.raises(Problem, match="sandbox"):
        worker._run(ECHO, {})


@isolated
def test_output_and_time_limits(monkeypatch):
    monkeypatch.setattr(worker, "_IO_LIMIT", 512)
    with pytest.raises(Problem, match="result within"):
        worker._run('def run(row): return {"data": "x" * 1000000}', {})
    with pytest.raises(Problem, match="time or memory"):
        worker._run("def run(row): import time; time.sleep(5)", {}, timeout=0.2)
    assert worker._run(ECHO, {"ok": True}) == {"ok": True}
