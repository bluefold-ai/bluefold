"""Preview changes without copying logs. Save completed records only on explicit collection."""

import json
import os
from pathlib import Path

import pytest

from bluefold import api, trace_watch
from bluefold.engine import Problem
from bluefold.trace_readers import INCOMPLETE

START = '{"type":"turn.started"}\n'
MESSAGE = '{"type":"item.completed","item":{"id":"sensitive","type":"agent_message","text":"sensitive"}}\n'
END = '{"type":"turn.completed","usage":{"input_tokens":1,"output_tokens":4}}\n'
FAILED = '{"type":"turn.failed","error":{"message":"sensitive"}}\n'
CLAUDE = '{"type":"system","subtype":"init"}\n{"type":"result","subtype":"success","is_error":false,"result":"sensitive"}\n'
OTLP = json.dumps({"resourceSpans": [{"scopeSpans": [{"spans": [{"name": "sensitive", "traceId": "1" * 32, "spanId": "1" * 16}]}]}]}, indent=2)


def test_stateless_poll_hides_raw_content_and_follows_same_size_replacement(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("USERPROFILE", str(tmp_path))
    log = tmp_path / "sensitive.jsonl"
    log.write_text(START + MESSAGE + END)
    path = str(log)
    first = trace_watch.poll(None, "~/sensitive.jsonl")
    assert first["changed"] and first["trace"]["status"] == "ok" and "sensitive" not in json.dumps(first)
    project = tmp_path / "no writes"
    again = trace_watch.poll(str(project), path, first["cursor"])
    assert again == dict(cursor=first["cursor"], changed=False, trace=None)
    assert not project.exists()
    replacement = tmp_path / "next.jsonl"
    replacement.write_text((START + MESSAGE + END).replace('input_tokens":1', 'input_tokens":2'))
    before = log.stat()
    os.utime(replacement, ns=(before.st_atime_ns, before.st_mtime_ns))
    replacement.replace(log)
    changed = trace_watch.poll(None, path, first["cursor"])
    assert changed["changed"] and changed["cursor"] != first["cursor"] and changed["trace"]["inputTokens"] == 2
    log.write_bytes(b"")
    assert trace_watch.poll(None, path, changed["cursor"])["trace"] is None


def test_partial_first_record_multibyte_and_last_row(tmp_path):
    file = tmp_path / "log.jsonl"
    for text in ("", '{"type":"turn.st', '{\n  "resourceSpans": ['):
        file.write_text(text)
        assert trace_watch.poll(None, str(file))["trace"] is None
    prefix = START + MESSAGE + '{"type":"turn.failed","error":{"message":"'
    file.write_bytes(prefix.encode() + "✓".encode()[:2])
    partial = trace_watch.poll(None, str(file))
    assert partial["trace"]["status"] == "unknown" and INCOMPLETE in partial["trace"]["notes"]
    assert "sensitive" not in json.dumps(partial)
    file.write_bytes(b"\xef\xbb\xbf" + (prefix + '✓"}}').encode())
    assert trace_watch.poll(None, str(file), partial["cursor"])["trace"]["status"] == "error"


@pytest.mark.parametrize("bad", [b"\xff", b"not JSON: sensitive", b'{"sensitive":true}', b"x" * (trace_watch.LIMIT + 1)])
def test_no_payload_or_path_in_errors(tmp_path, bad):
    file = tmp_path / "sensitive.json"
    file.write_bytes(bad)
    with pytest.raises(Problem) as error:
        trace_watch.poll(None, str(file))
    assert "sensitive" not in json.dumps(error.value.as_dict())


def test_only_regular_absolute_paths(tmp_path):
    for path in (str(tmp_path), str(tmp_path / "sensitive"), "sensitive", "", "//server/sensitive", "~sensitive/out", None):
        with pytest.raises(Problem) as error:
            trace_watch.poll(None, path)
        assert "sensitive" not in json.dumps(error.value.as_dict())
    if os.name != "nt":
        pipe = tmp_path / "pipe"
        os.mkfifo(pipe)
        link = tmp_path / "symlink"
        link.symlink_to(pipe)
        for path in (pipe, link):
            with pytest.raises(Problem, match="regular"):
                trace_watch.poll(None, str(path))


@pytest.fixture
def collector(tmp_path, monkeypatch):
    path = tmp_path / "sensitive.jsonl"
    args = ["--project", str(tmp_path), "--path", str(path), "--name", "Support", "--version", "v1"]
    saved = []
    monkeypatch.setattr(api, "import_trace", lambda **kw: saved.append(kw))
    return path, args, saved


def test_collector_skips_baseline_then_saves_each_completed_turn_once(collector, monkeypatch, capsys):
    path, args, saved = collector
    old = START + END
    path.write_text(old)
    stream = old + START + MESSAGE
    done = stream + FAILED + START + END
    changes = iter([stream, stream + FAILED[:10], done, done, done + START, None, CLAUDE])

    def tick(interval):
        assert interval == 2
        try:
            value = next(changes)
        except StopIteration:
            raise KeyboardInterrupt from None
        if value is None:
            path.unlink()
        else:
            path.write_text(value)

    monkeypatch.setattr(trace_watch.time, "sleep", tick)
    assert trace_watch.main(args) == 0
    assert [s["text"] for s in saved] == [(START + MESSAGE + FAILED).strip(), old.strip(), CLAUDE.strip()]
    assert all(s["name"] == "Support" and s["version"] == "v1" and Path(s["project"]) == path.parent for s in saved)
    output = capsys.readouterr()
    assert "sensitive" not in output.out + output.err


def test_once_explicitly_collects_otlp_unset_and_skips_incomplete(collector):
    path, args, saved = collector
    for body in [OTLP, START + MESSAGE, '{"type":"result","is_error":false}\n']:
        path.write_text(body)
        assert trace_watch.main(args + ["--once"]) == 0
    assert [entry["text"] for entry in saved] == [OTLP]


def test_collector_hides_errors_and_refuses_invalid_intervals(collector, monkeypatch, capsys):
    path, args, saved = collector
    path.write_text(START + END)

    def fail(**kwargs):
        raise Problem("private sensitive text")

    monkeypatch.setattr(api, "import_trace", fail)
    assert trace_watch.main(args + ["--once"]) == 1
    output = capsys.readouterr()
    assert output.err and "sensitive" not in output.out + output.err
    for value in ("nan", "inf", "-1", "0", "0.01"):
        with pytest.raises(SystemExit):
            trace_watch.main(args + ["--interval", value])


def test_preview_then_explicit_save_checks_cursor_and_only_stores_redacted_trace(tmp_path):
    path = tmp_path / "sensitive.jsonl"
    project = tmp_path / "project"
    path.write_text(START + MESSAGE)
    old = api.poll_trace(str(path), project=str(project))
    path.write_text(START + MESSAGE + END)
    with pytest.raises(Problem, match="changed"):
        api.save_trace_snapshot(str(project), str(path), old["cursor"], "Support", "v1")
    assert not project.exists()
    fresh = api.poll_trace(str(path), old["cursor"])
    saved = api.save_trace_snapshot(str(project), str(path), fresh["cursor"], "Support", "v1")
    assert api.trace(str(project), saved["id"])["status"] == "ok"
    assert trace_watch.main(["--project", str(project), "--path", str(path), "--name", "Support", "--version", "v2", "--once"]) == 0
    assert [(s["name"], s["version"]) for s in api.traces(str(project))] == [("Support", "v2"), ("Support", "v1")]
    for file in project.rglob("*"):
        if file.is_file():
            assert b"sensitive" not in file.read_bytes()
