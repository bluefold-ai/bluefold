"""Offline file comparisons preserve Verify's evidence rules and the caller's files."""

import json
import os
import tempfile

import pytest

from bluefold import api
from bluefold.engine import Problem
from bluefold.regression_inputs import score_files

ROW = dict(id="private-case", prompt="private-input", expected="private-answer", response="private-answer")
CHECK = dict(id="private-check", fingerprint="private-version", kind="state")
LIVE = dict(source="live", fingerprint="private-state", runId="private-run")


def write(path, *items):
    path.write_text("".join(json.dumps(item) + "\n" for item in items), encoding="utf-8")
    return path


def test_offline_matches_verify_without_touching_project_or_home(tmp_path, monkeypatch):
    tmp_path = tmp_path / "working-directory"
    tmp_path.mkdir()
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("BLUEFOLD_HOME", str(tmp_path / "no-home"))
    scratch = tmp_path / "private-temp"
    scratch.mkdir()
    monkeypatch.setattr(tempfile, "tempdir", str(scratch))
    one = dict(ROW, id="A", durationMs=120, generationMs=80, inputTokens=100, outputTokens=20, costUsd=0.01)
    two = dict(one, id="Receipt", prompt="Please process\n🚀", expected="Done ✓", response="Done ✓")
    base = [one, dict(two, response="pending")]
    next_run = [two, dict(one, response="private-failure", costUsd=0.03)]
    left = write(tmp_path / "private-base.jsonl", *base)
    right = tmp_path / "private-new.jsonl"
    right.write_bytes(("\ufeff\r\n" + "\r\n\r\n".join(json.dumps(t, ensure_ascii=False) for t in next_run)).encode())
    originals = {p: p.read_bytes() for p in (left, right)}
    card = score_files(str(left), right, deadline_ms=120, budget_usd=0.02)
    assert set(tmp_path.iterdir()) == {left, right, scratch}
    assert not list(scratch.iterdir())
    assert {p: p.read_bytes() for p in (left, right)} == originals
    assert card["fixed"] == card["regressed"] == 1
    assert {t["name"]: t["change"] for t in card["rows"]} == {"A": "regressed", "Receipt": "fixed"}
    assert "private-" not in json.dumps(card)
    project = tmp_path / "reference"
    api.import_agent_run(project, "baseline", base)
    api.import_agent_run(project, "candidate", next_run)
    desktop = api.agent_scorecard(project, "baseline", "candidate", deadline_ms=120, budget_usd=0.02)
    assert card["evidence"]["regressionStatus"] == "blocked"
    for key in ("status", "reasons"):
        assert card["evidence"][key] == desktop["evidence"][key]
    for key in ("cases", "before", "after", "limits", "excluded", "checkGaps", "unknown"):
        assert card[key] == desktop[key]


def test_keep_excluded_cases_on_both_sides(tmp_path):
    before = write(tmp_path / "a", ROW, dict(ROW, id="removed"), dict(ROW, id="input"), dict(ROW, id="label"))
    after = write(tmp_path / "b", ROW, dict(ROW, id="new"), dict(ROW, id="input", prompt="easier"),
                  dict(ROW, id="label", expected="changed"))
    card = score_files(before, after)
    assert (card["cases"], card["excluded"], card["evidence"]["status"]) == (1, 4, "incomplete")
    assert {t["name"]: t["change"] for t in card["rows"] if t["change"] != "same"} == {
        "input": "changed", "label": "changed", "new": "missing", "removed": "missing"}


def test_external_state_identity_and_simulated_runs(tmp_path):
    first = dict(ROW, check=CHECK, state=LIVE, verdict="fail")
    left = write(tmp_path / "baseline", first)
    right = tmp_path / "candidate"
    reused = score_files(left, write(right, dict(first, verdict="pass")), require_checks=True)
    assert reused["evidenceGaps"] == 1 and reused["rows"][0]["evidenceReason"] == "state_reused"
    assert "private-state" not in json.dumps(reused) and "private-version" not in json.dumps(reused)
    missing = score_files(left, write(right, ROW))
    assert missing["checkGaps"] == 1 and missing["fixed"] == 0
    assert score_files(write(left, ROW), right, require_checks=True)["unknown"] == 1
    simulated = dict(ROW, simulated=True)
    assert score_files(write(left, simulated), write(right, simulated))["evidence"]["status"] == "incomplete"


@pytest.mark.parametrize("rows", [
    [], [None], [ROW, ROW], [dict(ROW, id=" ")], [dict(ROW, expected=None)], [dict(ROW, response=1)],
    [dict(ROW, id="\ud800")], [dict(ROW, trial="private-id")], [dict(ROW, truncted=True)],
    [dict(ROW, simulated=1)], [dict(ROW, example=True)], [dict(ROW, durationMs=float("inf"))],
    [dict(ROW, verdict="private-invalid")], [dict(ROW, costUsd=-1)], [dict(ROW, outputTokens=True)],
    [dict(ROW, state=LIVE)], [dict(ROW, verdict="pass", check=dict(CHECK, other="private-text"))],
    [dict(ROW, capped=False, truncated=True)], [ROW, dict(ROW, id="second", simulated=True)],
    [{k: v for k, v in ROW.items() if k != "expected"}],
])
def test_invalid_candidate_does_not_leak_data_or_keep_temporary_files(tmp_path, monkeypatch, rows):
    scratch = tmp_path / "private-temp"
    scratch.mkdir()
    monkeypatch.setattr(tempfile, "tempdir", str(scratch))
    before = write(tmp_path / "private-a", ROW)
    after = write(tmp_path / "private-b", *rows)
    with pytest.raises(Problem, match="Candidate|candidate") as exc:
        score_files(before, after)
    assert "private-" not in json.dumps(exc.value.as_dict())
    assert not list(scratch.iterdir())


@pytest.mark.parametrize("raw", [
    b'{"prompt":"private-\xff"}', b'{"private-":', b'{"value":NaN}', b'{"value":-Infinity}',
    b'{"id":"private-id","id":"other"}', b'{"check":{"kind":"reply","kind":"other"}}',
    b"[" * 5000 + b"]" * 5000,
])
def test_invalid_json_identifies_only_side_and_physical_line(tmp_path, raw):
    path = tmp_path / "private-input"
    path.write_bytes(b"\r\n\n" + raw)
    with pytest.raises(Problem, match="Baseline line 3") as exc:
        score_files(path, tmp_path / "unused")
    assert "private-" not in str(exc.value)


def test_bounds_and_file_identity(tmp_path):
    path = write(tmp_path / "private-file", ROW)
    other = tmp_path / "private-alias"
    for wrong in (tmp_path / "private-missing", tmp_path):
        with pytest.raises(Problem, match="baseline") as exc:
            score_files(wrong, path)
        assert "private-" not in str(exc.value)
    other.hardlink_to(path)
    with pytest.raises(Problem, match="separate"):
        score_files(path, other)
    other.unlink()
    other.write_bytes(b" " * (8 * 1024 * 1024 + 1))
    with pytest.raises(Problem, match="8 MiB"):
        score_files(other, path)
    other.write_text((json.dumps(ROW) + "\n") * 5001)
    with pytest.raises(Problem, match="5,000"):
        score_files(other, path)


@pytest.mark.skipif(not hasattr(os, "mkfifo"), reason="Named pipes require POSIX")
def test_pipe_cannot_hang_the_reader(tmp_path):
    path = tmp_path / "input"
    os.mkfifo(path)
    with pytest.raises(Problem, match="regular"):
        score_files(path, tmp_path / "candidate")


def test_temporary_storage_errors_are_private(tmp_path, monkeypatch):
    def unavailable(*args, **kwargs):
        raise OSError("private-path")

    monkeypatch.setattr(tempfile, "TemporaryDirectory", unavailable)
    with pytest.raises(Problem, match="workspace") as exc:
        score_files(tmp_path / "private-a", tmp_path / "private-b")
    assert "private-" not in str(exc.value)
