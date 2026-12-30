"""Replay Yoomi's bounded CLI repair study without Codex or MLX."""

import json
import subprocess
import sys
from collections import Counter
from pathlib import Path

import pytest

from yoomi import api

ROOT = Path(__file__).resolve().parents[1] / "examples/inference/docs-assistant"
SAVED = ROOT / "autopilot"


def test_independent_questions_cover_each_challenge_command_twice():
    earlier = [
        row
        for name in ("questions", "holdout", "holdout2", "challenge")
        for row in json.loads((ROOT / f"{name}.json").read_text())
    ]
    questions = json.loads((SAVED / "unseen.json").read_text())
    commands = {label for _, label in json.loads((ROOT / "challenge.json").read_text())}
    assert Counter(label for _, label in questions) == {c: 2 for c in commands}
    assert len({q.strip().casefold() for q, _ in earlier + questions}) == 144


def test_only_bounded_command_vocabulary_is_allowed(monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT))
    import auto_repair

    def proposal(*words, command="log"):
        return dict(
            hypothesis="Check synonyms",
            edits=[dict(command=command, aliases=list(words))],
        )

    assert auto_repair.edits(proposal("History", "history")) == {"log": ["history"]}
    bad = proposal("loss")
    bad["edits"] *= 2
    for value in (
        bad,
        proposal("loss history"),
        proposal("TEST-01"),
        proposal("exit()"),
        proposal(*["loss"] * 17),
        proposal("x", command="unknown"),
    ):
        with pytest.raises(ValueError):
            auto_repair.edits(value)


def test_reproduce_selection_gate_and_next_queue(tmp_path):
    project = tmp_path / "project"
    subprocess.run(
        [
            sys.executable,
            str(ROOT / "auto_repair.py"),
            "--check",
            "--project",
            str(project),
        ],
        check=True,
        timeout=90,
    )
    search = json.loads((SAVED / "search.json").read_text())
    assert search["stop"] == "goal" and not search["remaining"]
    assert [r["correct"] for r in search["rounds"]] == [94, 96]
    trials = [t for r in search["rounds"] for t in r["trials"]]
    assert len(trials) == 13
    assert len(trials[0]["fixed"]) == 12 and trials[0]["regressed"] == ["TEST-28"]
    assert not trials[0]["accepted"]
    for t in trials:
        assert t["accepted"] == (
            bool(t["fixed"]) and not t["regressed"] and t["calls"] <= 7
        )
    report = json.loads((SAVED / "report.json").read_text())
    assert report["decision"] == "blocked"
    dev = report["development"]
    assert dev["calls"] == 5
    assert dev["vs_router"]["status"] == dev["vs_model"]["status"] == "passed"
    assert len(dev["vs_router"]["fixed"]) == 12 and not dev["vs_router"]["regressed"]
    blind = report["unseen"]
    assert blind["calls"] == dict(model=48, router=9, repair=8)
    assert blind["full"] == blind["reuse"] and not blind["cache_disagreements"]
    result = blind["reuse"]["vs_router"]
    assert (result["before"], result["after"]) == (26, 31)
    assert result["status"] == "failed" and len(result["fixed"]) == 7
    assert result["regressed"] == ["BLIND-10", "BLIND-25"]
    queue = [
        json.loads(row) for row in (project / "next.jsonl").read_text().splitlines()
    ]
    assert all(set(row) == {"id", "prompt"} for row in queue)
    ids = [r["id"] for r in queue]
    assert len(ids) == len(set(ids)) == 144
    assert sorted(ids[:17]) == report["next_failures"]
    prior = api.regression_suite(project, "explicit-96")["inputs"]
    assert set(ids[17:73]) == {r["id"] for r in prior[:49]} | set(result["fixed"])


def test_selected_lookup_works_without_weights():
    question, expected = json.loads((ROOT / "challenge.json").read_text())[8]
    out = subprocess.check_output(
        [
            sys.executable,
            str(ROOT / "ask.py"),
            "--variant",
            "repaired",
            "--inspect",
            question,
        ],
        text=True,
        timeout=30,
    )
    assert json.loads(out) == {"source": "lookup", "reply": expected}
