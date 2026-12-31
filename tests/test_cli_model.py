"""Reproduce the CLI model comparison from the frozen traces without MLX."""

import json
import re
import subprocess
import sys
from collections import Counter
from pathlib import Path

import pytest

from yoomi import api

ROOT = Path(__file__).resolve().parents[1] / "examples/inference/docs-assistant"
DATA = ROOT / "model-study"


def read(name):
    return json.loads((DATA / name).read_text(encoding="utf-8"))


def test_training_development_and_fresh_are_disjoint():
    train = read("practice.json")
    dev = read("development.json")
    fresh = read("independent.json")
    labels = {r["expected"] for r in dev}
    assert len(dev) == 216 and len(labels) == 24
    assert Counter(y for _, y in fresh) == {k: 4 for k in labels}
    commands = (ROOT / "commands.txt").read_text().split("\n\n")[1].splitlines()
    assert Counter(y for _, y in train) == {line.split(":")[0]: 6 for line in commands}
    prompts = [q for q, _ in train + fresh] + [r["prompt"] for r in dev]
    assert len({re.sub(r"\W+", "", q.casefold()) for q in prompts}) == 540
    assert [r["id"] for r in dev if r["expected"] != r["after"]] == [
        r["id"] for r in dev[:26]
    ]
    assert sum(r["afterCall"] for r in dev) == 27
    assert sum(r["afterCall"] for r in dev[:26]) == 13
    assert all(r["expected"] != r["model"] for r in dev[:26])


def test_held_out_labels_do_not_affect_predictions(monkeypatch):
    np = pytest.importorskip("numpy")
    monkeypatch.syspath_prepend(str(ROOT))
    import command_head as head

    labels = [r["expected"] for r in read("development.json")]
    folds = head.folds(labels)
    assert Counter(folds) == {i: 36 for i in range(6)}
    for label in set(labels):
        counts = Counter(folds[np.asarray(labels) == label])
        assert len(counts) == 6 and len(set(counts.values())) == 1
    x = np.random.default_rng(1).normal(size=(8, 2, 5))
    assignment = np.array([-1, -1, 0, 1, 2, 3, 4, 5])
    targets = np.eye(2)[np.arange(8) % 2]
    first = head.cross_validate(x, targets, assignment, "both")
    targets[2] = [0, 1]
    after = head.cross_validate(x, targets, assignment, "both")
    for k in first:
        np.testing.assert_array_equal(first[k][0], after[k][0])
    assert head.decide(np.array([[0.0, 0.05], [0.125, 0.0]]), 0.1).tolist() == [-1, 0]


def test_replay_preserves_unseen_regression_and_open_queue(tmp_path):
    project = tmp_path / "model"
    subprocess.run(
        [sys.executable, str(ROOT / "check_model.py"), "--project", str(project)],
        check=True,
        timeout=90,
    )
    record = read("selection.json")
    trial = next(t for t in record["trials"] if t["name"] == record["selected"])
    assert record["grid_size"] == 1386
    assert (trial["correct"], trial["fixes"], trial["regressions"], trial["calls"]) == (
        211,
        21,
        0,
        436,
    )
    assert record["refit"]["report"]["after"] == 216
    assert record["refit"]["report"]["status"] == "passed"
    assert len(record["refit"]["report"]["fixed"]) == 26
    assert [t["correct"] for t in read("adapters.json")["runs"]] == [59, 159]
    assert read("adapters.json")["mode"] == "training_loop"
    summary = read("report.json")
    fresh = summary["independent"]
    result = fresh["reuse"]
    assert not fresh["cache_disagreements"] and fresh["full"] == result
    assert (result["before"], result["after"], len(result["fixed"])) == (61, 84, 24)
    assert result["regressed"] == ["MODEL-69"] and summary["decision"] == "blocked"
    assert (result["head_calls"], result["router_calls"], result["deferred"]) == (
        197,
        17,
        16,
    )
    queue = [
        json.loads(line) for line in (project / "next.jsonl").read_text().splitlines()
    ]
    assert len({r["id"] for r in queue}) == 312
    assert all(set(r) == {"id", "prompt"} for r in queue)
    assert sorted(r["id"] for r in queue[:12]) == summary["next_failures"]
    memory = api.regression_memory(project, "previous-312", ["candidate-312"])
    assert sorted(memory["unresolved"]) == summary["next_failures"]
