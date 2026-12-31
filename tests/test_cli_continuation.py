"""Check the second repair study against the previously published 144 answers."""

import json
import math
import subprocess
import sys
from collections import Counter
from pathlib import Path

import pytest

from yoomi import api

ROOT = Path(__file__).resolve().parents[1] / "examples/inference/docs-assistant"
SAVED = ROOT / "continuation"


def test_pairs_require_both_terms_and_credit_only_once(monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT))
    import auto_repair as loop

    def terms(*words):
        answer = dict(
            hypothesis="Use context", edits=[dict(command="log", aliases=list(words))]
        )
        return loop.edits(answer, allow_pairs=True)

    catalog = loop.index(terms("alpha+gamma", "beta+alpha"))
    assert loop.route("alpha", catalog) is None
    assert loop.route("gamma and beta", catalog) is None
    assert loop.route("beta alpha", catalog) == "log"
    assert loop.assistant.best_match("alpha beta gamma", **catalog)[1] == round(
        1.5 * math.log(38), 6
    )
    for bad in [
        "watch+watch",
        "ci+pipe",
        "without+creating",
        "a+b+c",
        "TEST-09",
        "foo()",
    ]:
        with pytest.raises(ValueError):
            terms(bad)
    with pytest.raises(ValueError):
        terms(*(f"alpha+{name}" for name in ("beta", "gamma", "delta", "echo", "foil")))


def test_validation_questions_are_new():
    old = json.loads((ROOT.parents[2] / "site/assets/cli-study.json").read_text())
    earlier = old["known"] + old["fresh"]
    new = json.loads((SAVED / "validation.json").read_text())
    commands = {r["expected"] for r in old["fresh"]}
    assert len(commands) == 24
    assert Counter(answer for _, answer in new) == {k: 3 for k in commands}
    prompts = [r["prompt"] for r in earlier] + [q for q, _ in new]
    assert len({q.strip().casefold() for q in prompts}) == 216


def test_replay_from_the_previous_queue(tmp_path):
    project = tmp_path / "run"
    queue = tmp_path / "previous.jsonl"
    order = json.loads((SAVED / "order.json").read_text())
    old = json.loads((ROOT.parents[2] / "site/assets/cli-study.json").read_text())
    questions = {r["id"]: r["prompt"] for r in old["known"] + old["fresh"]}
    queue.write_text(
        "".join(json.dumps(dict(id=k, prompt=questions[k])) + "\n" for k in order)
    )
    subprocess.run(
        [
            sys.executable,
            str(ROOT / "continue_repair.py"),
            "--check",
            "--project",
            str(project),
            "--queue",
            str(queue),
        ],
        check=True,
        timeout=90,
    )
    search = json.loads((SAVED / "search.json").read_text())
    trials = [t for r in search["rounds"] for t in r["trials"]]
    assert len(trials) == 18 and search["stop"] == "goal"
    assert [r.get("correct") for r in search["rounds"]] == [None, 139, 142, 144]
    assert "invalid" in search["rounds"][0]
    assert not trials[0]["accepted"] and len(trials[0]["regressed"]) == 3
    assert any(t["calls"] > 13 for t in trials)
    for t in trials:
        assert t["accepted"] == (
            bool(t["fixed"]) and not t["regressed"] and t["calls"] <= 13
        )
    summary = json.loads((SAVED / "report.json").read_text())
    dev = summary["development"]
    assert dev["vs_router"]["fixed"] == order[:17] and dev["calls"] == 9
    assert not dev["vs_router"]["regressed"] and dev["vs_router"]["status"] == "passed"
    test = summary["unseen"]
    assert test["calls"] == dict(model=72, router=21, repair=18)
    assert not test["cache_disagreements"] and test["full"] == test["reuse"]
    comparison = test["reuse"]["vs_router"]
    assert (comparison["before"], comparison["after"]) == (43, 46)
    assert comparison["fixed"] == ["VALID-30", "VALID-48", "VALID-70"]
    assert not comparison["regressed"] and comparison["status"] == "failed"
    assert summary["decision"] == "blocked"
    memory = api.regression_memory(
        project,
        "blind-model-full",
        [
            "blind-model-reuse",
            "blind-router-full",
            "blind-router-reuse",
            "blind-repair-full",
            "blind-repair-reuse",
        ],
    )
    rows = [
        json.loads(line) for line in (project / "next.jsonl").read_text().splitlines()
    ]
    assert all(set(r) == {"id", "prompt"} for r in rows)
    ids = [r["id"] for r in rows]
    assert len(set(ids)) == len(ids) == 216
    assert sorted(ids[:26]) == summary["next_failures"]
    priority = set(order[:73] + memory["priority"])
    assert set(ids[: len(priority)]) == priority
