"""Replay the frozen routing decisions on CPU without calling Codex or MLX."""

import json
import subprocess
import sys
from collections import Counter
from pathlib import Path

from yoomi import api

ROOT = Path(__file__).resolve().parents[1] / "examples/inference/docs-assistant"
STUDY = ROOT / "comparison"


def test_challenge_is_disjoint_and_extends_command_coverage():
    earlier = [
        row
        for name in ("questions", "holdout", "holdout2")
        for row in json.loads((ROOT / f"{name}.json").read_text())
    ]
    challenge = json.loads((ROOT / "challenge.json").read_text())
    known = {a for _, a in earlier}
    assert len({q.strip().casefold() for q, _ in earlier + challenge}) == 96
    assert Counter(a for _, a in challenge if a in known) == {
        label: 2 for label in known
    }
    assert len({a for _, a in challenge if a not in known}) == 12


def test_paired_decisions_rescore_against_raw_observations():
    out = subprocess.check_output(
        [sys.executable, str(ROOT / "compare_codex.py"), "--check"],
        text=True,
        timeout=60,
    )
    runs = json.loads((STUDY / "decisions.json").read_text())["runs"]
    assert [r["arm"] for r in runs] == list("ABBAAB")
    assert out.count("0.5 6 of 6 missed []") == 6
    assert all(r["answer"]["calls"] == 1 for r in runs)


def test_history_changes_the_decision_and_keeps_the_new_failures(tmp_path):
    project = tmp_path / "project"
    subprocess.run(
        [
            sys.executable,
            str(ROOT / "challenge.py"),
            "--check",
            "--project",
            str(project),
        ],
        check=True,
        timeout=60,
    )
    report = json.loads((STUDY / "results.json").read_text())
    dev = report["development"]
    assert len(dev["priority"]) == 24
    assert (dev["last_only"], dev["selected"]) == ("1", "0.5")
    assert dev["policies"]["lookup"]["failed"] == ["NEW-12"]
    assert dev["policies"]["0.5"] == {"model_calls": 1, "failed": []}
    selected = report["challenge"][dev["selected"]]
    assert selected["calls"] == 6 and not selected["passed"]
    assert (selected["reuse"]["correct"], selected["reuse"]["regressed"]) == (24, 2)
    queue = [
        json.loads(line) for line in (project / "next.jsonl").read_text().splitlines()
    ]
    assert all(set(r) == {"id", "prompt"} for r in queue)
    assert len(queue) == len({r["id"] for r in queue}) == 96
    assert [r["id"] for r in queue[:12]] == report["unresolved"]
    assert set(dev["priority"]) <= {r["id"] for r in queue[:49]}
    assert api.regression_suite(project, "explicit-96")["inputs"] == queue
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "yoomi",
            "regression",
            "--project",
            str(project),
            "--baseline",
            "explicit-96",
            "--candidate",
            "routed-96",
            "--show-case-ids",
            "--json",
        ],
        text=True,
        capture_output=True,
        timeout=60,
    )
    gate = json.loads(result.stdout)
    assert result.returncode == 1 and gate["status"] == "failed"
    assert (gate["before"]["pass"], gate["after"]["pass"]) == (86, 84)
    assert next(i["caseIds"] for i in gate["issues"] if i["reason"] == "regressed") == [
        "TEST-16",
        "TEST-20",
    ]
