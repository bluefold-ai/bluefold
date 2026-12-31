"""Offline checks for the CLI assistant experiment. No weights or Metal required."""

import hashlib
import json
import re
import shutil
import subprocess
import sys
from collections import Counter
from pathlib import Path

from yoomi import api

ROOT = Path(__file__).resolve().parents[1] / "examples/inference/docs-assistant"


def test_held_out_cases_and_vocabulary():
    catalog = re.findall(r"^([a-z-]+): ", (ROOT / "commands.txt").read_text(), re.M)
    commands = re.findall(r"^    (\S+) +", (ROOT / "help.txt").read_text(), re.M)
    assert sorted(catalog) == sorted(commands)
    dev = json.loads((ROOT / "questions.json").read_text())
    labels = Counter(label for _, label in dev)
    questions = {q for q, _ in dev}
    plan = (ROOT / "plan.md").read_text()
    for filename in ("holdout.json", "holdout2.json"):
        raw = (ROOT / filename).read_text().encode()
        assert hashlib.sha256(raw).hexdigest() in plan
        cases = json.loads(raw)
        assert Counter(label for _, label in cases) == labels + labels
        for question, _ in cases:
            assert question not in questions
            questions.add(question)


def test_cli_assistant_end_to_end(tmp_path):
    project = tmp_path / "assistant"
    subprocess.run(
        [
            sys.executable,
            str(ROOT / "followup.py"),
            "--check",
            "--project",
            str(project),
        ],
        check=True,
        timeout=60,
    )
    report = json.loads((ROOT / "runs/report.json").read_text())
    assert report["dev"]["base"]["diagnosis"] == "answer_mismatch"
    assert report["dev"]["base"]["correct"] == 9
    first = report["first"]["retrieval"]
    assert first["reuse"]["status"] == "passed"
    assert first["mismatches"] == ["NEW-05"] and not first["passed"]
    assert all(report[s]["explicit"]["passed"] for s in ("dev", "first", "fresh"))
    assert report["fresh"]["lookup"]["correct"] == 24
    for mode in ("full", "reuse"):
        card = api.agent_scorecard(project, "fresh-base", "fresh-explicit-" + mode)
        assert (card["cases"], card["fixed"], card["regressed"]) == (24, 11, 0)


def test_cache_disagreement_stops_before_holdout(tmp_path):
    runs = tmp_path / "runs"
    runs.mkdir()
    for path in (ROOT / "runs").glob("dev-*.json"):
        shutil.copyfile(path, runs / path.name)
    file = runs / "dev-retrieval.json"
    data = json.loads(file.read_text())
    data["rows"][0]["reuse_ids"][0] += 1
    file.write_text(json.dumps(data))
    result = subprocess.run(
        [sys.executable, str(ROOT / "followup.py"), "--check", str(runs)],
        text=True,
        capture_output=True,
        timeout=60,
    )
    assert (
        result.returncode and "Stop before opening the first holdout" in result.stderr
    )
