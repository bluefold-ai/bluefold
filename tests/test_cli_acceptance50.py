"""Independent fixture checks with literal commands and no model predictions."""

import json
import re
from collections import Counter, defaultdict
from pathlib import Path

import pytest

from examples.improvement import (
    assistant,
    cli_acceptance43,
    cli_acceptance44,
    cli_acceptance45,
    cli_benchmark_reader,
    cli_frame45,
    cli_grade45,
    cli_replication,
)
from examples.improvement import cli_acceptance50 as panel
from yoomi import benchmark


def _gold():
    return {k: c.task.action.split()[0] for k, c in panel._cases().items()}


def test_four_axes_two_distinct_commands_and_no_target_tokens():
    rows = panel.requests()
    cases = panel._cases()
    gold = _gold()
    assert len(rows) == len(cases) == 48
    assert len(set(gold.values())) == 29
    assert Counter(axis for axis, *_ in panel._PAIRS) == {
        k: 6 for k in cli_grade45.AXES
    }
    groups = defaultdict(list)
    for row in rows:
        assert row.keys() == {"id", "input"}
        key = row["id"]
        case = cases[key]
        assert re.fullmatch(r"ind50-[0-9a-f]{16}", key)
        assert (panel.cli._ROOT / case.task.source).is_file()
        assert "--" not in row["input"]
        groups[case.group].append((case.axis, row["input"], gold[key]))
    assert len(groups) == 24
    for i, (axis, frame, a, b) in enumerate(panel._PAIRS, 1):
        group = groups[f"pair50-{i:02}"]
        assert frame.count("{}") == 1
        assert len(group) == 2 and {row[0] for row in group} == {axis}
        assert {row[1] for row in group} == {frame.format(a[0]), frame.format(b[0])}
        labels = {row[2] for row in group}
        assert len(labels) == 2
        for _, text, _ in group:
            assert labels.isdisjoint(re.findall(r"\w+(?:-\w+)*", text.lower()))
    rows[0].clear()
    assert panel.requests()[0]


def test_separated_from_training_development_templates_and_retired_panels():
    rows = panel.requests()
    cases = panel._cases()
    groups = defaultdict(list)
    for row in rows:
        groups[cases[row["id"]].group].append(row)
    assert not benchmark.separation(groups)["nearPairs"]
    originals = assistant.training_cases()
    templates = cli_frame45.split()
    earlier = [
        originals["training"],
        originals["development"],
        originals["validation"],
        cli_benchmark_reader.requests(),
        cli_replication.requests(),
        cli_acceptance43.requests(),
        cli_acceptance44.requests(),
        cli_acceptance45.requests(),
        templates["practice"],
        templates["probe"],
        cli_frame45.contextualize(templates["practice"]),
    ]
    for path in Path(panel.__file__).parent.glob("cli-*-check.json"):
        earlier.append(json.loads(path.read_text()))
    for old in earlier:
        assert not benchmark.separation(dict(previous=old, current=rows))["nearPairs"]


def test_oracle_executes_all_requests_and_supports_paired_grading(
    tmp_path, monkeypatch
):
    caller = tmp_path / "caller"
    caller.mkdir()
    monkeypatch.chdir(caller)
    monkeypatch.setenv("HOME", str(caller))
    monkeypatch.setenv("BLUEFOLD_HOME", str(caller))
    roots = set()
    prepare = panel._prepare

    def record(root, task, assets):
        assert root != caller and root not in roots
        roots.add(root)
        prepare(root, task, assets)

    monkeypatch.setattr(panel, "_prepare", record)
    gold = _gold()
    result = panel.evaluate(gold)
    assert len(roots) == 48 and not list(caller.iterdir())
    assert not any(r.exists() for r in roots)
    assert Counter(row["exitCode"] for row in result.values()) == {0: 36, 1: 12}
    assert all(row["passed"] for row in result.values())
    assert json.loads(json.dumps(result, allow_nan=False)) == result
    grade = cli_grade45.report(
        dict.fromkeys(cli_grade45.ARMS, gold),
        {arm: dict(totalMs=1) for arm in cli_grade45.ARMS},
        dict.fromkeys(cli_grade45.ARMS, result),
    )
    assert grade["scores"]["selected"]["complete"] == 24
    assert grade["decision"] == "no_group_gain"


def test_invalid_submissions_and_incorrect_routes_never_execute(monkeypatch):
    def unexpected(*args):
        pytest.fail("No fixture may be prepared")

    monkeypatch.setattr(panel, "_prepare", unexpected)
    gold = _gold()
    last = list(gold)[-1]
    for choices in [
        None,
        {},
        {**gold, last: "ask hello"},
        {**gold, last: ["ask"]},
        dict(gold, extra="ask"),
    ]:
        with pytest.raises(ValueError, match="supported command"):
            panel.evaluate(choices)
    misses = panel.evaluate(dict.fromkeys(gold, "open"))
    assert all(
        row["stage"] == "routing" and row["exitCode"] is None and not row["passed"]
        for row in misses.values()
    )


def test_exit_status_alone_cannot_pass(monkeypatch):
    def fake(root, action):
        if action.startswith("compare "):
            return 0, dict(better=1, worse=0)
        return 0, dict(results=[None])

    monkeypatch.setattr(panel.harness, "_launch", fake)
    choices = dict.fromkeys(_gold(), "open")
    for key, case in panel._cases().items():
        if case.task.group == "gym":
            choices[key] = case.task.action.split()[0]
    rows = panel.evaluate(choices)
    assert sum(r["stage"] == "verification" for r in rows.values()) == 2
    assert not any(r["passed"] for r in rows.values())


def test_refusal_must_match_specific_error_without_mutating_project(tmp_path):
    task = panel._recipes()["trainer.run"]
    error = dict(code="not_supported", error="cannot be started here")
    assert not panel._verify(tmp_path, task, {}, 1, dict(error, code="file_error"))
    assert not panel._verify(tmp_path, task, {}, 1, dict(error, error="unrelated"))
    assert not panel._verify(tmp_path, task, {}, 0, error)
    (tmp_path / "unexpected").touch()
    assert not panel._verify(tmp_path, task, {}, 1, error)
