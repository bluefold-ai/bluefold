"""Exercise the paired fixtures with literal oracle commands, never a predictor."""

import json
import re
from collections import Counter, defaultdict

import pytest

from examples.improvement import (
    assistant,
    cli_acceptance43,
    cli_acceptance44,
    cli_benchmark_reader,
    cli_replication,
)
from examples.improvement import cli_acceptance45 as panel
from yoomi import benchmark


def _gold():
    return {k: c.task.action.split()[0] for k, c in panel._cases().items()}


def test_one_span_per_pair_with_no_grading_metadata_on_inputs():
    rows = panel.requests()
    cases = panel._cases()
    gold = _gold()
    assert len(rows) == len(cases) == 48
    assert len(set(gold.values())) == 21
    assert Counter(axis for axis, *_ in panel._PAIRS) == dict(
        action=6, object=6, state=6, goal=6
    )
    groups = defaultdict(set)
    for row in rows:
        assert row.keys() == {"id", "input"}
        k = row["id"]
        assert re.fullmatch(r"ind45-[0-9a-f]{16}", k)
        case = cases[k]
        assert (panel.cli._ROOT / case.task.source).is_file()
        assert "--" not in row["input"]
        assert gold[k] not in re.findall(r"\w+(?:-\w+)*", row["input"].lower())
        groups[case.group].add((case.axis, row["input"], gold[k]))
    recipes = panel._recipes()
    for i, (axis, frame, left, right) in enumerate(panel._PAIRS, 1):
        assert frame.count("{}") == 1
        assert left[0] != right[0]
        expected = {
            (axis, frame.format(text), recipes[key].action.split()[0])
            for text, key in (left, right)
        }
        assert len({cmd for _, _, cmd in expected}) == 2
        assert groups[f"contrast-{i:02}"] == expected
    rows[0].clear()
    assert panel.requests()[0]


def test_no_overlap_outside_deliberate_contrasts():
    rows = panel.requests()
    cases = panel._cases()
    groups = defaultdict(list)
    for row in rows:
        groups[cases[row["id"]].group].append(row)
    assert not benchmark.separation(groups)["nearPairs"]
    data = assistant.training_cases(include_validation=False)
    for earlier in (
        data["training"],
        data["development"],
        cli_benchmark_reader.requests(),
        cli_replication.requests(),
        cli_acceptance43.requests(),
        cli_acceptance44.requests(),
    ):
        assert not benchmark.separation(dict(previous=earlier, current=rows))[
            "nearPairs"
        ]


def test_all_gold_actions_run_in_clean_isolated_projects(tmp_path, monkeypatch):
    tmp_path = tmp_path / "caller"
    tmp_path.mkdir()
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("BLUEFOLD_HOME", str(tmp_path))
    prepare = panel._prepare
    roots = set()

    def observe(root, task, assets):
        assert root != tmp_path and root not in roots
        roots.add(root)
        return prepare(root, task, assets)

    monkeypatch.setattr(panel, "_prepare", observe)
    gold = _gold()
    cases = panel._cases()
    records = panel.evaluate(gold)
    assert len(roots) == len(records) == 48
    assert not list(tmp_path.iterdir()) and not any(root.exists() for root in roots)
    assert Counter(r["exitCode"] for r in records.values()) == {0: 43, 1: 5}
    assert records.keys() == gold.keys()
    for key, row in records.items():
        assert row["prediction"] == row["expected"] == gold[key]
        assert row["group"] == cases[key].group
        assert row["axis"] == cases[key].axis
        assert row["passed"] and row["stage"] == "passed"
        assert row["exitCode"] == row["expectedExit"]
    assert json.loads(json.dumps(records, allow_nan=False)) == records


def test_no_execution_until_all_commands_valid(monkeypatch):
    def unexpected(*args):
        pytest.fail("untrusted command reached fixture setup")

    monkeypatch.setattr(panel, "_prepare", unexpected)
    gold = _gold()
    key = list(gold)[-1]
    for invalid in (
        {},
        {**gold, key: "log /tmp/foo"},
        {**gold, key: ["log"]},
        dict(gold, unexpected="open"),
    ):
        with pytest.raises(ValueError, match="supported command"):
            panel.evaluate(invalid)
    wrong = panel.evaluate(dict.fromkeys(gold, "open"))
    assert all(
        r["stage"] == "routing" and not r["passed"] and r["exitCode"] is None
        for r in wrong.values()
    )


def test_unverified_output_cannot_pass(monkeypatch):
    def fake(root, action):
        assert action == "compare first.json second.json"
        return 0, dict(same=31)

    monkeypatch.setattr(panel.prior, "_launch", fake)
    key = next(
        k
        for k, c in panel._cases().items()
        if c.task.action == "compare first.json second.json"
    )
    choices = dict.fromkeys(_gold(), "open")
    choices[key] = "compare"
    row = panel.evaluate(choices)[key]
    assert row["exitCode"] == 0 and row["stage"] == "verification" and not row["passed"]


def test_changed_fixture_rejected_before_sql_or_inference(monkeypatch):
    monkeypatch.setitem(panel._EXTRA, "sql", (panel._EXTRA["sql"][0], "0" * 64))
    with pytest.raises(ValueError, match="Changed contrast fixture"):
        panel.requests()
    with pytest.raises(ValueError, match="Changed contrast fixture"):
        panel.evaluate(_gold())
