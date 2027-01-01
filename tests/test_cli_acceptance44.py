"""Check independent P44 fixtures without invoking a predictor."""

import json
import re
from collections import Counter

import pytest

from examples.improvement import (
    assistant,
    cli_acceptance43,
    cli_benchmark_reader,
    cli_replication,
)
from examples.improvement import cli_acceptance44 as panel
from yoomi import benchmark


def _gold():
    return {key: c.action.split()[0] for key, c in panel._cases().items()}


def test_inputs_hide_grading_metadata_and_cover_predeclared_groups():
    rows = panel.requests()
    assert len(rows) == len({r["id"] for r in rows}) == 40
    assert len(set(_gold().values())) == 20
    assert Counter(c.group for c in panel._CASES) == dict(
        comparison=12, training=12, control=16
    )
    assert len(panel._catalog()) == 38
    for row in rows:
        assert row.keys() == {"id", "input"}
        assert re.fullmatch(r"ind44-\d\d", row["id"])
        case = panel._cases()[row["id"]]
        assert (panel._ROOT / case.source).is_file()
        assert "--" not in row["input"]
        assert _gold()[row["id"]] not in re.findall(
            r"\w+(?:-\w+)*", row["input"].lower()
        )
    rows[0].clear()
    assert panel.requests()[0]["input"]


def test_new_requests_do_not_overlap_prior_public_panels_or_each_other():
    current = panel.requests()
    assert not benchmark.separation({r["id"]: [r] for r in current})["nearPairs"]
    data = assistant.training_cases(include_validation=False)
    for earlier in (
        data["training"],
        data["development"],
        cli_benchmark_reader.requests(),
        cli_replication.requests(),
        cli_acceptance43.requests(),
    ):
        assert not benchmark.separation(dict(prior=earlier, current=current))[
            "nearPairs"
        ]


def test_literal_actions_pass_in_real_isolated_projects(tmp_path, monkeypatch):
    tmp_path = tmp_path / "caller"
    tmp_path.mkdir()
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("BLUEFOLD_HOME", str(tmp_path))
    entry = panel._prepare
    projects = []

    def observe(root, case, assets):
        assert root != tmp_path and root not in projects
        projects.append(root)
        return entry(root, case, assets)

    monkeypatch.setattr(panel, "_prepare", observe)
    truth = _gold()
    records = panel.evaluate(truth)
    assert len(projects) == 40 and not any(p.exists() for p in projects)
    assert not list(tmp_path.iterdir())
    assert records.keys() == truth.keys()
    assert Counter(r["exitCode"] for r in records.values()) == {0: 31, 1: 7, 2: 1, 3: 1}
    for key, r in records.items():
        assert r["prediction"] == r["expected"] == truth[key]
        assert r["passed"] is True and r["stage"] == "passed"
        assert r["expectedExit"] == r["exitCode"]
        assert r["group"] == panel._cases()[key].group
    assert json.loads(json.dumps(records, allow_nan=False)) == records


def test_invalid_or_wrong_routes_never_launch(monkeypatch):
    monkeypatch.setattr(panel.cli, "_execute", lambda *_: pytest.fail("launched"))
    truth = _gold()
    last = list(truth)[-1]
    for bad in (
        {},
        dict(truth, extra="open"),
        {**truth, last: "open --help"},
        {**truth, last: ["open"]},
    ):
        with pytest.raises(ValueError, match="supported command"):
            panel.evaluate(bad)
    rows = panel.evaluate(dict.fromkeys(truth, "open"))
    assert rows.keys() == truth.keys()
    for r in rows.values():
        assert (
            r["passed"] is False and r["stage"] == "routing" and r["exitCode"] is None
        )


def test_changed_fixtures_prevent_prediction_and_grading(monkeypatch):
    monkeypatch.setattr(panel, "_DIGEST", "0" * 64)
    with pytest.raises(ValueError, match="Changed P44 assets"):
        panel.requests()
    with pytest.raises(ValueError, match="Changed P44 assets"):
        panel.evaluate(_gold())


def test_correct_command_and_exit_code_cannot_substitute_for_evidence(monkeypatch):
    def fake(root, action):
        if action.startswith("notify "):
            return 0, dict(
                level="success", title="Finished", body="Ready", source="local"
            )
        if action.startswith("split "):
            (root / "bad-write").touch()
            return 1, dict(code="bad_input", error="4 usable examples")
        assert action.startswith("compare ")
        return 0, dict(verdict="better")

    monkeypatch.setattr(panel, "_launch", fake)
    keys = {"ind44-01", "ind44-27", "ind44-35"}
    records = panel.evaluate(
        {k: v if k in keys else "open" for k, v in _gold().items()}
    )
    for k in keys:
        assert records[k]["exitCode"] == records[k]["expectedExit"]
        assert not records[k]["passed"] and records[k]["stage"] == "verification"
