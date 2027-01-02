"""Exercise the new-source acceptance panel with controlled predictions only."""

import json
import re

import pytest

from examples.improvement import assistant, cli_benchmark_reader, cli_replication
from examples.improvement import cli_acceptance43 as panel
from yoomi import benchmark


def _gold():
    return {k: c.action.split()[0] for k, c in panel._cases().items()}


def test_only_opaque_inputs_are_released_and_sources_are_traceable():
    rows = panel.requests()
    assert len(rows) == len({row["id"] for row in rows}) == 20
    assert len(set(_gold().values())) == 13
    assert len(panel._catalog()) == 38
    for row in rows:
        assert set(row) == {"id", "input"}
        assert re.fullmatch(r"accept-\d\d", row["id"])
        label = _gold()[row["id"]]
        assert label not in re.findall(r"\w+(?:-\w+)*", row["input"].casefold())
        assert "--" not in row["input"]
        file, test = panel._cases()[row["id"]].source.split("::")
        source = (panel._ROOT / "tests" / file).read_text(encoding="utf-8")
        assert f"def {test}(" in source
    rows[0].clear()
    assert panel.requests()[0]["input"]


def test_no_exact_or_near_overlap_with_public_inputs():
    source = assistant.training_cases(include_validation=False)
    for previous in (
        source["training"],
        source["development"],
        cli_benchmark_reader.requests(),
        cli_replication.requests(),
    ):
        assert not benchmark.separation(
            dict(public=previous, acceptance=panel.requests())
        )["nearPairs"]


def test_correct_routes_complete_the_real_workflows_in_disposable_projects(
    tmp_path, monkeypatch
):
    caller = tmp_path / "caller"
    caller.mkdir()
    monkeypatch.chdir(caller)
    monkeypatch.setenv("HOME", str(caller))
    monkeypatch.setenv("BLUEFOLD_HOME", str(caller))
    marker = caller / "marker"
    marker.write_bytes(b"untouched")
    execute = panel.cli._execute
    actions = {}

    def observe(root, argv):
        assert root not in actions and root != caller
        actions[root] = argv
        return execute(root, argv)

    monkeypatch.setattr(panel.cli, "_execute", observe)
    truth = _gold()
    evidence = panel.evaluate(truth)
    assert set(evidence) == set(truth)
    assert list(actions.values()) == [
        [*c.action.split(), "--json"] for c in panel._CASES
    ]
    assert not any(root.exists() for root in actions)
    assert list(caller.iterdir()) == [marker]
    assert marker.read_bytes() == b"untouched"
    assert sum(r["exitCode"] != 0 for r in evidence.values()) == 7
    for key, row in evidence.items():
        assert row["prediction"] == row["expected"] == truth[key]
        assert row["passed"] is True and row["stage"] == "passed"
        assert row["exitCode"] == row["expectedExit"]
    assert json.loads(json.dumps(evidence, allow_nan=False)) == evidence


def test_invalid_panel_rejected_before_launch_and_misroutes_never_execute(monkeypatch):
    monkeypatch.setattr(panel.cli, "_execute", lambda *_: pytest.fail("launched"))
    truth = _gold()
    last = list(truth)[-1]
    for invalid in (
        {},
        {**truth, "extra": "open"},
        {**truth, last: truth[last] + " --help"},
        {**truth, last: ["open"]},
    ):
        with pytest.raises(ValueError, match="supported command"):
            panel.evaluate(invalid)
    wrong = {key: "open" for key in truth}
    rows = panel.evaluate(wrong)
    assert rows.keys() == wrong.keys()
    for row in rows.values():
        assert row["passed"] is False and row["stage"] == "routing"
        assert row["exitCode"] is None


def test_fixture_changes_block_collection_and_replay(monkeypatch):
    monkeypatch.setattr(panel.cli, "_execute", lambda *_: pytest.fail("launched"))
    monkeypatch.setattr(panel, "_FIXTURE_SHA", "0" * 64)
    with pytest.raises(ValueError, match="fixtures changed"):
        panel.requests()
    with pytest.raises(ValueError, match="fixtures changed"):
        panel.evaluate(_gold())


def test_exit_codes_alone_cannot_establish_success_or_safe_refusal(monkeypatch):
    def false_evidence(root, argv):
        if argv[0] == "notify":
            return 0, dict(
                source="local",
                read=False,
                level="warning",
                title="Warning",
                body="Paused",
            )  # no persisted notification
        if argv[0] == "carry-on":
            (root / "replacement").touch()
            return 1, dict(code="not_found", error="No improvement called improve-abcd")
        assert argv[0] == "check"
        return 1, dict(code="bad_input", error="unrelated error")

    monkeypatch.setattr(panel.cli, "_execute", false_evidence)
    chosen = {"notify", "carry-on", "check"}
    predictions = {k: cmd if cmd in chosen else "open" for k, cmd in _gold().items()}
    results = panel.evaluate(predictions)
    attempted = [row for row in results.values() if row["prediction"] in chosen]
    assert len(attempted) == len(chosen)
    for row in attempted:
        assert row["expectedExit"] == row["exitCode"]
        assert row["passed"] is False and row["stage"] == "verification"
