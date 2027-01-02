"""Independently exercise every approved action without a predictor."""

import json
import re
from collections import Counter
from pathlib import Path

import pytest

from examples.improvement import (
    assistant,
    cli_acceptance43,
    cli_acceptance44,
    cli_acceptance45,
    cli_acceptance50,
    cli_benchmark_reader,
    cli_demos47,
    cli_frame45,
    cli_replication,
)
from examples.improvement import fresh56 as panel
from yoomi import benchmark, workflow_validation


def _gold():
    return {k: v.action.split()[0] for k, v in panel._cases().items()}


def test_opaque_metadata_has_distinct_sources_and_workflows(monkeypatch):
    monkeypatch.setattr(panel, "requests", lambda: pytest.fail("opened requests"))
    meta = panel.public_metadata()
    history = panel.previous.history_metadata() + panel.previous.public_metadata()
    audit = workflow_validation.audit(history, meta)
    assert audit["eligible"] and audit["distinct"] == dict(
        id=22, source=22, workflow=22, family=16
    )
    for row in meta:
        assert row.keys() == {"id", "source", "workflow", "family"}
        file, name = row["source"].split("::")
        assert f"def {name}(" in (panel.cli._ROOT / file).read_text(encoding="utf-8")


def test_no_leaked_commands_or_repeated_requests():
    rows = panel.requests()
    assert [r["id"] for r in rows] == [m["id"] for m in panel.public_metadata()]
    gold = _gold()
    for r in rows:
        assert r.keys() == {"input", "id"} and re.fullmatch(
            "ind56-[0-9a-f]{16}", r["id"]
        )
        assert "--" not in r["input"] and gold[r["id"]] not in re.findall(
            r"\w+(?:-\w+)*", r["input"].lower()
        )
    assert not benchmark.separation({r["id"]: [r] for r in rows})["nearPairs"]
    data = assistant.training_cases()
    split = cli_frame45.split()
    for prior in (
        data["training"],
        data["development"],
        data["validation"],
        cli_demos47.demos(),
        cli_replication.requests(),
        cli_benchmark_reader.requests(),
        cli_acceptance43.requests(),
        cli_acceptance44.requests(),
        cli_acceptance45.requests(),
        cli_acceptance50.requests(),
        split["practice"],
        split["probe"],
        cli_frame45.contextualize(split["practice"]),
        panel.previous.requests(),
        *(
            json.loads(p.read_text(encoding="utf-8"))
            for p in Path(panel.__file__).parent.glob("cli-*-check.json")
        ),
    ):
        assert not benchmark.separation(dict(history=prior, new=rows))["nearPairs"]


def test_executions_verify_outputs_and_state_without_touching_callers(
    tmp_path, monkeypatch
):
    caller = tmp_path / "caller"
    caller.mkdir()
    monkeypatch.chdir(caller)
    monkeypatch.setenv("BLUEFOLD_HOME", str(caller))
    monkeypatch.setenv("HOME", str(caller))
    results = panel.evaluate(_gold())
    assert not list(caller.iterdir())
    assert Counter(row["exitCode"] for row in results.values()) == {0: 18, 1: 4}
    for meta in panel.public_metadata():
        row = results[meta["id"]]
        assert row["passed"] is True and row["stage"] == "passed"
        assert row["group"] == row["family"] == meta["family"]
        assert row["prediction"] == row["expected"]
        assert row["exitCode"] == row["expectedExit"]
        assert row["source"] == meta["source"] and row["workflow"] == meta["workflow"]
    assert results == json.loads(json.dumps(results, allow_nan=False))


def test_invalid_and_incorrect_choices_do_not_start_cli(monkeypatch):
    monkeypatch.setattr(panel, "_prepare", lambda *_: pytest.fail("prepared fixture"))
    gold = _gold()
    for bad in (
        None,
        {},
        dict(gold, extra="tools"),
        {**gold, next(iter(gold)): "run --unsafe"},
    ):
        with pytest.raises(ValueError, match="supported command"):
            panel.evaluate(bad)
    miss = panel.evaluate(dict.fromkeys(gold, "open"))
    assert all(
        not row["passed"] and row["stage"] == "routing" and row["exitCode"] is None
        for row in miss.values()
    )


def test_zero_exit_code_does_not_override_damaged_state(monkeypatch):
    key = next(k for k, v in panel._cases().items() if v.fixture == "half-epoch")
    choices = dict.fromkeys(_gold(), "open")
    choices[key] = _gold()[key]
    launch = panel._launch

    def tamper(root, command):
        recorded = launch(root, command)
        (root / "runs/run-0001/job.json").write_text("{}")
        return recorded

    monkeypatch.setattr(panel, "_launch", tamper)
    row = panel.evaluate(choices)[key]
    assert row["exitCode"] == 0 and not row["passed"] and row["stage"] == "verification"
