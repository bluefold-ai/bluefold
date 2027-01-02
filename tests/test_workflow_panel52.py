"""Audit provenance and exercise the actual CLI without a learned predictor."""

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
    cli_frame45,
    cli_replication,
)
from examples.improvement import workflow_panel52 as panel
from yoomi import benchmark


def _gold():
    return {key: case.action.split()[0] for key, case in panel._cases().items()}


def test_metadata_excludes_retired_sources_families_and_workflows(monkeypatch):
    def forbidden(*args):
        pytest.fail("Metadata inspection must not open the panel or start a CLI")

    monkeypatch.setattr(panel, "requests", forbidden)
    monkeypatch.setattr(panel, "_launch", forbidden)
    current, history = panel.public_metadata(), panel.history_metadata()
    assert len(current) == 20
    assert len({r["workflow"] for r in current}) == len(current)
    assert len({r["source"] for r in current}) == 18
    assert Counter(Counter(r["family"] for r in current).values()) == {1: 10, 2: 5}
    fields = {"id", "family", "source", "workflow"}
    for row in current + history:
        assert row.keys() == fields
        assert all(re.fullmatch("[0-9a-f]{64}", row[k]) for k in ("family", "workflow"))
        file, _, name = row["source"].partition("::")
        path = panel.cli._ROOT / file
        assert path.is_file()
        if name:
            assert f"def {name}(" in path.read_text(encoding="utf-8")
    for field in fields:
        assert {r[field] for r in current}.isdisjoint(r[field] for r in history)
    # Changing prose alone must not make a retired action look independent.
    old = {r["workflow"] for r in history}
    for suite in (
        cli_acceptance43,
        cli_acceptance44,
        cli_acceptance45,
        cli_acceptance50,
    ):
        for case in suite._cases().values():
            task = getattr(case, "task", case)
            row = panel._metadata(
                "another-id",
                "another-family",
                "elsewhere",
                task.fixture,
                "  " + task.action,
            )
            assert row["workflow"] in old
    current[0].clear()
    history[0].clear()
    assert panel.public_metadata()[0] and panel.history_metadata()[0]


def test_no_command_hint_rewritten_prompt_or_near_duplicate():
    rows = panel.requests()
    assert [r["id"] for r in rows] == [r["id"] for r in panel.public_metadata()]
    gold = _gold()
    for r in rows:
        assert r.keys() == {"id", "input"}
        assert re.fullmatch("ind52-[0-9a-f]{16}", r["id"])
        assert "--" not in r["input"]
        assert gold[r["id"]] not in re.findall(r"\w+(?:-\w+)*", r["input"].lower())
    assert not benchmark.separation({r["id"]: [r] for r in rows})["nearPairs"]
    original = assistant.training_cases()
    templates = cli_frame45.split()
    prior = [
        *(original[name] for name in ("training", "development", "validation")),
        cli_benchmark_reader.requests(),
        cli_replication.requests(),
        cli_acceptance43.requests(),
        cli_acceptance44.requests(),
        cli_acceptance45.requests(),
        cli_acceptance50.requests(),
        templates["practice"],
        templates["probe"],
        cli_frame45.contextualize(templates["practice"]),
    ]
    for path in Path(panel.__file__).parent.glob("cli-*-check.json"):
        prior.append(json.loads(path.read_text(encoding="utf-8")))
    for previous in prior:
        assert not benchmark.separation(dict(previous=previous, current=rows))[
            "nearPairs"
        ]


def test_all_commands_and_expected_refusals_on_isolated_projects(tmp_path, monkeypatch):
    caller = tmp_path / "caller"
    caller.mkdir()
    monkeypatch.chdir(caller)
    monkeypatch.setenv("HOME", str(caller))
    monkeypatch.setenv("BLUEFOLD_HOME", str(caller))
    roots = set()
    prepare = panel._prepare

    def record(root, case):
        assert root != caller and root not in roots and not list(root.iterdir())
        roots.add(root)
        prepare(root, case)

    monkeypatch.setattr(panel, "_prepare", record)
    gold = _gold()
    records = panel.evaluate(gold)
    assert records.keys() == gold.keys()
    assert len(roots) == len(gold) and not any(root.exists() for root in roots)
    assert not list(caller.iterdir())
    assert Counter(row["exitCode"] for row in records.values()) == {0: 8, 1: 9, 2: 3}
    for meta in panel.public_metadata():
        key = meta["id"]
        row = records[key]
        assert row["stage"] == "passed" and row["passed"] is True
        assert row["expected"] == row["prediction"] == gold[key]
        assert row["exitCode"] == row["expectedExit"]
        assert row["group"] == row["family"] == meta["family"]
        assert row["source"] == meta["source"] and row["workflow"] == meta["workflow"]
    assert json.loads(json.dumps(records, allow_nan=False)) == records


def test_invalid_submissions_and_misroutes_never_prepare(monkeypatch):
    def forbidden(*args):
        pytest.fail("Must fail before preparing fixtures")

    monkeypatch.setattr(panel, "_prepare", forbidden)
    gold = _gold()
    last = list(gold)[-1]
    for bad in (
        None,
        {},
        dict(gold, extra="tools"),
        {**gold, last: "tools list"},
        {**gold, last: ["tools"]},
    ):
        with pytest.raises(ValueError, match="supported command"):
            panel.evaluate(bad)
    misses = panel.evaluate(dict.fromkeys(gold, "open"))
    assert all(
        r["stage"] == "routing" and r["exitCode"] is None and not r["passed"]
        for r in misses.values()
    )


def test_right_exit_codes_require_evidence_and_preserved_state(monkeypatch):
    cases = panel._cases()
    chosen = {
        k: c
        for k, c in cases.items()
        if c.fixture in {"retired", "invalid-name", "nested"}
    }
    gold = _gold()
    choices = {k: v if k in chosen else "open" for k, v in gold.items()}
    launch = panel._launch

    def corrupted(root, action):
        code, out = launch(root, action)
        if action.startswith("tools "):
            # Simulate a false deletion receipt.
            (root / ".yoomi/tools/trl-1").mkdir()
        elif action.startswith("computers "):
            (root / "unexpected").write_bytes(b"side effect")
        else:
            del out["series"]
        return code, out

    monkeypatch.setattr(panel, "_launch", corrupted)
    result = panel.evaluate(choices)
    for key, case in chosen.items():
        row = result[key]
        assert row["exitCode"] == case.exit
        assert row["stage"] == "verification" and not row["passed"]
