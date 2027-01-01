"""Verify the selection pool without consulting any independent target."""

from collections import Counter

import pytest

from examples.improvement import (
    assistant,
    cli_acceptance43,
    cli_acceptance44,
    cli_acceptance45,
    cli_acceptance50,
    cli_benchmark_reader,
    cli_replication,
    pool56,
)
from yoomi import benchmark, workflow_validation


def test_metadata_and_splits_without_execution(monkeypatch):
    monkeypatch.setattr(
        pool56.panel, "_launch", lambda *_: pytest.fail("executed before selection")
    )
    rows = pool56.pool()
    assert len(rows) == 40
    assert Counter(r["split"] for r in rows) == {"train": 20, "dev": 20}
    splits = {s: [r for r in rows if r["split"] == s] for s in ("train", "dev")}
    for subset in splits.values():
        targets = Counter(r["expected"] for r in subset)
        assert all(targets[n] == 4 for n in ("new", "import", "tools"))
    for row in rows:
        file, _, method = row["source"].partition("::")
        if method:
            source = (pool56.panel.cli._ROOT / file).read_text(encoding="utf-8")
            assert f"def {method}(" in source
        else:
            assert file.startswith("yoomi ") and " --help" in file
    history = pool56.panel.history_metadata() + pool56.panel.public_metadata()
    assert workflow_validation.audit(history, rows)["eligible"]
    assert workflow_validation.audit(splits["train"], splits["dev"])["eligible"]
    assert benchmark.separation(splits)["nearPairs"] == 0
    original = assistant.training_cases()
    for source in [
        *(original[n] for n in ("training", "development", "validation")),
        cli_benchmark_reader.requests(),
        cli_replication.requests(),
        cli_acceptance43.requests(),
        cli_acceptance44.requests(),
        cli_acceptance45.requests(),
        cli_acceptance50.requests(),
        pool56.panel.requests(),
    ]:
        assert not benchmark.separation(dict(public=source, additional=rows))[
            "nearPairs"
        ]


def test_all_public_workflows_run_with_matching_effects(monkeypatch, tmp_path):
    caller = tmp_path / "caller"
    caller.mkdir()
    monkeypatch.chdir(caller)
    roots = set()
    setup = pool56._setup

    def record(root, kind):
        assert root != caller and root not in roots
        roots.add(root)
        setup(root, kind)

    monkeypatch.setattr(pool56, "_setup", record)
    rows = pool56.pool()
    evidence = pool56.verify(row["id"] for row in rows)
    assert len(evidence) == len(roots) == 40
    assert all(not p.exists() for p in roots)
    assert not list(caller.iterdir())
    for row in rows:
        observed = evidence[row["id"]]
        assert observed["passed"] is True and observed["stage"] == "passed"
        assert observed["prediction"] == row["expected"]
        assert observed["exitCode"] == observed["expectedExit"]
        assert all(
            observed[k] == row[k] for k in ("source", "family", "workflow", "expected")
        )
    assert {s["exitCode"] for s in evidence.values()} == {0, 1}


def test_selection_must_be_complete_and_unique_before_execution(monkeypatch):
    monkeypatch.setattr(
        pool56, "_setup", lambda *_: pytest.fail("started an untrusted case")
    )
    key = pool56.pool()[0]["id"]
    for ids in [[key, "unknown"], [key, key]]:
        with pytest.raises(ValueError, match="distinct"):
            pool56.verify(ids)
    assert pool56.verify([]) == {}


def test_reject_inconsistent_output_and_unexpected_file_writes(monkeypatch):
    picks = [row["id"] for row in pool56.pool() if row["expected"] == "tools"][:2]
    calls = []

    def falsify(root, action):
        calls.append(action)
        if len(calls) == 1:
            return 0, [{"id": "argilla", "kind": "data"}]
        (root / "unexpected").write_text("catalog should be read-only")
        return 0, [{"id": "argilla", "kind": "data"}]

    monkeypatch.setattr(pool56.panel, "_launch", falsify)
    observed = pool56.verify(picks)
    assert len(calls) == len(observed) == 2
    assert not any(row["passed"] for row in observed.values())
