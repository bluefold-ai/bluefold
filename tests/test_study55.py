from copy import deepcopy

import pytest

from examples.improvement import assistant55, study55


def example():
    meta = [dict(id="q", family="f", source="s", workflow="w")]
    correct = dict(
        family="f",
        group="f",
        source="s",
        workflow="w",
        prediction="watch",
        expected="watch",
        passed=True,
        stage="passed",
        exitCode=1,
        expectedExit=1,
    )
    evidence = {k: {"q": correct.copy()} for k in (*study55.ARMS, "reference")}
    for name in ("P28", "P45"):
        evidence[name]["q"].update(
            prediction="agents", passed=False, stage="routing", exitCode=None
        )
    doc = dict(
        calls=1,
        arms={
            k: {"q": dict(label=evidence[k]["q"]["prediction"], ms=1)}
            for k in study55.ARMS
        },
    )
    return doc, evidence, meta


def test_expected_refusals_are_real_executions():
    report = study55.grade(*example())
    assert report["decision"] == "improved"
    assert report["scores"]["P55"]["expectedRefusals"] == 1
    assert report["scores"]["P28"]["executed"] == 0
    assert report["reviewCalls"] == 1 and not report["deployed"]


@pytest.mark.parametrize(
    ("name", "field", "value"),
    [
        ("reference", "passed", False),
        ("P55", "source", "changed"),
        ("P45", "family", "changed"),
        ("P55", "workflow", "changed"),
        ("P28", "exitCode", 0),
        ("P55", "exitCode", True),
        ("P55", "prediction", "compare"),
        ("P55", "passed", 1),
        ("P55", "stage", "routing"),
    ],
)
def test_evidence_binds_choices_and_execution(name, field, value):
    doc, evidence, meta = example()
    evidence[name]["q"][field] = value
    with pytest.raises(ValueError):
        study55.grade(doc, evidence, meta)


def test_partial_reviewer_abstains_on_ambiguity_and_is_replayable():
    texts = {
        "x": "Inspect an undivided collection",
        "y": "No task specified.",
        "z": "Absolute accuracy and default batch size",
    }
    records = assistant55.contracts(texts)
    assert [r["label"] for r in records.values()] == ["split", "abstain", "abstain"]
    assert assistant55.contracts(texts, deepcopy(records)) == records
    records["x"]["label"] = "check"
    with pytest.raises(ValueError, match="Changed"):
        assistant55.contracts(texts, records)


def test_receipt_covers_every_arm_before_offline_replay(tmp_path, monkeypatch):
    monkeypatch.setattr(study55, "preflight", lambda *_: {})
    for file in ("freeze", "blind", "evidence", "acceptance"):
        study55._save(tmp_path / f"{file}.json", {})
    study55._save(tmp_path / "receipt.json", study55._receipt(tmp_path))
    study55._save(tmp_path / "blind.json", {"edited": True})
    with pytest.raises(ValueError, match="Changed submission"):
        study55.verify(None, tmp_path, "digest")


def test_failed_preflight_never_reaches_live_calls(tmp_path, monkeypatch):
    before = set(tmp_path.iterdir())
    monkeypatch.setattr(
        study55, "preflight", lambda *_, **kw: dict(status="infeasible", winner=None)
    )
    monkeypatch.setattr(study55, "_inputs", lambda *_: [])
    monkeypatch.setattr(
        study55.panel, "requests", lambda: pytest.fail("opened fresh inputs")
    )
    monkeypatch.setattr(study55, "LEDGER", tmp_path / "guard")
    with pytest.raises(ValueError, match="sealed"):
        study55.check(None, tmp_path, "a" * 64, {})
    assert set(tmp_path.iterdir()) == before
