"""Verify the training-only demonstration generator and workflow evidence."""

import json
from collections import Counter
from copy import deepcopy

import pytest

from examples.improvement import cli_demos47 as demos


def _wrong():
    return {r["id"]: "open" for r in demos.demos()}


def test_variants_have_one_origin_and_fixed_semantics():
    rows = demos.demos()
    assert rows == demos.demos()
    assert len(rows) == len({r["id"] for r in rows}) == 212
    assert len({r["input"].casefold() for r in rows}) == len(rows)
    assert len({r["group"] for r in rows}) == 176
    assert Counter(r["expected"] for r in rows)["open"] == 0
    originals = {r["source"]: r for r in rows if r["variant"] == "seed"}
    assert len(originals) == 106
    assert set(Counter(r["source"] for r in rows).values()) == {2}
    for r in rows:
        seed = originals[r["source"]]
        assert r["expected"] == seed["expected"]
        if r["variant"] == "context":
            assert r["group"] != seed["group"]
            assert r["input"].casefold().endswith(seed["input"].casefold())


def test_entire_submission_checked_before_dispatch(monkeypatch):
    def fail(*args):
        pytest.fail("execution forbidden")

    monkeypatch.setattr(demos.cli_metric_execution, "_execute", fail)
    monkeypatch.setattr(demos.cli_acceptance43.cli, "_execute", fail)
    wrong = _wrong()
    last = list(wrong)[-1]
    for malformed in (
        None,
        {},
        {**wrong, "extra": "open"},
        {**wrong, last: "open --help"},
        {**wrong, last: []},
    ):
        with pytest.raises(ValueError):
            demos.execute(malformed)
    wrong["demo47/original/seed/work-01-0"] = "sample"
    evidence = demos.execute(wrong)
    assert not any(r["passed"] or r["receipt"] for r in evidence.values())


@pytest.fixture(scope="module")
def recorded():
    choices = _wrong()
    for r in demos.demos():
        if r["group"].endswith(("/work-01", "/wf-01", "/accept-05")):
            choices[r["id"]] = r["expected"]
    choices["demo47/replica/seed/work-01-1"] = "open"
    choices["demo47/prior/seed/accept-05"] = "open"
    return choices, json.loads(json.dumps(demos.execute(choices), allow_nan=False))


def test_shared_execution_replay_never_dispatches(monkeypatch, recorded):
    choices, evidence = recorded

    def fail(*args):
        pytest.fail("unexpected execution")

    monkeypatch.setattr(demos.cli_metric_execution, "_execute", fail)
    monkeypatch.setattr(demos.cli_acceptance43, "evaluate", fail)
    demos.validate(choices, evidence)
    receipt = evidence["demo47/original/seed/work-01-0"]["receipt"]
    assert receipt["steps"][1]["evidence"]["noTraining"] is True
    assert receipt == evidence["demo47/replica/context/work-01-1"]["receipt"]
    assert evidence["demo47/replica/seed/work-01-0"]["passed"] is False
    assert evidence["demo47/prior/seed/accept-05"]["passed"] is False
    prior = evidence["demo47/prior/context/accept-05"]
    assert prior["passed"] and prior["receipt"]["exitCode"] == 1
    assert sum(v["passed"] for v in evidence.values()) == 11


@pytest.mark.parametrize(
    "change",
    ["selection", "receipt", "artifact", "exit", "missing", "partial", "digest"],
)
def test_no_credit_for_changed_submission_or_evidence(recorded, change):
    choices, evidence = deepcopy(recorded)
    key = "demo47/original/seed/work-01-0"
    if change == "selection":
        choices[key] = "open"
    elif change == "receipt":
        evidence[key]["receipt"] = None
    elif change == "artifact":
        evidence[key]["receipt"]["steps"][0]["evidence"] = {}
    elif change == "exit":
        evidence["demo47/prior/context/accept-05"]["receipt"]["exitCode"] = 0
    elif change == "missing":
        evidence.pop(key)
    elif change == "partial":
        evidence["demo47/replica/seed/work-01-0"] = evidence[key]
    else:
        evidence[key]["sha256"] = "0" * 64
    with pytest.raises(ValueError):
        demos.validate(choices, evidence)


def test_replay_checks_fixture_pin(monkeypatch, recorded):
    monkeypatch.setattr(demos.cli_acceptance43, "_FIXTURE_SHA", "0" * 64)
    with pytest.raises(ValueError, match="fixtures changed"):
        demos.validate(*recorded)
