"""Small CPU controls for the train, route and execution study."""

from types import SimpleNamespace

import pytest

from examples.improvement import cli_semantic as study


def answer(response="left"):
    return dict(response=response, called=True, cost=4)


def test_only_development_errors_set_strict_fallback_boundary():
    rows = [dict(id=k, expected=k) for k in ("x", "y", "z")]
    outputs = [dict(response="x", gap=g) for g in (0.56, 0.0903, 0.01)]
    fit = dict(
        ids=["x", "y", "z"], treatment="trial", trials={"trial": dict(outputs=outputs)}
    )
    threshold = study.cutoff(rows, fit)
    assert threshold == 0.1
    with pytest.raises(ValueError, match="development"):
        study.cutoff(rows[::-1], fit)
    calls = []

    def reference(text):
        calls.append(text)
        return answer()

    route = study.cascade(
        lambda text: dict(response="right", gap=float(text), top=["right", "left"]),
        reference,
        threshold,
    )
    assert route(".1")["cost"] == 4
    assert route(".001")["response"] == "left"
    direct = route(".101")
    assert direct["response"] == "right" and direct["direct"]
    assert not direct["called"] and direct["cost"] == 0
    assert calls == [".1", ".001"]


def test_measure_times_both_routes_and_keeps_mandatory_control_separate():
    inputs = []

    def reference(text):
        inputs.append(text)
        return answer()

    def predict(text):
        return study._top([1.0, float(text)], ["right", "left"])

    route = study.cascade(predict, reference, 0.1)
    checks = []

    def slow(text, q):
        checks.append(text)
        return SimpleNamespace(response="left")

    def quick(text):
        return SimpleNamespace(cost=3, response="right")

    rows = [
        dict(id="old", input="0.5", expected="left", live=answer(), required=True),
        dict(id="new", input="0.99", expected="right"),
    ]
    measured = study._measure(rows, reference, route, quick, slow)
    assert inputs == ["0.5", "0.99", "0.99"]
    assert checks == ["0.99"]
    result = study.summarize(measured)
    assert result["baselineTiming"]["pairs"] == 8
    assert result["timing"]["pairs"] == 4 and result["timing"]["calls"] == 1
    assert result["direct"] == 1 and result["specialist"] == 1
    assert result["regressed"] == ["old"] and result["requiredFailed"] == ["new", "old"]
    assert "Candidate scoring budget exceeded" in result["reasons"]
    rows[0]["live"]["cost"] = 0
    with pytest.raises(ValueError, match="Baseline"):
        study._measure(rows, reference, route, quick, slow)


def test_no_implicit_approval_when_validation_or_execution_is_missing():
    case = dict(baseline=1, correct=2, reasons=[])
    splits = dict(development=case, regression=case)
    assert study.decision(splits, {})["decision"] == "needs_validation"
    splits["validation"] = case
    assert study.decision(splits, {})["decision"] == "needs_validation"
    valid = dict(total=1, passed=1, failed=[], sha256="frozen")
    failed = dict(baseline=valid, candidate=dict(valid, failed=["B"], passed=0))
    assert study.decision(splits, failed)["decision"] == "blocked"
    passed = dict(baseline=valid, candidate=valid)
    partial = dict(baseline=valid, candidate=dict(valid, passed=0))
    assert study.decision(splits, partial)["decision"] == "blocked"
    assert study.decision(splits, passed)["decision"] == "review"
    splits["regression"] = dict(case, reasons=["Lost passing cases"])
    assert study.decision(splits, passed)["decision"] == "blocked"
    splits["regression"] = case
    splits["validation"] = dict(case, correct=1)
    assert study.decision(splits, passed)["decision"] == "blocked"


def test_reject_overlapping_questions_before_grading(tmp_path, monkeypatch):
    with pytest.raises(ValueError, match="reuse"):
        study._unique([dict(id="a", input="Hello?"), dict(id="b", input=" HELLO ")])
    invalid = tmp_path / "changed.json"
    invalid.write_bytes(b"[]")
    monkeypatch.setattr(study, "_CHECK", invalid)
    with pytest.raises(ValueError, match="changed"):
        study._fresh([], [])
    with pytest.raises(ValueError, match="Duplicate"):
        study.fit(
            None,
            [dict(input="test")],
            [dict(input="other", rival="x")],
            [dict(input="TEST!")],
            tmp_path,
        )


def test_invalid_scores_and_incomplete_measurements_fail_closed():
    for values in ([1], [1, float("nan")], [float("inf"), 1]):
        with pytest.raises(ValueError, match="finite"):
            study._top(values, ["a", "b"])
    with pytest.raises(ValueError, match="finite"):
        study.summarize([dict(elapsedMs=-1, baselineMs=8)])


def test_all_reserved_inputs_disjoint_from_known_inputs_and_each_other():
    data = study.training_cases(include_validation=False)
    used = data["training"] + data["development"]
    rows = study._fresh(used, sorted(study.cli_discovery._catalog()))
    clauses = study.cli_tasks.requests()
    assert len(rows) == 190
    assert len(clauses) == 25
    study._unique(used + rows + clauses)
    with pytest.raises(ValueError, match="reuse"):
        study._unique(
            used + rows + clauses + [dict(id="aug", input=clauses[-1]["input"].upper())]
        )
