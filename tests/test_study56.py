"""Exercise optimizer and CLI acceptance invariants on illustrative actions."""

from copy import deepcopy

import pytest

from examples.improvement import active56, study56


def test_contrast_method_uses_the_fitted_head():
    np = pytest.importorskip("numpy")
    model = dict(
        mean=np.zeros(2),
        head=np.array([[0.0, 1.0], [1.0, 0.0]]),
        labels=np.array(["one", "two"]),
        targets=np.array([0, 1]),
        examples=np.eye(2),
    )
    x = np.array([1.0, 0.0])
    assert active56._score(model, "contrast", x) == ("two", 1.0)
    assert active56._score(model, "nearest", x) == ("one", 1.0)


def test_score_replay_checks_feature_cost_and_decisions():
    np = pytest.importorskip("numpy")
    m = dict(mean=np.zeros(2), head=np.eye(2), labels=np.array(["one", "two"]))
    args = (m, "ridge", ["q"], np.array([[1.0, 0.0]]), [4.0])
    calls = active56._measure(*args)
    assert active56._measure(*args, calls) == calls
    with pytest.raises(ValueError, match="cost"):
        active56._measure(*args, {"q": dict(calls["q"], ms=3.0)})
    with pytest.raises(ValueError, match="predictions"):
        active56._measure(*args, {"q": dict(calls["q"], label="two")})


def test_old_reference_cannot_be_its_own_improvement():
    refs = {
        n: {"q": dict(label=v, ms=1.0)}
        for n, v in [("P28", "b"), ("P45", "b"), ("P55", "a")]
    }
    result = active56._compare({"q": "a"}, {"q": "one"}, refs, {})
    assert not result["winner"] and result["status"] == "infeasible"


def fixture():
    meta = [dict(id="q", family="f", source="s", workflow="w")]
    row = dict(
        family="f",
        group="f",
        source="s",
        workflow="w",
        expected="new",
        prediction="new",
        passed=True,
        stage="passed",
        exitCode=0,
        expectedExit=0,
    )
    evidence = {
        n: {"q": row.copy()} for n in (*active56.ARMS, "P56", "Control", "reference")
    }
    for name in (*active56.ARMS, "Control"):
        evidence[name]["q"].update(
            passed=False, exitCode=None, stage="routing", prediction="sample"
        )
    arms = {
        n: {"q": dict(label=evidence[n]["q"]["prediction"], ms=1)}
        for n in evidence
        if n != "reference"
    }
    return dict(arms=arms, calls={"P56": {"q": row}, "Control": {}}), evidence, meta


def test_independent_win_can_only_request_replication():
    doc, evidence, meta = fixture()
    result = study56.grade(doc, evidence, meta)
    assert result["gainOverBest"] == 1 and not result["deployed"]
    assert result["scores"]["P56"]["changed"] == 1
    assert result["action"] == "replicate_independently"
    doc["arms"]["Control"] = deepcopy(doc["arms"]["P56"])
    evidence["Control"] = deepcopy(evidence["P56"])
    assert study56.grade(doc, evidence, meta)["action"] == "stop"


@pytest.mark.parametrize(
    ("name", "field", "wrong"),
    [
        ("reference", "passed", False),
        ("Control", "stage", "passed"),
        ("P28", "exitCode", 0),
        ("P56", "prediction", "import"),
        ("P56", "exitCode", True),
        ("P45", "source", "other"),
    ],
)
def test_corrupted_evidence_cannot_receive_credit(name, field, wrong):
    doc, evidence, meta = fixture()
    evidence[name]["q"][field] = wrong
    with pytest.raises(ValueError):
        study56.grade(doc, evidence, meta)


def test_changed_freeze_rejected_before_looking_up_inputs(tmp_path, monkeypatch):
    monkeypatch.setattr(
        study56.fresh56, "requests", lambda: pytest.fail("opened fresh inputs")
    )
    (tmp_path / "freeze.json").write_text("{}")
    with pytest.raises(ValueError, match="freeze"):
        study56.preflight(tmp_path, tmp_path, "a" * 64)
