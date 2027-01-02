"""Confidence alone cannot override the support, workflow and cost checks."""

import json

import pytest

from bluefold.engine import Problem
from yoomi import intent_learning as learn
from yoomi.protected_search import Contract

TASK = Contract("classify", "one label", ("b", "a"))


def test_margin_boundary_requires_a_rule_for_the_top_label():
    policy = learn.Policy(TASK, (("a", 0.25),))
    assert policy.apply("b", "a", "b", 0.25) == "a"
    assert policy.apply("b", "a", "b", 0.24) == "b"
    assert policy.apply("a", "b", "a", 0.99) == "a"
    assert learn.Policy(TASK).apply("b", "a", "b", 1.0) == "b"


@pytest.mark.parametrize(
    "rules",
    [
        [("a", 0.1)],
        (("a", 0.1, "extra"),),
        (("c", 1),),
        (("a", 1), ("a", 2)),
        (("b", True),),
        (("b", 0),),
        (("b", float("inf")),),
    ],
)
def test_invalid_policy(rules):
    with pytest.raises(Problem):
        learn.Policy(TASK, rules)


@pytest.mark.parametrize(
    "values",
    [
        ("a", "b", "b", 1),
        ("c", "a", "b", 1),
        ("a", "c", "b", 1),
        ("b", "a", "c", 1),
        ("b", "a", "b", True),
        ("b", "a", "b", -1),
        ("b", "a", "b", float("nan")),
    ],
)
def test_predictions_checked_even_without_delegation(values):
    with pytest.raises(Problem):
        learn.Policy(TASK).apply(*values)


def _result(answers="10000", workflows="1000", cost=100):
    def flags(text):
        return {str(i): c == "1" for i, c in enumerate(text)}

    return dict(answers=flags(answers), workflows=flags(workflows), cost=cost)


def _calibrate(score, **options):
    defaults = dict(
        groups=dict(zip("0123", "xxyy", strict=True)),
        max_rules=2,
        max_ratio=1.1,
        margins=(0.1,),
        support=set("1234"),
    )
    return learn.calibrate(TASK, lambda p: score(dict(p.rules)), **(defaults | options))


def test_individual_losses_veto_total_gains_even_when_cheaper():
    def score(rules):
        if "a" in rules:
            return _result("01111", "1111", 90)
        if "b" in rules:
            return _result("11111", "0111", 80)
        return _result()

    plan = _calibrate(score)
    assert plan["rules"] == {}
    assert plan["decision"] == "no_gain"
    a, b = plan["trials"]
    assert a["status"] == b["status"] == "regression"
    assert a["changes"]["answers"]["lost"] == ["0"]
    assert b["changes"]["workflows"]["lost"] == ["0"]


def test_two_corrections_must_come_from_the_support_set():
    def score(rules):
        if "a" in rules:
            return _result("11011", "1111")
        if "b" in rules:
            return _result("11100", "1110", 111)
        return _result()

    plan = _calibrate(score, support=["1", "1", "2"])
    assert not plan["rules"]
    a, b = plan["trials"]
    assert a["support"] == 1 and a["status"] == "insufficient_support"
    assert b["support"] == 2 and b["status"] == "over_budget"


def test_stricter_tie_break_and_incremental_protection():
    def score(rules):
        if len(rules) == 2:
            return _result("10111", "1111")
        if "a" in rules:
            return _result("11100", "1100")
        if "b" in rules:
            return _result("10011", "1010", 90)
        return _result()

    plan = _calibrate(score, margins=(0.1, 0.2))
    assert plan["rules"] == {"a": 0.2}
    assert plan["decision"] == "improved"
    assert plan["changes"]["answers"]["fixed"] == ["1", "2"]
    assert plan["trials"][-1]["status"] == "regression"
    assert plan["trials"][-1]["changes"]["answers"]["lost"] == ["1"]


@pytest.mark.parametrize(
    "options",
    [
        dict(max_rules=True),
        dict(max_rules=0),
        dict(max_ratio=0.9),
        dict(max_ratio=float("inf")),
        dict(margins=()),
        dict(margins=(0.1, 0.0)),
        dict(support={"absent"}),
    ],
)
def test_invalid_calibration(options):
    with pytest.raises(Problem):
        _calibrate(lambda rules: _result(), **options)


def test_learned_cues_resolve_ties_and_the_head_round_trips():
    pytest.importorskip("numpy")
    vectors = [[1.0], [1.0]]
    head = learn.fit(TASK, vectors, [("early",), ("late",)], ["b", "a"])
    predict = learn.predictor(TASK, json.loads(json.dumps(head)))
    assert predict([1], ("late", "unknown"))["label"] == "a"
    assert predict([1], ("early",))["label"] == "b"
    assert predict([1], ("early",))["margin"] > 0
    assert predict([1], ()) == dict(label="b", runnerUp="a", margin=0.0)
    with pytest.raises(Problem):
        predict([1, 2], ())
    with pytest.raises(Problem):
        learn.predictor(TASK, head | dict(cues=["early", 2]))


def test_dense_only_head_and_contract_validation():
    pytest.importorskip("numpy")
    head = learn.fit(TASK, [[1], [-1]], [(), ()], ["a", "b"])
    predict = learn.predictor(TASK, head)
    assert predict([1], ())["label"] == "a"
    assert predict([-1], ())["label"] == "b"
    for updates in (
        dict(labels=["a", "b"]),
        dict(coefficients=[[1]]),
        dict(intercept=[float("nan"), 0]),
        dict(weight=0),
    ):
        with pytest.raises(Problem):
            learn.predictor(TASK, head | updates)


@pytest.mark.parametrize(
    "updates",
    [
        dict(targets=["a", "a"]),
        dict(cues=[(" ",), ()]),
        dict(cues=[("word", 1), ()]),
        dict(embeddings=[[0]]),
        dict(embeddings=[[float("inf")], [1]]),
        dict(weight=-1),
        dict(penalty=0),
    ],
)
def test_bad_training_inputs(updates):
    pytest.importorskip("numpy")
    data = dict(embeddings=[[0], [1]], cues=[(), ()], targets=["a", "b"])
    with pytest.raises(Problem):
        learn.fit(TASK, **(data | updates))


def test_veto_is_directional_and_applies_even_with_a_large_gap():
    blocked = learn.vetoes(dict(x="a", y="b"), dict(x="b", y="a"), dict(x="a", y="a"))
    assert blocked == {("a", "b")}
    policy = learn.Policy(TASK, (("a", 0.1), ("b", 0.1)), blocked)
    assert policy.apply("a", "b", "a", 0.99) == "a"
    assert policy.apply("b", "a", "b", 0.99) == "a"
    with pytest.raises(Problem):
        learn.vetoes(dict(x="a"), {}, dict(x="a"))
    with pytest.raises(Problem):
        learn.Policy(TASK, blocked=frozenset({("a", "bad")}))


def test_cost_does_not_compound_with_each_generation():
    def score(rules):
        return _result("11111", "1111", 114) if rules else _result(cost=106)

    result = _calibrate(score, reference_cost=100)
    assert not result["rules"]
    assert {r["status"] for r in result["trials"]} == {"over_budget"}
    for reference in [80, float("nan"), True]:
        with pytest.raises(Problem):
            _calibrate(score, reference_cost=reference)
