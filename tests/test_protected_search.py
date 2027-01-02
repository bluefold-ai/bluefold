"""No candidate can edit a contract or buy a better total with old passes."""

from dataclasses import FrozenInstanceError

import pytest

from bluefold.engine import Problem
from yoomi import protected_search as ps

TASK = ps.Contract("route", "one label", ("a", "b", "c"))
ONE = ps.Rule("a", "b", "specialist")
TWO = ps.Rule("b", "c", "reviewer")
THREE = ps.Rule("c", "a", "specialist")


def _result(answers="10", tasks="100", cost=10):
    def flags(text):
        return {str(i): v == "1" for i, v in enumerate(text)}

    return dict(answers=flags(answers), workflows=flags(tasks), cost=cost)


def test_only_structured_disagreements_can_be_edited():
    p = ps.Policy(TASK, (ONE, TWO))
    assert ps.Policy.load(TASK, p.export()) == p
    with pytest.raises(FrozenInstanceError):
        p.contract.goal = "another task"
    with pytest.raises(TypeError):
        p._lookup["a", "b"] = "reviewer"

    def bad():
        return pytest.fail("unrequested inference")

    assert p.decide("c", bad, bad) == ("c", "primary")
    assert p.decide("a", lambda: "a", bad) == ("a", "specialist")
    assert p.decide("a", lambda: "c", bad) == ("a", "specialist")
    assert p.decide("a", lambda: "b", bad) == ("b", "specialist")
    assert p.decide("b", lambda: "c", lambda: "a") == ("a", "reviewer")
    with pytest.raises(Problem):
        p.decide("b", lambda: "c", lambda: "do something else")


@pytest.mark.parametrize(
    "data",
    [
        {"task": "changed"},
        [{"goal": "override"}],
        [dict(primary="a", specialist="a", action="specialist")],
        [dict(primary="a", specialist="c", action="return c")],
        [dict(primary="a", specialist="d", action="reviewer")],
        [dict(primary="a", specialist="b", action="reviewer", id="memorize")],
        [dict(primary="a", specialist="b", action="specialist")] * 2,
    ],
)
def test_no_prompt_or_case_edits(data):
    with pytest.raises(Problem):
        ps.Policy.load(TASK, data)


def test_lost_individual_answer_and_workflow_each_veto_larger_gains():
    def score(p):
        return {
            (): _result(),
            (ONE,): _result("01", "111", 1),
            (TWO,): _result("11", "011", 1),
        }[p.rules]

    plan = ps.search(TASK, [ONE, TWO], score, max_rules=2)
    assert plan["rules"] == []
    assert [r["status"] for r in plan["trials"]] == ["regression", "regression"]


def test_later_rounds_cannot_erase_earlier_fixes():
    scores = {
        (): _result(),
        (ONE,): _result("11", "110"),
        (TWO,): _result(),
        (ONE, TWO): _result("10", "111"),
    }
    plan = ps.search(TASK, [ONE, TWO], lambda p: scores[p.rules], max_rules=3)
    assert plan["rules"] == ps.Policy(TASK, (ONE,)).export()
    assert plan["trials"][-1]["status"] == "regression"
    assert plan["trials"][-1]["changes"]["answers"]["lost"] == ["1"]


def test_groups_dominate_total_then_cost_and_expense_cap():
    groups = dict(zip("01234", "aabbc", strict=True))
    scores = {
        (): _result(tasks="00000"),
        (ONE,): _result(tasks="10100", cost=1),
        (TWO,): _result(tasks="11000", cost=11),
        (THREE,): _result(tasks="11000", cost=12),
    }
    plan = ps.search(
        TASK, [THREE, ONE, TWO], lambda p: scores[p.rules], groups=groups, max_rules=1
    )
    assert plan["rules"] == ps.Policy(TASK, (TWO,)).export()
    assert plan["selected"]["complete"] == 1
    plan = ps.search(
        TASK,
        [THREE, ONE, TWO],
        lambda p: scores[p.rules],
        groups=groups,
        max_rules=1,
        max_cost=10,
    )
    assert plan["rules"] == ps.Policy(TASK, (ONE,)).export()
    assert sum(t["status"] == "over_budget" for t in plan["trials"]) == 2


def test_perfect_ties_keep_incumbent_and_project_an_independent_loss():
    r = ps.search(TASK, [ONE], lambda p: _result(), max_rules=1)
    assert not r["rules"]
    assert ps.assess(_result(), _result())["decision"] == "no_gain"
    assert ps.assess(_result(), _result(cost=9))["decision"] == "improved"
    assert (
        ps.assess(_result(), _result(tasks="110", cost=12), max_cost=10)["decision"]
        == "over_budget"
    )
    assert (
        ps.assess(_result(), _result(answers="01", tasks="111"))["decision"]
        == "regression"
    )


@pytest.mark.parametrize(
    "other",
    [
        _result(cost=float("nan")),
        _result(cost=True),
        _result(cost=-1),
        _result(tasks="1"),
        _result(answers=""),
        _result(answers="100"),
        dict(_result(), answers={"x": 1}),
        dict(_result(), workflows={}),
    ],
)
def test_malformed_or_incomplete_evidence_stops(other):
    with pytest.raises(Problem):
        ps.assess(_result(), other)
