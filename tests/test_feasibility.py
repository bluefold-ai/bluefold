import json

import pytest

from yoomi.feasibility import diagnose, replay, search


def rows(labels, ms=1, margin=3):
    return {k: dict(label=v, ms=ms, margin=margin) for k, v in labels.items()}


def case():
    expected = dict(a="A", b="B", c="S", d="D", history="S")
    groups = dict(a="one", b="one", c="two", d="two")
    refs = {
        "old": rows(dict(a="S", b="S", c="S", d="D", history="S")),
        "new": rows(dict(a="A", b="S", c="S", d="X", history="S")),
    }
    candidates = {"expert": rows(dict(a="A", b="B", c="X", d="X", history="A"), ms=2)}
    candidates["expert"]["history"]["margin"] = 1
    return expected, groups, refs, candidates


def test_before_inference_history_only_transition_blocks_route():
    expected, groups, refs, _ = case()
    refs["old"]["history"]["label"] = "Z"
    starts = diagnose(expected, groups, refs, budget=10, limit=1)
    old = starts["old"]
    assert old["requiredIds"] == ["a", "history"]
    assert old["requiredRules"] == 2
    assert old["missingRules"] == [{"source": "Z", "target": "S"}]
    assert old["sources"] == ["S", "Z"]
    assert old["reasons"] == ["unsupported_switch", "rule_limit"]
    result = search(expected, groups, refs, {}, budget=10)
    assert result["status"] == "infeasible" and result["exhaustive"]
    assert not result["trials"] and result["winner"] is None
    assert result["starts"]["new"]["requiredIds"] == ["d"]


def test_required_plus_optional_switch_shared_source_and_margin():
    expected, groups, refs, candidates = case()
    result = search(expected, groups, refs, candidates, budget=10)
    assert json.loads(json.dumps(result, allow_nan=False)) == result
    assert result["status"] == "improved" and result["exhaustive"]
    assert result["trials"] == 2
    winner = result["winner"]
    assert winner["policy"] == {
        "mode": "selective",
        "primary": "old",
        "model": "expert",
        "rules": [
            dict(source="S", target="A", margin=2),
            dict(source="S", target="B", margin=0),
        ],
    }
    assert winner["devCalls"] == 3
    assert winner["score"] == dict(
        correct=4, complete=2, fixed=["a", "b"], lost=[], ms=10
    )
    route = result["starts"]["old"]["reviewers"]["expert"]
    assert route["minimumExtraMs"] == 6 and route["minimumMs"] == 10
    assert result["starts"]["new"]["reviewers"]["expert"]["missingIds"] == ["d"]
    assert result["direct"]["expert"]["status"] == "regression"
    del candidates["expert"]["d"]
    out = replay(winner["policy"], refs, candidates)
    assert {k: r["label"] for k, r in out.items()} == expected
    assert out["history"] == {"label": "S", "ms": 3}
    assert out["c"] == {"label": "S", "ms": 3}
    assert out["d"] == {"label": "D", "ms": 1}


def test_preflight_rejects_impossible_cost_and_margin_without_trials():
    result = search(*case(), budget=9.99)
    assert result["status"] == "infeasible" and result["trials"] == 0
    assert result["starts"]["old"]["reviewers"]["expert"]["reasons"] == ["over_budget"]
    result = search(*case(), budget=10, margins=(0, 1))
    assert result["status"] == "infeasible" and result["trials"] == 0
    assert result["starts"]["old"]["reviewers"]["expert"]["unsafeIds"] == ["a"]


def test_shared_cost_applies_only_to_scheduled_rows():
    expected, groups, refs, candidates = case()
    costs = {("old", "expert"): {k: 0.25 for k in groups}}
    result = search(expected, groups, refs, candidates, budget=4.75, extra_costs=costs)
    assert result["winner"]["score"]["ms"] == 4.75
    assert result["direct"]["expert"]["ms"] == 8
    out = replay(result["winner"]["policy"], refs, candidates, extra_costs=costs)
    assert out["c"]["ms"] == 1.25 and out["d"]["ms"] == 1
    assert out["history"]["ms"] == 3


def test_unfinished_workflow_earns_no_credit_and_trial_cap_is_not_a_proof():
    result = search(*case(), budget=10, limit=1)
    assert result["winner"] is None and result["status"] == "infeasible"
    result = search(*case(), budget=10, max_trials=1)
    assert result["winner"] is None and result["status"] == "undetermined"
    assert not result["exhaustive"]
    assert result["starts"]["old"]["reviewers"]["expert"]["truncated"]


def test_alternate_reference_can_win_without_review_and_requires_explicit_baseline():
    expected, groups, refs, _ = case()
    refs["new"] = rows(expected, ms=2)
    result = search(expected, groups, refs, {}, budget=8)
    winner = result["winner"]
    assert winner["policy"] == dict(
        primary="new", model=None, mode="baseline", rules=[]
    )
    assert winner["score"]["complete"] == 2 and winner["devCalls"] == 0
    assert (
        search(expected, groups, refs, {}, budget=8, baseline="new")["winner"] is None
    )


def test_cost_requires_strict_gain_and_all_reference_successes():
    expected, groups, refs, candidates = case()
    assert search(*case(), budget=10, objective="cost")["winner"] is None
    candidates["fast"] = rows(dict(expected, b="X"), ms=0.5)
    candidates["better"] = rows(expected, ms=0.75)
    candidates["loss"] = rows(dict(expected, history="Y"), ms=0.1)
    args = expected, groups, refs, candidates
    result = search(*args, budget=4, objective="cost", limit=0)
    assert result["direct"]["loss"]["missingIds"] == ["history"]
    winner = result["winner"]
    assert winner["policy"] == dict(
        primary="old", model="fast", mode="direct", rules=[]
    )
    assert winner["score"]["ms"] == 2
    assert winner["score"]["complete"] == result["reference"]["complete"]
    assert result["trials"] == 0
    assert replay(winner["policy"], refs, candidates)["a"] == {"label": "A", "ms": 0.5}
    assert search(*args, budget=4, limit=0)["winner"]["policy"]["model"] == "better"


def test_direct_and_selective_both_can_reuse_explicitly_supplied_reference():
    expected = dict(a="A", b="B", history="S")
    groups = dict(a="one", b="one")
    refs = {
        "base": rows(dict(a="X", b="B", history="S"), ms=4),
        "fast": rows(dict(a="A", b="Y", history="S"), ms=1),
    }
    result = search(expected, groups, refs, refs, objective="cost", budget=7)
    assert result["winner"]["policy"]["primary"] == "fast"
    assert result["winner"]["policy"]["model"] == "base"
    assert result["winner"]["score"]["ms"] == 6


@pytest.mark.parametrize(
    "overrides",
    [
        dict(limit=True),
        dict(limit=-1),
        dict(budget=float("inf")),
        dict(max_trials=0),
        dict(baseline="missing"),
        dict(objective="unknown"),
        dict(margins=[float("nan")]),
        dict(extra_costs={("old", "expert"): {"a": 0}}),
        dict(extra_costs={("old", "expert"): dict(a=5, b=1, c=1, d=1)}),
        dict(extra_costs={("old", "unknown"): {}}),
    ],
)
def test_invalid_configuration(overrides):
    with pytest.raises(ValueError):
        search(*case(), **{"budget": 10, **overrides})


def test_reject_invalid_predictions_even_if_route_would_be_skipped():
    expected, groups, refs, candidates = case()
    del candidates["expert"]["a"]["margin"]
    with pytest.raises(ValueError):
        search(expected, groups, refs, candidates, budget=0)
    del refs["old"]["history"]
    with pytest.raises(ValueError):
        diagnose(expected, groups, refs, budget=0)


def test_selective_only_excludes_standalone_without_disabling_review():
    expected, groups, refs, _ = case()
    candidates = {"review": rows(expected)}
    result = search(
        expected, groups, refs, candidates, budget=7, selective_only={"review"}
    )
    assert result["direct"]["review"] == dict(
        missingIds=[], ms=4, status="selective_only"
    )
    assert result["winner"]["policy"]["mode"] == "selective"
    assert result["winner"]["score"]["ms"] == 7
    with pytest.raises(ValueError):
        search(expected, groups, refs, candidates, budget=7, selective_only={"unknown"})
