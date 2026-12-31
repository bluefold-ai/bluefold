"""A post-call score must never be needed to decide whether to pay for a call."""

import json
import math

import pytest

from bluefold.engine import Problem
from yoomi import routing


def case(key, advantage, *, fast="old", slow="right", signal=0, required=False):
    return dict(
        id=key,
        input="request " + key,
        expected="right",
        fast=fast,
        reranked=slow,
        signals={"margin": signal},
        cost=2,
        required=required,
        advantage=advantage,
    )


def pairs(prefix):
    return [
        case(prefix + "a", 0.5, required=True),
        case(prefix + "b", 2),
        case(prefix + "c", 20, fast="right", slow="wrong", signal=1),
        case(prefix + "d", None, fast="right", signal=1),
    ]


def closed():
    pytest.fail("A disqualified policy must not open a later split")


def policy(strategy="rules"):
    result = routing.run(
        pairs("d"), verify=True, strategy=strategy, validation=lambda: pairs("v")
    )
    assert result["decision"] == "review"
    return json.loads(json.dumps(result["policy"], allow_nan=False))


@pytest.mark.parametrize("strategy", ["rules", "gain"])
def test_only_supported_development_fixes_set_the_floor_before_fresh_cases(strategy):
    selected = []

    def freeze(choice):
        assert choice["threshold"] == 0.5
        selected.append(choice.copy())
        choice["threshold"] = 0.01  # The hook must not change the checked policy.

    def validate():
        assert len(selected) == 1
        fresh = pairs("v")
        fresh[0]["advantage"] = math.nextafter(0.5, 0)
        return fresh

    result = routing.run(
        pairs("d"),
        strategy=strategy,
        verify=True,
        regression=lambda: pairs("r"),
        validation=validate,
        on_selected=freeze,
    )
    assert len(selected) == 1
    assert result["verification"]["threshold"] == 0.5
    assert result["decision"] == "blocked" and result["policy"] is None
    fresh = result["validation"]
    assert fresh["correct"] > fresh["fastCorrect"]
    assert fresh["requiredFailed"] == fresh["verification"]["missed"] == ["va"]
    assert fresh["verification"]["accepted"] == ["vb"]


@pytest.mark.parametrize("advantage", [None, 0, -1])
def test_no_positive_support_stops_before_known_or_fresh_cases(advantage):
    dev = pairs("d")
    dev[0]["advantage"] = advantage
    del dev[1]["advantage"]
    result = routing.run(dev, verify=True, regression=closed, validation=closed)
    assert result["decision"] == "keep_baseline"
    assert result["policy"] is None


@pytest.mark.parametrize("strategy", ["rules", "gain"])
def test_a_strong_but_wrong_override_can_veto_the_whole_policy(strategy):
    known = pairs("r")
    known[1].update(fast="right", reranked="wrong", advantage=100)
    result = routing.run(
        pairs("d"),
        verify=True,
        strategy=strategy,
        regression=lambda: known,
        validation=closed,
    )
    assert result["decision"] == "blocked"
    assert result["regression"]["regressed"] == ["rb"]
    assert result["policy"] is None


@pytest.mark.parametrize("strategy", ["rules", "gain"])
def test_binding_compares_scores_only_after_dispatch_and_matches_replay(strategy):
    learned = policy(strategy)
    assert learned["threshold"] == 0.5
    calls = []

    def fast(value):
        return routing.Fast("old", {"margin": int(value == "bypass")}, cost=2)

    def rerank(value, quick):
        calls.append(value)
        if value == "no score":
            return "new"
        if value == "same":
            return routing.Reranked(quick.response, 1)
        return routing.Reranked("new", value)

    predict = routing.bind(learned, fast, rerank)
    if strategy == "gain":
        for value in ("no score", "bypass"):
            quick = fast(value)
            assert routing.estimate(learned, quick) == routing.estimate(
                learned["route"], quick
            )
    # Neither editing the artifact after binding nor changing the post-call
    # evidence should affect how many times the expensive callback runs.
    learned["threshold"] = 0.1
    assert not predict("bypass")["called"] and not calls
    examples = [
        ("no score", "missing"),
        (None, "missing"),
        (-0.1, "rejected"),
        (0, "rejected"),
        (math.nextafter(0.5, 0), "rejected"),
        (0.5, "accepted"),
        (10, "accepted"),
        ("same", "unchanged"),
    ]
    for value, expected in examples:
        answer = predict(value)
        assert answer["verification"] == expected
        assert answer["response"] == ("new" if expected == "accepted" else "old")
        assert answer["called"] and answer["cost"] == 2
    assert calls == [v for v, _ in examples]


@pytest.mark.parametrize("budget", [{"max_calls": 1}, {"max_cost": 2}])
def test_rejected_change_still_spends_the_last_reservation(budget):
    calls = []
    predict = routing.bind(
        policy(),
        lambda _: routing.Fast("old", {"margin": 0}, cost=2),
        lambda v, _: calls.append(v) or routing.Reranked("new", v),
        **budget,
    )
    assert predict(0.1)["verification"] == "rejected"
    assert predict(10) == dict(response="old", called=False, limited=True, cost=0)
    assert calls == [0.1]


@pytest.mark.parametrize("name", ["advantage", "Advantage"])
def test_post_call_score_is_not_a_pre_call_signal(name):
    with pytest.raises(Problem):
        routing.run([case("d", 1) | {"signals": {name: 1}}], verify=True)


@pytest.mark.parametrize(
    "fields",
    [
        {"threshold": 0},
        {"threshold": -1},
        {"threshold": True},
        {"threshold": math.nan},
        {"threshold": math.inf},
        {"threshold": "0.5"},
        {"route": None},
        {"route": {"schema": "unknown"}},
        {"extra": "field"},
    ],
)
def test_invalid_verified_artifacts_cannot_dispatch_or_produce_estimates(fields):
    bad = policy("gain") | fields
    with pytest.raises(Problem):
        routing.bind(bad, closed, closed)
    with pytest.raises(Problem):
        routing.estimate(bad, routing.Fast("quick", {"margin": 0}))


@pytest.mark.parametrize("strategy", ["rules", "gain"])
def test_weak_overrides_with_the_same_pre_call_signals_need_a_second_decision(strategy):
    def rows(p):
        return [
            case(p + "a", 0.5, required=True),
            case(p + "b", 1),
            case(p + "c", 2),
            case(p + "d", 0.1, fast="right", slow="wrong"),
        ]

    result = routing.run(
        rows("d"),
        strategy=strategy,
        verify=True,
        max_call_pct=100,
        validation=lambda: rows("v"),
    )
    assert result["decision"] == "review"
    for split, prefix in (("development", "d"), ("validation", "v")):
        stage = result[split]
        assert stage["calls"] == 4 and stage["cost"] == 8
        assert stage["correct"] == 4 and stage["verification"]["beforeCorrect"] == 3
        assert stage["verification"]["protected"] == [prefix + "d"]
        assert not stage["regressed"]
