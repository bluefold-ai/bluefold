"""Replay and serve the same pre-dispatch candidate expansion."""

import json
from copy import deepcopy

import pytest

from bluefold import api
from bluefold.engine import Problem
from yoomi import routing


def cases(prefix):
    rows = []
    for i in range(4):
        # b was already correct on the last three. Only widening can reach c.
        rows.append(
            dict(
                id=f"{prefix}{i}",
                input=f"request {prefix}{i}",
                fast="a",
                expected="c" if i == 0 else "b",
                reranked="b",
                candidates=["a", "b"],
                advantage=1,
                cost=2,
                required=i != 0,
                signals={"margin": 0},
                confidence=0.1 if i == 0 else 0.9,
                expanded=dict(
                    candidates=["a", "b", "c"], cost=3, reranked="c", advantage=2
                ),
            )
        )
    return rows


def run(**kwargs):
    options = dict(
        strategy="gain",
        max_call_pct=100,
        recall=True,
        verify=True,
        cost_weight=0.01,
        evidence=cases("e"),
        regression=lambda: cases("r"),
        validation=lambda: cases("v"),
    )
    return routing.run(cases("d"), **(options | kwargs))


def closed(*args):
    pytest.fail("Unexpected dispatch or validation access")


def test_evidence_selects_cutoff_before_fresh_validation_and_desktop_matches():
    selected = []

    def validation():
        assert len(selected) == 1
        assert selected[0]["cutoff"] == 0.1
        selected[0]["cutoff"] = 1
        return cases("v")

    report = run(on_selected=selected.append, validation=validation)
    assert report["decision"] == "review"
    assert report["policy"]["cutoff"] == 0.1
    assert report["recall"]["evidence"]["fixed"] == ["e0"]
    assert "request " not in json.dumps(report)
    for split, prefix in [
        ("development", "d"),
        ("regression", "r"),
        ("validation", "v"),
    ]:
        stage = report[split]
        assert stage["correct"] == stage["calls"] == 4
        assert stage["cost"] == 9 and stage["fullCost"] == 8
        assert stage["rerankCorrect"] == 3
        delta = stage["recall"]
        assert delta["fixedCorrect"] == delta["fixedHits"] == 3
        assert delta["wideCorrect"] == 1 and delta["wideCost"] == 12
        assert delta["hits"] == 4 and delta["fixedCost"] == 8
        assert (
            delta["expanded"] == delta["recovered"] == delta["fixed"] == [prefix + "0"]
        )
        assert delta["net"] == pytest.approx(0.99)
    payload = dict(
        development=cases("d"),
        evidence=cases("e"),
        regression=cases("r"),
        validation=cases("v"),
    )
    assert api.run_routing(
        json.dumps(payload),
        strategy="gain",
        maxCallPct=100,
        recall=True,
        verify=True,
        costWeight=0.01,
    ) == dict(report, example=False)


def test_same_decision_and_total_cost_reserved_before_one_dispatch():
    policy = run()["policy"]
    seen = []

    def fast(confidence):
        return routing.Fast(
            "a",
            {"margin": 0},
            ["a", "b"],
            2,
            confidence,
            routing.Expansion(3, ["a", "b", "c"]),
        )

    def slow(value, quick):
        seen.append((quick.context, quick.cost))
        return routing.Reranked(quick.context[-1], 1)

    predict = routing.bind(policy, fast, slow, max_cost=5, max_calls=3)
    assert routing.estimate(policy, fast(0.1))["expand"]
    assert routing.estimate(policy, fast(0.1))["cost"] == 3
    assert not routing.estimate(policy, fast(0.10001))["expand"]
    policy["cutoff"] = 1
    assert predict(0.1) == dict(
        response="c", cost=3, called=True, expanded=True, verification="accepted"
    )
    assert predict(0.1) == dict(response="a", cost=0, called=False, limited=True)
    assert predict(0.10001) == dict(
        response="b", cost=2, called=True, expanded=False, verification="accepted"
    )
    assert seen == [(["a", "b", "c"], 3), (["a", "b"], 2)]


def test_skip_does_not_require_wider_context_or_dispatch():
    policy = run()["policy"]
    policy["route"]["route"]["threshold"] = 0.95
    quick = routing.Fast("a", {"margin": 0}, confidence=0.0)
    est = routing.estimate(policy, quick)
    assert not est["call"] and not est["expand"] and est["cost"] == 0
    assert routing.bind(policy, lambda _: quick, closed)("q")["called"] is False


def test_known_veto_and_unprofitable_evidence_keep_fresh_split_closed():
    bad = cases("r")
    bad[1]["confidence"] = 0.1
    bad[1]["required"] = False
    assert run(regression=lambda: bad, validation=closed)["decision"] == "keep_baseline"
    evidence = cases("e")
    evidence[0]["expanded"].pop("advantage")
    assert run(evidence=evidence, validation=closed)["decision"] == "keep_baseline"
    assert run(max_extra_cost_pct=12, validation=closed)["decision"] == "keep_baseline"


@pytest.mark.parametrize("kind", ["loss", "cost", "no_gain", "missing_score"])
def test_validation_alone_can_block_even_if_fast_predictor_improves(kind):
    check = cases("v")
    if kind == "loss":
        check[1].update(confidence=0.1, required=False)
    elif kind == "cost":
        check[0]["expanded"]["cost"] = 5
    elif kind == "no_gain":
        check[0]["expanded"]["reranked"] = "b"
    else:
        check[0]["expanded"].pop("advantage")
    report = run(validation=lambda: check)
    stage = report["validation"]
    assert stage["correct"] > stage["fastCorrect"]
    assert report["policy"] is None and report["decision"] == "blocked"
    assert not stage["regressed"] and not stage["requiredFailed"]
    if kind == "loss":
        assert stage["recall"]["regressed"] == ["v1"]
    if kind == "cost":
        assert report["reasons"] == ["Extra candidate cost limit exceeded"]
    if kind == "missing_score":
        assert stage["verification"]["missing"] == ["v0"]
        assert stage["recall"]["recovered"] == ["v0"] and not stage["recall"]["fixed"]


@pytest.mark.parametrize(
    "update",
    [
        {"cost": 1},
        {"cost": float("nan")},
        {"reranked": "d"},
        {"reranked": []},
        {"candidates": ["a", "c"]},
        {"candidates": ["a", "b", "c", "c"]},
        {"candidates": ["a", "b"], "reranked": "b"},
        {"signals": {"leak": 1}},
        {"advantage": True},
        {"expected": "c"},
    ],
)
def test_reject_invalid_expanded_pair_before_selection(update):
    records = cases("e")
    records[0]["expanded"].update(update)
    with pytest.raises(Problem):
        run(evidence=records, validation=closed)


@pytest.mark.parametrize(
    "options",
    [
        {"recall": "true"},
        {"evidence": None},
        {"max_extra_cost_pct": 101},
        {"max_extra_cost_pct": True},
        {"max_extra_cost_pct": -1},
    ],
)
def test_invalid_configuration(options):
    with pytest.raises(Problem):
        run(**options)


def test_malformed_policy_and_unavailable_cost_fail_before_dispatch():
    policy = run()["policy"]
    for patch in ({"cutoff": -1}, {"cutoff": True}, {"route": {}}, {"unknown": 0}):
        with pytest.raises(Problem):
            routing.bind({**policy, **patch}, closed, closed)
    for wide in (None, routing.Expansion(1), routing.Expansion(float("inf"))):
        quick = routing.Fast("a", {"margin": 0}, cost=2, confidence=0.1, expansion=wide)
        with pytest.raises(Problem):
            routing.bind(deepcopy(policy), lambda _, q=quick: q, closed)("q")
