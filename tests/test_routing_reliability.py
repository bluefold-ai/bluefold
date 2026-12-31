"""Synthetic tests for borrowing rerank evidence from other signal groups."""

import json
import math

import pytest

from bluefold.engine import Problem
from yoomi.routing import Fast, Reranked, bind, estimate, run


def row(key, x, confidence, outcome):
    fast, slow = {
        "fix": ("wrong", "right"),
        "loss": ("right", "wrong"),
        "same": ("right", "right"),
    }[outcome]
    return dict(
        id=key,
        input=f"question {key}",
        expected="right",
        fast=fast,
        reranked=slow,
        signals={"x": x},
        confidence=confidence,
        advantage=1,
    )


def evidence():
    return [row(f"a{i}", 0, 1, "same") for i in range(8)] + [
        row(f"b{i}", 1, 0, "fix") for i in range(40)
    ]


def cases(prefix):
    # A required fix in a sparse group shares all signals and its price
    # with fifteen protected answers. Only fast confidence separates them.
    return [
        dict(row(prefix + "0", 0, 0.1, "fix"), required=True),
        *[row(f"{prefix}{i}", 1, 0.6, "fix") for i in range(1, 5)],
        *[row(f"{prefix}{i}", 0, 1, "loss") for i in range(5, 20)],
    ]


def fit(**kwargs):
    options = dict(
        strategy="gain",
        reliability=True,
        evidence=evidence(),
        validation=lambda: cases("v"),
    )
    return run(cases("d"), **(options | kwargs))


def closed(*args):
    pytest.fail("An ineligible decision opened another split or dispatched a call")


def test_sparse_fix_requires_independent_support_and_respects_budget():
    report = fit(
        evidence=evidence()[:-8], regression=lambda: cases("r"), max_call_pct=25
    )
    assert report["decision"] == "review"
    policy = report["policy"]
    assert policy["schema"] == "yoomi-rerank-reliable-v1"
    assert policy["counts"] == [[8, 0, 0], [32, 32, 0]]
    cutoff = policy["reliability"]["cutoff"]
    assert 0.1 <= cutoff < 1
    assert report["reliability"] == dict(minSupport=32, cutoff=cutoff)
    assert policy["reliability"]["lowCounts"] == [[0, 0, 0], [32, 32, 0]]
    for stage, key in (
        ("development", "d0"),
        ("regression", "r0"),
        ("validation", "v0"),
    ):
        audit = report[stage]
        assert audit["calls"] == 5 and audit["correct"] == 20
        assert audit["reliability"] == dict(
            adjusted=[key], extraCalls=[key], fixed=[key], regressed=[]
        )
    for options in (dict(max_call_pct=24), dict(evidence=evidence()[:-9])):
        blocked = fit(regression=closed, validation=closed, **options)
        assert blocked["decision"] == "keep_baseline" and blocked["policy"] is None


def test_rejected_donor_proposals_do_not_count_as_independent_fixes():
    donors = evidence()
    for r in donors:
        r["advantage"] = 0
    result = fit(verify=True, evidence=donors, regression=closed, validation=closed)
    assert result["decision"] == "keep_baseline" and result["policy"] is None


def test_adjustment_below_dispatch_threshold_is_not_an_extra_call():
    fresh = cases("v")
    fresh[0].update(required=False, cost=100)
    result = fit(validation=lambda: fresh, cost_weight=0.05)
    stage = result["validation"]
    assert result["decision"] == "review"
    assert stage["calls"] == stage["cost"] == 4
    assert stage["reliability"] == dict(
        adjusted=["v0"], extraCalls=[], fixed=[], regressed=[]
    )


@pytest.mark.parametrize("split", ["regression", "validation"])
def test_new_loss_vetoes_borrowed_dispatch(split):
    def unsafe():
        rows = cases("bad")
        rows[0] = row("bad0", 0, 0.1, "loss")
        return rows

    result = fit(**({"validation": closed} | {split: unsafe}))
    assert result["decision"] == "blocked" and result["policy"] is None
    audit = result[split]["reliability"]
    assert audit["regressed"] == audit["extraCalls"] == ["bad0"]
    assert audit["fixed"] == []


def test_known_loss_can_disable_borrowing_before_policy_freezes():
    dev, known, fresh = cases("d"), cases("r"), cases("v")
    dev[0]["required"] = fresh[0]["required"] = False
    known[0] = row("r0", 0, 0.1, "loss")
    frozen = []

    def validate():
        assert len(frozen) == 1 and frozen[0]["reliability"]["cutoff"] is None
        return fresh

    result = run(
        dev,
        strategy="gain",
        reliability=True,
        evidence=evidence(),
        regression=lambda: known,
        on_selected=frozen.append,
        validation=validate,
    )
    assert result["decision"] == "review" and frozen == [result["policy"]]
    assert result["vetoed"]["reliability"]["cutoff"] is not None
    assert result["reliability"]["cutoff"] is None
    assert result["validation"]["calls"] == 4
    assert not estimate(frozen[0], Fast("fast", {"x": 0}, confidence=0))["call"]


def test_verified_live_replay_matches_report_and_charges_rejected_dispatch():
    fresh = cases("v")
    fresh[5].update(confidence=0, advantage=0)
    result = fit(verify=True, validation=lambda: fresh)
    stage = result["validation"]
    assert stage["verification"]["protected"] == ["v5"]
    assert stage["reliability"] == dict(
        adjusted=["v0", "v5"], extraCalls=["v0", "v5"], fixed=["v0"], regressed=[]
    )
    policy = json.loads(json.dumps(result["policy"]))
    calls = []

    def quick(r):
        return Fast(r["fast"], r["signals"], confidence=r["confidence"])

    def rerank(r, _):
        calls.append(r["id"])
        return Reranked(r["reranked"], r["advantage"])

    predict = bind(policy, quick, rerank, max_cost=6)
    for r in fresh:
        reply = predict(r)
        assert reply["called"] is estimate(policy, quick(r))["call"]
        assert reply["response"] == r["expected"]
    assert "v5" in calls and len(calls) == stage["calls"] == stage["cost"] == 6
    assert predict(fresh[0])["limited"] and len(calls) == 6


def test_confidence_is_inclusive_but_net_must_strictly_exceed_price():
    policy = fit()["policy"] | dict(threshold=0, costWeight=1)
    cutoff = policy["reliability"]["cutoff"]

    def quick(cost, confidence=cutoff):
        return Fast("fast", {"x": 0}, cost=cost, confidence=confidence)

    base = estimate(policy, quick(0, math.nextafter(cutoff, 1)))
    boosted = estimate(policy, quick(0))
    assert not base["adjusted"] and boosted["adjusted"]
    assert boosted["support"] == 8
    assert boosted["baseNet"] == base["net"] <= 0 < boosted["net"]
    # Only 24 slots are missing. The three outcomes each get a half-count.
    assert boosted["fix"] == pytest.approx((24 * (40.5 / 41.5) + 0.5) / 33.5)
    assert boosted["loss"] == pytest.approx((24 * (0.5 / 41.5) + 0.5) / 33.5)
    price = boosted["net"]
    cheaper = math.nextafter(price, 0)
    assert not estimate(policy, quick(price))["call"]
    assert estimate(policy, quick(cheaper))["call"]
    predict = bind(policy, quick, lambda *_: "slow", max_calls=1)
    policy["reliability"]["lowCounts"][1][:] = [0, 0, 0]
    assert not predict(price)["called"]
    assert predict(cheaper)["called"]
    assert predict(cheaper)["limited"]


@pytest.mark.parametrize(
    "local, external, low",
    [
        ([8, 0, 0], [40, 40, 0], [31, 31, 0]),  # own rows cannot meet the minimum
        ([32, 0, 0], [40, 40, 0], [40, 40, 0]),  # sufficient local support
        ([8, 0, 1], [40, 40, 0], [40, 40, 0]),  # observed local harm
        ([8, 8, 0], [40, 4, 0], [40, 4, 0]),  # no improvement in net gain
    ],
)
def test_borrowing_requires_eligible_local_and_external_evidence(local, external, low):
    policy = fit()["policy"]
    policy["counts"] = [local, external]
    policy["reliability"]["lowCounts"] = [local, low]
    score = estimate(policy, Fast("fast", {"x": 0}, confidence=0))
    assert score["support"] == local[0]
    assert not score["adjusted"] and score["net"] == score["baseNet"]


@pytest.mark.parametrize("bad", [None, True, -0.1, 1.1, float("nan"), float("inf")])
def test_confidence_required_on_every_split_and_live_prediction(bad):
    def broken(rows):
        if bad is None:
            rows[-1].pop("confidence")
        else:
            rows[-1]["confidence"] = bad
        return rows

    with pytest.raises(Problem):
        run(broken(cases("d")), strategy="gain", reliability=True, evidence=evidence())
    with pytest.raises(Problem):
        fit(evidence=broken(evidence()), validation=closed)
    with pytest.raises(Problem):
        fit(regression=lambda: broken(cases("r")), validation=closed)
    with pytest.raises(Problem):
        fit(validation=lambda: broken(cases("v")))
    policy = fit()["policy"]
    quick = Fast("fast", {"x": 1}, confidence=bad)
    with pytest.raises(Problem):
        estimate(policy, quick)
    with pytest.raises(Problem):
        bind(policy, lambda _: quick, closed)("input")


@pytest.mark.parametrize(
    "options",
    [
        dict(strategy="rules", evidence=None),
        dict(evidence=None),
        dict(evidence=[]),
        dict(reliability=1),
    ],
)
def test_only_gain_with_independent_evidence_can_opt_in(options):
    with pytest.raises(Problem):
        fit(**options, validation=closed)


@pytest.mark.parametrize(
    "tampered",
    [
        dict(minSupport=31),
        dict(cutoff=None),
        dict(cutoff=True),
        dict(cutoff=-0.1),
        dict(cutoff=float("nan")),
        dict(lowCounts=[[0, 0, 0]]),
        dict(lowCounts=[[0, 0, 0], [41, 40, 0]]),
        dict(lowCounts=[[1, 1, 0], [40, 40, 0]]),
        dict(lowCounts=[[0, 0, 0], [40, 39, 0]]),  # invented unchanged outcome
        dict(lowCounts=[[False, 0, 0], [40, 40, 0]]),
        dict(extra=True),
    ],
)
def test_live_policy_rejects_invalid_reliability_tables(tampered):
    policy = fit()["policy"]
    policy["reliability"].update(tampered)
    with pytest.raises(Problem):
        estimate(policy, Fast("fast", {"x": 1}, confidence=0.5))
    with pytest.raises(Problem):
        bind(policy, closed, closed)
