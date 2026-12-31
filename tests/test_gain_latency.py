"""Nearest-rank tail latency constraints during gain-policy search."""

import json

import pytest

from yoomi import routing, routing_gain


def row(**changes):
    return (
        dict(
            expected="right",
            fast="wrong",
            reranked="right",
            signals={"x": 0},
            fastMs=1,
            elapsedMs=10,
            cost=1,
            required=True,
        )
        | changes
    )


def fit(dev, known=(), **options):
    return routing_gain.fit(
        dev,
        tuple(sorted(dev[0]["signals"])),
        100,
        2,
        0.01,
        (),
        known,
        routing._cost_sum([r["cost"] for r in dev]),
        **({"max_p95_ms": 10} | options),
    )


@pytest.mark.parametrize("size", [1, 19, 20, 21, 39, 40])
@pytest.mark.parametrize("check_known", [False, True])
def test_nearest_rank_per_split_with_ties(size, check_known):
    # A pooled budget could hide excess late calls on the smaller split.
    rows = [row(elapsedMs=11 if i < size // 20 else 10) for i in range(size)]
    other = [row() for _ in range(100)]
    args = (other, rows) if check_known else (rows, other)
    assert fit(*args)[0] is not None
    rows[-1]["elapsedMs"] = 10.0001
    assert fit(*args) == (None, [], 0)


def test_latency_veto_precedes_deduplication_by_development_calls():
    # Both signals produce the same development calls. The first also calls
    # on the known row, where its elapsed time alone would breach the limit.
    dev = [
        row(signals={"x": 0, "y": 0}),
        row(signals={"x": 1, "y": 1}, fast="right", reranked="wrong", required=False),
    ]
    known = [row(signals={"x": 0, "y": 1}, required=False, elapsedMs=11)]
    policy, _, _ = fit(dev, known)
    assert policy["tests"] == [{"signal": "y", "threshold": 0.5}]
    assert not routing.estimate(policy, routing.Fast("wrong", known[0]["signals"]))[
        "call"
    ]


def test_slow_bypasses_do_not_prune_a_subsequent_feasible_call():
    # Independent time measurements can give a bypass a longer observed latency.
    dev = [row(fastMs=11, required=False)]
    policy, frontier, patterns = fit(dev)
    assert policy and patterns == 1
    assert frontier == [dict(correct=1, calls=1, cost=1)]


@pytest.mark.parametrize("reliability", [False, True])
def test_finer_grid_can_select_a_safe_subset_and_round_trip(reliability):
    # The two net scores are about 0.189 and 0.169. Only the first call fits.
    dev = [
        row(cost=24, confidence=0.5),
        row(cost=26, confidence=0.5, elapsedMs=11, required=False),
    ]
    policy, _, _ = fit(dev, reliability=reliability)
    assert policy["threshold"] == 0.18
    policy = json.loads(json.dumps(policy))
    assert "Ms" not in json.dumps(policy)
    calls = [
        routing.estimate(
            policy, routing.Fast("wrong", r["signals"], cost=r["cost"], confidence=0.5)
        )["call"]
        for r in dev
    ]
    assert calls == [True, False]
    # The original grid and choices remain unchanged without a latency budget.
    old = [{k: v for k, v in r.items() if not k.endswith("Ms")} for r in dev]
    assert fit(old, max_p95_ms=None, reliability=reliability)[0]["threshold"] == 0.15
