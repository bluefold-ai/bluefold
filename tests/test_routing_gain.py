"""Exercise the gain policy with synthetic outcomes only."""

import json

import pytest

from bluefold.engine import Problem
from yoomi.routing import Fast, bind, estimate, run


def row(key, x=0, *, outcome="fix", **kwargs):
    fast, slow = {
        "fix": ("wrong", "right"),
        "loss": ("right", "wrong"),
        "same": ("right", "right"),
    }[outcome]
    return (
        dict(
            id=key,
            input=f"question {key}",
            expected="right",
            fast=fast,
            reranked=slow,
            signals={"x": x},
        )
        | kwargs
    )


def pair(prefix):
    return [row(prefix + "0"), row(prefix + "1", 1, outcome="loss")]


def closed():
    pytest.fail("An ineligible candidate opened another split")


def test_outcome_counts_come_only_from_separate_evidence():
    evidence = [*pair("e"), row("e2"), row("e3", outcome="same")]
    report = run(
        pair("d"),
        strategy="gain",
        evidence=evidence,
        regression=lambda: pair("r"),
        validation=lambda: pair("v"),
    )
    policy = report["policy"]
    assert report["gain"]["source"] == "evidence"
    assert report["gain"]["evidenceCases"] == len(evidence)
    assert policy["counts"] == [[3, 2, 0], [1, 0, 1]]
    assert "question" not in json.dumps(policy)
    assert estimate(policy, Fast("label", {"x": 1}))["net"] < 0
    assert estimate(policy, Fast("other", {"x": 0}))["call"]


def test_loss_weight_can_block_even_when_development_has_only_gains():
    evidence = [row("e1"), row("e2"), row("e3", outcome="loss")]
    safe = run(
        pair("d"),
        strategy="gain",
        evidence=evidence,
        loss_weight=1,
        validation=lambda: pair("v"),
    )
    assert safe["decision"] == "review"
    # Even at equal weights and zero cost the bucket with no evidence abstains.
    unseen = estimate(safe["policy"], Fast("label", {"x": 1}, cost=0))
    assert unseen["net"] <= 0 and not unseen["call"]
    blocked = run(
        pair("d"),
        strategy="gain",
        evidence=evidence,
        loss_weight=2,
        regression=closed,
        validation=closed,
    )
    assert blocked["decision"] == "keep_baseline" and blocked["policy"] is None


@pytest.mark.parametrize("split", ["development", "regression", "validation"])
@pytest.mark.parametrize("field", ["id", "input"])
def test_evidence_cannot_overlap_scored_cases(split, field):
    duplicate = pair("e")[0][field]

    def rows(name):
        a, b = pair(name)
        if split == name:
            a[field] = duplicate
        return [a, b]

    with pytest.raises(Problem, match="distinct"):
        run(
            rows("development"),
            strategy="gain",
            evidence=pair("e"),
            regression=lambda: rows("regression"),
            validation=lambda: rows("validation"),
        )


def test_known_veto_preserves_a_required_fix_then_freezes_before_validation():
    def record(key, x, y, **kwargs):
        return row(key, signals={"x": x, "y": y}, **kwargs)

    dev = [record("a", 0, 0), record("b", 1, 1, outcome="loss")]
    known = [record("c", 1, 0, required=True), record("d", 0, 1, outcome="loss")]
    frozen = []

    def validate():
        assert len(frozen) == 1
        # A fresh failure cannot send the learner back to the original feature.
        return [record("e", 0, 1, required=True), record("f", 1, 0, outcome="loss")]

    result = run(
        dev,
        strategy="gain",
        regression=lambda: known,
        validation=validate,
        on_selected=frozen.append,
    )
    assert result["vetoed"]["regression"]["requiredFailed"] == ["c"]
    assert result["regression"]["fixed"] == ["c"]
    assert result["regression"]["regressed"] == []
    assert result["validation"]["regressed"] == ["f"]
    assert result["validation"]["gain"]["skippedFixes"] == 1
    assert result["decision"] == "blocked" and result["policy"] is None
    assert len(frozen) == 1 and frozen[0]["counts"] == [[1, 1, 0], [1, 0, 1]]


def test_known_budget_failure_never_opens_validation():
    result = run(
        pair("d"),
        strategy="gain",
        regression=lambda: [row("r")],
        validation=closed,
    )
    assert result["decision"] == "blocked" and result["policy"] is None
    assert result["reasons"] == ["Rerank call limit exceeded"]


def test_two_signal_interaction_survives_json_and_uses_the_same_live_cells():
    def cases(prefix):
        return [
            row(
                f"{prefix}{x}{y}",
                signals={"x": x, "y": y},
                outcome="fix" if x == y else "loss",
            )
            for x in (0, 1)
            for y in (0, 1)
        ]

    fresh = cases("v")
    result = run(cases("d"), strategy="gain", validation=lambda: fresh)
    policy = json.loads(json.dumps(result["policy"]))
    predict = bind(
        policy, lambda r: Fast(r["fast"], r["signals"]), lambda r, _: r["reranked"]
    )
    calls = []
    for case in fresh:
        quick = Fast(case["fast"], case["signals"])
        reply = predict(case)
        assert estimate(policy, quick)["call"] is reply["called"]
        assert reply["response"] == case["expected"]
        if reply["called"]:
            calls.append(case["id"])
    assert calls == result["validation"]["fixed"] == ["v00", "v11"]


@pytest.mark.parametrize("budget", [{"max_calls": 1}, {"max_cost": 0.1}])
def test_price_changes_decision_for_identical_signals_before_live_caps(budget):
    def examples(prefix):
        return [row(prefix + "A", cost=0.1), row(prefix + "B", cost=5, outcome="loss")]

    result = run(
        examples("d"),
        evidence=[row("e")],
        strategy="gain",
        cost_weight=0.25,
        validation=lambda: examples("v"),
    )
    assert result["validation"]["calls"] == 1
    policy = result["policy"]
    calls = []
    predict = bind(
        policy,
        lambda cost: Fast("fast", {"x": 0}, cost=cost),
        lambda cost, _: calls.append(cost) or "slow",
        **budget,
    )
    # Once compiled, later edits to the caller's artifact cannot change behavior.
    policy["counts"][0][1] = 0
    assert predict(5) == dict(response="fast", called=False, cost=0)
    assert predict(0.1) == dict(response="slow", called=True, cost=0.1)
    assert predict(0.1) == dict(response="fast", called=False, cost=0, limited=True)
    assert calls == [0.1]


@pytest.mark.parametrize(
    "invalid",
    [
        {"threshold": float("nan")},
        {"costWeight": -1},
        {"lossWeight": True},
        {"counts": [[1, 1, 0]]},
        {"counts": [[1, 1, 1], [1, 0, 0]]},
        {"counts": [[0, 0, 0], [0, 0, 0]]},
        {"counts": [[1, 1, 0], [5000, 0, 0]]},
        {"counts": [[10**500, 0, 0], [1, 0, 0]]},
        {"counts": [[1, True, 0], [1, 0, 0]]},
        {"counts": [[1, -1, 0], [1, 0, 0]]},
        {"tests": [{"signal": "unknown", "threshold": 0.5}]},
        {"tests": [{"signal": "x", "threshold": float("inf")}]},
        {"unexpected": "field"},
    ],
)
def test_estimate_and_binding_reject_malformed_gain_tables(invalid):
    policy = run(pair("d"), strategy="gain", validation=lambda: pair("v"))["policy"]
    with pytest.raises(Problem):
        estimate(policy | invalid, Fast("fast", {"x": 1}))
    with pytest.raises(Problem):
        bind(policy | invalid, closed, closed)


def test_fresh_accuracy_improvement_must_cover_the_actual_spend():
    # Positive predictions from the same bucket can still be too optimistic.
    fresh = [row("new")] + [row(str(i), outcome="same") for i in range(11)]
    result = run(
        [row("dev")],
        strategy="gain",
        max_call_pct=100,
        cost_weight=0.1,
        validation=lambda: fresh,
    )
    assert result["validation"]["correct"] == 12
    assert result["validation"]["gain"]["observedNet"] == pytest.approx(-0.2)
    assert result["decision"] == "blocked"
    assert result["policy"] is None


def test_development_tradeoffs_keep_the_winner_when_cost_outweighs_one_fix():
    # Four calls can fix three errors for 0.3 or four for 12.1 cost units.
    prices = [0.1, 0.1, 4, 1, 0, 0.1, 4, 4]
    signals = [(1, 2), (1, 1), (0, 0), (3, 0), (1, 2), (3, 1), (0, 1), (0, 0)]
    dev = [
        row(
            str(i),
            outcome="same" if i in (3, 4) else "fix",
            cost=prices[i],
            signals={"a": a, "x": x},
        )
        for i, (a, x) in enumerate(signals)
    ]
    report = run(dev, strategy="gain", cost_weight=0.09)
    stage = report["development"]
    assert stage["calls"] == 4 and stage["cost"] == pytest.approx(0.3)
    assert {k: stage[k] for k in ("calls", "correct", "cost")} in report["frontier"]
