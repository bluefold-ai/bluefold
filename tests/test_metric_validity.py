"""Check frozen proxy evaluation without model or task dependencies."""

import json
import math
import random
from statistics import quantiles

import pytest

from bluefold.engine import Problem
from yoomi.metric_validity import audit


def _ordered():
    scores = {f"c{i}": i for i in range(5)}
    outcomes = {c: {str(j): j < i * 5 for j in range(20)} for c, i in scores.items()}
    return scores, outcomes


def test_proxy_winner_ignores_task_outcomes_and_order_when_tied():
    outcomes = {
        "c": dict(w=True, x=True, y=True, z=True),
        "b": dict(w=True, x=True, y=False, z=False),
        "d": dict(w=False, x=False, y=False, z=False),
        "a": dict(w=False, x=False, y=True, z=True),
    }
    scores = dict(c=2, b=1, d=1, a=2)
    result = audit({"proxy": scores}, outcomes, baseline="b")
    assert json.loads(json.dumps(result, allow_nan=False)) == result
    assert result["baselinePassed"] == 2 and result["bestPassed"] == 4
    row = result["metrics"]["proxy"]
    assert row["winner"] == "a" and row["tiedWinners"] == ["a", "c"]
    assert row["passed"] == row["fixed"] == row["lost"] == row["regret"] == 2
    assert row["regretPp"] == 50 and row["deltaPp"] == 0
    assert row["spearman"] == pytest.approx(1 / math.sqrt(2))
    assert row["comparablePairs"] == 3
    assert row["pairCoverage"] == 0.5 and row["pairAccuracy"] == 1
    assert row["verdict"] == "inconclusive"
    reordered = {
        k: dict(reversed(row.items())) for k, row in reversed(outcomes.items())
    }
    assert result == audit({"proxy": scores}, reordered, baseline="b")
    tie = audit({"proxy": scores}, outcomes, baseline="c")["metrics"]["proxy"]
    assert tie["winner"] == "c"
    assert tie["regret"] == tie["lost"] == tie["fixed"] == 0
    assert tie["deltaCi95Pp"] == [0, 0]


def test_positive_negative_flat_and_unreliable_signals():
    scores, outcomes = _ordered()
    metrics = {
        "right": scores,
        "wrong": {k: -v for k, v in scores.items()},
        "flat": dict.fromkeys(scores, 0),
        "tie": {k: min(v, 3) for k, v in scores.items()},
        "sparse": {k: int(v == 4) for k, v in scores.items()},
    }
    rows = audit(metrics, outcomes, baseline="c0")["metrics"]
    assert rows["right"]["verdict"] == "promising"
    assert rows["right"]["spearman"] == rows["right"]["pairAccuracy"] == 1
    assert rows["right"]["spearmanCi95"][0] > 0
    assert rows["right"]["deltaCi95Pp"] == [100, 100]
    assert rows["wrong"]["spearman"] == -1
    assert rows["wrong"]["pairAccuracy"] == 0
    assert rows["wrong"]["verdict"] == "reject"
    assert rows["flat"]["spearman"] is rows["flat"]["pairAccuracy"] is None
    assert rows["flat"]["pairCoverage"] == rows["flat"]["validRankDraws"] == 0
    assert rows["flat"]["spearmanCi95"] is None
    for name in ("tie", "flat", "sparse"):
        assert rows[name]["verdict"] == "inconclusive"


def test_too_few_independent_units_or_draws_prevent_promotion():
    scores, outcomes = _ordered()
    for kwargs in ({"draws": 30}, {"groups": dict.fromkeys(outcomes["c0"], "one")}):
        result = audit({"score": scores}, outcomes, baseline="c0", **kwargs)
        assert result["metrics"]["score"]["verdict"] == "inconclusive"
    single = audit({"one": {"a": 1}}, {"a": {"t": False}}, baseline="a")
    row = single["metrics"]["one"]
    assert row["verdict"] == "inconclusive"
    assert row["spearman"] is row["pairCoverage"] is row["pairAccuracy"] is None


def test_negative_winner_delta_overrides_positive_global_rank():
    scores, outcomes = _ordered()
    scores.update(c3=9)
    row = audit({"s": scores}, outcomes, baseline="c4")["metrics"]["s"]
    assert row["spearman"] > 0 and row["deltaCi95Pp"][1] < 0
    assert row["verdict"] == "reject"


def test_bootstrap_reuses_groups_for_all_candidates_and_weights_each_task():
    groups = dict(a="1", b="1", c="1", d="2", e="3", f="4")
    before = dict(a=False, b=False, c=False, d=True, e=True, f=True)
    after = dict(a=True, b=True, c=True, d=False, e=True, f=True)
    scores = dict(before=0.3, after=0.6)
    result = audit(
        {"score": scores},
        dict(before=before, after=after),
        baseline="before",
        groups=groups,
        seed=15,
        draws=500,
    )
    assert result["total"] == 6 and result["groups"] == 4
    rng = random.Random(15)
    expected = []
    for _ in range(500):
        sample = rng.choices(["abc", "d", "e", "f"], k=4)
        tasks = "".join(sample)
        expected.append(100 * sum(after[t] - before[t] for t in tasks) / len(tasks))
    cuts = quantiles(expected, n=40, method="inclusive")
    row = result["metrics"]["score"]
    assert row["deltaCi95Pp"] == pytest.approx([cuts[0], cuts[-1]])
    assert row["deltaPp"] == pytest.approx(100 / 3)
    assert row["validRankDraws"] == sum(v != 0 for v in expected)


def test_constant_business_outcome_or_rare_difference_is_inconclusive():
    scores, outcomes = _ordered()
    for c in outcomes:
        outcomes[c] = dict.fromkeys(outcomes[c], True)
    row = audit({"s": scores}, outcomes, baseline="c0")["metrics"]["s"]
    assert row["spearman"] is row["spearmanCi95"] is None
    assert row["verdict"] == "inconclusive"
    outcomes["c0"]["1"] = False
    row = audit({"s": scores}, outcomes, baseline="c0")["metrics"]["s"]
    assert 0 < row["validRankDraws"] < 950
    assert row["verdict"] == "inconclusive"


@pytest.mark.parametrize(
    "invalid",
    [
        dict(metrics={}),
        dict(metrics={"": {"a": 1, "b": 2}}),
        dict(metrics={"s": {"a": 1}}),
        dict(metrics={"s": {"a": 1, "b": 2, "c": 3}}),
        dict(outcomes={"a": {}, "b": {}}),
        dict(outcomes={"a": {"x": True}, "b": {"x": 1}}),
        dict(outcomes={"a": {"x": True}, "b": {"y": False}}),
        dict(outcomes={"a": {" ": True}, "b": {" ": False}}),
        dict(groups={"x": ""}),
        dict(groups={"x": 0}),
        dict(groups={"y": "g"}),
        dict(baseline="missing"),
        dict(draws=True),
        dict(draws=1),
        dict(seed=-1),
        dict(seed=False),
    ],
)
def test_reject_unmatched_and_malformed_records(invalid):
    params = dict(
        metrics={"s": {"a": 0.0, "b": 1}},
        outcomes={"a": {"x": False}, "b": {"x": True}},
        baseline="a",
    )
    with pytest.raises(Problem):
        audit(**(params | invalid))


@pytest.mark.parametrize(
    "value", [True, float("inf"), float("-inf"), float("nan"), "1"]
)
def test_metrics_require_finite_numbers(value):
    scores, outcomes = _ordered()
    scores["c2"] = value
    with pytest.raises(Problem):
        audit({"s": scores}, outcomes, baseline="c0")
