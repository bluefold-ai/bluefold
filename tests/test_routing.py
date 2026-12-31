"""Synthetic paired predictions for the selective reranker."""

import json

import pytest

from bluefold.engine import Problem
from yoomi.routing import Fast, bind, run


def case(key, margin, fast="miss", reranked="ok", **extra):
    return (
        dict(
            id=key,
            input={"query": key},
            expected="ok",
            fast=fast,
            reranked=reranked,
            signals={"margin": margin},
        )
        | extra
    )


def pair(prefix):
    return [case(prefix + "1", 0), case(prefix + "2", 1, "ok", "miss")]


def unopened():
    pytest.fail("A later split was opened before passing the previous check")


def test_screen_known_cases_then_freeze_one_choice_before_validation():
    events = []

    def freeze(policy):
        events.append("selected")
        assert policy.keys() == {"schema", "match", "signals", "tests"}
        assert policy["signals"] == ["margin"]
        assert policy["tests"] == [{"signal": "margin", "op": "<=", "threshold": 0.5}]
        policy["tests"][0]["threshold"] = 100  # Only the callback's copy may change.

    def regression():
        events.append("regression")
        return [case("r", 1, "ok", "miss", required=True)]

    def validation():
        events.append("validation")
        return [case("v1", 0.5, cost=3), case("v2", 0.51, "ok", "miss", cost=7)]

    report = run(
        pair("d"), regression=regression, validation=validation, on_selected=freeze
    )
    assert events == ["regression", "selected", "validation"]
    assert report["decision"] == "review"
    assert report["policy"]["tests"][0]["threshold"] == 0.5
    assert report["regression"]["calls"] == 0  # Preserving all passes suffices here.
    assert report["validation"] == dict(
        total=2,
        fastCorrect=1,
        rerankCorrect=1,
        correct=2,
        calls=1,
        cost=3,
        fullCost=10,
        fixed=["v1"],
        regressed=[],
        requiredFailed=[],
    )
    assert json.loads(json.dumps(report, allow_nan=False)) == report


def test_no_export_without_fresh_validation():
    report = run(pair("d"), regression=lambda: pair("r"))
    assert report["decision"] == "needs_validation"
    assert report["policy"] is report["validation"] is None


@pytest.mark.parametrize(
    "development, cap",
    [
        (pair("d"), 0),
        ([case("a", 0, "ok")], 100),
        ([case("a", 0), case("b", 0), case("c", 0, "ok", "miss")], 100),
        ([case("a", 0), case("b", 1, reranked="miss", required=True)], 100),
        ([*pair("d"), case("extra", 1, "ok")], 33),  # 1/3 exceeds 33%.
    ],
)
def test_ineligible_development_never_opens_later_splits(development, cap):
    report = run(
        development,
        max_call_pct=cap,
        on_selected=lambda _: unopened(),
        regression=unopened,
        validation=unopened,
    )
    assert report["decision"] == "keep_baseline"
    assert report["policy"] is None
    assert report["reasons"]


def test_regression_loss_stops_before_validation_even_with_net_gain():
    rows = [case("r1", 0), case("r2", 0), case("r3", 0, "ok", "miss")]
    report = run(
        pair("d"), max_call_pct=100, regression=lambda: rows, validation=unopened
    )
    assert report["decision"] == "blocked"
    assert report["regression"]["regressed"] == ["r3"]
    assert report["policy"] is report["validation"] is None


@pytest.mark.parametrize(
    "rows, reason",
    [
        ([case("a", 0)], "Rerank call limit exceeded"),
        ([case("a", 0), case("b", 1, required=True)], "Required cases failed"),
        ([case("a", 0, "ok"), case("b", 1)], "No strict accuracy gain"),
        ([case("a", 0, "ok", "miss"), case("b", 1)], "Lost passing cases"),
    ],
)
def test_failed_validation_never_exports_or_refits_on_fresh_labels(rows, reason):
    selected = []
    report = run(pair("d"), on_selected=selected.append, validation=lambda: rows)
    assert len(selected) == 1
    assert report["decision"] == "blocked"
    assert report["policy"] is None
    assert report["validation"]["calls"] == 1
    assert any(reason in item for item in report["reasons"])


@pytest.mark.parametrize(
    "cost, required, fixed, calls",
    [(5, False, "cheap", 2), (4, False, "single", 1), (5, True, "single", 1)],
)
def test_break_accuracy_ties_by_cost_then_calls_subject_to_required_cases(
    cost, required, fixed, calls
):
    rows = [
        case("single", 0, cost=cost, required=required),
        case("cheap", 1, cost=2),
        case("tied", 1, "ok", cost=2),
    ]
    stage = run(rows, max_call_pct=67)["development"]
    assert stage["fixed"] == [fixed]
    assert stage["calls"] == calls


def test_cost_ties_use_the_same_precision_as_reported_totals():
    costs = [0.05, 0.05, 0.05, 0.01, 0.16, 0, 0, 0, 0]
    rows = [
        case(str(i), int(i >= 4), "miss" if i in (0, 4) else "ok", cost=cost)
        for i, cost in enumerate(costs)
    ]
    report = run(rows, max_call_pct=56)
    assert report["development"]["calls"] == 4
    assert report["frontier"] == [
        dict(calls=0, correct=7, cost=0),
        dict(calls=4, correct=8, cost=0.16),
        dict(calls=9, correct=9, cost=0.32),
    ]


def test_choose_cheaper_of_two_equal_size_groups_with_many_distinct_prices():
    rows = [
        case(str(i), i % 2, "miss" if i < 2 else "ok", cost=18 - i) for i in range(18)
    ]
    report = run(rows)
    assert report["development"]["fixed"] == ["1"]
    assert report["development"]["cost"] == sum(range(1, 19, 2))
    assert report["frontier"][1] == dict(calls=9, correct=17, cost=81)


@pytest.mark.parametrize("match, combine", [("all", all), ("any", any)])
def test_learn_two_signal_rule_then_skip_actual_reranker_on_bypass(match, combine):
    def rows(prefix):
        recorded = []
        for i, (x, y) in enumerate([(0, 0), (0, 1), (1, 0), (1, 1)]):
            fast, slow = ("miss", "ok") if combine([x, y]) else ("ok", "miss")
            recorded.append(
                case(prefix + str(i), x, fast, slow, signals={"x": x, "y": y})
            )
        return recorded

    report = run(rows("d"), max_call_pct=75, validation=lambda: rows("v"))
    policy = json.loads(json.dumps(report["policy"]))
    assert policy["match"] == match
    assert {t["signal"] for t in policy["tests"]} == {"x", "y"}
    calls = []

    def fast(value):
        calls.append(("fast", value))
        return Fast("quick", dict(x=value[0], y=value[1]), context=value, cost=7)

    def rerank(value, prediction):
        assert prediction.context is value
        calls.append(("slow", value))
        return "careful"

    predict = bind(policy, fast, rerank)
    assert predict((0, 0)) == dict(response="quick", called=False, cost=0)
    assert predict((1, 1)) == dict(response="careful", called=True, cost=7)
    assert calls == [("fast", (0, 0)), ("fast", (1, 1)), ("slow", (1, 1))]


@pytest.mark.parametrize("cap", [True, -1, 101, 50.5, "50"])
def test_budget_is_a_whole_percentage(cap):
    with pytest.raises(Problem):
        run(pair("d"), max_call_pct=cap)


@pytest.mark.parametrize(
    "change",
    [
        {"id": "d1"},
        {"input": {"query": "d1"}},
        {"input": [float("nan")]},
        {"required": 1},
        {"expected": ""},
        {"fast": None},
        {"cost": -1},
        {"cost": float("inf")},
        {"extra": 3},
        {"signals": {}},
        {"signals": {"margin": True}},
        {"signals": {"margin": float("nan")}},
        {"signals": {"other": 2}},
    ],
)
def test_reject_malformed_or_overlapping_fresh_cases(change):
    with pytest.raises(Problem):
        run(pair("d"), validation=lambda: [case("v", 0) | change])


@pytest.mark.parametrize(
    "name", ["Expected", "reranked", "id", "validation", "required"]
)
def test_prohibit_reserved_signals_even_on_development(name):
    with pytest.raises(Problem):
        run([case("a", 0, signals={name: 1})])


def test_validation_may_not_repeat_a_regression_input():
    with pytest.raises(Problem, match="distinct"):
        run(
            pair("d"),
            regression=lambda: pair("r"),
            validation=lambda: [case("v", 0, input={"query": "r1"})],
        )


@pytest.fixture
def policy():
    return run(pair("d"), validation=lambda: pair("v"))["policy"]


@pytest.mark.parametrize(
    "change",
    [
        {"schema": "unknown"},
        {"signals": ["margin", "margin"]},
        {"match": "none"},
        {"id": "d1"},
        {"tests": [None]},
        {"tests": [dict(signal="expected", op=">", threshold=1)]},
        {"tests": [dict(signal="margin", op="==", threshold=1)]},
        {"tests": [dict(signal="margin", op=">", threshold=float("inf"))]},
        {"tests": [dict(signal="margin", op=">", threshold=1)] * 2},
    ],
)
def test_bind_rejects_malformed_artifacts(policy, change):
    with pytest.raises(Problem):
        bind(policy | change, unopened, unopened)


@pytest.mark.parametrize(
    "result",
    [
        None,
        Fast("", {"margin": 1}),
        Fast("ok", {"margin": 1}, cost=-1),
        Fast("ok", {"other": 1}),
        Fast("ok", {"margin": float("inf")}),
    ],
)
def test_validate_fast_output_even_on_bypass(policy, result):
    predict = bind(policy, lambda _: result, unopened)
    with pytest.raises(Problem):
        predict("query")


def test_reject_an_empty_reranker_response(policy):
    predict = bind(policy, lambda _: Fast("ok", {"margin": 0}), lambda *_: " ")
    with pytest.raises(Problem, match="reranker"):
        predict("query")


def test_known_cases_can_veto_a_cheaper_rule_without_fitting_new_thresholds():
    # Features have identical outcomes on development and distinct outcomes
    # on the regression split. The learner must not discard both together.
    def row(key, a, b, *, fast="ok", slow="miss"):
        return case(key, a, fast, slow, signals={"a": a, "b": b})

    dev = [row("d1", 0, 0, fast="miss", slow="ok"), row("d2", 1, 1)]
    prior = [
        row("r1", 0, 1),
        row(
            "r2",
            1,
            0,
            fast="miss",
            slow="ok",
        )
        | {"required": True},
    ]
    opened = []
    result = run(
        dev,
        regression=lambda: prior,
        validation=lambda: (
            opened.append(1)
            or [row("v1", 0.9, 0.4, fast="miss", slow="ok"), row("v2", 0.1, 0.6)]
        ),
    )
    assert result["decision"] == "review" and opened == [1]
    assert result["vetoed"]["regression"]["regressed"] == ["r1"]
    assert result["vetoed"]["regression"]["requiredFailed"] == ["r2"]
    assert result["policy"]["tests"] == [dict(signal="b", op="<=", threshold=0.5)]
    assert result["regression"]["correct"] == result["validation"]["correct"] == 2


def test_an_alternative_must_still_respect_the_limit_on_prior_cases():
    data = [
        case("a", 0, signals={"x": 0, "y": 0}),
        case("b", 1, "ok", "miss", signals={"x": 1, "y": 1}),
    ]
    prior = [case("old", 0, "ok", "ok", signals={"x": 0, "y": 0})]
    report = run(data, regression=lambda: prior, validation=unopened)
    assert report["decision"] == "blocked" and report["reasons"] == [
        "Rerank call limit exceeded"
    ]


def test_live_budget_limits_dispatch_without_spending_on_skips(policy):
    events = []
    predict = bind(
        policy,
        lambda pair: Fast("quick", {"margin": pair[0]}, cost=pair[1]),
        lambda pair, _: events.append(pair) or "changed",
        max_calls=3,
        max_cost=0.30,
    )
    assert not predict((1, 1))["called"]
    assert predict((0, 0.1))["called"]
    assert predict((0, 0.21)) == dict(
        response="quick", called=False, cost=0, limited=True
    )
    assert predict((0, 0.2))["called"]
    assert predict((0, 0))["called"]
    assert predict((0, 0))["limited"]
    assert events == [(0, 0.1), (0, 0.2), (0, 0)]


def test_live_budget_is_shared_by_concurrent_calls(policy):
    from concurrent.futures import ThreadPoolExecutor

    predict = bind(
        policy,
        lambda _: Fast("quick", {"margin": 0}),
        lambda *_: "changed",
        max_calls=4,
    )
    with ThreadPoolExecutor(max_workers=8) as pool:
        results = list(pool.map(predict, range(50)))
    assert sum(x["called"] for x in results) == 4
    assert sum(x.get("limited", False) for x in results) == 46


@pytest.mark.parametrize(
    "bad",
    [
        {"max_calls": True},
        {"max_calls": 1.5},
        {"max_cost": -1},
        {"max_cost": float("inf")},
    ],
)
def test_invalid_live_budget(policy, bad):
    with pytest.raises(Problem):
        bind(policy, unopened, unopened, **bad)
