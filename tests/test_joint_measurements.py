"""A recorded latency estimate never overrides a slower live measurement."""

import json

import pytest

from bluefold import api
from bluefold.engine import Problem
from examples.improvement import cli_joint as study
from yoomi import routing

from .test_routing_joint import cases, closed, run


def observe(split, policy):
    rows = cases({"development": "d", "regression": "r", "validation": "v"}[split])
    name = policy["variant"]

    def fast(row):
        variant = row["variants"][name]
        return routing.Fast(
            row["fast"],
            row["signals"],
            cost=row["cost"],
            confidence=row["confidence"],
            variants={name: routing.Expansion(variant["cost"], variant)},
        )

    def slow(_, quick):
        return routing.Reranked(quick.context["reranked"], quick.context["advantage"])

    predictor = routing.bind(policy, fast, slow)
    result = {}
    for row in rows:
        prediction = predictor(row)
        prediction.pop("verification", None)
        result[row["id"]] = dict(
            prediction, variant=name, elapsedMs=120 if prediction["called"] else 1
        )
    return result


@pytest.mark.parametrize("bad", ["development", "regression", "validation"])
def test_live_tail_blocks_without_reselection(bad):
    calls = []

    def measure(split, policy):
        calls.append(split)
        times = observe(split, policy)
        if split == bad:
            next(iter(times.values()))["elapsedMs"] = 120.01
        return times

    report = run(
        measure=measure,
        validation=(lambda: cases("v")) if bad == "validation" else closed,
    )
    assert report["decision"] == "blocked" and report["policy"] is None
    assert report[bad]["joint"]["measured"]
    assert report[bad]["joint"]["replayP95Ms"] < 120 < report[bad]["joint"]["p95Ms"]
    assert report["reasons"] == [f"P95 limit exceeded on {bad}"]
    assert calls.count("validation") == int(bad == "validation")


@pytest.mark.parametrize(
    "update",
    [
        {"called": False},
        {"elapsedMs": -1},
        {"elapsedMs": float("nan")},
        {"cost": 0},
        {"variant": "fixed"},
        {"response": "stale"},
    ],
)
def test_mismatched_measurement_is_rejected(update):
    def measure(split, policy):
        live = observe(split, policy)
        live["d0"].update(update)
        return live

    with pytest.raises(Problem):
        run(measure=measure, validation=closed)


def test_desktop_reproduces_matched_live_observations_and_detects_partial_data():
    payload = dict(
        development=cases("d"),
        regression=cases("r"),
        validation=cases("v"),
        evidence=cases("e"),
    )

    def measure(split, policy):
        results = observe(split, policy)
        for row in payload[split]:
            row["live"] = results[row["id"]]
        return results

    report = run(measure=measure)
    assert report["decision"] == "review"

    def replay():
        return api.run_routing(
            json.dumps(payload),
            strategy="joint",
            reliability=True,
            verify=True,
            maxP95Ms=120,
            maxCallPct=100,
        )

    assert replay() == dict(report, example=False)
    payload["regression"][0].pop("live")
    with pytest.raises(Problem):
        replay()


def test_cli_alternatives_share_identical_work_but_keep_cache_modes_distinct():
    uses = []
    wide = routing.Expansion(2, (["a", "b"], False))

    def fast(_):
        return routing.Fast(
            "a",
            {"agreement": 1},
            wide.context,
            2,
            0.2,
            variants={"wide": wide, "cached": routing.Expansion(2, (["a", "b"], True))},
        )

    def slow(_, quick):
        uses.append(quick.context[1])
        return routing.Reranked("b", 1)

    rows = study.record([dict(id="x", input="q", expected="b")], fast, slow)
    assert uses == [False, True]
    assert rows[0]["required"]
    assert rows[0]["variants"]["wide"]["elapsedMs"] == rows[0]["elapsedMs"]


def test_cli_uses_ridge_and_tfidf_without_expected_or_reranked_labels(monkeypatch):
    class Model:
        def rank(self, text):
            return list("abgfec")

    monkeypatch.setattr(study.research_text, "train", lambda *_: Model())
    generators = study._generators([])

    def lists(confidence):
        return generators("request", list("abc"), list("abcdefg"), "a", confidence)

    assert lists(0.05)["compact"].context == (list("abcdg"), True)
    assert lists(0.10)["compact"].context == (list("abcd"), True)
    assert lists(0.10)["hybrid"].context == (list("abcdg"), True)
    assert lists(0.10)["wide"].context == (list("abcde"), False)
    assert lists(0.50)["compact"].context == (list("ab"), True)


@pytest.mark.parametrize(
    "name", ["elapsedMs", "P95MS", "LIVE", "variants", "response", "called", "correct"]
)
def test_post_call_values_cannot_be_used_as_dispatch_signals(name):
    records = cases("e")
    records[0]["signals"] = {name: 1}
    with pytest.raises(Problem, match="pre-call"):
        run(evidence=records, validation=closed)
    policy = run()["policy"]
    route = policy["route"]["route"]
    route["signals"] = [name]
    for test in route["tests"]:
        test["signal"] = name
    with pytest.raises(Problem, match="pre-call"):
        routing.bind(policy, closed, closed)


def test_live_data_cannot_disappear_on_validation():
    payload = dict(
        development=cases("d"),
        regression=cases("r"),
        validation=cases("v"),
        evidence=cases("e"),
    )
    policy = run()["policy"]
    for split in ("development", "regression"):
        observations = observe(split, policy)
        for row in payload[split]:
            row["live"] = observations[row["id"]]
    with pytest.raises(Problem, match="every scored split"):
        api.run_routing(
            json.dumps(payload),
            strategy="joint",
            reliability=True,
            verify=True,
            maxP95Ms=120,
            maxCallPct=100,
        )


def test_measurement_callback_cannot_rewrite_original_call_decisions():
    rows = cases("v")

    def measure(split, policy):
        live = observe(split, policy)
        if split == "validation":
            rows[1]["signals"]["agreement"] = 1
            live["v1"].update(called=False, cost=0, response="orders")
        return live

    with pytest.raises(Problem, match="do not match"):
        run(measure=measure, validation=lambda: rows)


def test_cost_guard_is_relative_to_the_original_lists_on_the_same_calls():
    known = cases("r")
    for row in known:
        row["variants"]["other"]["cost"] = 4
    # 8 instead of 6 is above 25% and below 34%. The same two requests
    # are dispatched regardless of which option is selected.
    assert run(regression=lambda: known)["joint"]["selected"] == "fixed"
    assert (
        run(regression=lambda: known, max_extra_cost_pct=34)["joint"]["selected"]
        == "other"
    )
    check = cases("v")
    for row in check:
        row["variants"]["other"]["cost"] = 4
    report = run(validation=lambda: check)
    assert report["validation"]["joint"]["fixedCost"] == 6
    assert report["decision"] == "blocked" and report["policy"] is None
    assert report["reasons"] == ["Extra candidate cost limit exceeded on validation"]


@pytest.mark.parametrize("limit", [True, -1, 101, 1.5])
def test_joint_cost_limit_is_validated_before_selection(limit):
    with pytest.raises(Problem):
        run(max_extra_cost_pct=limit, validation=closed)
