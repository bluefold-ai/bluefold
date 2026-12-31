"""Exercise pair-specific review limits with synthetic shop requests."""

import json

import pytest

from bluefold.engine import Problem
from yoomi import intent_experts as intents
from yoomi import research_program as programs

from .test_intent_experts import LEFT, RIGHT
from .test_pair_experts import LABELS, edge, scorer

ROUTES = ("route", "route_strict", "route_plain", "route_strict_plain")
ACTIONS = {"a": "print receipt", "b": "cancel order", "c": "mail parcel"}
PAIRS = [(f"{action} {i}", y) for y, action in ACTIONS.items() for i in range(3)]


@pytest.mark.parametrize("method", ROUTES)
def test_fit_preserves_each_gap_and_the_corresponding_intent_training(method):
    plan = [edge(examples=[LEFT, RIGHT]), edge("a", "c", examples=[])]
    routed = [dict(plan[0], gapPct=10), dict(plan[1], gapPct=75)]
    model = programs.fit(PAIRS, ("nbsvm", method), expert_plan=routed)
    original = programs.fit(
        PAIRS, ("nbsvm", method.replace("route", "intent")), expert_plan=plan
    )
    assert model["primary"] == original["primary"]
    assert model["selector"] == original["selector"]
    assert (
        model["extra"] == original["extra"] == (0 if method.endswith("_plain") else 2)
    )
    restored = json.loads(json.dumps(model))
    assert [item["gapPct"] for item in restored["experts"]] == [10, 75]
    for item, old in zip(restored["experts"], original["experts"], strict=True):
        assert item["weights"] == old["weights"]
    assert programs.compile_model(restored)("print receipt") == "a"


def check_review(model, method, scores, prompt, expected, reason):
    reviews, audit = [], []
    predict = intents.compile_intents(
        model,
        scorer(scores),
        method,
        lambda first, answer: reviews.append((first, answer)),
        audit=audit.append,
    )
    first = LABELS[scores.index(max(scores))]
    assert predict(prompt) == expected
    assert reviews == ([(first, expected)] if reason else [])
    assert [event["reason"] for event in audit] == ([reason] if reason else [])


@pytest.mark.parametrize("method", ROUTES)
@pytest.mark.parametrize("gap", [10, 25, 40, 50, 75])
def test_pair_limits_are_inclusive_in_both_directions_for_expert_and_control(
    method, gap
):
    plan = [edge(examples=[], gapPct=gap), edge("a", "c", examples=[], gapPct=75)]
    model = programs.fit(PAIRS, ("nbsvm", method), expert_plan=plan)
    # Both pairs share a label. Only the selected pair's limit should apply.
    for first, second, limit in (
        ("a", "b", gap),
        ("b", "a", gap),
        ("a", "c", 75),
        ("c", "a", 75),
    ):
        scores = [0, 0, 0]
        # One score unit beyond the boundary is only a third of a percent.
        scores[LABELS.index(first)] = 300
        scores[LABELS.index(second)] = 300 - 3 * limit
        check_review(model, method, scores, ACTIONS[second], second, "override")
        scores[LABELS.index(second)] -= 1
        check_review(model, method, scores, ACTIONS[second], first, None)


@pytest.mark.parametrize("method", ROUTES)
def test_unmatched_pair_or_nonpositive_top_score_skips_review(method):
    expert = edge(gapPct=75, weights={"cancel": -1, "order": -1})
    model = dict(labels=LABELS, experts=[expert], selector={})
    for scores in ((0, 0, 0), (-1, -1, -2), (100, 98, 99)):
        check_review(model, method, scores, "cancel order", "a", None)


@pytest.mark.parametrize("method", ROUTES)
def test_strict_vote_still_requires_half_the_evidence_after_routing(method):
    expert = edge(gapPct=40, weights={"cancel": -1, "order": -1, "print": 1})
    model = dict(labels=LABELS, experts=[expert], selector={})
    # Two supporting cues and one opposing cue give a net vote of 1/3.
    answer, reason = ("a", "weak_vote") if "strict" in method else ("b", "override")
    check_review(model, method, (100, 60, 0), "cancel order print", answer, reason)


@pytest.mark.parametrize("method", ROUTES)
@pytest.mark.parametrize(
    "fields",
    [
        {},
        *(
            {"gapPct": value}
            for value in (None, True, False, 25.0, "25", 0, 30, 100, [])
        ),
    ],
)
def test_each_route_requires_an_allowed_integer_gap_at_train_and_compile(
    method, fields
):
    plan = [edge(gapPct=25, examples=[]), edge("a", "c", examples=[], **fields)]
    with pytest.raises(Problem):
        intents.train(PAIRS, LABELS, plan, method)
    experts = [edge(gapPct=25, weights={}), edge("a", "c", weights={}, **fields)]
    model = dict(labels=LABELS, experts=experts, selector={})
    with pytest.raises(Problem):
        intents.compile_intents(model, scorer((100, 75, 0)), method, None)


@pytest.mark.parametrize("method", ["intent", "intent_strict", "intent_wide"])
@pytest.mark.parametrize("suffix", ["", "_plain"])
def test_original_methods_keep_fixed_limits_without_gap_metadata(method, suffix):
    limit = 50 if method == "intent_wide" else 25
    model = programs.fit(
        PAIRS, ("nbsvm", method + suffix), expert_plan=[edge(examples=[])]
    )
    check_review(
        model, method + suffix, (100, 100 - limit, 0), "cancel order", "b", "override"
    )
    check_review(
        model, method + suffix, (100, 99 - limit, 0), "cancel order", "a", None
    )
