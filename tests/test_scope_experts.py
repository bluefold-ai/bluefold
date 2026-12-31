"""Keep protected objects out of the requested action in a synthetic shop."""

import json
import runpy

import pytest

from bluefold.auto_improve import key
from bluefold.engine import Problem
from yoomi import intent_experts as intents
from yoomi import research_program as programs

from .test_intent_experts import ACTIONS, BASE, group, shop
from .test_pair_experts import scorer

METHODS = ("scope", "scope_strict")
OBJECTS = {"issue": "receipt", "void": "order"}


@pytest.fixture
def training():
    rows = shop()
    pairs = [(r["prompt"], r["expected"]) for r in rows]
    return pairs, programs.discover_scopes(rows, group, BASE)


def test_discovery_reverses_requested_and_protected_objects(training):
    pairs, [item] = training
    assert item["labels"] == ["issue", "void"]
    seen = {key(q) for q, _ in pairs}
    seen.update(key(ex["prompt"]) for ex in item["examples"])
    items = item["scopeExamples"]
    assert items
    for left, right in zip(items[::2], items[1::2], strict=True):
        assert [left["label"], right["label"]] == item["labels"]
        assert left["frame"] == right["frame"]
        for ex, other in ((left, right), (right, left)):
            prompt = ex["prompt"].casefold()
            assert key(prompt) not in seen
            seen.add(key(prompt))
            assert ex["target"].casefold() in prompt
            assert ex["protected"].casefold() in prompt
            assert OBJECTS[ex["label"]] in ex["target"].casefold()
            assert OBJECTS[other["label"]] in ex["protected"].casefold()


@pytest.mark.parametrize("side", [0, 1])
def test_discovery_drops_both_sides_on_normalized_collision(training, side):
    _, [item] = training
    examples = item["scopeExamples"]
    blocked = examples[side]
    exclude = [(blocked["prompt"].upper(), blocked["label"])]
    [kept] = programs.discover_scopes(shop(), group, BASE, exclude=exclude)
    assert kept["scopeExamples"] == examples[2:]


@pytest.mark.parametrize("method", METHODS)
def test_scope_training_preserves_route_weights_and_round_trips(
    training, method, tmp_path
):
    pairs, plan = training
    ops = (*BASE, method)
    model = programs.fit(pairs, ops, expert_plan=plan)
    control = programs.fit(
        pairs,
        (*BASE, method.replace("scope", "route")),
        expert_plan=programs.discover_routes(shop(), group, BASE),
    )
    for field in ("primary", "selector", "experts"):
        assert model[field] == control[field]
    examples = plan[0]["scopeExamples"]
    assert model["scopeExtra"] == len(examples) > 0
    assert model["roles"]
    assert all(
        isinstance(cue, str) and type(weight) is int and weight != 0
        for cue, weight in model["roles"].items()
    )

    path = tmp_path / "candidate.py"
    source = programs.emit(ops)
    path.write_text(source)
    module = runpy.run_path(str(path))
    assert module["train"](pairs, expert_plan=plan) == model
    exported = json.dumps(model, sort_keys=True)
    restored = json.loads(exported)
    classify = module["classifier"](restored)
    direct = programs.compile_model(model)
    for ex in examples:
        prompt = ex["prompt"]
        assert classify(prompt) == direct(prompt)
        assert prompt.casefold() not in (source + exported).casefold()
    assert json.dumps(restored, sort_keys=True) == exported


@pytest.mark.parametrize("method", METHODS)
@pytest.mark.parametrize("target,other", [("issue", "void"), ("void", "issue")])
def test_review_omits_the_protected_object_in_either_direction(
    training, method, target, other
):
    pairs, plan = training
    model = programs.fit(pairs, (*BASE, method), expert_plan=plan)
    # Force a close call with the wrong label ahead, regardless of the primary fit.
    scores = {other: 100, target: 99}
    audit = []
    predict = intents.compile_intents(
        model,
        scorer([scores.get(label, 0) for label in model["labels"]]),
        method,
        None,
        audit=audit.append,
    )
    prompt = f"Please {ACTIONS[target]} and leave my {OBJECTS[other]} alone."
    assert predict(prompt) == target
    [event] = audit
    assert event["reason"] == "override"
    assert ACTIONS[target] in event["clause"]
    assert OBJECTS[other] not in event["clause"]
    assert isinstance(event["protected"], list)
    assert OBJECTS[other] in " ".join(event["protected"])


def test_fit_rejects_malformed_scope_pairs_and_training_collisions(training):
    pairs, [item] = training
    left, right = item["scopeExamples"][:2]
    for examples in (
        None,
        [left],
        [right, left],
        [left, dict(right, label=left["label"])],
        [left, dict(right, frame=None)],
        [left, dict(right, prompt="Unrelated request.")],
        [left, dict(right, target="another purchase")],
        [left, dict(right, protected=None)],
        [left, right, left, right],
    ):
        with pytest.raises(Problem):
            programs.fit(
                pairs,
                (*BASE, "scope"),
                expert_plan=[dict(item, scopeExamples=examples)],
            )
    duplicate = (right["prompt"].upper(), right["label"])
    with pytest.raises(Problem):
        programs.fit([*pairs, duplicate], (*BASE, "scope"), expert_plan=[item])


@pytest.mark.parametrize(
    "bad", [None, [], {1: 5}, {"leave": True}, {"leave": 0}, {"leave": 2**31}]
)
def test_compile_rejects_corrupt_scope_roles(training, bad):
    pairs, plan = training
    model = programs.fit(pairs, (*BASE, "scope"), expert_plan=plan)
    assert "leave" in model["roles"]
    with pytest.raises(Problem):
        programs.compile_model(dict(model, roles=bad))


@pytest.mark.parametrize(
    "text,requested,excluded",
    [
        (
            "Leave the receipt and invoice alone and cancel my order.",
            "cancel my order",
            "leave the receipt and invoice alone",
        ),
        (
            "Please cancel my order but do not print my receipt.",
            "please cancel my order",
            "do not print my receipt",
        ),
        (
            "Don’t print my receipt. Please cancel my order.",
            "please cancel my order",
            "don't print my receipt",
        ),
        (
            "How can I cancel my order without printing a receipt?",
            "how can i cancel my order",
            "without printing a receipt",
        ),
        (
            "Keep the receipt unchanged, then cancel my order.",
            "cancel my order",
            "keep the receipt unchanged",
        ),
    ],
)
def test_protected_clause_stays_together(training, text, requested, excluded):
    from yoomi import scope_experts

    pairs, plan = training
    model = programs.fit(pairs, (*BASE, "scope"), expert_plan=plan)
    separate = scope_experts.compile_roles(model)
    assert separate(text.casefold()) == (requested, [excluded])


def test_protected_only_request_abstains_and_unmarked_text_round_trips(training):
    from yoomi import scope_experts

    pairs, plan = training
    model = programs.fit(pairs, (*BASE, "scope"), expert_plan=plan)
    separate = scope_experts.compile_roles(model)
    assert separate("don't cancel my order") == ("", ["don't cancel my order"])
    for text in (
        "please print my receipt",
        "print not only the receipt but also the invoice",
    ):
        assert separate(text) == (text, ())
