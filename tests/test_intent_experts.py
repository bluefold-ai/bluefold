"""Distinguish the requested action from background in a synthetic shop domain."""

import json
import runpy
from collections import Counter

import pytest

from bluefold.auto_improve import key
from bluefold.engine import Problem
from yoomi import intent_experts as intents
from yoomi import pair_experts
from yoomi import research_program as programs

from .test_pair_experts import LABELS, edge, scorer

BASE = ("nbsvm",)
ACTIONS = {
    "issue": "print my receipt",
    "void": "cancel my order",
    "send": "mail my package",
}


def shop():
    # Three independent sources describe individual actions. The fourth mixes
    # two actions, yielding close out-of-fold errors for the unigram classifier.
    rows = []
    for i, template in enumerate(
        ("How can I {} at the counter?", "Can I {} online?", "I want to {} today.")
    ):
        for y, action in ACTIONS.items():
            rows.append(dict(id=f"{i}-{y}", prompt=template.format(action), expected=y))
    for i, template in enumerate(
        ("I know how to {}. How do I {}?", "Earlier I had to {}. Now I need to {}.")
    ):
        for a, b in (("issue", "void"), ("void", "issue")):
            prompt = template.format(ACTIONS[b], ACTIONS[a])
            rows.append(dict(id=f"3-{i}-{a}", prompt=prompt, expected=a))
    return rows


def group(name):
    return name.split("-")[0]


@pytest.fixture
def training():
    rows = shop()
    return [(r["prompt"], r["expected"]) for r in rows], programs.discover_intents(
        rows, group, BASE
    )


def test_discovery_generates_matched_pairs_and_drops_both_sides_on_collision(training):
    pairs, [plan] = training
    assert plan["labels"] == ["issue", "void"]
    assert plan["support"] == [5, 5] and plan["mistakes"] >= 2
    items = plan["examples"]
    assert len(items) == 2 * len(intents.FRAMES)
    originals = {key(q) for q, _ in pairs}
    assert len({key(e["prompt"]) for e in items} - originals) == len(items)
    positions = Counter()
    sources = {r["id"]: r["expected"] for r in shop() if group(r["id"]) != "3"}
    for left, right in zip(items[::2], items[1::2], strict=True):
        assert [left["label"], right["label"]] == plan["labels"]
        assert left["background"] == right["background"]
        first = left["prompt"].startswith(left["request"])
        positions[first] += 1
        for ex in (left, right):
            assert sources[ex["source"]] == ex["label"]
            assert ACTIONS[ex["label"]] in ex["request"].casefold()
            clauses = [ex["request"], ex["background"]]
            assert ex["prompt"] == " ".join(clauses if first else reversed(clauses))
    assert positions[True] == positions[False]
    blocked = [(items[1]["prompt"].upper(), "void")]
    [kept] = programs.discover_intents(shop(), group, BASE, exclude=blocked)
    assert kept["examples"] == items[2:]
    assert programs.discover_intents(shop(), lambda _: "one", BASE) == []


@pytest.mark.parametrize("method", intents.MODES)
def test_learned_selector_follows_the_request_in_either_position(training, method):
    pairs, plan = training
    model = programs.fit(pairs, (*BASE, method), expert_plan=plan)
    plain = programs.fit(pairs, (*BASE, intents.CONTROLS[method]), expert_plan=plan)
    assert model["primary"] == plain["primary"] == programs.fit(pairs, BASE)
    assert model["extra"] == len(plan[0]["examples"]) and model["selector"]
    assert plain["extra"] == 0 and plain["selector"] == {}
    events, audit = {}, []
    predict = programs.track_reviews(model, events, audit=audit.append)
    control = programs.compile_model(plain)
    seen = {key(q) for q, _ in pairs} | {
        key(ex["prompt"]) for ex in plan[0]["examples"]
    }
    for frame in (
        "Yesterday I had to {past}. How do I {ask} now?",
        "Please {ask}. I was told how to {past}.",
        "How can I {ask} but I already know how to {past}.",
        # Only the final time markers distinguish the two clause roles.
        "I plan to {past} later. I plan to {ask} now.",
        "I plan to {ask} now. I plan to {past} later.",
    ):
        # Each reversal keeps the same words while swapping the actions.
        baseline = set()
        for target, context in (("issue", "void"), ("void", "issue")):
            q = frame.format(ask=ACTIONS[target], past=ACTIONS[context])
            assert key(q) not in seen
            baseline.add(control(q))
            assert predict(q) == target
            assert events[q][1] == target
            assert ACTIONS[target] in audit[-1]["clause"]
            assert ACTIONS[context] not in audit[-1]["clause"]
        assert len(baseline) == 1
    assert {e["reason"] for e in audit} == {"agree", "override"}
    unclear = "How do I cancel my order? How do I print my receipt?"
    assert predict(unclear) == programs.compile_model(model["primary"])(unclear)
    assert audit[-1]["reason"] == "unclear_request"


def test_selector_preserves_lists_and_separates_introductory_clauses(training):
    pairs, plan = training
    selector = programs.fit(pairs, (*BASE, "intent"), expert_plan=plan)["selector"]
    request = "please print the training, practice and test sets."
    assert intents._focus(request, selector) == request
    assert (
        intents._focus("after reading how to cancel my order, " + request, selector)
        == request
    )
    for ex in plan[0]["examples"]:
        clause = intents._focus(ex["prompt"].casefold(), selector)
        assert key(clause) == key(ex["request"])


def test_role_weights_distinguish_action_from_object():
    data = [
        (f"{text} {i}", y)
        for y, text in (("a", "order print"), ("b", "print order"))
        for i in range(3)
    ]
    trained = intents.train(data, LABELS, [edge(examples=[])], "intent")
    weights = trained["experts"][0]["weights"]
    assert "order" not in weights and "print" not in weights
    assert weights["v:order"] > 0 > weights["o:order"]
    assert weights["o:print"] > 0 > weights["v:print"]


@pytest.mark.parametrize(
    "method,scores,prompt,answer,reason",
    [
        ("intent", (12, 9, 0), "cancel order", "b", "override"),
        ("intent", (9, 12, 0), "print receipt", "a", "override"),
        ("intent", (12, 9, 0), "print receipt", "a", "agree"),
        ("intent", (12, 9, 0), "cancel cancel cancel", "a", "insufficient_cues"),
        ("intent", (12, 9, 0), "cancel order print receipt", "a", "weak_vote"),
        ("intent", (12, 9, 0), "unrelated", "a", "weak_vote"),
        ("intent", (12, 9, 0), "cancel order print", "b", "override"),
        ("intent_strict", (12, 9, 0), "cancel order print", "a", "weak_vote"),
        ("intent_wide", (12, 6, 0), "cancel order", "b", "override"),
        ("intent", (12, 8, 0), "cancel order", "a", None),
        ("intent", (12, 10, 11), "cancel order", "a", None),
        ("intent", (0, 0, 0), "cancel order", "a", None),
    ],
)
def test_vote_requires_two_distinct_words_and_a_close_top_two(
    method, scores, prompt, answer, reason
):
    # "cancel" matches several role features but counts as just one cue.
    weights = {
        "cancel": -1,
        "v:cancel": -1,
        "o:cancel": -1,
        "order": -3,
        "print": 3,
        "receipt": 2,
    }
    model = dict(labels=LABELS, selector={}, experts=[edge(weights=weights)])
    audit, reviews = [], []
    predict = intents.compile_intents(
        model,
        scorer(scores),
        method,
        lambda *args: reviews.append(args),
        audit=audit.append,
    )
    assert predict(prompt) == answer
    first = LABELS[scores.index(max(scores))]
    assert reviews == ([(first, answer)] if reason else [])
    assert [x["reason"] for x in audit] == ([reason] if reason else [])
    if reason == "insufficient_cues":
        assert audit[0]["hits"] == 1


@pytest.mark.parametrize("method", intents.METHODS)
def test_generated_module_round_trip_is_reproducible_and_prompt_free(
    training, method, tmp_path
):
    pairs, plan = training
    ops = (*BASE, method)
    path = tmp_path / "candidate.py"
    source = programs.emit(ops)
    path.write_text(source)
    module = runpy.run_path(str(path))
    model = module["train"](pairs, expert_plan=plan)
    assert model == programs.fit(pairs, ops, expert_plan=plan)
    exported = json.dumps(model, sort_keys=True)
    loaded = json.loads(exported)
    restored = module["classifier"](loaded)
    direct = programs.compile_model(model)
    reserved = "Please print my receipt. Yesterday I wanted to cancel my order."
    assert restored(reserved) == direct(reserved)
    assert json.dumps(loaded, sort_keys=True) == exported
    for text in [
        reserved,
        *(q for q, _ in pairs),
        *(e["prompt"] for e in plan[0]["examples"]),
    ]:
        assert text.casefold() not in (source + exported).casefold()
    assert all(
        k not in loaded["experts"][0]
        for k in ("examples", "request", "background", "source")
    )
    loaded["primary"]["labels"].reverse()
    with pytest.raises(Problem, match="primary"):
        programs.compile_model(loaded)


def test_rejects_incomplete_and_unsupported_source_pairs():
    source = dict(prompt="How can I print my receipt?", label="a", source="guide")
    with pytest.raises(Problem):
        intents.contrasts([edge(examples=[source])], [])
    bad = dict(source, label="b", prompt="missing request form")
    with pytest.raises(Problem):
        intents.contrasts([edge(examples=[source, bad])], [])


def example(label, request, background="Yesterday I checked out."):
    return dict(
        label=label,
        request=request,
        background=background,
        prompt=background + " " + request,
    )


LEFT = example("a", "Please print my receipt.")
RIGHT = example("b", "Please cancel my order.")
PAIRS = [(f"{y} shop row {n}", y) for y in "ab" for n in range(3)]


@pytest.mark.parametrize(
    "examples",
    [
        None,
        [LEFT],
        [LEFT, RIGHT] * (len(intents.FRAMES) + 1),
        [LEFT, dict(RIGHT, label="a")],
        [RIGHT, LEFT],
        [LEFT, dict(RIGHT, request=None)],
        [LEFT, dict(RIGHT, prompt="An unrelated prompt.")],
        [LEFT, example("b", "!!!")],
        [example("a", LEFT["request"], "..."), example("b", RIGHT["request"], "...")],
        [LEFT, example("b", RIGHT["request"], "Yesterday I ordered online.")],
        [LEFT, dict(RIGHT, prompt=RIGHT["request"] + " " + RIGHT["background"])],
        [LEFT, example("b", LEFT["request"].upper())],
        [LEFT, RIGHT, LEFT, RIGHT],
    ],
)
def test_fit_rejects_unmatched_or_malformed_contrasts(examples):
    with pytest.raises(Problem):
        programs.fit(PAIRS, (*BASE, "intent"), expert_plan=[edge(examples=examples)])


def test_normalized_training_duplicates_and_inflated_support_are_rejected():
    plan = edge(examples=[LEFT, RIGHT])
    with pytest.raises(Problem, match="distinct"):
        intents.train(
            [*PAIRS, (RIGHT["prompt"].upper(), "b")], LABELS, [plan], "intent"
        )
    with pytest.raises(Problem, match="support"):
        intents.train(PAIRS[:-1], LABELS, [plan], "intent")


def test_cues_are_bounded_in_both_directions():
    data = [(f"{y}{i}", y) for y in "ab" for i in range(2 * pair_experts.CUES)]
    plan = [edge(examples=[])]
    model = intents.train(data, LABELS, plan, "intent")
    assert model == intents.train(data[::-1], LABELS, plan, "intent")
    weights = model["experts"][0]["weights"]
    assert sum(v > 0 for v in weights.values()) == pair_experts.CUES
    assert sum(v < 0 for v in weights.values()) == pair_experts.CUES


def test_bank_and_per_pair_caps_apply_even_to_distinct_valid_examples():
    names = [f"b{i}" for i in range(pair_experts.LIMIT + 1)]
    edges = [edge("a", name, examples=[]) for name in names]
    labels = ["a", *names]
    data = [(f"{y} {i}", y) for y in labels for i in range(3)]
    assert (
        len(intents.train(data, labels, edges[:-1], "intent")["experts"])
        == pair_experts.LIMIT
    )
    with pytest.raises(Problem, match="number"):
        intents.train(data, labels, edges, "intent")
    examples = [
        example(ex["label"], ex["request"], f"I checked out on day {i}.")
        for i in range(len(intents.FRAMES) + 1)
        for ex in (LEFT, RIGHT)
    ]
    with pytest.raises(Problem, match="complete"):
        intents.train(PAIRS, LABELS, [edge(examples=examples)], "intent")


@pytest.mark.parametrize(
    "bad",
    [
        None,
        {1: 5},
        {"x": True},
        {"x": 0},
        {"x": 2**31},
        {str(i): 1 for i in range(2 * pair_experts.CUES + 1)},
    ],
)
def test_compile_rejects_corrupt_selector_or_expert_weights(bad):
    for selector, weights in ((bad, {}), ({}, bad)):
        model = dict(labels=LABELS, selector=selector, experts=[edge(weights=weights)])
        with pytest.raises(Problem):
            intents.compile_intents(model, scorer((1, 1, 0)), "intent", None)


@pytest.mark.parametrize(
    "ops",
    [
        ("intent",),
        (*BASE, "intent", "intent_plain"),
        (*BASE, "intent", "expert_words"),
        (*BASE, "intent", "review_vectors"),
    ],
)
def test_no_standalone_or_nested_intent_expert(ops):
    with pytest.raises(Problem):
        programs.emit(ops)
