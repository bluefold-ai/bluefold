"""Prioritize repeatable close calls and isolate each expert's extra examples."""

import json
from collections import Counter

import pytest

from bluefold.auto_improve import key
from bluefold.engine import Problem
from yoomi import contrast_pairs
from yoomi import pair_experts as experts
from yoomi import research_program as programs

from .test_contrast_pairs import tickets
from .test_pair_experts import row, scorer, source


def test_directional_priority_uses_only_close_held_out_runner_up_errors():
    labels = list("abcde")
    rows = [row(g, y) for g in "wxyz" for y in labels if y != "e" or g in "wx"]
    # The stored answers are all correct. Only fresh inner predictions count.
    for r in rows:
        r["response"] = r["expected"]
    scores = {
        "w a": (5, 10, 0, 0, 0),  # 50% inclusive, even with packed score bias
        "x a": (9, 10, 0, 0, 0),
        "y a": (8, 10, 0, 0, 0),
        "z a": (4, 10, 0, 0, 0),  # too far
        "w b": (0, 9, 10, 0, 0),
        "x b": (0, 8, 10, 0, 0),
        "y b": (0, 8, 10, 9, 0),  # third choice
        "z b": (0, 0, 0, 0, 0),  # no positive score
        "w c": (0, 0, 9, 10, 0),
        "x d": (0, 0, 10, 8, 0),
        "z d": (10, 0, 0, 9, 0),  # one-off
        "w e": (10, 0, 0, 0, 9),
        "x e": (10, 0, 0, 0, 9),  # not enough real support
    }
    seen = Counter()

    def build(training):
        groups = {q.split()[0] for q, _ in training}
        assert len(groups) == 3

        def predict(q):
            assert q.split()[0] not in groups
            seen[q] += 1
            return scorer(scores.get(q, (0,) * len(labels)))(q)

        return labels, predict

    plan = experts.discover_gaps(rows, source, build)
    assert seen == Counter(r["prompt"] for r in rows)
    assert [(e["labels"], e["directions"]) for e in plan] == [
        (["c", "d"], [1, 1]),
        (["a", "b"], [0, 3]),
        (["b", "c"], [0, 2]),
    ]
    for edge in plan:
        assert edge["support"] == [4, 4]
        assert edge["mistakes"] == sum(edge["directions"])
        assert edge["examples"] == []


def test_missing_source_groups_or_scarce_labels_skip_the_inner_fits():
    rows = tickets()[:6]

    def unexpected(training):
        pytest.fail("Insufficient independent support for an expert.")

    assert experts.discover_gaps(rows, lambda n: "only", unexpected) == []
    assert experts.discover_gaps(rows[:-1], source, unexpected) == []


def ticket_gaps(**kwargs):
    rows = tickets()[:6]
    for r in rows:
        # Only the first group is marked correct, but it fails out of fold.
        if source(r["id"]) == "0":
            r["response"] = r["expected"]
        else:
            r["response"] = "stale"
    lookup = {r["prompt"]: r for r in rows}

    def build(training):
        assert len(training) == 4

        def predict(q):
            r = lookup[q]
            buy = (r["expected"] == "buy") != (source(r["id"]) == "0")
            return ((10, 9) if buy else (9, 10)), 0

        return ["buy", "refund"], predict

    [edge] = experts.discover_gaps(rows, source, build, **kwargs)
    return rows, edge["examples"]


def test_three_source_groups_support_balanced_examples_from_correct_rows_only():
    rows, examples = ticket_gaps()
    assert Counter(x["label"] for x in examples) == {"buy": 2, "refund": 2}
    assert {x["source"] for x in examples} == {r["id"] for r in rows[2:]}
    prompts = {key(x["prompt"]) for x in examples}
    assert len(prompts) == 4 and prompts.isdisjoint(key(r["prompt"]) for r in rows)


def test_documented_actions_and_seeds_constrain_both_sides():
    actions = {
        y: [dict(verbs=[y], objects=["my museum pass"], source="guide")]
        for y in ("buy", "refund")
    }
    _, examples = ticket_gaps(actions=actions)
    assert sorted(x["label"] for x in examples) == ["buy", "refund"]
    assert all(
        x["source"] == "guide" and "my museum pass" in x["prompt"] for x in examples
    )
    seed = [
        (frame.format("BUY MY MUSEUM PASS"), "buy") for frame in contrast_pairs.FRAMES
    ]
    assert ticket_gaps(actions=actions, seed=seed)[1] == []


def test_directional_generation_prefers_terms_from_the_correct_request():
    rows = [
        dict(prompt="I'd like a ferry voucher.", expected="buy", response="refund"),
        dict(
            prompt="Reverse my prepaid museum ticket.",
            expected="refund",
            response="buy",
        ),
    ]
    actions = {
        "buy": [
            dict(
                verbs=["buy"],
                objects=["a ferry pass", "a prepaid museum ticket"],
                source="guide",
            )
        ],
        "refund": [dict(verbs=["refund"], objects=["a museum ticket"], source="guide")],
    }

    def best(directional):
        batch = contrast_pairs.generate(
            rows, actions=actions, directional=directional, per_edge=1
        )
        return {y: q for q, y in contrast_pairs.examples(batch)}

    pooled, targeted = best(False), best(True)
    assert "prepaid museum ticket" in pooled["buy"]
    assert "ferry pass" in targeted["buy"]
    assert "museum ticket" in targeted["refund"]


def example(label, prompt):
    return dict(label=label, prompt=prompt, source="guide")


def plan(a, b, *examples):
    return dict(
        labels=[a, b],
        support=[3, 3],
        mistakes=2,
        directions=[1, 1],
        examples=list(examples),
    )


DATA = [(f"{y} ticket {i}", y) for y in ("buy", "refund", "sell") for i in range(3)]
LEFT = example("buy", "How can I purchase my pass?")
RIGHT = example("refund", "How can I return my pass?")


@pytest.mark.parametrize("features", ["words", "fragments"])
def test_examples_change_only_their_own_expert_and_stay_out_of_export(features):
    edges = [plan("buy", "refund", LEFT, RIGHT), plan("buy", "sell")]
    base = ("averaged_perceptron", "word_ngrams")
    model = programs.fit(DATA, (*base, f"gap_{features}"), expert_plan=edges)
    plain = programs.fit(DATA, (*base, f"expert_{features}"), expert_plan=edges)
    assert model["extra"] == 2 and plain["extra"] == 0
    assert model["primary"] == plain["primary"] == programs.fit(DATA, base)
    assert model["experts"][1]["weights"] == plain["experts"][1]["weights"]
    enriched = model["experts"][0]["weights"]
    assert enriched["purchase"] > 0 > enriched["return"]
    assert "purchase" not in plain["experts"][0]["weights"]
    exported = json.dumps(model)
    assert LEFT["prompt"] not in exported and RIGHT["prompt"] not in exported
    predict = programs.compile_model(json.loads(exported))
    assert all(predict(q) == label for q, label in DATA)


@pytest.mark.parametrize(
    "examples",
    [
        [LEFT],
        [LEFT, RIGHT] * 3,
        [LEFT, example("buy", "How can I book my pass?")],
        [LEFT, example("sell", "How can I resell my pass?")],
        [LEFT, example("refund", LEFT["prompt"].upper())],
        [example("buy", "BUY ticket 0!"), RIGHT],
    ],
)
def test_invalid_examples_cannot_pollute_an_expert(examples):
    with pytest.raises(Problem):
        experts.train(
            DATA,
            ["buy", "refund", "sell"],
            [plan("buy", "refund", *examples)],
            "gap_words",
        )


def test_an_example_cannot_be_reused_for_another_pair():
    edges = [
        plan("buy", "refund", LEFT, RIGHT),
        plan("buy", "sell", LEFT, example("sell", "How can I sell my pass?")),
    ]
    with pytest.raises(Problem, match="distinct"):
        experts.train(DATA, ["buy", "refund", "sell"], edges, "gap_fragments")
