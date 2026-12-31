"""Training-only pair discovery and sparse binary expert routing."""

import json
import runpy
from collections import Counter

import pytest

from bluefold.engine import Problem
from yoomi import pair_experts as experts
from yoomi import research_program as programs

LABELS = ["a", "b", "c"]


def edge(a="a", b="b", mistakes=1, **extra):
    return dict(labels=[a, b], mistakes=mistakes, support=[3, 3], **extra)


def row(group, label):
    return dict(id=f"{group}-{label}", prompt=f"{group} {label}", expected=label)


def source(name):
    return name.split("-")[0]


def test_discovery_only_counts_supported_top_two_errors_on_unseen_groups():
    rows = [row(g, y) for g in "xyz" for y in "abcd" if (g, y) != ("z", "d")]
    scores = {
        "x a": (8, 9, 0, 0),  # b over a
        "x b": (9, 8, 0, 0),  # a over b
        "x c": (9, 0, 8, 0),
        "y b": (0, 8, 9, 0),
        "y a": (7, 8, 9, 0),  # correct label in third place
        "z a": (0, 0, 0, 0),
        "z b": (0, 0, 0, 0),  # no positive primary score
        "x d": (9, 0, 0, 8),  # d has only two examples
        "y d": (9, 0, 0, 8),
    }
    calls = Counter()

    def build(train):
        groups = {q.split()[0] for q, _ in train}
        assert len(groups) == 2
        assert set(train) == {
            (r["prompt"], r["expected"]) for r in rows if source(r["id"]) in groups
        }

        def score(q):
            assert q.split()[0] not in groups
            calls[q] += 1
            return tuple(v + 100 for v in scores.get(q, (0, 0, 9, 0))), 100

        return list("abcd"), score

    assert experts.discover(rows, source, build) == [
        edge(mistakes=2),
        edge("a", "c"),
        edge("b", "c"),
    ]
    assert calls == Counter(r["prompt"] for r in rows)


def test_discovery_skips_missing_labels_and_single_class_fits():
    rows = [row(g, "a" if g == "z" else "b") for g in "xyz" for _ in range(3)]
    for i, r in enumerate(rows):
        r["prompt"] += f" {i}"
        r["id"] += f"-{i}"

    def build(train):
        labels = sorted({y for _, y in train})

        def score(q):
            assert len(labels) == 2 and not q.startswith("z")
            return (1, 2), 0

        return labels, score

    assert experts.discover(rows, source, build) == []
    assert (
        experts.discover(
            rows[:7], source, lambda _: pytest.fail("insufficient support")
        )
        == []
    )


def test_discovery_caps_frequent_pairs_with_stable_ties():
    labels = [f"label{i:02}" for i in range(experts.LIMIT + 2)]
    rows = [row(g, y) for g in "xyz" for y in labels]

    def build(train):
        def score(q):
            index = labels.index(q.split()[1])
            scores = [0] * len(labels)
            scores[0 if index else -1] = 2
            scores[index] = 1
            return scores, 0

        return labels, score

    expected = [edge(labels[0], labels[-1], 6)] + [
        edge(labels[0], y, 3) for y in labels[1 : experts.LIMIT]
    ]
    assert experts.discover(rows, source, build) == expected
    assert experts.discover(rows[::-1], source, build) == expected


@pytest.mark.parametrize("method", ["expert_words", "expert_fragments"])
def test_training_only_uses_the_two_labels_and_counts_presence_once(method):
    data = [
        (f"{word} ticket {i}", label)
        for label, word in zip(LABELS, ["buy", "sell", "refund"], strict=True)
        for i in range(3)
    ]
    plan = [edge(), edge("b", "c")]
    first, second = experts.train(data, LABELS, plan, method)
    assert first == experts.train(data[:6], LABELS, [plan[0]], method)[0]
    assert second == experts.train(data[3:], LABELS, [plan[1]], method)[0]
    weights = first["weights"]
    assert weights["buy"] > 0 > weights["sell"]
    assert "ticket" not in weights and "refund" not in weights
    assert "buy" not in second["weights"] and second["weights"]["sell"] > 0
    assert ("buy ticket" in weights) == (method == "expert_words")
    assert (":<bu" in weights) == (method == "expert_fragments")
    repeated = [("buy " + q if y == "a" else q, y) for q, y in data]
    assert (
        experts.train(repeated, LABELS, plan, method)[0]["weights"]["buy"]
        == weights["buy"]
    )


def test_sparse_weights_retain_a_bounded_number_of_cues_from_both_classes():
    data = [(f"{label}{i}", label) for label in "ab" for i in range(2 * experts.CUES)]
    plan = [edge()]
    first = experts.train(data, LABELS, plan, "expert_words")
    assert first == experts.train(data[::-1], LABELS, plan, "expert_words")
    weights = first[0]["weights"]
    assert sum(w > 0 for w in weights.values()) == experts.CUES
    assert sum(w < 0 for w in weights.values()) == experts.CUES
    with pytest.raises(Problem, match="support exceeds"):
        experts.train(data[:3], LABELS, plan, "expert_words")


def scorer(scores):
    offset = 2**63
    return lambda q: (tuple(w + offset for w in scores), offset)


@pytest.mark.parametrize(
    "method,scores,prompt,answer,consulted",
    [
        ("expert_words", (12, 9, 0), "sell", "b", True),
        ("expert_words", (9, 12, 0), "buy", "a", True),
        ("expert_words", (12, 8, 0), "sell", "a", False),
        ("expert_words_wide", (12, 6, 0), "sell", "b", True),
        ("expert_words_wide", (12, 5, 0), "sell", "a", False),
        ("expert_fragments", (9, 12, 0), "buy", "a", True),
        ("expert_fragments_wide", (6, 12, 0), "buy", "a", True),
        ("expert_words", (10, 10, 10), "sell", "b", True),
        ("expert_words", (0, 0, 0), "sell", "a", False),
        ("expert_words", (12, 10, 11), "sell", "a", False),  # missing a/c
        ("expert_words", (12, 10, 0), "buy sell", "b", True),  # exact 25% vote
        ("expert_words", (12, 10, 0), "buy weak", "a", True),
        ("expert_words", (12, 10, 0), "unknown", "a", True),
    ],
)
def test_expert_direction_thresholds_and_abstention(
    method, scores, prompt, answer, consulted
):
    events = []
    weights = {"buy": 3, "sell": -5, "weak": -4}
    if "fragments" in method:
        weights = {":<bu": 3}
    predict = experts.compile_experts(
        LABELS,
        scorer(scores),
        [edge(weights=weights)],
        method,
        lambda *args: events.append(args),
    )
    assert predict(prompt) == answer
    original = LABELS[scores.index(max(scores))]
    assert events == ([(original, answer)] if consulted else [])


def test_only_the_matching_expert_runs_and_unsupported_pairs_skip_feature_work(
    monkeypatch,
):
    calls, events = [], []
    features = experts._features

    def track(q, fragments):
        calls.append(q)
        return features(q, fragments)

    monkeypatch.setattr(experts, "_features", track)
    bank = json.loads(
        json.dumps(
            [edge(weights={"ticket": 10}), edge("b", "c", weights={"ticket": -20})]
        )
    )
    for scores, expected in [
        ((9, 10, 0), "a"),
        ((0, 10, 9), "c"),
        ((9, 0, 10), "c"),
        ((10, 0, 0), "a"),
    ]:
        classify = experts.compile_experts(
            LABELS,
            scorer(scores),
            bank,
            "expert_words",
            lambda *args: events.append(args),
        )
        assert classify("ticket") == expected
    assert calls == ["ticket", "ticket"]
    assert events == [("b", "a"), ("b", "c")]


@pytest.mark.parametrize(
    "bank",
    [
        None,
        [None],
        [edge(weights={})] * (experts.LIMIT + 1),
        [edge(weights={})] * 2,
        [edge("a", "a", weights={})],
        [edge("b", "a", weights={})],
        [edge("a", "z", weights={})],
        [edge(mistakes=0, weights={})],
        [edge(mistakes=7, weights={})],
        [dict(edge(weights={}), support=[2, 3])],
        [dict(edge(weights={}), support=[True, 3])],
        [edge()],
        [edge(weights={"word": 0})],
        [edge(weights={"word": True})],
        [edge(weights={1: 1})],
        [edge(weights={"word": 2**31})],
        [edge(weights={str(i): 1 for i in range(2 * experts.CUES + 1)})],
    ],
)
def test_malformed_bank_is_rejected_before_inference(bank):
    with pytest.raises(Problem):
        experts.compile_experts(LABELS, scorer((2, 2, 1)), bank, "expert_words", None)


def test_precomputed_words_count_shared_fragments_once_and_keep_unknown_terms():
    words = ["calling", "call", "foo", "résumé"]
    vocabulary = {word: experts._features(word, True) for word in words}
    table = {
        ":<ca": 5,
        ":all": 2,
        ":ing": -3,
        "calling": -7,
        "call": 3,
        "recalled": 1,
        ":led": -2,
        ":rés": 1,
    }
    index = {w: tuple(table.keys() & parts) for w, parts in vocabulary.items()}
    for prompt in [
        "Call calling calling.",
        "recalled foo",
        "réSumé CALLING",
        "calling recalled",
        "123",
        "",
        "Call! CALL",
    ]:
        assert experts._active_cues(
            prompt, index, table
        ) == table.keys() & experts._features(prompt, True)


@pytest.mark.parametrize("method", list(experts.METHODS))
def test_generated_expert_module_round_trip(method, tmp_path):
    ops = ("word_ngrams", "averaged_perceptron", method)
    pairs = [
        (f"{verb} the ticket {i}", y)
        for i in range(4)
        for verb, y in (("book", "a"), ("refund", "b"))
    ]
    script = tmp_path / "candidate.py"
    script.write_text(programs.emit(ops))
    generated = runpy.run_path(str(script))
    model = generated["train"](pairs, expert_plan=[edge()])
    assert model["primary"] == programs.fit(pairs, ops[:-1])
    classify = generated["classifier"](json.loads(json.dumps(model)))
    assert all(classify(q) == y for q, y in pairs)
    model["primary"]["labels"].reverse()
    with pytest.raises(Problem, match="primary"):
        programs.compile_model(model)


@pytest.mark.parametrize(
    "ops",
    [
        ("expert_words",),
        ("ridge", "lsa", "expert_words"),
        ("word_ngrams", "review_vectors", "expert_fragments"),
        ("word_ngrams", "expert_words", "expert_fragments_wide"),
        ("char_ngrams", "expert_unknown"),
    ],
)
def test_no_nested_or_unknown_experts(ops):
    with pytest.raises(Problem):
        programs.emit(ops)
