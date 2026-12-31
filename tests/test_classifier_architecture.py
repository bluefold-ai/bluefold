"""Scores and decisions for the local vector and two-stage classifiers."""

import json

import pytest

from bluefold.engine import Problem
from yoomi import classifier_architecture as architecture
from yoomi import local_classifier
from yoomi import research_program as program

from .test_research_program import PAIRS

CASCADE = architecture.DESKTOP[architecture.CASCADE]


@pytest.mark.parametrize(
    ("first", "second", "answer"),
    [
        ((12, 9, 2), (1, 7, 2), "bus"),  # exactly at the 25% margin
        ((9, 2, 11), (1, 0, 0), "air"),
        ((9, 10, 3), (2, 1, 7), "bus"),  # reviewer prefers third place
        ((10, 9, 1), (1, 5, 5), "air"),  # tied review
        ((10, 9, 1), (-1, 0, -2), "air"),  # no positive evidence
        ((2, 8, 8), (0, 1, 2), "rail"),
        ((8, 8, 8), (0, 0, 1), "air"),  # stable top two exclude rail
        ((8, 7, 7), (0, 0, 1), "air"),
        ((0, 0, 0), (0, 0, 0), "air"),
    ],
)
def test_review_requires_a_unique_positive_vote_for_the_runner_up(
    first, second, answer
):
    labels = ["air", "bus", "rail"]
    events = []

    def scorer(scores, offset):
        def score(prompt):
            assert prompt == "private question"
            return tuple(s + offset for s in scores), offset

        return score

    predict = architecture.cascade(
        labels,
        scorer(first, 2**63),
        scorer(second, 2**31),
        lambda *args: events.append(args),
    )
    assert predict("private question") == answer
    assert events == [(labels[first.index(max(first))], answer)]


def test_confident_or_single_label_prediction_skips_review():
    def unexpected(*args):
        pytest.fail("Unexpected review or observer call")

    classify = architecture.cascade(
        ["air", "bus", "rail"], lambda _: ((12, 20, 28), 8), unexpected, unexpected
    )
    assert classify("question") == "rail"
    assert (
        architecture.cascade(["only"], unexpected, unexpected, unexpected)("q")
        == "only"
    )


def test_vector_scores_discount_rare_terms_and_ignore_class_neutral_terms():
    model = program.fit(PAIRS, architecture.VECTORS)
    weights = model["weights"]
    # Each ticket class has one ticket and one other example. Its own terms
    # point to a single coordinate of the normalized class centroid.
    assert "ticket" not in weights
    assert weights["train"] == {"2": round(2**20 * 2 / 5)}
    assert weights["train ticket"] == {"2": 2**18}
    scores, bias = program._packed(model, True)("TRAIN ticket train ticket")
    assert tuple(s - bias for s in scores) == (0, 0, weights["train"]["2"] + 2**18)


@pytest.mark.parametrize(
    "ops",
    [
        *architecture.DESKTOP.values(),
        ("ridge", "lsa"),
        ("ridge", "review_lsa"),
        ("ridge", "review_vectors"),
    ],
)
def test_exported_architecture_predicts_after_json_round_trip(ops):
    if "ridge" in ops:
        pytest.importorskip("numpy")
    model = json.loads(json.dumps(program.fit(PAIRS, ops)))
    events = []
    predict = program.compile_model(model, on_review=lambda *args: events.append(args))
    for prompt, expected in PAIRS:
        assert predict(prompt) == local_classifier.predict(model, prompt) == expected
    events.clear()
    assert predict("") == model["labels"][0] == "air"
    assert events == ([("air", "air")] if "reviewer" in model else [])


@pytest.mark.parametrize("stage", ["primary", "reviewer"])
@pytest.mark.parametrize(
    ("key", "value"),
    [
        ("labels", ["bus", "air", "rail"]),
        ("ops", ["word_ngrams"]),
        ("schema", "unknown"),
    ],
)
def test_changed_component_cannot_be_compiled(stage, key, value):
    model = program.fit(PAIRS, CASCADE)
    model[stage][key] = value
    with pytest.raises(Problem):
        program.compile_model(model)


def test_latent_scores_match_explicit_ridge_on_a_rank_deficient_matrix():
    np = pytest.importorskip("numpy")
    x = np.array([[1.0, 2.0, 0.0], [0.0, 2.0, 1.0], [2.0, 4.0, 0.0], [0.0, 0.0, 0.0]])
    y = np.eye(2)[[0, 1, 0, 1]]
    expected = np.linalg.solve(x.T @ x + 0.5 * np.eye(x.shape[1]), x.T @ y)
    np.testing.assert_allclose(architecture.latent_weights(x, y), expected, atol=1e-12)


def test_lsa_keeps_the_largest_256_modes():
    np = pytest.importorskip("numpy")
    scales = np.arange(1.0, 258.0)
    x = np.diag(scales)
    y = np.ones((len(scales), 1))
    expected = scales / (scales**2 + 0.5)
    expected[0] = 0
    np.testing.assert_allclose(architecture.latent_weights(x, y), expected[:, None])


@pytest.mark.parametrize(
    "ops",
    [
        ("class_vectors",),
        ("char_ngrams", "class_vectors"),
        (*architecture.VECTORS, "ridge"),
        (*architecture.VECTORS, "review_vectors"),
        ("review_vectors",),
        ("review_vectors", "ridge", "review_lsa"),
        ("ridge", "review_vectors", "review_vectors"),
        ("lsa",),
        ("word_ngrams", "review_lsa"),
        ("ridge", "lsa", "review_vectors"),
        ("ridge", "lsa", "review_lsa"),
    ],
)
def test_invalid_architecture_cannot_be_trained_or_exported(ops):
    with pytest.raises(Problem):
        program.fit(PAIRS, ops)
    with pytest.raises(Problem):
        program.emit(ops)


def test_review_summary_separates_reversals_from_abstentions_and_wrong_switches():
    events = {
        "fix": ("bus", "rail"),
        "loss": ("bus", "air"),
        "miss": ("air", "rail"),
        "abstain": ("rail", "rail"),
    }
    rows = [
        dict(id=str(i), prompt=q, expected=label)
        for i, (q, label) in enumerate(
            [
                ("fix", "rail"),
                ("loss", "bus"),
                ("miss", "bus"),
                ("abstain", "rail"),
                ("skip", "air"),
            ]
        )
    ]
    assert architecture.review_summary(events, rows) == dict(
        routed=["0", "1", "2", "3"],
        changed=["0", "1", "2"],
        fixed=["0"],
        regressed=["1"],
    )


def test_compiled_stages_use_their_own_score_offsets():
    model = program.fit(PAIRS, CASCADE)
    model["primary"]["weights"] = {"trip": {"0": 2**33, "1": 2**33 - 1, "2": -4}}
    model["reviewer"]["weights"] = {"trip": {"1": 1}}
    reviews = []
    predict = program.compile_model(model, on_review=lambda *args: reviews.append(args))
    assert predict("trip") == "bus"
    assert reviews == [("air", "bus")]
