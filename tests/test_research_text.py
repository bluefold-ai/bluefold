"""Exercise train-only text representations and portable ranked predictions."""

import json

import pytest

from bluefold.engine import Problem
from yoomi import research_text

TRAINING = [
    dict(input="red", expected="a"),
    dict(input="blue", expected="a"),
    dict(input="green", expected="b"),
    dict(input="red green", expected="c"),
]


@pytest.mark.parametrize("method, expected", [("tfidf", "bca"), ("ridge", "abc")])
def test_rank_all_classes_and_restore_without_training_data_or_numpy(
    monkeypatch, method, expected
):
    if method == "ridge":
        pytest.importorskip("numpy")
    assert method in research_text.available()
    fitted = research_text.train(TRAINING, method)
    artifact = research_text.export_model(fitted)
    assert artifact["format"] == "yoomi-research-text-v1"
    assert artifact["method"] == method
    wire = json.dumps(artifact, allow_nan=False)
    assert "green" not in wire and "blue" not in wire

    monkeypatch.setattr(research_text, "_numpy", lambda: None)
    restored = research_text.load_model(artifact)
    restored_json = research_text.load_model(json.loads(wire))
    features = len(artifact["weights"])
    artifact["weights"].clear()
    artifact["labels"].reverse()
    for model in (fitted, restored, restored_json):
        assert model.rank("BLUE, green!") == list(expected)
        assert model("blue green") == dict(response=expected[0], features=features)
        assert model.rank("blue blue green")[0] == "a"
        assert model.rank("greenery")[0] == "b"
        assert model.rank("red green")[0] == "c"
        assert model.rank("!?") == ["a", "b", "c"]


def test_centroids_work_without_numpy(monkeypatch):
    monkeypatch.setattr(research_text, "_numpy", lambda: None)
    assert research_text.available() == ["tfidf"]
    assert research_text.train(TRAINING, "tfidf")("green")["response"] == "b"
    with pytest.raises(Problem, match="NumPy"):
        research_text.train(TRAINING, "ridge")


@pytest.mark.parametrize("method", ["tfidf", "ridge"])
def test_bounded_vocabulary_and_primal_ridge_on_many_examples(monkeypatch, method):
    if method == "ridge":
        pytest.importorskip("numpy")
    # Exercise pruning and the dense cell limit with small allocations in CI.
    monkeypatch.setattr(research_text, "_MAX_FEATURES", 64)
    monkeypatch.setattr(research_text, "_MAX_CELLS", 5000 * 32)
    training = [
        dict(input=f"{label} {i}", expected=label)
        for i in range(2500)
        for label in ("red", "green")
    ]
    model = research_text.train(training, method)
    assert model("green") == dict(
        response="green", features=64 if method == "tfidf" else 32
    )
    assert model("red")["response"] == "red"


@pytest.mark.parametrize("method", ["tfidf", "ridge"])
def test_punctuation_only_inputs_have_a_stable_tie(method):
    if method == "ridge":
        pytest.importorskip("numpy")
    rows = [dict(input="...", expected="z"), dict(input="!", expected="a")]
    fitted = research_text.train(rows, method)
    restored = research_text.load_model(research_text.export_model(fitted))
    assert restored("unknown") == dict(response="a", features=0)


def test_validate_training_and_prediction_inputs():
    with pytest.raises(Problem):
        research_text.train(TRAINING, "unknown")
    with pytest.raises(Problem):
        research_text.train(TRAINING[:2], "tfidf")
    with pytest.raises(Problem):
        research_text.train(TRAINING * 1251, "ridge")
    with pytest.raises(Problem):
        research_text.export_model({})
    fitted = research_text.train(TRAINING, "tfidf")
    for bad in (None, " ", "x" * 4097):
        with pytest.raises(Problem):
            fitted.rank(bad)


def test_reject_untrusted_model_shapes_hashes_and_numeric_values():
    artifact = research_text.export_model(research_text.train(TRAINING, "tfidf"))
    key = next(iter(artifact["weights"]))
    for change in (
        {"format": "wrong"},
        {"extra": True},
        {"method": "other"},
        {"labels": ["a", "a", "c"]},
        {"labels": ["a", "b", None]},
        {"labels": ["b", "c", "a"]},
        {"weights": {"raw word": [1, 2, 3]}},
        {"weights": {key: [1, 2]}},
        {"weights": {key: [1, 2, True]}},
        {"weights": {key: [1, 2, -0.01]}},
        {"weights": {key: [1, 2, float("nan")]}},
        {"method": "ridge", "weights": {key: [1, 2, float("inf")]}},
        {"method": "ridge", "weights": {key: [1, 2, 10**100]}},
    ):
        with pytest.raises(Problem):
            research_text.load_model(artifact | change)
