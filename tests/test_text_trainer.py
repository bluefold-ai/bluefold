"""Run the desktop CPU trainer and planner without a project or network."""

import json
from copy import deepcopy

import pytest

from bluefold.engine import Problem
from yoomi import experiment, text_trainer
from yoomi.improvement import Goal, Measurement, Search


def test_train_on_custom_labels_and_reload_independent_json_artifact():
    rows = [
        dict(id="x", input="private glacier forecast", expected="weather"),
        dict(id="y", input="private galaxy survey", expected="astronomy"),
    ]
    model = text_trainer.train(rows, {})
    before = model("Glacier updates")
    assert before["response"] == "weather"
    assert model("nearby galaxies and galaxy clusters")["response"] == "astronomy"
    artifact = text_trainer.export_model(model)
    assert before["features"] == len(artifact["weights"]) == 4
    wire = json.dumps(artifact, allow_nan=False)
    assert "glacier" not in wire and "private" not in wire
    restored = text_trainer.load_model(json.loads(wire))
    artifact["weights"].clear()
    rows[0]["expected"], rows[1]["expected"] = "astronomy", "weather"
    changed = text_trainer.train(rows, {})
    assert changed("Glacier updates")["response"] == "astronomy"
    assert restored("Glacier updates") == model("Glacier updates") == before


def test_dynamic_example_fits_new_models_and_verifies_selected_artifact():
    data = text_trainer.example()
    fitted, events = {}, []
    configs = {"baseline": data["baseline"]}
    (fixed,) = data["candidates"]
    configs[fixed["name"]] = fixed["config"]

    def fit(name):
        events.append(name)
        fitted[name] = text_trainer.train(data["training"], configs[name])
        return fitted[name]

    def propose(state):
        assert state["failed"] == ["d4"] and state["remaining"] == 3
        new = text_trainer.propose({**state, "configs": configs})
        assert new["reason"] and new["name"] == "char-3-512"
        configs[new["name"]] = new["config"]
        return new["name"], lambda: fit(new["name"])

    def validation():
        events.append("validate")
        return [experiment.Case(**row) for row in data["validation"]]

    report = experiment.run(
        fit("baseline"),
        {fixed["name"]: lambda: fit(fixed["name"])},
        development=[experiment.Case(**row) for row in data["development"]],
        validation=validation,
        propose=propose,
        budget=4,
        goal=Goal(target=100),
        check=lambda p, expected: p["response"] == expected,
        metrics=lambda predictions: {
            "features": max(p["features"] for p in predictions)
        },
    )
    assert events == ["baseline", "word-2-512", "char-3-512", "validate"]
    assert report["stop"] == "goal" and report["decision"] == "review"
    assert report["baseline"]["correct"] == 3
    assert [t["metrics"]["correct"] for t in report["history"]] == [3, 4]
    assert report["validation"]["baseline"]["correct"] == 1
    assert report["validation"]["metrics"]["correct"] == 2
    chosen = text_trainer.export_model(fitted[report["selected"]])
    assert chosen["config"] == configs["char-3-512"]
    assert text_trainer.load_model(chosen)("late parcels")["response"] == "shipping"


def _score(n, size):
    return Measurement(
        {f"d{i}": i < n for i in range(4)}, {} if size is None else {"features": size}
    )


def _feedback(n=3, size=10, goal=None, config=None):
    return Search(_score(n, size), goal=goal or Goal(target=100)).feedback() | {
        "configs": {"baseline": config or {}}
    }


def test_change_representation_based_on_coverage_and_regression():
    narrow = _feedback(3, size=None)
    assert text_trainer.propose(narrow)["config"] == dict(
        unit="char", ngram=3, maxFeatures=512
    )
    broad = _feedback(1)
    assert text_trainer.propose(broad)["config"] == dict(
        unit="char", ngram=2, maxFeatures=512
    )
    assert text_trainer.propose(_feedback(4)) is None
    assert text_trainer.propose(narrow | {"remaining": 0}) is None

    search = Search(_score(3, 10), goal=Goal(target=100))
    search.consider("bad", _score(2, 17))
    state = search.feedback() | {
        "configs": {"baseline": {}, "bad": {"unit": "char", "ngram": 3}}
    }
    untouched = deepcopy(state)
    suggested = text_trainer.propose(state)
    assert state == untouched
    assert "lost" in suggested["reason"] and suggested["config"]["unit"] == "word"
    assert suggested["config"]["ngram"] == 2
    state["configs"][suggested["name"]] = suggested["config"]
    assert text_trainer.propose(state)["config"] != suggested["config"]


def test_feature_limits_apply_before_training_and_control_proposals():
    training = text_trainer.example()["training"]
    for limit in (1, 2, 8, 2048):
        model = text_trainer.train(
            training, {"unit": "char", "ngram": 2, "maxFeatures": limit}
        )
        assert model("receipt")["features"] <= limit
    assert text_trainer.settings({}) == {"unit": "word", "ngram": 1, "maxFeatures": 512}
    limited = _feedback(size=4, config={"maxFeatures": 4})
    assert text_trainer.propose(limited)["config"]["maxFeatures"] == 8
    compact = _feedback(goal=Goal(metric="features", direction="minimize", target=6))
    assert text_trainer.propose(compact)["config"]["maxFeatures"] == 6
    constrained = _feedback(goal=Goal(maximums={"features": 5}))
    assert text_trainer.propose(constrained)["config"]["maxFeatures"] == 5
    assert text_trainer.propose(_feedback(goal=Goal(maximums={"features": 0}))) is None

    search = Search(_score(3, 10), goal=Goal(max_increase_pct={"features": 10}))
    search.consider("fragments", _score(4, 70))
    state = search.feedback() | {
        "configs": {"baseline": {}, "fragments": {"unit": "char", "ngram": 3}}
    }
    assert text_trainer.propose(state)["config"] == {
        "unit": "char",
        "ngram": 3,
        "maxFeatures": 11,
    }


@pytest.mark.parametrize(
    "bad",
    [
        {"unit": "code"},
        {"ngram": 0},
        {"ngram": 6},
        {"ngram": True},
        {"maxFeatures": False},
        {"maxFeatures": 2049},
        {"maxFeatures": 0},
        {"maxFeatures": 2.1},
        {"path": "bad"},
        None,
    ],
)
def test_preview_rejects_invalid_settings_without_fitting(monkeypatch, bad):
    monkeypatch.setattr(
        text_trainer, "class_vectors", lambda *_: pytest.fail("fitted during preview")
    )
    training = text_trainer.example()["training"]
    text_trainer.validate(training, [{}])
    with pytest.raises(Problem):
        text_trainer.validate(training, [bad])


def test_bounded_inputs_and_training_size():
    training = text_trainer.example()["training"]
    with pytest.raises(Problem, match="different training labels"):
        text_trainer.train(training[:2], {})
    for row in (
        dict(input=" ", expected="x"),
        dict(input="x", expected=1),
        dict(input="x" * 4097, expected="y"),
    ):
        with pytest.raises(Problem):
            text_trainer.validate_cases([row])
    with pytest.raises(Problem, match="training characters"):
        text_trainer.validate(
            [dict(input="x" * 4096, expected=str(i % 2)) for i in range(126)], [{}]
        )


def test_malformed_saved_models_are_not_loaded():
    data = text_trainer.example()
    artifact = text_trainer.export_model(text_trainer.train(data["training"], {}))
    token = next(iter(artifact["weights"]))
    for change in (
        {"schema": "other"},
        {"extra": 1},
        {"labels": ["x", "x"]},
        {"config": {}},
        {"weights": {token: {"9": 1}}},
        {"weights": {token: {"0": True}}},
    ):
        with pytest.raises(Problem):
            text_trainer.load_model(artifact | change)
