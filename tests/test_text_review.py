"""Exercise automatic disagreement review outside the CLI Assistant study."""

import json
from copy import deepcopy

import pytest

from bluefold.engine import Problem
from yoomi import text_trainer as text
from yoomi.improvement import Goal, Measurement, Search


def example():
    training = text.example()["training"]
    return training, dict(
        review="tf-idf", baseline={}, challenger={"unit": "char", "ngram": 3}
    )


def test_separate_representations_and_training_only_evidence():
    training, config = example()
    model = text.train(training, config)
    first, second = (
        text.train(training, config[k]) for k in ("baseline", "challenger")
    )
    artifact = text.export_model(model)
    encoded = json.dumps(artifact)
    assert "invoice" not in encoded and "parcels" not in encoded
    loaded = text.load_model(json.loads(encoded))
    for prompt, expected in [
        ("parcels", "shipping"),
        ("invoices status", "shipping"),
        ("payment", "billing"),
    ]:
        before, after = first(prompt), second(prompt)
        assert (
            loaded(prompt)
            == model(prompt)
            == {
                "response": expected,
                "features": before["features"] + 2 * after["features"],
            }
        )
    assert (
        first("parcels")["response"]
        == second("invoices status")["response"]
        == "billing"
    )
    # Labels with equal independent support retain the original prediction.
    for key in artifact["evidence"]:
        artifact["evidence"][key] = {"0": 1, "1": 1}
    assert text.load_model(artifact)("parcels")["response"] == "billing"
    assert model("parcels")["response"] == "shipping"


def test_review_rejects_mixed_models_untrusted_tables_and_nested_reviews():
    training, config = example()
    artifact = text.export_model(text.train(training, config))
    for change in [
        {"baseline": artifact},
        {"baseline": artifact["challenger"]},
        {"baseline": artifact["baseline"] | {"labels": ["other", "labels"]}},
        {"evidence": {}},
        {"evidence": []},
        {"extra": []},
    ]:
        with pytest.raises(Problem):
            text.load_model(artifact | change)
    for bad in ({"2": 1}, {"0": True}, {"1": 2**20 + 1}, {}):
        evidence = artifact["evidence"].copy()
        evidence[next(iter(evidence))] = bad
        with pytest.raises(Problem):
            text.load_model(artifact | {"evidence": evidence})
    for patch in ({"review": "other"}, {"baseline": config}, {"challenger": {}}):
        with pytest.raises(Problem):
            text.train(training, config | patch)


def _proposal(goal):
    baseline = Measurement({"a": True, "b": False, "c": False}, {"features": 5})
    challenger = Measurement({"a": False, "b": True, "c": True}, {"features": 8})
    search = Search(baseline, goal=goal)
    search.consider("other", challenger)
    configs = {"baseline": {}, "other": {"unit": "char", "ngram": 3}}
    return search.feedback() | {"configs": configs}


def test_generated_repair_policy_counts_all_tables_and_avoids_duplicates():
    state = _proposal(Goal(maximums={"features": 21}))
    untouched = deepcopy(state)
    proposal = text.propose(state)
    assert state == untouched and proposal["repairOf"] == "other"
    assert proposal["config"] == text.trial_settings(example()[1])
    state["configs"][proposal["name"]] = proposal["config"]
    assert "repairOf" not in text.propose(state)
    assert text.propose(_proposal(Goal(metric="correct")))["repairOf"] == "other"
    for goal in (
        Goal(maximums={"features": 20}),
        Goal(max_increase_pct={"features": 300}),
        Goal(max_regressions=1),
        Goal(direction="minimize"),
        Goal(metric="features"),
    ):
        assert "repairOf" not in (text.propose(_proposal(goal)) or {})


def test_class_scores_keep_old_integer_order_even_at_maximum_size():
    keys = {f"{i:032x}": {"0": 2**20, "1": 2**20} for i in range(2048)}
    assert text._scores(keys, 2)(keys) == 0
    keys[next(iter(keys))]["0"] -= 1
    assert text._scores(keys, 2)(keys) == 1
