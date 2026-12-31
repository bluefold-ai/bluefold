"""Pair expert discovery, comparison and validation through the desktop API."""

import json

import pytest

from bluefold import api, home_stream
from bluefold.engine import Problem
from yoomi import classifier_architecture as arch
from yoomi import local_classifier
from yoomi import research_program as programs

from .test_contrast_pairs import case
from .test_local_classifier import suite


def reservations(place, *, loss=False):
    rows = []
    for i, city in enumerate(("London", "Paris", "New York", "Amsterdam")):
        rows.append(case(f"{i}-book", f"book ticket to {city}", "book", "refund"))
        rows.append(case(f"{i}-refund", f"refund cancelled ticket to {city}", "refund"))
    api.import_agent_run(place, "dev", rows)
    held = (
        "book my pass",
        "book tickets",
        "replace cancelled order" if loss else "fresh booking",
    )
    api.import_agent_run(
        place, "test", [case(str(i), q, "book", "refund") for i, q in enumerate(held)]
    )
    return rows, held


def run(place, **options):
    return api.train_agent_classifier(
        place, "dev", "test", experts=True, goal=60, max_ms=100, **options
    )


def test_groups_stay_together_and_plans_are_shared_only_within_a_training_split(
    place, monkeypatch
):
    rows, held = reservations(place)
    discover, fit = programs.discover_experts, programs.fit
    plans = {}
    consumers = {}

    def record(training, group, ops):
        assert ops == arch.DESKTOP[arch.TEXT]
        split = tuple((r["prompt"], r["expected"]) for r in training)
        assert split not in plans
        assert all(group(r["id"]) == r["id"].split("-")[0] for r in training)
        plans[split] = discover(training, group, ops)
        return plans[split]

    def inspect(data, ops, **kwargs):
        assert not any(q in held for q, _ in data)
        if "expert_plan" in kwargs:
            split = tuple(data)
            assert kwargs["expert_plan"] is plans[split]
            consumers.setdefault(split, []).append(ops[-1])
        return fit(data, ops, **kwargs)

    monkeypatch.setattr(programs, "discover_experts", record)
    monkeypatch.setattr(programs, "fit", inspect)
    result = run(place, trials=8)
    assert result["grouped"] and result["cv"]["sizes"] == [2] * 4
    assert len(result["history"]) == 3
    assert len(plans) == 5 and plans.keys() == consumers.keys()
    for fold in range(5):
        split = tuple(
            (r["prompt"], r["expected"])
            for r in rows
            if not r["id"].startswith(f"{fold}-")
        )
        assert sorted(consumers[split]) == ["expert_fragments", "expert_words"]


@pytest.mark.parametrize("loss", [False, True])
def test_experts_beat_the_control_but_must_retain_its_passes(place, monkeypatch, loss):
    # Force a close primary call. The inner folds still discover their own errors
    # and each expert learns its binary weights from the local training data.
    _, held = reservations(place, loss=loss)
    fit = programs.fit

    def close_scores(data, ops, **kwargs):
        model = fit(data, ops, **kwargs)
        if ops == arch.DESKTOP[arch.TEXT]:
            model["weights"] = {
                "book": {"0": 7, "1": 8},
                "refund": {"1": 50},
                "cancelled": {"0": 8, "1": 7},
            }
        return model

    monkeypatch.setattr(programs, "fit", close_scores)
    before = api.traces(place)
    frames = []
    with home_stream.window(frames.append):
        result = run(place, trials=3)
    assert api.traces(place) == before
    assert sum("Cross-validation" in f["text"] for f in frames) == 3
    assert "book ticket" not in json.dumps(frames)
    assert all(q not in json.dumps(result) for q in held)
    study = result["expertStudy"]
    assert study["control"] == arch.TEXT
    assert study["selected"] == result["chosen"] == "Word experts"
    assert study["pairs"] == [
        dict(labels=["book", "refund"], mistakes=4, support=[4, 4])
    ]
    assert study["comparisons"] == [
        dict(name=arch.TEXT, correct=4, routed=None, fixed=0, lost=0, experts=0),
        dict(name="Word experts", correct=8, routed=4, fixed=4, lost=0, experts=1),
        dict(name="Fragment experts", correct=8, routed=4, fixed=4, lost=0, experts=1),
    ]
    assert study["validation"] == dict(
        plain=1,
        candidate=2 if loss else 3,
        total=3,
        routed=3 if loss else 2,
        fixed=2,
        regressed=["2"] if loss else [],
    )
    assert result["decision"] == ("blocked" if loss else "review")
    assert result["reasons"] == (
        ["Pair experts lost validation passes from the matching refit."] if loss else []
    )
    assert (
        local_classifier.predict(json.loads(json.dumps(result["model"])), held[0])
        == "book"
    )


def test_insufficient_support_uses_text_model_and_does_not_activate_experts(place):
    suite(place)
    api.import_agent_run(
        place,
        "dev-small",
        [
            case("a", "train station", "rail"),
            case("b", "train ticket", "rail", "bus"),
            case("c", "bus station", "bus"),
            case("d", "bus ticket", "bus"),
        ],
    )
    result = api.train_agent_classifier(
        place, "dev-small", "test", experts=True, max_ms=100
    )
    study = result["expertStudy"]
    assert result["chosen"] == arch.TEXT and "experts" not in result["model"]
    assert (
        study["selected"] is None and study["pairs"] == [] and "validation" not in study
    )
    assert [item["routed"] for item in study["comparisons"]] == [None, 0, 0]


def test_no_eligible_model_preserves_diagnostic_and_skips_validation(place):
    suite(place)
    result = api.train_agent_classifier(
        place, "dev", "test", experts=True, max_ms=0.000001
    )
    assert result["decision"] == "keep_baseline" and result["bottleneck"]["focus"]
    assert result["expertStudy"]["selected"] is None
    assert result["validation"] is None and "validation" not in result["expertStudy"]


@pytest.mark.parametrize(
    "options",
    [
        dict(experts=1),
        dict(experts=True, trials=2),
        dict(experts=True, research=True),
        dict(experts=True, paired=True),
        dict(experts=True, architectures=True),
        dict(experts=True, share_memory=True),
    ],
)
def test_invalid_expert_options(place, options):
    with pytest.raises(Problem, match="experts|sharing"):
        api.train_agent_classifier(place, "dev", "test", **options)
