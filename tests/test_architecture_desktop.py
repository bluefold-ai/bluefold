"""Initial-training architecture comparisons, input isolation and adoption gates."""

import json

import pytest

from bluefold import api, home_stream
from bluefold.engine import Problem
from yoomi import classifier_architecture as arch
from yoomi import local_classifier
from yoomi import research_program as program

from .test_local_classifier import suite


def test_cascade_tie_retains_text_model_and_keeps_cases_private(place):
    suite(place)
    before = api.traces(place)
    frames = []
    with home_stream.window(frames.append):
        report = api.train_agent_classifier(
            place, "dev", "test", max_ms=100, architectures=True
        )
    assert report["chosen"] == arch.TEXT and report["decision"] == "review"
    study = report["architectureStudy"]
    assert "validation" not in study and study["control"] == arch.TEXT
    assert len(report["history"]) == len(study["comparisons"]) == 3
    assert [c["routed"] for c in study["comparisons"]] == [None, None, 0]
    assert "train stop" not in json.dumps(report)
    assert "train ticket" not in json.dumps(frames)
    assert api.traces(place) == before
    assert (
        local_classifier.predict(json.loads(json.dumps(report["model"])), "train stop")
        == "rail"
    )


@pytest.mark.parametrize("lose", [True, False])
def test_validation_checks_the_matching_text_control_even_when_total_improves(
    place, monkeypatch, lose
):
    suite(place)
    validation = [
        dict(id=str(i), prompt=q, expected="rail", response="bus")
        for i, q in enumerate(["train alpha", "train beta", "express gamma"])
    ]
    api.import_agent_run(place, "new", validation)
    original = program.fit

    def fit(data, ops):
        assert not any(q in {r["prompt"] for r in validation} for q, _ in data)
        model = original(data, ops)
        if ops == arch.DESKTOP[arch.TEXT]:
            model["weights"] = {
                "train": {"0": 8, "1": 7},
                "bus": {"0": 10},
                "express": {"1": 8, "0": 7},
            }
        elif ops == arch.VECTORS:
            model["weights"] = {
                "train": {"1": 1},
                "bus": {"1": 1},
                "express": {"0" if lose else "1": 1},
            }
        return model

    monkeypatch.setattr(program, "fit", fit)
    report = api.train_agent_classifier(
        place, "dev", "new", architectures=True, trials=3, max_ms=100, goal=60
    )
    study = report["architectureStudy"]
    assert report["chosen"] == arch.CASCADE
    assert study["comparisons"][-1] == dict(name=arch.CASCADE, correct=6, routed=3)
    assert len(study["review"]["fixed"]) == 3
    assert study["validation"]["plain"] == 1
    assert study["validation"]["candidate"] == (2 if lose else 3)
    assert study["validation"]["regressed"] == (["2"] if lose else [])
    assert study["validation"]["review"]["correctable"] == ["0", "1"]
    assert report["decision"] == ("blocked" if lose else "review")
    assert report["reasons"] == (
        ["The new architecture lost validation passes from the matching refit."]
        if lose
        else []
    )


def test_no_eligible_architecture_does_not_use_validation_for_fallback(place):
    suite(place)
    result = api.train_agent_classifier(
        place, "dev", "test", architectures=True, max_ms=0.000001
    )
    assert result["decision"] == "keep_baseline" and result["model"] is None
    assert (
        result["validation"] is None and "validation" not in result["architectureStudy"]
    )
    assert result["bottleneck"]["focus"]


@pytest.mark.parametrize(
    "options",
    [
        dict(architectures=1),
        dict(architectures=True, trials=2),
        dict(architectures=True, research=True),
        dict(architectures=True, paired=True),
        dict(architectures=True, share_memory=True),
    ],
)
def test_architecture_option_guards(place, options):
    with pytest.raises(Problem, match="architectures|sharing"):
        api.train_agent_classifier(place, "dev", "test", **options)
