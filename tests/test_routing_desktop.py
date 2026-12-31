"""Check fold-local routing, saved evidence and opt-in desktop behavior."""

import json

import pytest

from bluefold import api, home_stream
from bluefold.engine import Problem
from yoomi import classifier_architecture as arch
from yoomi import expert_memory, local_classifier
from yoomi import research_program as programs

from .test_expert_desktop import reservations, run
from .test_intent_desktop import _matched_cases


def test_routing_plans_are_shared_within_folds_and_export_only_counts(
    place, monkeypatch
):
    rows, held = _matched_cases(place, monkeypatch)
    plans = {}

    def discover(training, group, ops, *, project):
        assert project == place and ops == arch.DESKTOP[arch.TEXT]
        ids = frozenset(r["id"] for r in training)
        assert ids not in plans
        [edge] = programs.discover_intents(training, group, ops)
        plans[ids] = edge["examples"]
        # Inject a restored pair and extra private metadata to check the export.
        return [
            dict(
                edge,
                remembered=True,
                gapPct=40,
                evidence=dict(fixes=3, losses=0, reviews=6, prompt="private marker"),
            )
        ]

    monkeypatch.setattr(programs, "discover_routes", discover)
    recorded = api.traces(place)
    frames = []
    with home_stream.window(frames.append):
        result = run(place, gaps=True, intent=True, routing=True, trials=3)
    assert api.traces(place) == recorded
    assert set(plans) == {
        frozenset(r["id"] for r in rows if not r["id"].startswith(f"{fold}-"))
        for fold in range(5)
    }
    assert any("routing limits" in frame["text"] for frame in frames)
    assert sum("Cross-validation" in frame["text"] for frame in frames) == 3
    study = result["expertStudy"]
    control, routed, cautious = study["comparisons"]
    assert control["name"] == arch.TEXT
    assert routed["name"] == study["selected"] == "Routed experts"
    assert cautious["name"] == "Cautious routed experts"
    assert routed["correct"] == cautious["correct"] > control["correct"]
    assert routed["changed"] == routed["fixed"] == 8
    assert study["validation"]["fixed"] == study["validation"]["abstained"] == 1
    assert result["decision"] == "review"
    [pair] = study["pairs"]
    assert pair["remembered"] is True and study["rememberedPairs"] == 1
    assert pair["evidence"] == dict(fixes=3, losses=0, reviews=6)
    assert pair["generated"] == 2 * study["matchedPairs"] > 0
    assert pair["gapPct"] == result["model"]["experts"][0]["gapPct"] == 40
    saved = json.dumps([result, frames])
    assert "private marker" not in saved
    assert all(e["prompt"] not in saved for batch in plans.values() for e in batch)
    model = json.loads(saved)[0]["model"]
    for row in held:
        assert row["prompt"] not in saved
        assert local_classifier.predict(model, row["prompt"]) == row["expected"]


def test_routing_is_optional_and_handles_no_experts(place):
    reservations(place)
    result = run(place, gaps=True, intent=True, routing=True)
    study = result["expertStudy"]
    assert study["pairs"] == [] and study["rememberedPairs"] == 0
    assert study["selected"] is None and result["chosen"] == arch.TEXT


def test_routing_replays_earlier_groups_only_on_opt_in_and_reuses_counts(
    place, monkeypatch
):
    cities = (
        "Tokyo",
        "London",
        "Paris",
        "Berlin",
        "Dublin",
        "Oslo",
        "Stockholm",
        "Seoul",
    )
    rows, held = _matched_cases(place, monkeypatch, cities=cities)
    cache = place / "eval/expert-routes.json"
    ordinary = run(place, gaps=True, intent=True)
    assert "rememberedPairs" not in ordinary["expertStudy"] and not cache.exists()
    study = run(place, gaps=True, intent=True, routing=True)["expertStudy"]
    [pair] = study["pairs"]
    assert pair["remembered"] is False and study["rememberedPairs"] == 0
    assert pair["evidence"]["fixes"] > 0
    assert pair["evidence"]["reviews"] < len(rows)
    saved = cache.read_text()
    assert all(row["prompt"] not in saved for row in rows + held)

    def fail(*args, **kwargs):
        pytest.fail("Matching replay outcomes should come from this project's cache.")

    monkeypatch.setattr(expert_memory, "_probe", fail)
    assert run(place, gaps=True, intent=True, routing=True)["expertStudy"] == study


@pytest.mark.parametrize(
    "invalid",
    [
        dict(routing=1),
        dict(routing=None),
        dict(intent=False),
        dict(gaps=False),
        dict(experts=False),
        dict(research=True),
        dict(share_memory=True),
        dict(architectures=True),
        dict(paired=True),
        dict(trials=2),
    ],
)
def test_routing_requires_initial_current_request_training(place, invalid):
    options = dict(experts=True, gaps=True, intent=True, routing=True, trials=3)
    options.update(invalid)
    with pytest.raises(Problem, match="experts|sharing"):
        api.train_agent_classifier(place, "dev", "test", **options)
    with pytest.raises(Problem, match="experts"):
        local_classifier.train(
            place, "dev", "test", goal=100, max_ms=1, stamp=None, **options
        )
