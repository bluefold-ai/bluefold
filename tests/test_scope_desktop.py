"""Scope training stays local to each split and exports aggregate evidence."""

import json

import pytest

from bluefold import api, home_stream
from bluefold.engine import Problem
from yoomi import classifier_architecture as arch
from yoomi import local_classifier
from yoomi import research_program as programs

from .test_expert_desktop import reservations, run
from .test_intent_desktop import _matched_cases


def _study(place):
    return run(place, gaps=True, intent=True, routing=True, scope=True, trials=3)


def test_scope_plans_shared_by_both_experts_and_only_counts_exported(
    place, monkeypatch
):
    rows, held = _matched_cases(place, monkeypatch)
    discover = programs.discover_scopes
    plans = {}

    def record(training, group, ops, *, project):
        assert project == place and ops == arch.DESKTOP[arch.TEXT]
        ids = frozenset(r["id"] for r in training)
        assert ids not in plans
        plan = discover(training, group, ops, project=project)
        [pair] = plan
        assert pair["scopeExamples"] and pair["examples"]
        plans[ids] = pair
        return plan

    monkeypatch.setattr(programs, "discover_scopes", record)
    before = api.traces(place)
    frames = []
    with home_stream.window(frames.append):
        report = _study(place)
    assert api.traces(place) == before
    assert set(plans) == {
        frozenset(r["id"] for r in rows if not r["id"].startswith(f"{fold}-"))
        for fold in range(5)
    }
    study = report["expertStudy"]
    control, scope, cautious = study["comparisons"]
    assert control["name"] == arch.TEXT
    assert scope["name"] == study["selected"] == "Scope experts"
    assert cautious["name"] == "Cautious scope experts"
    assert report["decision"] == "review"
    for review in (scope, cautious, study["validation"]):
        assert review["changed"] == review["reviewReasons"]["override"] > 0
        assert review["routed"] == sum(review["reviewReasons"].values())
        assert (
            review["unchanged"]
            == review["abstained"] + review["reviewReasons"]["agree"]
        )

    [pair] = study["pairs"]
    final = plans[frozenset(r["id"] for r in rows)]
    assert pair["generated"] == study["generated"] == len(final["examples"])
    assert 2 * study["matchedPairs"] == study["generated"] == report["model"]["extra"]
    assert pair["scopePairs"] == study["scopePairs"] > 0
    assert (
        2 * study["scopePairs"]
        == len(final["scopeExamples"])
        == report["model"]["scopeExtra"]
    )
    assert pair["gapPct"] == report["model"]["experts"][0]["gapPct"]
    saved = json.dumps([report, frames])
    assert all(
        item[field] not in saved
        for plan in plans.values()
        for item in plan["scopeExamples"]
        for field in ("prompt", "target", "protected")
    )
    model = json.loads(saved)[0]["model"]
    for row in held:
        assert row["prompt"] not in saved
        assert local_classifier.predict(model, row["prompt"]) == row["expected"]
    # Swapping the same two actions leaves the primary word scores unchanged.
    book, refund = "book an outbound ticket", "refund my cancelled ticket"
    for target, protected, label in ((book, refund, "book"), (refund, book, "refund")):
        request = f"Please {target} but do not {protected}."
        assert local_classifier.predict(model, request) == label


def test_scope_needs_its_own_examples_in_final_fit(place, monkeypatch):
    rows, _ = _matched_cases(place, monkeypatch)
    discover = programs.discover_scopes

    def empty_final(training, group, ops, *, project):
        plan = discover(training, group, ops, project=project)
        if len(training) == len(rows):
            for pair in plan:
                pair["scopeExamples"] = []
        return plan

    monkeypatch.setattr(programs, "discover_scopes", empty_final)
    result = _study(place)
    study = result["expertStudy"]
    control, candidate, _ = study["comparisons"]
    assert candidate["correct"] > control["correct"]
    assert study["matchedPairs"] > 0 and study["scopePairs"] == 0
    assert study["selected"] is None and result["chosen"] == arch.TEXT


def test_scope_optional_and_empty_plan_uses_text_control(place):
    reservations(place)
    routing = run(place, gaps=True, intent=True, routing=True)
    assert "scopePairs" not in routing["expertStudy"]
    result = _study(place)
    study = result["expertStudy"]
    assert study["pairs"] == [] and study["scopePairs"] == 0
    assert study["selected"] is None and result["chosen"] == arch.TEXT


@pytest.mark.parametrize("collision", ["fold", "validation", "final-validation"])
@pytest.mark.parametrize("field", ["prompt", "target", "protected"])
def test_normalized_scope_inputs_must_stay_separate(
    place, monkeypatch, collision, field
):
    rows, held = reservations(place)

    def overlap(training, group, ops, *, project):
        if (len(training) == len(rows)) != (collision == "final-validation"):
            return []
        ids = {r["id"] for r in training}
        prompt = (
            next(r["prompt"] for r in rows if r["id"] not in ids)
            if collision == "fold"
            else held[0]
        )
        example = dict(prompt="Combined", target="Requested", protected="Preserved")
        example[field] = prompt.upper() + "!"
        return [dict(examples=[], scopeExamples=[example])]

    monkeypatch.setattr(programs, "discover_scopes", overlap)
    with pytest.raises(Problem, match="overlap"):
        _study(place)


@pytest.mark.parametrize(
    "invalid",
    [
        dict(scope=1),
        dict(scope=None),
        dict(routing=False),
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
def test_scope_requires_initial_routing_study(place, invalid):
    options = dict(
        experts=True, gaps=True, intent=True, routing=True, scope=True, trials=3
    )
    options.update(invalid)
    with pytest.raises(Problem, match="experts|sharing"):
        api.train_agent_classifier(place, "dev", "test", **options)
    with pytest.raises(Problem, match="experts"):
        local_classifier.train(
            place, "dev", "test", goal=100, max_ms=1, stamp=None, **options
        )
