"""Exercise gap discovery, generation and model selection through the desktop API."""

import json

import pytest

from bluefold import api, home_stream
from bluefold.engine import Problem
from yoomi import classifier_architecture as arch
from yoomi import local_classifier
from yoomi import research_program as programs

from .test_contrast_pairs import case
from .test_expert_desktop import reservations, run


def test_gaps_generate_within_each_fold_and_export_counts_only(place, monkeypatch):
    rows = [
        case(
            f"{i}-{label}{item}",
            f"How do I {label} my {item} to {city}?",
            label,
            "book" if item == "seat" else "refund",
        )
        for i, city in enumerate(("Tokyo", "London", "Paris", "Berlin"))
        for label in ("book", "refund")
        for item in ("seat", "ticket")
    ]
    api.import_agent_run(place, "dev", rows)
    held = "Book my ticket to Rome"
    api.import_agent_run(place, "test", [case("held", held, "book", "refund")])
    fit, discover = programs.fit, programs.discover_gaps
    plans = {}

    def close_scores(data, ops, **kwargs):
        # Provide a repeatable ambiguity while still learning all expert weights.
        assert all(q != held for q, _ in data)
        model = fit(data, ops, **kwargs)
        if ops == arch.DESKTOP[arch.TEXT]:
            model["weights"] = {
                "seat": {"0": 8, "1": 7},
                "ticket": {"0": 7, "1": 8},
            }
        return model

    def record(training, group, ops):
        ids = frozenset(r["id"] for r in training)
        assert ids not in plans
        plan = discover(training, group, ops)
        [pair] = plan
        examples = pair["examples"]
        assert len(examples) == 4
        assert all(e["source"] in ids for e in examples)
        plans[ids] = examples
        return plan

    monkeypatch.setattr(programs, "fit", close_scores)
    monkeypatch.setattr(programs, "discover_gaps", record)
    before = api.traces(place)
    frames = []
    with home_stream.window(frames.append):
        report = run(place, trials=3, gaps=True)
    assert api.traces(place) == before
    assert set(plans) == {
        frozenset(r["id"] for r in rows if not r["id"].startswith(f"{fold}-"))
        for fold in range(5)
    }
    assert report["decision"] == "review"
    study = report["expertStudy"]
    assert study["pairs"] == [
        dict(
            labels=["book", "refund"],
            mistakes=8,
            directions=[4, 4],
            support=[8, 8],
            generated=4,
        )
    ]
    assert study["generated"] == report["model"]["extra"] == 4
    assert sorted(r["extra"] for r in report["history"]) == [0, 4, 4]
    assert study["validation"] == dict(
        plain=0, candidate=1, total=1, routed=1, fixed=1, regressed=[]
    )
    assert report["model"]["ops"][-1] in ("gap_words", "gap_fragments")
    saved = json.dumps(report)
    assert held not in saved and "ticket" not in json.dumps(frames)
    assert all(e["prompt"] not in saved for plan in plans.values() for e in plan)
    assert local_classifier.predict(json.loads(saved)["model"], held) == "book"


@pytest.mark.parametrize("collision", ["held-fold", "validation", "final-validation"])
def test_generated_examples_cannot_overlap_held_inputs(place, monkeypatch, collision):
    rows, held = reservations(place)

    def contaminated(training, group, ops):
        if (len(training) == len(rows)) != (collision == "final-validation"):
            return []
        prompt = held[0]
        if collision == "held-fold":
            ids = {r["id"] for r in training}
            prompt = next(r["prompt"] for r in rows if r["id"] not in ids)
        return [dict(examples=[dict(prompt=prompt.upper() + "!")])]

    monkeypatch.setattr(programs, "discover_gaps", contaminated)
    with pytest.raises(Problem, match="overlap"):
        run(place, gaps=True)


def test_empty_gap_plan_keeps_the_control_and_reports_zero(place):
    reservations(place)
    report = run(place, gaps=True)
    study = report["expertStudy"]
    assert study["pairs"] == [] and study["generated"] == 0
    assert study["selected"] is None and report["chosen"] == arch.TEXT
    assert all(not item["extra"] for item in report["history"])


@pytest.mark.parametrize(
    "options",
    [
        dict(gaps=True),
        dict(experts=True, gaps=1),
        dict(gaps=True, research=True),
        dict(gaps=True, experts=True, paired=True),
        dict(gaps=True, experts=True, architectures=True),
        dict(gaps=True, experts=True, trials=2),
    ],
)
def test_gap_mode_requires_a_valid_initial_expert_run(place, options):
    with pytest.raises(Problem, match="experts"):
        api.train_agent_classifier(place, "dev", "test", **options)
