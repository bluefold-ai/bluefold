"""Exercise current-request training and private reporting through the desktop API."""

import json

import pytest

from bluefold import api, home_stream
from bluefold.engine import Problem
from yoomi import classifier_architecture as arch
from yoomi import local_classifier
from yoomi import research_program as programs

from .test_contrast_pairs import case
from .test_expert_desktop import reservations, run


def _matched_cases(
    place, monkeypatch, *, cities=("Tokyo", "London", "Paris", "Berlin")
):
    rows = [
        case(
            f"{i}-{label}{item}",
            f"How do I {label} my {kind} {item} to {city}?",
            label,
            "refund" if label == "book" else "book",
        )
        for i, city in enumerate(cities)
        for label, kind in (("book", "outbound"), ("refund", "cancelled"))
        for item in ("seat", "ticket")
    ]
    api.import_agent_run(place, "dev", rows)
    held = [
        case("fix", "Please book an outbound ticket to Rome.", "book", "refund"),
        case("agree", "Please refund my cancelled ticket to Rome.", "refund", "book"),
        case("weak", "Who can reimburse my fare?", "refund", "book"),
    ]
    api.import_agent_run(place, "test", held)
    fit = programs.fit

    def close_scores(data, ops, **kwargs):
        # Force repeatable ambiguity. The selector and both experts learn normally.
        assert not {r["prompt"] for r in held}.intersection(q for q, _ in data)
        model = fit(data, ops, **kwargs)
        if ops == arch.DESKTOP[arch.TEXT]:
            model["weights"] = {
                "seat": {"0": 8, "1": 7},
                "ticket": {"0": 7, "1": 8},
                "my": {"0": 7, "1": 8},
            }
        return model

    monkeypatch.setattr(programs, "fit", close_scores)
    return rows, held


def test_shared_context_training_stays_in_fold_and_reports_kept_answers(
    place, monkeypatch
):
    rows, held = _matched_cases(place, monkeypatch)
    discover = programs.discover_intents
    plans = {}

    def record(training, group, ops):
        ids = frozenset(r["id"] for r in training)
        assert ids not in plans
        plan = discover(training, group, ops)
        [edge] = plan
        examples = edge["examples"]
        assert examples and len(examples) % 2 == 0
        assert all(e["source"] in ids for e in examples)
        for left, right in zip(examples[::2], examples[1::2], strict=True):
            assert left["background"] == right["background"]
            assert left["label"] != right["label"]
            assert left["request"] != right["request"]
        plans[ids] = examples
        return plan

    monkeypatch.setattr(programs, "discover_intents", record)
    recorded = api.traces(place)
    frames = []
    with home_stream.window(frames.append):
        report = run(place, gaps=True, intent=True, trials=3)
    assert api.traces(place) == recorded
    assert set(plans) == {
        frozenset(r["id"] for r in rows if not r["id"].startswith(f"{fold}-"))
        for fold in range(5)
    }
    study = report["expertStudy"]
    assert [r["name"] for r in study["comparisons"]] == [
        arch.TEXT,
        "Intent experts",
        "Cautious experts",
    ]
    assert (
        study["generated"]
        == 2 * study["matchedPairs"]
        == len(plans[frozenset(r["id"] for r in rows)])
    )
    for arm in study["comparisons"][1:]:
        assert arm["routed"] == arm["changed"] + arm["unchanged"] == len(rows)
        assert arm["fixed"] == arm["changed"] == 8
        assert arm["lost"] == 0
        assert arm["abstained"] + arm["reviewReasons"]["agree"] == arm["unchanged"]
        assert arm["reviewReasons"]["override"] == arm["changed"]
    assert report["decision"] == "review"
    assert study["selected"] == "Intent experts"
    check = study["validation"]
    assert check["changed"] == check["fixed"] == 1
    assert check["unchanged"] == 2 and check["routed"] == 3
    assert check["abstained"] == check["reviewReasons"]["agree"] == 1
    assert check["reviewReasons"]["override"] == 1
    assert check["reviewReasons"]["weak_vote"] == 1
    assert not check["regressed"]
    saved = json.dumps(report)
    assert all(e["prompt"] not in saved for batch in plans.values() for e in batch)
    assert all(e["background"] not in saved for batch in plans.values() for e in batch)
    for row in held:
        assert row["prompt"] not in saved and row["prompt"] not in json.dumps(frames)
        assert (
            local_classifier.predict(json.loads(saved)["model"], row["prompt"])
            == row["expected"]
        )


def test_experts_need_contrasts_in_final_fit_even_if_they_win_in_folds(
    place, monkeypatch
):
    rows, _ = _matched_cases(place, monkeypatch)
    discover = programs.discover_intents

    def empty_final_batch(training, group, ops):
        plan = discover(training, group, ops)
        if len(training) == len(rows):
            for edge in plan:
                edge["examples"] = []
        return plan

    monkeypatch.setattr(programs, "discover_intents", empty_final_batch)
    result = run(place, gaps=True, intent=True)
    study = result["expertStudy"]
    control, candidate, _ = study["comparisons"]
    assert candidate["correct"] > control["correct"]
    assert study["matchedPairs"] == 0
    assert result["chosen"] == arch.TEXT and study["selected"] is None


@pytest.mark.parametrize("collision", ["fold", "validation"])
@pytest.mark.parametrize("field", ["prompt", "request", "background"])
@pytest.mark.parametrize("routing", [False, True])
def test_expert_context_does_not_bypass_separation(
    place, monkeypatch, collision, field, routing
):
    rows, held = reservations(place)

    def overlap(training, group, ops, *, project=None):
        training_ids = {r["id"] for r in training}
        q = (
            held[0]
            if collision == "validation"
            else next(r["prompt"] for r in rows if r["id"] not in training_ids)
        )
        example = dict(
            prompt="Unique combined prompt",
            request="New request",
            background="New context",
        )
        example[field] = q.upper() + "!"
        return [dict(examples=[example])]

    method = "discover_routes" if routing else "discover_intents"
    monkeypatch.setattr(programs, method, overlap)
    with pytest.raises(Problem, match="overlap"):
        run(place, gaps=True, intent=True, routing=routing)


@pytest.mark.parametrize(
    "options",
    [
        dict(intent=True),
        dict(intent=True, experts=True),
        dict(intent=True, gaps=True),
        dict(intent=1, experts=True, gaps=True),
        dict(intent=True, experts=True, gaps=True, trials=2),
        dict(intent=True, experts=True, gaps=True, research=True),
        dict(intent=True, experts=True, gaps=True, paired=True),
        dict(intent=True, experts=True, gaps=True, architectures=True),
    ],
)
def test_intent_requires_an_initial_gap_study(place, options):
    with pytest.raises(Problem, match="experts"):
        api.train_agent_classifier(place, "dev", "test", **options)
