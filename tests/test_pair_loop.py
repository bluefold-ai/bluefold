"""Check the frozen CLI pair study and its comparison with ordinary retraining."""

from collections import Counter
from pathlib import Path

import pytest

from bluefold.auto_improve import key
from bluefold.engine.files import digest, write_json

EXAMPLE = Path(__file__).resolve().parents[1] / "examples/inference/docs-assistant"


@pytest.fixture
def study(monkeypatch):
    monkeypatch.syspath_prepend(str(EXAMPLE))
    import pair_loop

    return pair_loop


def test_recorded_pairs_and_independent_results(study):
    seed, rows, _, extra = study.inputs()
    assert (len(seed), len(rows), len(extra)) == (228, 1176, 96)
    previous = {key(row["prompt"]) for row in rows} | {key(q) for q, _ in seed + extra}
    assert len(previous) == 1500
    fresh = study.p6.p5.checked(study.DATA / "fresh.json", study.FRESH)
    held = {key(q) for q, _ in fresh}
    assert len(held) == len(fresh) == 120 and held.isdisjoint(previous)
    assert set(Counter(y for _, y in fresh).values()) == {5}

    selected, audit = study.frozen(study.DATA)
    cv = selected["cv"]
    assert selected["chosen"] == cv["ranking"][0] == "focused-1"
    assert [f["held"] for f in audit["folds"]] == cv["sizes"]
    empty = audit["folds"][cv["groups"]["DIAGNOSIS"]]
    assert not empty["mistakes"] and not any(
        t["accepted"] for t in empty["trials"].values()
    )
    for name, batch in audit["trials"].items():
        prompts = {key(q) for q, _ in study.pairs.examples(batch)}
        assert (
            len(prompts) == batch["accepted"] * 2 == selected["memory"]["added"][name]
        )
        assert prompts.isdisjoint(previous | held)
        assert digest(batch) == audit["full"]["trials"][name]["digest"]
    assert audit["trials"][selected["chosen"]]["accepted"] == 7
    assert len(selected["history"]) == 6
    for trial in selected["history"]:
        assert trial["fixed"] == audit["full"]["mistakes"] and not trial["lost"]

    result = study.p6.load(study.DATA, "report.json")
    assert result["decision"] == "blocked" and result["reasons"] == ["quality_gate"]
    assert result["reservedSha256"] == study.FRESH and result["saved"] == 6
    hits = {
        name: {
            f"PAIR-{i:03}"
            for i, (a, (_, y)) in enumerate(zip(answers, fresh, strict=True), 1)
            if a == y
        }
        for name, answers in result["answers"].items()
    }
    assert [len(hits[k]) for k in ("before", "refit", "after")] == [112, 113, 114]
    assert hits["before"] < hits["refit"] < hits["after"]
    evaluated = result["live"]["fresh"]
    assert sorted(hits["after"] - hits["before"]) == evaluated["fixed"]
    assert len(evaluated["remaining"]) == 6 and not evaluated["regressed"]
    assert (
        study.compare_control(selected, result, fresh)
        == result["vsRefit"]
        == dict(cvGain=2, fixed=["PAIR-022"], regressed=[], reasons=[])
    )
    assert (
        max(evaluated["timing"]["after"][k] for k in ("meanMs", "p95Ms"))
        <= study.p7.LIMIT
    )
    assert study.p6.load(study.DATA, "resume.json") == dict(
        decision="stopped", trained=0, alreadyTested=6
    )


def test_tie_and_lost_control_pass_block_pairs(study):
    selection = dict(
        chosen="test",
        cv=dict(
            rounds=[dict(name=study.CONTROL, correct=8), dict(name="test", correct=8)]
        ),
    )
    report = dict(answers=dict(refit=["a", "a"], after=["b", "b"]))
    comparison = study.compare_control(selection, report, [("one", "a"), ("two", "b")])
    assert comparison == dict(
        cvGain=0,
        fixed=["PAIR-002"],
        regressed=["PAIR-001"],
        reasons=["no_cv_gain_over_refit", "no_gain_over_refit", "regression_vs_refit"],
    )


def test_mutated_training_samples_invalidate_selection(study, place):
    selection, audit = study.frozen(study.DATA)
    audit["trials"][selection["chosen"]]["examples"].pop()
    write_json(place / "generation.json", audit)
    write_json(place / "selection.json", selection)
    write_json(place / "freeze.json", study.p6.load(study.DATA, "freeze.json"))
    with pytest.raises(ValueError, match="generated data changed"):
        study.frozen(place)


def test_regenerate_training_splits_and_replay_predictions(study, place):
    pytest.importorskip("numpy")
    _, recorded = study.frozen(study.DATA)
    batches, rebuilt = study.generate(*study.inputs())
    assert rebuilt == recorded and len(batches) == 5
    held = {key(q) for q, _ in study.p6.load(study.DATA, "fresh.json")}
    for split in batches.values():
        assert all(held.isdisjoint(key(q) for q, _ in data) for data in split.values())
    replay = study.replay(place)
    assert replay["samePairs"] and replay["samePredictions"]
    verification = study.p6.load(study.DATA, "verification.json")
    assert (
        verification["sameWeights"]
        and verification["sha256"] == study.frozen(study.DATA)[0]["sha256"]
    )
