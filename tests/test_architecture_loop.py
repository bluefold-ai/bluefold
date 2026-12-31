"""Verify architecture selection, held-out routing and the reserved CLI results."""

from collections import Counter
from pathlib import Path

import pytest

from bluefold.auto_improve import key
from bluefold.engine.files import digest, write_json

EXAMPLE = Path(__file__).resolve().parents[1] / "examples/inference/docs-assistant"


@pytest.fixture
def study(monkeypatch):
    monkeypatch.syspath_prepend(str(EXAMPLE))
    import architecture_loop

    return architecture_loop


def test_architecture_inputs_and_grouped_splits(study):
    seed, rows, _, extra, pairs = study.inputs()
    assert (len(seed), len(rows), len(extra), len(pairs)) == (228, 1296, 96, 14)
    previous = {key(r["prompt"]) for r in rows} | {
        key(q) for q, _ in seed + extra + pairs
    }
    assert len(previous) == 1634
    fresh = study.p6.p5.checked(study.DATA / "fresh.json", study.FRESH)
    held = {key(q) for q, _ in fresh}
    assert len(held) == len(fresh) == 120 and held.isdisjoint(previous)
    assert set(Counter(y for _, y in fresh).values()) == {5}

    selected = study.frozen(study.DATA)
    groups, assignment, sizes = study.fold_assignment(rows, lambda n: n.split("-")[0])
    assert selected["cv"]["groups"] == assignment and selected["cv"]["sizes"] == sizes
    splits = selected["memory"]["splits"]
    assert len(splits) == len(sizes) + 1 == 5
    for fold, split in enumerate(splits):
        train = [r for r, g in zip(rows, groups, strict=True) if assignment[g] != fold]
        assert split["training"] == len(train)
        assert split["source"] == len(study.older(train))
    assert splits[assignment["DIAGNOSIS"]]["pairs"] == 0
    assert splits[-1]["pairs"] * 2 == len(pairs)


def test_review_gains_match_each_held_out_fold(study):
    _, rows, ops, _, _ = study.inputs()
    selected = study.frozen(study.DATA)
    cv = selected["cv"]
    trials = {r["name"]: r for r in cv["rounds"]}
    assert list(trials) == list(study.menu(ops))
    assert [r["correct"] for r in trials.values()] == [1252, 1201, 1227, 1260, 1244]
    assert selected["chosen"] == cv["ranking"][0] == "Text then label vectors"
    control = trials[study.CONTROL]
    winner = trials[selected["chosen"]]["review"]
    assert (len(winner["routed"]), len(winner["fixed"]), len(winner["regressed"])) == (
        78,
        11,
        3,
    )
    fold = {r["id"]: cv["groups"][r["id"].split("-")[0]] for r in rows}
    for trial in trials.values():
        assert trial["correct"] == sum(trial["folds"])
        if "review" not in trial:
            continue
        review = trial["review"]
        assert review["routed"] == winner["routed"]
        assert set(review["changed"]) <= set(review["routed"]) <= fold.keys()
        assert set(review["fixed"]).isdisjoint(review["regressed"])
        assert set(review["fixed"] + review["regressed"]) <= set(review["changed"])
        gains = Counter(fold[i] for i in review["fixed"])
        gains.subtract(fold[i] for i in review["regressed"])
        assert trial["folds"] == [n + gains[i] for i, n in enumerate(control["folds"])]


def test_reserved_tie_loses_a_pass_and_blocks_adoption(study):
    selected = study.frozen(study.DATA)
    report = study.p6.load(study.DATA, "report.json")
    fresh = study.p6.p5.checked(study.DATA / "fresh.json", study.FRESH)
    assert report["selectionDigest"] == digest(selected)
    assert report["reservedSha256"] == study.FRESH and report["saved"] == 5
    assert report["selected"] == selected["chosen"]
    assert report["live"]["dev"]["after"] == 1296
    answers = report["answers"]
    hits = {
        name: {
            f"ARCH-{i:03}"
            for i, (a, (_, y)) in enumerate(zip(predictions, fresh, strict=True), 1)
            if a == y
        }
        for name, predictions in answers.items()
    }
    result = report["live"]["fresh"]
    assert (
        [len(hits[k]) for k in ("before", "refit", "after")]
        == [result["before"], result["refitCorrect"], result["after"]]
        == [106, 110, 110]
    )
    assert sorted(hits["after"] - hits["before"]) == result["fixed"]
    assert sorted(hits["before"] - hits["after"]) == result["regressed"] == ["ARCH-063"]
    assert len(result["remaining"]) == 10
    review = report["review"]
    changed = [
        f"ARCH-{i:03}"
        for i, (a, b) in enumerate(
            zip(answers["refit"], answers["after"], strict=True), 1
        )
        if a != b
    ]
    assert len(review["routed"]) == 13 and set(changed) <= set(review["routed"])
    assert changed == review["changed"] == ["ARCH-015", "ARCH-038", "ARCH-063"]
    assert sorted(hits["after"] - hits["refit"]) == review["fixed"] == ["ARCH-038"]
    assert sorted(hits["refit"] - hits["after"]) == review["regressed"] == ["ARCH-063"]
    comparison = study.p8.compare_control(
        selected, report, fresh, control=study.CONTROL, prefix="ARCH"
    )
    assert (
        comparison
        == report["vsRefit"]
        == dict(
            cvGain=8,
            fixed=review["fixed"],
            regressed=review["regressed"],
            reasons=["no_gain_over_refit", "regression_vs_refit"],
        )
    )
    assert report["decision"] == "blocked"
    assert report["reasons"] == ["regression", "quality_gate", *comparison["reasons"]]
    for name in hits:
        timing = result["timing"][name]
        assert len(timing["totalsMs"]) == 10
        assert max(timing["meanMs"], timing["p95Ms"]) <= study.p7.LIMIT
    assert study.p6.load(study.DATA, "verification.json") == dict(
        selected=selected["chosen"],
        samePredictions=True,
        sameWeights=True,
        sameRefit=True,
        sha256=selected["sha256"],
    )
    assert study.p6.load(study.DATA, "resume.json") == dict(
        decision="stopped", trained=0, alreadyTested=5
    )


def test_changed_architecture_invalidates_freeze(study, place):
    selected = study.frozen(study.DATA)
    selected["chosen"] = study.CONTROL
    write_json(place / "selection.json", selected)
    write_json(place / "freeze.json", study.p6.load(study.DATA, "freeze.json"))
    with pytest.raises(ValueError, match="architecture selection changed"):
        study.frozen(place)


def test_rebuild_pairs_and_review_decisions(study):
    pytest.importorskip("numpy")
    seed, rows, ops, extra, pairs = study.inputs()
    batches, splits = study.supplements(seed, rows, ops, extra, pairs)
    selected = study.frozen(study.DATA)
    assert splits == selected["memory"]["splits"]
    fresh = study.p6.p5.checked(study.DATA / "fresh.json", study.FRESH)
    held = {key(q) for q, _ in fresh}
    for batch in batches.values():
        assert held.isdisjoint(key(q) for q, _ in batch)
    # Verify labels and review events without relying on identical BLAS rounding.
    report = study.p6.load(study.DATA, "report.json")
    recipe = study.menu(ops)[selected["chosen"]]
    candidate = study.p7.refit(seed, rows, (recipe, pairs))
    assert (
        study.reviews(candidate, fresh, report["answers"]["after"]) == report["review"]
    )
    capacity = study.review_capacity(
        candidate,
        [
            dict(id=f"ARCH-{i:03}", prompt=q, expected=y)
            for i, (q, y) in enumerate(fresh, 1)
        ],
    )
    recorded = study.p6.load(study.DATA, "review.json")
    assert recorded.pop("additionalFixesFromWiderRouting") == []
    assert capacity == recorded and len(capacity["primaryMisses"]) == 10
    assert len(capacity["runnerUp"]) == 7
    assert capacity["correctable"] == capacity["reviewerCorrect"] == ["ARCH-038"]
