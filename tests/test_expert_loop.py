"""Recheck the CLI pair specialists against the frozen text-only control."""

from collections import Counter
from pathlib import Path

import pytest

from bluefold.auto_improve import key
from bluefold.engine.files import digest, write_json

EXAMPLE = Path(__file__).resolve().parents[1] / "examples/inference/docs-assistant"


@pytest.fixture
def study(monkeypatch):
    monkeypatch.syspath_prepend(str(EXAMPLE))
    import expert_loop

    return expert_loop


@pytest.fixture
def selected(study):
    return study.p9.frozen(study.DATA, study=study.STUDY)


@pytest.fixture
def fresh(study):
    return study.p9.p6.p5.checked(study.DATA / "fresh.json", study.FRESH)


def test_reserved_questions_and_previous_text_control(study, fresh):
    seed, rows, _, extra, pairs = study.inputs()
    assert (len(seed), len(rows), len(extra), len(pairs)) == (228, 1416, 96, 14)
    prior = study.p9.p6.p5.checked(study.p9.DATA / "report.json", study.PREVIOUS)
    assert [r["response"] for r in rows if r["id"].startswith("ARCH-")] == prior[
        "answers"
    ]["refit"]
    previous = {key(r["prompt"]) for r in rows} | {
        key(q) for q, _ in seed + extra + pairs
    }
    held = {key(q) for q, _ in fresh}
    assert len(previous) == 1754 and held.isdisjoint(previous)
    assert len(fresh) == len(held) == 120
    last = study.p9.p6.p5.checked(study.p9.DATA / "fresh.json", study.p9.FRESH)
    counts = Counter(label for _, label in fresh)
    assert counts == Counter(label for _, label in last) and set(counts.values()) == {5}


def test_expert_support_excludes_other_groups_seeds_and_generated_pairs(
    study, selected
):
    _, rows, _, _, _ = study.inputs()
    groups, assignment, sizes = study.p9.fold_assignment(
        rows, lambda n: n.split("-")[0]
    )
    assert selected["cv"]["groups"] == assignment and selected["cv"]["sizes"] == sizes
    splits = selected["memory"]["splits"]
    assert len(splits) == len(sizes) + 1 == 5
    assert splits[assignment["DIAGNOSIS"]]["pairs"] == 0
    for fold, split in enumerate(splits):
        train = [r for r, g in zip(rows, groups, strict=True) if assignment[g] != fold]
        assert split["training"] == len(train)
        assert split["source"] == len(study.p9.older(train))
        counts = Counter(r["expected"] for r in train)
        plan = split["experts"]
        assert 0 < len(plan) == len({tuple(e["labels"]) for e in plan}) <= 24
        assert plan == sorted(plan, key=lambda e: (-e["mistakes"], e["labels"]))
        for item in plan:
            left, right = item["labels"]
            assert left < right and item["support"] == [counts[left], counts[right]]
            assert min(item["support"]) >= 3 and 0 < item["mistakes"] <= sum(
                item["support"]
            )
    assert len(splits[-1]["experts"]) == 24


def test_nested_cv_explains_each_change_relative_to_refitting(study, selected):
    _, rows, ops, _, _ = study.inputs()
    cv = selected["cv"]
    trials = {r["name"]: r for r in cv["rounds"]}
    assert list(trials) == list(study.menu(ops))
    assert [r["correct"] for r in trials.values()] == [1367, 1368, 1370, 1367, 1369]
    assert selected["chosen"] == cv["ranking"][0] == "Fragments 25%"
    assert selected["control"] == study.CONTROL
    control = trials[study.CONTROL]
    winner = trials[selected["chosen"]]["review"]
    assert (len(winner["routed"]), len(winner["fixed"]), len(winner["regressed"])) == (
        48,
        5,
        2,
    )
    fold = {r["id"]: cv["groups"][r["id"].split("-")[0]] for r in rows}
    for name, trial in trials.items():
        assert trial["correct"] == sum(trial["folds"])
        if name == study.CONTROL:
            continue
        review = trial["review"]
        width = name.split()[-1]
        assert review["routed"] == trials[f"Words {width}"]["review"]["routed"]
        assert set(review["changed"]) <= set(review["routed"]) <= fold.keys()
        assert set(review["fixed"]).isdisjoint(review["regressed"])
        assert set(review["fixed"] + review["regressed"]) <= set(review["changed"])
        gain = Counter(fold[i] for i in review["fixed"])
        gain.subtract(fold[i] for i in review["regressed"])
        assert trial["folds"] == [
            score + gain[i] for i, score in enumerate(control["folds"])
        ]
    assert set(winner["routed"]) < set(trials["Fragments 50%"]["review"]["routed"])


def test_reserved_tie_with_a_lost_refit_pass_blocks_the_experts(study, selected, fresh):
    report = study.p9.p6.load(study.DATA, "report.json")
    assert report["selected"] == selected["chosen"] and report[
        "selectionDigest"
    ] == digest(selected)
    assert report["reservedSha256"] == study.FRESH and report["saved"] == 5
    dev = report["live"]["dev"]
    assert (dev["before"], dev["after"], dev["regressed"]) == (1406, 1416, [])
    answers = report["answers"]
    hits = {
        name: {
            f"EXPERT-{i:03}"
            for i, (a, (_, y)) in enumerate(zip(predictions, fresh, strict=True), 1)
            if a == y
        }
        for name, predictions in answers.items()
    }
    result = report["live"]["fresh"]
    assert (
        [len(hits[k]) for k in ("before", "refit", "after")]
        == [result["before"], result["refitCorrect"], result["after"]]
        == [110, 113, 113]
    )
    assert (
        sorted(hits["after"] - hits["before"])
        == result["fixed"]
        == ["EXPERT-054", "EXPERT-073", "EXPERT-090"]
    )
    assert not result["regressed"] and hits["before"] < hits["after"]
    assert len(result["remaining"]) == 7
    changes = [
        f"EXPERT-{i:03}"
        for i, (a, b) in enumerate(
            zip(answers["refit"], answers["after"], strict=True), 1
        )
        if a != b
    ]
    review = report["review"]
    assert review["routed"] == ["EXPERT-022", "EXPERT-025", "EXPERT-047", "EXPERT-060"]
    assert changes == review["changed"] == ["EXPERT-025", "EXPERT-060"]
    assert sorted(hits["after"] - hits["refit"]) == review["fixed"] == ["EXPERT-025"]
    assert (
        sorted(hits["refit"] - hits["after"]) == review["regressed"] == ["EXPERT-060"]
    )
    comparison = study.p9.p8.compare_control(
        selected, report, fresh, control=study.CONTROL, prefix="EXPERT"
    )
    assert (
        comparison
        == report["vsRefit"]
        == dict(
            cvGain=3,
            fixed=review["fixed"],
            regressed=review["regressed"],
            reasons=["no_gain_over_refit", "regression_vs_refit"],
        )
    )
    assert report["decision"] == "blocked" and report["reasons"] == [
        "quality_gate",
        *comparison["reasons"],
    ]
    for name in hits:
        timing = result["timing"][name]
        assert len(timing["totalsMs"]) == 10
        assert max(timing["meanMs"], timing["p95Ms"]) <= study.p9.p7.LIMIT


def test_frozen_expert_evidence_and_restart(study, selected):
    read = study.p9.p6.load
    archived = read(study.DATA, "review.json")
    assert archived["samePrimary"]
    assert archived["review"] == read(study.DATA, "report.json")["review"]
    for item, spec in zip(
        archived["experts"], selected["memory"]["splits"][-1]["experts"], strict=True
    ):
        assert 0 < item["cues"] <= 256
        assert {k: item[k] for k in spec} == spec
    assert read(study.DATA, "verification.json") == dict(
        selected=selected["chosen"],
        samePredictions=True,
        sameWeights=True,
        sameRefit=True,
        sha256=selected["sha256"],
    )
    assert read(study.DATA, "resume.json") == dict(
        decision="stopped", trained=0, alreadyTested=5
    )


def test_tampered_expert_plan_invalidates_freeze(study, selected, place):
    selected["memory"]["splits"][-1]["experts"].pop()
    write_json(place / "selection.json", selected)
    write_json(place / "freeze.json", study.p9.p6.load(study.DATA, "freeze.json"))
    with pytest.raises(ValueError, match="architecture selection changed"):
        study.p9.frozen(place, study=study.STUDY)


def test_no_collisions_with_earlier_fold_specific_augmentations(study, fresh):
    pytest.importorskip("numpy")
    seed, rows, _, extra, _ = study.inputs()
    previous = {key(r["prompt"]) for r in rows} | {key(q) for q, _ in seed + extra}
    p9 = study.p9
    p8_batches, _ = p9.p8.generate(*p9.p8.inputs())
    for split in p8_batches.values():
        for data in split.values():
            previous.update(key(q) for q, _ in data)
    p9_batches, _ = p9.supplements(*p9.inputs())
    for data in p9_batches.values():
        previous.update(key(q) for q, _ in data)
    assert len(previous) == 1999 and previous.isdisjoint(key(q) for q, _ in fresh)


def test_rebuild_training_splits_and_expert_predictions(study, selected, fresh):
    pytest.importorskip("numpy")
    seed, rows, ops, extra, pairs = study.inputs()
    p9 = study.p9
    batches, splits = p9.supplements(seed, rows, ops, extra, pairs)
    held = {key(q) for q, _ in fresh}
    for batch in batches.values():
        assert held.isdisjoint(key(q) for q, _ in batch)
    p9.plan_experts(seed, rows, ops, batches, splits)
    assert splits == selected["memory"]["splits"]
    plan = selected["memory"]["splits"][-1]["experts"]
    train = [*seed, *pairs, *[(r["prompt"], r["expected"]) for r in rows]]
    candidate = p9.fit(train, study.menu(ops)[selected["chosen"]], expert_plan=plan)
    # Compare both local fits directly so the BLAS implementation may vary across hosts.
    assert candidate["primary"] == p9.fit(train, ops)
    report = p9.p6.load(study.DATA, "report.json")
    refit = p9.compile_model(candidate["primary"])
    assert [refit(q) for q, _ in fresh] == report["answers"]["refit"]
    assert (
        p9.reviews(candidate, fresh, report["answers"]["after"], prefix="EXPERT")
        == report["review"]
    )
