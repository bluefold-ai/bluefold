"""Recompute P11 data boundaries, controls and both frozen comparisons."""

from collections import Counter
from pathlib import Path

import pytest

from bluefold.auto_improve import key
from bluefold.engine.files import digest, write_json

EXAMPLE = Path(__file__).resolve().parents[1] / "examples/inference/docs-assistant"


@pytest.fixture
def study(monkeypatch):
    monkeypatch.syspath_prepend(str(EXAMPLE))
    import gap_loop

    return gap_loop


def test_plans_exclude_outer_groups_and_keep_generated_examples_local(study):
    selected = study.p9.frozen(study.DATA, study=study.STUDY)
    seed, rows, _, extra, pairs = study.inputs()
    assert (len(rows), len(seed), len(extra), len(pairs)) == (1536, 228, 96, 14)
    reserved = study.p9.p6.p5.checked(study.DATA / "fresh.json", study.FRESH)
    held = {key(q) for q, _ in reserved}
    assert len(held) == len(reserved) == 120
    assert sorted(Counter(y for _, y in reserved).values()) == [5] * 24
    known = {key(r["prompt"]) for r in rows} | {key(q) for q, _ in seed + extra}
    assert held.isdisjoint(known | {key(q) for q, _ in pairs})
    groups, assignment, sizes = study.p9.fold_assignment(
        rows, lambda n: n.split("-")[0]
    )
    assert selected["cv"]["groups"] == assignment and selected["cv"]["sizes"] == sizes
    splits = selected["memory"]["splits"]
    assert len(splits) == len(sizes) + 1 == 5
    for slot, split in enumerate(splits):
        training = [
            r for r, g in zip(rows, groups, strict=True) if assignment[g] != slot
        ]
        counts = Counter(r["expected"] for r in training)
        assert len(training) == split["training"]
        plan = split["experts"]
        assert len(plan) == len({tuple(e["labels"]) for e in plan}) <= 24
        assert plan == sorted(
            plan, key=lambda e: (not all(e["directions"]), -e["mistakes"], e["labels"])
        )
        for edge in plan:
            assert edge["support"] == [counts[y] for y in edge["labels"]]
            assert sum(edge["directions"]) == edge["mistakes"] >= 2
            assert Counter(e["label"] for e in edge["examples"]) == Counter(
                {y: 2 for y in edge["labels"]}
            )
        new = study.p9.new_examples(plan)
        prompts = {key(q) for q, _ in new}
        assert len(prompts) == len(new) and prompts.isdisjoint(known | held)
    assert prompts.isdisjoint(key(q) for q, _ in pairs)
    assert len(plan) == 9 and len(new) == 36
    index = {tuple(e["labels"]): e["directions"] for e in plan}
    assert index["models", "sample"] == [1, 1]


def test_all_controls_share_routing_and_selection_precedes_independent_evaluation(
    study,
):
    selection = study.p9.frozen(study.DATA, study=study.STUDY)
    history = selection["history"]
    trials = {r["name"]: r for r in selection["cv"]["rounds"]}
    assert len(trials) == len(history) == 9
    chosen = selection["chosen"]
    assert (
        chosen
        == next(t["name"] for t in history if t["eligible"])
        == "Words 25% + examples"
    )
    for name, trial in trials.items():
        if name == study.CONTROL:
            continue
        review = trial["review"]
        assert trial["correct"] - trials[study.CONTROL]["correct"] == len(
            review["fixed"]
        ) - len(review["regressed"])
        plain = name.removesuffix(" + examples")
        assert review["routed"] == trials[plain]["review"]["routed"]
    assert (trials[study.CONTROL]["correct"], trials[chosen]["correct"]) == (1473, 1475)
    report = study.p9.p6.load(study.DATA, "report.json")
    assert report["selectionDigest"] == digest(selection)
    assert report["decision"] == "blocked" and report["reasons"] == [
        "no_gain",
        "no_gain_over_refit",
    ]
    assert set(report["live"]["fresh"]["timing"]) == {
        "after",
        "before",
        "refit",
        "unaugmented",
    }
    assert report["review"]["routed"] == [] and report["vsUnaugmented"]["cvGain"] == 0
    answers = [
        y for _, y in study.p9.p6.p5.checked(study.DATA / "fresh.json", study.FRESH)
    ]
    assert all(
        v == answers
        for v in [*report["answers"].values(), report["vsUnaugmented"]["answers"]]
    )
    assert study.p9.p6.load(study.DATA, "resume.json") == dict(
        decision="stopped", trained=0, alreadyTested=9
    )


def test_diagnostic_never_replaces_primary_evaluation(study):
    import gap_challenge as challenge

    selection = study.p9.frozen(study.DATA, study=study.STUDY)
    data = study.p9.p6.p5.checked(study.DATA / "challenge.json", challenge.CHALLENGE)
    plan = selection["memory"]["splits"][-1]["experts"]
    challenge.check_questions(data, plan, set())
    with pytest.raises(ValueError, match="Repeated"):
        challenge.check_questions(data, plan, {key(data[0]["prompt"])})
    with pytest.raises(ValueError, match="each side"):
        challenge.check_questions(data[:-1], plan, set())
    result = study.p9.p6.load(study.DATA, "challenge-results.json")
    assert result["diagnosticOnly"] and result["selectionDigest"] == digest(selection)
    assert result["challengeSha256"] == challenge.CHALLENGE
    hits = {
        arm: {
            f"HARD-{i:03}"
            for i, (a, r) in enumerate(zip(answers, data, strict=True), 1)
            if a == r["expected"]
        }
        for arm, answers in result["answers"].items()
    }
    assert (
        result["correct"]
        == {arm: len(ids) for arm, ids in hits.items()}
        == dict(before=91, refit=91, after=89, unaugmented=89)
    )
    for arm, change in result["changes"].items():
        assert change["fixed"] == sorted(hits["after"] - hits[arm])
        assert change["regressed"] == sorted(hits[arm] - hits["after"])
    assert len(result["review"]["routed"]) == 14
    assert result["review"]["regressed"] == ["HARD-094", "HARD-108"]
    assert result["answers"]["after"] == result["answers"]["unaugmented"]
    assert sorted(result["votes"]) == result["review"]["routed"]
    for name, votes in result["votes"].items():
        for arm, vote in votes.items():
            changed = vote["total"] > 0 and 4 * vote["net"] >= vote["total"]
            i = int(name[-3:]) - 1
            assert changed == (
                result["answers"][arm][i] != result["answers"]["refit"][i]
            )


def test_changed_training_examples_break_freeze(study, tmp_path):
    selection = study.p9.frozen(study.DATA, study=study.STUDY)
    selection["memory"]["splits"][0]["experts"][0]["examples"][0]["prompt"] = "changed"
    write_json(tmp_path / "selection.json", selection)
    write_json(tmp_path / "freeze.json", study.p9.p6.load(study.DATA, "freeze.json"))
    with pytest.raises(ValueError, match="selection changed"):
        study.p9.frozen(tmp_path, study=study.STUDY)


def test_challenge_replays_from_frozen_weights(study):
    pytest.importorskip("numpy")
    import gap_challenge as challenge

    recorded = study.p9.p6.load(study.DATA, "challenge-results.json")
    rebuilt = challenge.run()
    for result in (recorded, rebuilt):
        for field in ("timing", "routedTiming"):
            result.pop(field)
    assert rebuilt == recorded
