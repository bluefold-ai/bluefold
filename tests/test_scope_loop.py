"""Audit the reserved P14 cohorts and the matched action-role comparison."""

from collections import Counter
from pathlib import Path

import pytest

from bluefold.auto_improve import key
from bluefold.engine.files import digest
from yoomi import scope_experts

EXAMPLE = Path(__file__).resolve().parents[1] / "examples/inference/docs-assistant"


@pytest.fixture
def study(monkeypatch):
    monkeypatch.syspath_prepend(str(EXAMPLE))
    import scope_loop

    return scope_loop


def test_no_new_question_or_held_input_in_reversal_training(study):
    pytest.importorskip("numpy")
    seed, rows, _, extra, pairs = study.inputs()
    assert len(rows) == 2220 and sum(r["expected"] != r["response"] for r in rows) == 18
    general = study.checked(study.DATA / "fresh.json", study.FRESH)
    hard = study.checked(study.DATA / "challenge.json", study.CHALLENGE)
    assert Counter(y for _, y in general) == {r["expected"]: 5 for r in rows}
    reserved = {key(q) for q, _ in general} | {key(r["prompt"]) for r in hard}
    assert len(reserved) == 228 and all(reserved)
    assert reserved.isdisjoint(key(q) for q, _ in seed + extra + pairs)
    assert reserved.isdisjoint(key(r["prompt"]) for r in rows)
    groups, assignment, sizes = study.p9.fold_assignment(
        rows, lambda name: name.split("-")[0]
    )
    selected = study.p9.frozen(study.DATA, study=study.STUDY)
    assert selected["cv"]["groups"] == assignment
    assert selected["cv"]["sizes"] == sizes
    for slot, split in enumerate(selected["memory"]["splits"]):
        held = reserved | {
            key(r["prompt"])
            for r, g in zip(rows, groups, strict=True)
            if assignment[g] == slot
        }
        plan = split["experts"]
        assert held.isdisjoint(key(q) for q, _ in study.p9.new_examples(plan))
        assert held.isdisjoint(
            key(q) for item in plan for q, _ in study.p9.clauses(item)
        )
        model = scope_experts.train(plan, [])
        separate = scope_experts.compile_roles(dict(model, experts=plan))
        for item in plan:
            for ex in item["scopeExamples"]:
                assert separate(ex["prompt"].casefold()) == (
                    ex["target"].casefold(),
                    [ex["protected"].casefold()],
                )


def test_same_experts_held_out_behavior_and_decision(study):
    read = study.p9.p6.load
    selection = study.p9.frozen(study.DATA, study=study.STUDY)
    report = read(study.DATA, "report.json")
    assert report["selectionDigest"] == digest(selection)
    assert report["selected"] == selection["chosen"] == "Action scope"
    assert (
        selection["withoutExamples"]["name"]
        == report["vsUnaugmented"]["name"]
        == "Adaptive"
    )
    cv = {t["name"]: t for t in selection["cv"]["rounds"]}
    assert cv[study.CONTROL]["correct"] == 2133
    for a, b in (
        ("Action scope", "Adaptive"),
        ("Cautious action scope", "Cautious adaptive"),
    ):
        assert cv[a]["correct"] == cv[b]["correct"] + 1
        assert cv[a]["review"]["routed"] == cv[b]["review"]["routed"]
        assert set(cv[b]["review"]["regressed"]) - set(
            cv[a]["review"]["regressed"]
        ) == {"SWITCH-098"}
    assert report["live"]["fresh"]["after"] == report["vsUnaugmented"]["correct"] == 114
    assert report["decision"] == "blocked" and "quality_gate" in report["reasons"]
    assert read(study.DATA, "resume.json") == dict(
        decision="stopped", trained=0, alreadyTested=5
    )
    hard = report["challenge"]
    assert hard["sha256"] == study.CHALLENGE
    assert hard["scores"] == dict(
        before=dict(correct=77, both=24),
        refit=dict(correct=74, both=21),
        unaugmented=dict(correct=78, both=25),
        after=dict(correct=81, both=28),
    )
    events = {e["id"]: e for e in hard["intent"]["events"]}
    assert list(events) == hard["review"]["routed"]
    assert not hard["changes"]["refit"]["regressed"]
    changes = hard["changes"]["unaugmented"]
    assert changes == dict(
        fixed=["OBJECT-002", "OBJECT-084", "OBJECT-092"], regressed=[]
    )
    for name in changes["fixed"]:
        assert events[name]["protected"] and events[name]["reason"] == "override"
    assert study._gate(report, hard, None, None, None, None, True) == []
    tied = dict(hard, changes=dict(unaugmented=dict(fixed=["one"], regressed=["two"])))
    assert study._gate(report, tied, None, None, None, None, True) == [
        "no_gain_over_same_experts"
    ]


def test_replay_without_selection_or_historical_cache(study, tmp_path, monkeypatch):
    pytest.importorskip("numpy")
    monkeypatch.setattr(study.p9, "select", lambda *a, **kw: pytest.fail("reselected"))
    verified = study.p9.replay(tmp_path, study=study.STUDY)
    read = study.p9.p6.load
    assert verified == read(study.DATA, "verification.json")
    for name in ("review.json", "challenge-review.json"):
        actual, saved = read(tmp_path, name), read(study.DATA, name)
        for audit in (actual, saved):
            assert len(audit.pop("routedTiming")["after"]["totalsMs"]) == 10
        assert actual == saved


def test_extra_review_probe_includes_correct_inputs_and_never_changes_frozen_scores(
    study,
):
    pytest.importorskip("numpy")
    import scope_capacity

    read = study.p9.p6.load
    before = read(study.DATA, "report.json")
    probe = scope_capacity.run()
    assert probe == read(study.DATA, "capacity.json")
    assert read(study.DATA, "report.json") == before
    for name, result, count, fixes in (
        ("general", before, 21, 1),
        ("challenge", before["challenge"], 50, 8),
    ):
        audit = probe[name]
        assert not audit["regressed"] and len(audit["fixed"]) == fixes
        skipped = {r["id"] for r in audit["additional"]}
        assert len(skipped) == count
        assert skipped.isdisjoint(result["review"]["routed"])
        assert set(audit["fixed"]) <= set(audit["correctRunnerUp"]) < skipped
