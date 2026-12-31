"""Verify the frozen routing experiment, including the first failed development fit."""

from collections import Counter
from pathlib import Path

import pytest

from bluefold.auto_improve import key
from bluefold.engine.files import digest

EXAMPLE = Path(__file__).resolve().parents[1] / "examples/inference/docs-assistant"


@pytest.fixture
def study(monkeypatch):
    monkeypatch.syspath_prepend(str(EXAMPLE))
    import routing_loop

    return routing_loop


def test_no_expert_is_selected_until_refitted_overrides_are_checked(study):
    read = study.p9.p6.load
    early = read(study.DATA, "initial.json")
    assert early["chosen"] is None
    assert [trial["lost"] for trial in early["history"][:2]] == [
        ["HARD-054", "HARD-071"],
        ["HARD-071"],
    ]
    selection = study.p9.frozen(study.DATA, study=study.STUDY)
    assert selection["refitSha256"] == early["refitSha256"]
    chosen = next(t for t in selection["history"] if t["eligible"])
    assert chosen["name"] == selection["chosen"] == "Adaptive"
    assert not chosen["lost"] and len(chosen["fixed"]) == 16
    assert "HARD-050" in chosen["fixed"]
    rounds = {r["name"]: r for r in selection["cv"]["rounds"]}
    assert rounds[study.CONTROL]["correct"] == 1912
    assert rounds[chosen["name"]]["correct"] == 1921
    assert not rounds[chosen["name"]]["review"]["regressed"]
    for name in ("Adaptive", "Cautious adaptive"):
        assert (
            rounds[name]["review"]["routed"]
            == rounds[name + " without contrasts"]["review"]["routed"]
        )
    plan = selection["memory"]["splits"][-1]["experts"]
    assert Counter(p["gapPct"] for p in plan) == {10: 1, 25: 11, 40: 1, 50: 1, 75: 1}
    assert {tuple(p["labels"]) for p in plan if p["remembered"]} == {
        ("check", "new"),
        ("merge", "pack"),
    }
    assert sum(len(p["examples"]) for p in plan) == 240
    assert all(not p["evidence"]["losses"] for p in plan)
    assert all(p["evidence"]["fixes"] for p in plan if p["remembered"])
    assert sum("unsafeFromPct" in p for p in plan) == 2
    assert read(study.DATA, "resume.json") == dict(
        decision="stopped", trained=0, alreadyTested=5
    )


def test_historical_questions_and_generated_clauses_stay_out_of_both_sets(study):
    pytest.importorskip("numpy")
    seed, rows, _, extra, pairs = study.inputs()
    assert len(rows) == 1992
    assert sum(r["expected"] != r["response"] for r in rows) == 16
    fresh = study.checked(study.DATA / "fresh.json", study.FRESH)
    hard = study.checked(study.DATA / "challenge.json", study.CHALLENGE)
    reserved = {key(q) for q, _ in fresh} | {key(r["prompt"]) for r in hard}
    assert len(reserved) == 228 and all(reserved)
    labels = {r["expected"] for r in rows}
    assert Counter(y for _, y in fresh) == {y: 5 for y in labels}
    assert reserved.isdisjoint(key(q) for q, _ in seed + extra + pairs)
    assert reserved.isdisjoint(key(r["prompt"]) for r in rows)
    groups, assignment, sizes = study.p9.fold_assignment(
        rows, lambda name: name.split("-")[0]
    )
    selection = study.p9.frozen(study.DATA, study=study.STUDY)
    assert selection["cv"]["groups"] == assignment
    assert selection["cv"]["sizes"] == sizes
    for slot, split in enumerate(selection["memory"]["splits"]):
        training, held = [], set(reserved)
        for row, group in zip(rows, groups, strict=True):
            if assignment[group] == slot:
                held.add(key(row["prompt"]))
            else:
                training.append(row)
        assert split["training"] == len(training)
        counts = Counter(r["expected"] for r in training)
        for pair in split["experts"]:
            assert pair["support"] == [counts[label] for label in pair["labels"]]
            assert all(
                key(e[field]) not in held
                for e in pair["examples"]
                for field in ("prompt", "request", "background")
            )


@pytest.mark.parametrize("name", ["general", "challenge"])
def test_fixed_and_adaptive_policies_use_the_same_reference(study, name):
    report = study.p9.p6.load(study.DATA, "report.json")
    assert report["decision"] == "blocked"
    assert "no_gain_over_fixed_routing" in report["reasons"]
    assert report["selectionDigest"] == digest(
        study.p9.frozen(study.DATA, study=study.STUDY)
    )
    fixed = report["routing"][name]
    assert fixed["memory"] == dict(fixed=[], regressed=[])
    assert fixed["answers"]["current"] == fixed["answers"]["fixed"]
    if name == "general":
        result = report
        items = study.checked(study.DATA / "fresh.json", study.FRESH)
        assert fixed["changes"]["fixed"] == dict(fixed=[], regressed=[])
        totals = (117, 116, 117, 117)
    else:
        result = report["challenge"]
        items = [
            (r["prompt"], r["expected"])
            for r in study.checked(study.DATA / "challenge.json", study.CHALLENGE)
        ]
        assert fixed["changes"]["fixed"] == dict(
            fixed=["SWITCH-101"], regressed=["SWITCH-098"]
        )
        totals = (92, 94, 98, 98)
        assert result["scores"]["after"]["both"] == 45
        assert fixed["scores"]["fixed"]["both"] == 44
    answers = dict(result["answers"], fixed=fixed["answers"]["fixed"])
    assert (
        tuple(
            sum(a == y for a, (_, y) in zip(answers[arm], items, strict=True))
            for arm in ("before", "refit", "fixed", "after")
        )
        == totals
    )
    assert result["review"]["routed"] == [e["id"] for e in result["intent"]["events"]]


def test_rebuild_without_cache_or_reselection(study, tmp_path, monkeypatch):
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
