"""Audit both P12 cohorts against the same frozen intent expert and controls."""

from collections import Counter
from pathlib import Path

import pytest

from bluefold.auto_improve import key
from bluefold.engine.files import digest

EXAMPLE = Path(__file__).resolve().parents[1] / "examples/inference/docs-assistant"


@pytest.fixture
def study(monkeypatch):
    monkeypatch.syspath_prepend(str(EXAMPLE))
    import intent_loop

    return intent_loop


@pytest.fixture
def selected(study):
    return study.p9.frozen(study.DATA, study=study.STUDY)


def test_source_folds_and_matched_training_are_separate_from_both_cohorts(
    study, selected
):
    seed, rows, _, extra, pairs = study.inputs()
    assert (len(rows), len(seed), len(extra), len(pairs)) == (1764, 228, 96, 14)
    fresh = study.checked(study.DATA / "fresh.json", study.FRESH)
    hard = study.checked(study.DATA / "challenge.json", study.CHALLENGE)
    labels = {r["expected"] for r in rows if r["id"].startswith("GAP-")}
    assert Counter(y for _, y in fresh) == {y: 5 for y in labels}
    assert len(fresh) == 120 and len(hard) == 108
    reserved = {key(q) for q, _ in fresh} | {key(r["prompt"]) for r in hard}
    assert len(reserved) == 228 and all(reserved)
    known = {key(r["prompt"]) for r in rows} | {key(q) for q, _ in seed + extra + pairs}
    assert reserved.isdisjoint(known)
    for left, right in zip(hard[::2], hard[1::2], strict=True):
        assert left["pair"] == right["pair"]
        assert {left["expected"], right["expected"]} == set(left["pair"])

    groups, assignment, sizes = study.p9.fold_assignment(
        rows, lambda n: n.split("-")[0]
    )
    assert groups.count("HARD") == 108
    assert selected["cv"]["groups"] == assignment and selected["cv"]["sizes"] == sizes
    splits = selected["memory"]["splits"]
    assert len(splits) == len(sizes) + 1 == 5
    assert len(splits[-1]["experts"]) == 10
    for slot, split in enumerate(splits):
        train = [r for r, g in zip(rows, groups, strict=True) if assignment[g] != slot]
        held = {
            key(r["prompt"])
            for r, g in zip(rows, groups, strict=True)
            if assignment[g] == slot
        }
        excluded = reserved | held
        assert split["training"] == len(train)
        assert split["source"] == len(study.p9.older(train))
        counts = Counter(r["expected"] for r in train)
        prompts = set()
        for edge in split["experts"]:
            assert edge["support"] == [counts[y] for y in edge["labels"]]
            assert sum(edge["directions"]) == edge["mistakes"] >= 2
            examples = edge["examples"]
            assert len(examples) == 16
            for a, b in zip(examples[::2], examples[1::2], strict=True):
                assert [a["label"], b["label"]] == edge["labels"]
                assert a["background"] == b["background"]
                order = (
                    ("background", "request")
                    if a["prompt"].startswith(a["background"])
                    else ("request", "background")
                )
                for e in (a, b):
                    assert e["prompt"] == " ".join(e[k] for k in order)
                    assert all(key(e[k]) not in excluded for k in order)
                    prompts.add(key(e["prompt"]))
        assert len(prompts) == 16 * len(split["experts"])
        assert prompts.isdisjoint(known | reserved)


def test_cv_ranking_and_eligibility_are_frozen_before_evaluation(study, selected):
    cv = selected["cv"]
    trials = {r["name"]: r for r in cv["rounds"]}
    assert list(trials) == list(study.menu(study.inputs()[2]))
    assert len(trials) == 9
    for name, trial in trials.items():
        assert trial["correct"] == sum(trial["folds"])
        assert trial["worst"] == min(
            a / b for a, b in zip(trial["folds"], cv["sizes"], strict=True)
        )
        if name != study.CONTROL:
            review = trial["review"]
            assert trial["correct"] - trials[study.CONTROL]["correct"] == len(
                review["fixed"]
            ) - len(review["regressed"])
            width = name.removesuffix(" without contrasts").split()[-1]
            assert review["routed"] == trials[f"Words {width}"]["review"]["routed"]
    ranking = sorted(trials, key=lambda n: (-trials[n]["correct"], -trials[n]["worst"]))
    history = selected["history"]
    assert ranking == cv["ranking"] == [t["name"] for t in history]
    eligible = [t["name"] for t in history if t["eligible"]]
    assert eligible == ["Intent 25%", "Intent 50%", "Cautious 25%"]
    assert selected["chosen"] == eligible[0]
    assert selected["withoutExamples"]["name"] == eligible[0] + " without contrasts"
    assert trials[study.CONTROL]["correct"] == 1693
    assert trials[eligible[0]]["correct"] == 1699
    report = study.p9.p6.load(study.DATA, "report.json")
    assert report["selectionDigest"] == digest(selected)
    assert report["selected"] == eligible[0]
    assert report["decision"] == "blocked" and report["reasons"] == [
        "quality_gate",
        "challenge_quality",
    ]
    assert study.p9.p6.load(study.DATA, "resume.json") == dict(
        decision="stopped", trained=0, alreadyTested=9
    )


@pytest.mark.parametrize("targeted", [False, True])
def test_frozen_answers_and_review_decisions_against_every_control(study, targeted):
    report = study.p9.p6.load(study.DATA, "report.json")
    if targeted:
        result = report["challenge"]
        assert result["sha256"] == study.CHALLENGE
        expected = [
            r["expected"]
            for r in study.checked(study.DATA / "challenge.json", study.CHALLENGE)
        ]
        answers = result["answers"]
        changes, timing = result["changes"], result["timing"]
        prefix, totals = "FOCUS", (92, 97, 97, 98)
        reasons = dict(override=1, agree=3, unclear_request=1)
    else:
        result = report
        assert report["reservedSha256"] == study.FRESH
        expected = [y for _, y in study.checked(study.DATA / "fresh.json", study.FRESH)]
        plain = report["vsUnaugmented"]
        answers = dict(report["answers"], unaugmented=plain["answers"])
        fresh = report["live"]["fresh"]
        changes = dict(before=fresh, refit=report["vsRefit"], unaugmented=plain)
        timing = fresh["timing"]
        prefix, totals = "INTENT", (115, 116, 116, 117)
        assert (
            fresh["before"],
            fresh["refitCorrect"],
            plain["correct"],
            fresh["after"],
        ) == totals
        reasons = dict(override=1)
    arms = ("before", "refit", "unaugmented", "after")
    assert set(answers) == set(timing) == set(arms)
    hits = {
        arm: {
            f"{prefix}-{i:03}"
            for i, (a, y) in enumerate(zip(answers[arm], expected, strict=True), 1)
            if a == y
        }
        for arm in arms
    }
    assert tuple(map(len, hits.values())) == totals
    for arm in arms:
        assert len(timing[arm]["totalsMs"]) == 10
        if arm != "after":
            assert sorted(hits["after"] - hits[arm]) == changes[arm]["fixed"]
            assert sorted(hits[arm] - hits["after"]) == changes[arm]["regressed"] == []
        if targeted:
            both = sum(
                answers[arm][i : i + 2] == expected[i : i + 2]
                for i in range(0, len(expected), 2)
            )
            assert result["scores"][arm] == dict(correct=len(hits[arm]), both=both)
    audit = result["intent"]
    assert Counter(e["reason"] for e in audit["events"]) == audit["reasons"] == reasons
    assert [e["id"] for e in audit["events"]] == result["review"]["routed"]
    assert result["review"]["changed"] == changes["refit"]["fixed"]
    for e in audit["events"]:
        i = int(e["id"].split("-")[1]) - 1
        assert e["first"] == answers["refit"][i] and e["answer"] == answers["after"][i]
        if e["reason"] == "override":
            assert (
                e["answer"] == e["second"]
                and e["hits"] >= 2
                and 4 * e["net"] >= e["mass"] > 0
            )
        else:
            assert e["answer"] == e["first"]
        if e["reason"] == "unclear_request":
            assert not e["clause"]


def test_pair_score_distinguishes_two_half_right_pairs_from_one_correct(study):
    items = [("left", "a"), ("right", "b")] * 2
    scores = study._score(items, dict(scattered="aaaa", together="abba"))
    assert scores == dict(
        scattered=dict(correct=2, both=0), together=dict(correct=2, both=1)
    )


def test_challenge_gate_requires_quality_gains_no_losses_and_latency(study):
    scores = {
        arm: dict(correct=n)
        for arm, n in dict(before=106, refit=107, unaugmented=108, after=108).items()
    }
    changes = {arm: dict(regressed=[]) for arm in scores if arm != "after"}
    times = dict(after=dict(meanMs=0.025, p95Ms=0.025))
    assert study._gate(scores, changes, times) == []
    for metric in times["after"]:
        slower = dict(after={**times["after"], metric: 0.0251})
        assert study._gate(scores, changes, slower) == ["challenge_latency"]
    scores["after"]["correct"] = 107
    changes["unaugmented"]["regressed"] = ["FOCUS-001"]
    assert set(study._gate(scores, changes, times)) == {
        "challenge_quality",
        "challenge_no_gain_vs_refit",
        "challenge_regression_vs_unaugmented",
    }


def test_replay_rebuilds_both_cohorts_without_reselection(study, tmp_path, monkeypatch):
    pytest.importorskip("numpy")
    monkeypatch.setattr(study.p9, "select", lambda *a, **kw: pytest.fail("reselected"))
    verified = study.p9.replay(tmp_path, study=study.STUDY)
    read = study.p9.p6.load
    assert verified == read(study.DATA, "verification.json")
    for name in ("review.json", "challenge-review.json"):
        actual, archived = read(tmp_path, name), read(study.DATA, name)
        for audit in (actual, archived):
            timing = audit.pop("routedTiming")
            assert all(
                len(timing[arm]["totalsMs"]) == 10 for arm in ("before", "after")
            )
        assert actual == archived
