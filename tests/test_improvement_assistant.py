import json
from pathlib import Path

import pytest

from examples.improvement import assistant as replay


def test_recorded_search_blocked_on_fresh_questions():
    report = replay.assistant()
    assert report["selected"] == "revised-search"
    (trial,) = report["history"]
    assert trial["accepted"] and not trial["regressed"]
    assert len(trial["fixed"]) == 12
    assert (report["baseline"]["correct"], trial["metrics"]["correct"]) == (84, 96)
    assert (report["baseline"]["calls"], trial["metrics"]["calls"]) == (7, 5)
    assert trial["metrics"]["total"] == 96

    fresh = report["validation"]
    assert fresh["metrics"]["total"] == 48
    assert (fresh["baseline"]["correct"], fresh["metrics"]["correct"]) == (26, 31)
    assert (fresh["baseline"]["calls"], fresh["metrics"]["calls"]) == (9, 8)
    assert len(fresh["fixed"]) == 7
    assert set(fresh["regressed"]) == {"BLIND-10", "BLIND-25"}
    assert not fresh["accepted"]
    assert report["decision"] == "blocked"


def test_extra_model_calls_disqualify_revision_before_validation(tmp_path, monkeypatch):
    rows = json.loads(replay.DATA.read_text(encoding="utf-8"))["known"]
    for row in rows:
        row["afterCall"] = row["after"] == row["model"]
    recording = tmp_path / "development-only.json"
    recording.write_text(json.dumps({"known": rows}), encoding="utf-8")
    monkeypatch.setattr(replay, "DATA", recording)
    report = replay.assistant()
    assert report["selected"] is None
    assert report["validation"] is None
    assert not report["history"][0]["accepted"]
    assert any("calls" in reason for reason in report["history"][0]["reasons"])


def test_refit_blocked_when_three_new_fixes_replace_three_old_passes(monkeypatch):
    """Fit the lightweight model again. Only the reference replies are replayed."""
    pytest.importorskip("numpy")
    monkeypatch.syspath_prepend(
        str(Path(__file__).resolve().parents[1] / "examples/inference/docs-assistant")
    )
    import strategy_run as study
    from strategy_candidate import classifier

    from bluefold.auto_improve import key
    from yoomi.improvement import Goal, Measurement, optimize
    from yoomi.strategies import select

    rows, fresh, policy = study.inputs()
    train, _ = study.review.dataset()
    used = {key(r["prompt"]) for r in rows} | {key(q) for q, _ in train}
    assert not used.intersection(key(r["prompt"]) for r in fresh)

    def refit(passing):
        pairs = list(train) + list(passing)
        weights = study.review.prior.lexical(
            [q for q, _ in pairs], study.review.h.targets(pairs, [])
        )
        return classifier(weights, policy)

    plan, predict, replies = select(rows, {"refit": {"lexical-0": refit}}, None, 100, 1)
    assert plan["before"] == 597 and plan["development"]["correct"] == 600

    def measure(cases, answers):
        return Measurement({r["id"]: answers[r["id"]] == r["expected"] for r in cases})

    def validate(name):
        assert name == "lexical-0"
        recorded = json.loads((study.DATA / "answers.json").read_text())
        observed = {r["id"]: predict(r["prompt"]) for r in fresh}
        assert observed == recorded["fresh-after"]
        return measure(fresh, recorded["fresh-before"]), measure(fresh, observed)

    report = optimize(
        measure(rows, {r["id"]: r["response"] for r in rows}),
        {"lexical-0": lambda: measure(rows, replies)},
        goal=Goal(target=100),
        budget=1,
        validate=validate,
    )
    check = report["validation"]
    assert report["decision"] == "blocked"
    assert check["baseline"]["correct"] == check["metrics"]["correct"] == 69
    assert len(check["fixed"]) == len(check["regressed"]) == 3
