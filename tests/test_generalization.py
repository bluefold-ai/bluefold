import json
from pathlib import Path

import pytest

from bluefold.auto_improve import key
from bluefold.engine import Problem
from yoomi.generalization import (
    assess,
    choose_route,
    contrasts,
    cross_validate,
    within_budget,
)

ROOT = Path(__file__).resolve().parents[1] / "examples/inference/docs-assistant"


def test_contrast_pairs():
    pairs = [
        ("How do I start training now?", "run"),
        ("Please stop training now!", "stop"),
    ]
    assert contrasts(pairs) == [
        ("start training now?", "run"),
        ("stop training now!", "stop"),
    ]
    assert not contrasts(pairs + [("Start training now", "run")])
    assert not contrasts(pairs, 1)


def test_disjoint_group_selection():
    rows = [dict(id=x, prompt=x, expected="ok") for x in ("a1", "a2", "b1", "c1", "d1")]

    def train(pairs):
        seen = {q[0] for q, _ in pairs}

        def predict(q):
            assert q[0] not in seen
            return "ok"

        return predict

    def group(name):
        return name[0]

    builders = {"bad": lambda _: lambda q: "no", "good": train}
    report = cross_validate(rows, group, builders)
    assert report["ranking"] == ["good", "bad"]
    assert report["rounds"][1]["correct"] == 5
    with pytest.raises(Problem, match="distinct"):
        cross_validate(rows + rows, group, builders)
    with pytest.raises(Problem, match="separate"):
        cross_validate(rows, group, builders, folds=5)


def test_dormant_route_cannot_win(monkeypatch):
    def measure(before, policy, rows, n, after):
        for _ in range(n + 1):
            after("q")
        return {}, dict(before=dict(meanMs=1, p95Ms=1), after=dict(meanMs=1, p95Ms=1))

    monkeypatch.setattr("yoomi.auto_improve._measure", measure)

    def agent(q):
        return "ok"

    trials, review = choose_route([{}], agent, lambda r, t: agent, agent)
    assert [t["speedMet"] for t in trials] == [False, False, True] and review is None
    trials, review = choose_route([{}], agent, lambda r, t: r or agent, agent)
    assert trials[0]["calls"] == 1 and review is agent


def test_both_limits_and_no_regression():
    timing = dict(before=dict(meanMs=1, p95Ms=2), after=dict(meanMs=1, p95Ms=2.1))
    assert within_budget(timing)
    split = dict(timing=timing, before=1, after=2, regressed=[], status="passed")
    report = dict(
        live=dict(dev=split, fresh=split.copy()), decision="review", maxSlowdownPct=5
    )
    assert assess(report)["decision"] == "review"
    report["live"]["fresh"]["regressed"] = ["x"]
    assert assess(report)["decision"] == "blocked"
    timing["after"]["p95Ms"] = 2.11
    assert not assess(report)["speedMet"]


def test_p3_recordings(monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT))
    import generalize as g

    rows, _ = g.development()
    seen = {key(r["prompt"]) for r in rows}
    seed, _ = g.prior.review.dataset()
    seen.update(key(q) for q, _ in seed + g.prior.review.contrast())
    record = json.loads((g.DATA / "report.json").read_text())
    cv = record["selection"]["cv"]
    assert sum(cv["sizes"]) == len(rows) == 672
    assert cv["ranking"][0] == record["selection"]["selected"]
    assert record["selection"]["threshold"] == 0
    for name, file, digest in [
        ("gen", "fresh", g.FRESH),
        ("confirm", "confirm", g.CONFIRM),
    ]:
        pairs = g.checked(g.DATA / (file + ".json"), digest)
        report = record[name]
        assert assess(report) == report and report["decision"] == "blocked"
        answers = record["answers"][name]
        for q, _ in pairs:
            assert key(q) not in seen
            seen.add(key(q))
        before, after = [
            {
                f"{name.upper()}-{i:02}"
                for i, ((q, y), a) in enumerate(zip(pairs, answers[k], strict=True), 1)
                if y != a
            }
            for k in ["before", "after"]
        ]
        fresh = report["live"]["fresh"]
        assert sorted(before - after) == fresh["fixed"]
        assert sorted(after - before) == fresh["regressed"]
        assert len(pairs) - len(after) == fresh["after"]
