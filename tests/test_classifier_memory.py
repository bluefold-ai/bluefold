import json
from pathlib import Path

import pytest

from bluefold import api, traces
from bluefold.engine import Problem
from bluefold.engine.files import home
from yoomi import classifier_memory as memory

from .test_local_classifier import suite

EXAMPLE = Path(__file__).resolve().parents[1] / "examples/inference/docs-assistant"
ROWS = [
    dict(
        id=str(i),
        prompt=f"private prompt {i}",
        expected="target-" + str(i % 2),
        response="old",
    )
    for i in range(4)
]
PROGRAMS = {
    "slow": ("nbsvm",),
    "regresses": ("char_ngrams",),
    "steady": ("word_ngrams",),
    "best": ("word_ngrams", "nbsvm"),
    "new": ("averaged_perceptron",),
}
HISTORY = [
    dict(name="slow", lost=0, fixed=1, meanMs=0.4, p95Ms=1.1),
    dict(name="regresses", lost=["1"], fixed=["2"], meanMs=0.1, p95Ms=0.2),
    dict(name="steady", lost=0, fixed=1, meanMs=0.2, p95Ms=0.5),
    dict(name="best", lost=0, fixed=2, meanMs=0.2, p95Ms=0.3),
]
CV = dict(
    sizes=[2, 2],
    rounds=[
        dict(name=t["name"], correct=3 if i >= 2 else 4) for i, t in enumerate(HISTORY)
    ],
)
VALIDATION = dict(total=2, before=1, correct=0, fixed=[], regressed=["secret-id"])


def remember(place, ctx, history=HISTORY, **kwargs):
    return memory.remember(
        place, ctx, PROGRAMS, CV, history, "best", VALIDATION, **kwargs
    )


def test_desktop_research_exhaustion_and_new_limits(place):
    suite(place)
    run = api.train_agent_classifier
    initial = run(place, "dev", "reversed", max_ms=100)
    assert "memory" not in initial

    def research(prior, limit=100):
        return run(
            place, "dev", "reversed", max_ms=limit, research=True, previous=prior
        )

    first = research(initial)
    second = research(first)
    assert first["memory"]["saved"] == 8 and first["memory"]["remaining"] == 7
    assert second["memory"]["saved"] == 7 and second["memory"]["remaining"] == 0
    assert set(first["memory"]["recommended"]) == set(second["memory"]["skipped"])
    assert not set(first["memory"]["recommended"]).intersection(
        second["memory"]["recommended"]
    )
    empty = research(initial)
    assert len(empty["memory"]["skipped"]) == 15 and not empty["history"]
    assert empty["decision"] == "keep_baseline" and empty["model"] is None
    previous = second["memory"]["previous"]
    assert (
        len(previous) == 8 and sum(t["validation"] is not None for t in previous) == 1
    )
    checked = next(t for t in previous if t["name"] == first["chosen"])
    assert checked["validation"]["regressed"] == 1 and checked["fixed"] == 1
    assert not (home() / "classifier-methods.json").exists()
    changed = research(initial, 99)
    assert changed["memory"]["prior"] == 15 and changed["memory"]["saved"] == 8
    assert not changed["memory"]["skipped"]
    for flag in (True, "yes", 1):
        with pytest.raises(Problem):
            run(place, "dev", "reversed", share_memory=flag)


def test_scope_and_scheduling(place):
    ctx = memory.context(ROWS, "a", 100, 1)
    assert remember(place, ctx) == 4
    assert remember(place, ctx) == 0
    renamed = {"reverse": ("nbsvm", "word_ngrams")}
    assert memory.recall(place, ctx, renamed, 1)["skipped"] == ["reverse"]
    for changed in [
        memory.context(ROWS, "b", 100, 1),
        memory.context(ROWS, "a", 99, 1),
        memory.context(ROWS, "a", 100, 0.9),
        memory.context(ROWS, "a", 100, 1, seed=[("test", "label")]),
        memory.context(ROWS, "a", 100, 1, validation="different"),
        memory.context(ROWS[::-1], "a", 100, 1),
        memory.context([dict(r, response="new") for r in ROWS], "a", 100, 1),
    ]:
        plan = memory.recall(place, changed, PROGRAMS, 5)
        assert not plan["skipped"] and plan["prior"] == 4
        # Excellent CV alone cannot offset a known regression or excessive p95.
        assert plan["recommended"] == ["best", "steady", "new", "regresses", "slow"]
        assert memory.recall(place, changed, PROGRAMS, 2)["recommended"] == [
            "best",
            "new",
        ]
    with traces.store(place) as db:
        results = db.execute(
            "SELECT method,validation,fixed FROM classifier_experience"
        ).fetchall()
    tested = [
        (op, json.loads(score), fixed)
        for op, score, fixed in results
        if json.loads(score)
    ]
    assert tested == [
        (
            "nbsvm + word_ngrams",
            dict(total=2, before=1, after=0, fixed=0, regressed=1),
            2,
        )
    ]


def test_same_machine_opt_in_and_idempotent_import(place):
    ctx = memory.context(ROWS, "a", 100, 1)
    pool = home() / "classifier-methods.json"
    other = place / "other"
    assert remember(place, ctx, HISTORY[:1]) == 1
    assert not pool.exists()
    assert remember(place, ctx, shared=True) == 3
    assert remember(place, ctx, shared=True) == 0
    raw = pool.read_text()
    entries = json.loads(raw)
    assert len(entries) == 3 and all(item["method"] != "nbsvm" for item in entries)
    for item in entries:
        assert set(item) == {"profile", "method", "cv", "lossRate", "meanMs", "p95Ms"}
    for private in (
        str(place),
        ctx["exact"],
        "target-",
        "private prompt",
        "secret-id",
        "validation",
        "weights",
    ):
        assert private not in raw
    assert memory.recall(other, ctx, PROGRAMS, 1)["prior"] == 0
    shared = memory.recall(other, ctx, PROGRAMS, 1, shared=True)
    assert (
        shared["prior"] == 3
        and not shared["skipped"]
        and shared["recommended"] == ["best"]
    )
    unrelated = memory.context(ROWS[:1], "a", 100, 1)
    assert memory.recall(other, unrelated, PROGRAMS, 1, shared=True)["prior"] == 0
    pool.write_text("[] invalid")
    with pytest.raises(Problem):
        memory.recall(other, ctx, PROGRAMS, 1, shared=True)
    assert not memory.recall(other, ctx, PROGRAMS, 1)["prior"]


def test_lock_and_changed_rows_do_not_record_trials(place):
    suite(place)
    with (
        memory.session(place),
        pytest.raises(Problem, match="already running"),
        memory.session(place),
    ):
        pass
    ctx = memory.context(ROWS, "a", 100, 1)
    with pytest.raises(Problem, match="changed"):
        remember(place, ctx, expected={"dev": "stale"}, shared=True)
    assert not memory.recall(place, ctx, PROGRAMS, 4)["skipped"]
    assert not (home() / "classifier-methods.json").exists()


def test_cli_memory_study(place, monkeypatch):
    monkeypatch.syspath_prepend(str(EXAMPLE))
    import memory_loop as study

    seed, rows, programs, previous, ctx, info = study.restore(place)
    assert len(rows) == 936 and len(seed) == 228
    assert info["imported"] == len(info["unchanged"]["skipped"]) == len(programs) == 22
    assert not info["unchanged"]["recommended"]
    selection = study.load(study.DATA, "selection.json")
    report = study.load(study.DATA, "report.json")
    schedule = info["expanded"]
    assert not schedule["previous"]
    assert schedule == dict(selection["memory"]["expanded"], previous=[])
    assert schedule["recommended"] != list(programs)[: study.BUDGET]
    assert previous["chosen"] in schedule["recommended"]
    assert len(selection["history"]) == report["saved"] == study.BUDGET
    assert {r["name"] for r in selection["history"]} == set(schedule["recommended"])
    assert selection["chosen"] == report["selected"] == selection["cv"]["ranking"][0]
    fresh = study.p5.checked(study.DATA / "fresh.json", study.FRESH)
    seen = {study.key(r["prompt"]) for r in rows}
    seen.update(study.key(q) for q, _ in seed + study.p5.g.prior.review.contrast())
    prompts = {study.key(q) for q, _ in fresh}
    assert not seen.intersection(prompts) and len(prompts) == len(fresh) == 120
    for predictions in report["answers"].values():
        assert sum(a == y for a, (_, y) in zip(predictions, fresh, strict=True)) == 116
    check = report["live"]["fresh"]
    assert report["decision"] == "blocked" and check["regressed"] == ["MEMORY-055"]
    assert (
        check["fixed"] == ["MEMORY-095"]
        and study.load(study.DATA, "verification.json")["samePredictions"]
    )
    memory.remember(
        place,
        ctx,
        programs,
        selection["cv"],
        selection["history"],
        selection["chosen"],
        check,
    )
    with pytest.raises(ValueError, match="Incomplete"):
        study.run(place)
    for name in ("selection.json", "report.json"):
        (place / name).write_bytes((study.DATA / name).read_bytes())
    assert study.run(place) == study.load(study.DATA, "resume.json")
