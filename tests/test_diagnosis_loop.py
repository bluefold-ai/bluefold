"""Check the CLI study without allowing the reserved answers to guide training."""

import json
from collections import Counter
from pathlib import Path

import pytest

from bluefold.auto_improve import key
from bluefold.engine import Problem
from bluefold.engine.files import digest, write_json
from yoomi import research_program as programs

EXAMPLE = Path(__file__).resolve().parents[1] / "examples/inference/docs-assistant"


def test_multiscale_vector_matches_unpacked_features():
    ops = ("ridge", "char_ngrams", "multiscale")
    weights = {
        "tool": 8,
        ":<to": -5,
        ":<too": 5,
        ":too": 3,
        ":ols": 2,
        ":ol>": 4,
        ":<a>": -1,
        ":too>": 9,
        ":ool": -2,
        ":ooo": 6,
    }
    vector = programs._multiscale_vector(weights)
    for word in ("tool", "tools", "too", "to", "a", "x", "oooo", "unknown"):
        assert vector(word) == sum(
            weights.get(t, 0) for t in programs._parts(word, ops)
        )
    with pytest.raises(Problem):
        programs.emit(("multiscale",))
    with pytest.raises(Problem):
        programs.emit(("ridge", "multiscale"))


def test_recorded_bottleneck_study(monkeypatch):
    monkeypatch.syspath_prepend(str(EXAMPLE))
    import diagnosis_loop as study

    seed, rows, ops, previous = study.inputs()
    assert len(rows) == 1056 and len(seed) == 228 and previous["decision"] == "blocked"
    extras = study.frozen_data(seed, rows)
    assert {k: len(v) for k, v in extras.items()} == {
        "catalog": 38,
        "help": 38,
        "contrasts": 20,
    }
    reserved = study.p6.p5.checked(study.DATA / "fresh.json", study.FRESH)
    seen = {key(r["prompt"]) for r in rows} | {
        key(q) for q, _ in seed + sum(extras.values(), [])
    }
    assert len(seen) == 1380
    prompts = {key(q) for q, _ in reserved}
    assert not seen.intersection(prompts)
    assert len(prompts) == 120 and set(Counter(y for q, y in reserved).values()) == {5}

    selected, analysis = study.frozen(study.DATA)
    finding = analysis["bottleneck"]
    assert {c["id"] for c in finding["cases"]} == set(
        previous["live"]["fresh"]["remaining"]
    )
    assert finding["probes"] == dict(
        halfA=993,
        halfB=987,
        reference=1020,
        alternative=1021,
        dataWins=4,
        featureWins=1,
    )
    assert (
        finding["focus"] == "coverage"
        and finding["focus"] in analysis["research"]["signals"]
    )
    choices = study.menu(finding["focus"], ops, extras)
    assert len(choices) == 6 and study.CONTROL in choices
    assert set(choices) == set(selected["cv"]["ranking"])
    assert len(study.menu("representation", ops, extras)) <= 6
    assert selected["cv"]["ranking"][0] == selected["chosen"] == study.WIDE
    assert [f["total"] for f in finding["folds"]] == selected["cv"]["sizes"]
    for t in selected["history"]:
        assert choices[t["name"]][0] == tuple(t["ops"])
    for t in selected["cv"]["rounds"][:2]:
        probe = "reference" if t["name"] == study.CONTROL else "alternative"
        assert t["folds"] == [f[probe] for f in finding["folds"]]

    result = study.p6.load(study.DATA, "report.json")
    assert result["decision"] == "blocked" and result["reasons"] == ["quality_gate"]
    assert result["saved"] == 6 and result["reservedSha256"] == study.FRESH
    assert result["live"]["dev"]["after"] == 1056
    hits = {
        name: {
            f"DIAGNOSIS-{i:03}"
            for i, (a, (_, y)) in enumerate(zip(answers, reserved, strict=True), 1)
            if a == y
        }
        for name, answers in result["answers"].items()
    }
    assert [len(hits[k]) for k in ("before", "refit", "after")] == [111, 112, 113]
    fresh = result["live"]["fresh"]
    assert (
        sorted(hits["after"] - hits["before"])
        == fresh["fixed"]
        == ["DIAGNOSIS-014", "DIAGNOSIS-118"]
    )
    assert not hits["before"] - hits["after"] and not fresh["regressed"]
    assert hits["after"] - hits["refit"] == {"DIAGNOSIS-014"}
    assert study.follow_up(selected, result) == study.p6.load(
        study.DATA, "follow-up.json"
    )
    verified = study.p6.load(study.DATA, "verification.json")
    assert (
        verified["sameWeights"]
        and verified["samePredictions"]
        and verified["sha256"] == selected["sha256"]
    )
    for timing in [fresh["timing"], verified["timing"]]:
        assert max(timing["after"][k] for k in ("meanMs", "p95Ms")) <= study.LIMIT


def test_study_freezes_local_timings_and_rejects_incomplete_memory(place, monkeypatch):
    monkeypatch.syspath_prepend(str(EXAMPLE))
    import diagnosis_loop as study

    selection, analysis = study.frozen(study.DATA)
    selection["history"][0]["timing"]["meanMs"] = 0.0098
    write_json(place / "selection.json", selection)
    write_json(place / "diagnosis.json", analysis)
    write_json(place / "freeze.json", digest([analysis, selection, study.FRESH]))
    assert study.frozen(place) == (selection, analysis)
    report = json.loads((study.DATA / "report.json").read_text())
    write_json(place / "report.json", report)
    with pytest.raises(ValueError, match="disagree"):
        study.run(place)
    selection["chosen"] = study.CONTROL
    write_json(place / "selection.json", selection)
    with pytest.raises(ValueError, match="changed"):
        study.frozen(place)
