import json
import runpy
from pathlib import Path

import pytest

from bluefold import api, home_stream
from bluefold.engine import Problem
from yoomi import research_program as program
from yoomi.research_planner import plan

from .test_local_classifier import suite

EXAMPLE = Path(__file__).resolve().parents[1] / "examples/inference/docs-assistant"
PAIRS = [
    ("train carriage", "rail"),
    ("train ticket", "rail"),
    ("bus fare", "bus"),
    ("bus ticket", "bus"),
    ("plane flight", "air"),
    ("plane ticket", "air"),
]


def test_only_supported_operators_produce_training_code(tmp_path):
    p = plan([dict(decision="keep_baseline", history=[dict(lost=1)])], program.SOURCES)
    specs = program.synthesize(p, 15)
    assert len(specs) == 15
    assert len(program.synthesize(p, 1)) == 1
    assert not program.transfer(specs, {"ranking": ["new"]}, "refit")
    assert len(program.transfer(specs, {"ranking": ["refit"]}, "refit")) == 7
    with pytest.raises(Problem):
        program.synthesize(
            dict(proposals=[dict(method="arbitrary", evidence=["source"])]), 8
        )
    with pytest.raises(Problem):
        program.emit(["unknown"])
    with pytest.raises(Problem):
        program.synthesize(dict(proposals=[dict(method="nbsvm", evidence=[])]), 1)
    script = tmp_path / "generated.py"
    script.write_text(program.emit(tuple(program.METHODS)))
    module = runpy.run_path(str(script))
    model = module["train"](PAIRS)
    assert model == program.fit(PAIRS, program.METHODS)
    predict = module["classifier"](json.loads(json.dumps(model)))
    assert [predict(q) for q, _ in PAIRS] == [y for _, y in PAIRS]


@pytest.mark.parametrize(
    "ops",
    [
        program.METHODS,
        ("word_ngrams",),
        ("ridge", "word_ngrams"),
        ("ridge", "char_ngrams", "nbsvm"),
        ("ridge", "char_ngrams", "word_ngrams", "multiscale"),
    ],
)
def test_packed_matches_scalar_scores(ops):
    if "ridge" in ops:
        pytest.importorskip("numpy")
    model = program.fit(PAIRS, ops)
    predict = program.compile_model(model)
    for q in [
        "",
        "train tickets to trainland",
        "TRAIN train trains",
        "bus bus ticket",
        "unknown!!",
        "plane ticket",
        "bus transport",
    ]:
        scores = [0] * len(model["labels"])
        for term in program._keys(q, ops):
            for index, w in model["weights"].get(term, {}).items():
                scores[int(index)] += w
        assert predict(q) == model["labels"][scores.index(max(scores))]


def test_desktop_research_after_regression(place):
    suite(place)
    with pytest.raises(Problem, match="blocked"):
        api.train_agent_classifier(place, "dev", "test", research=True)
    initial = api.train_agent_classifier(place, "dev", "reversed", max_ms=100)
    assert initial["decision"] == "blocked"
    events = []
    with home_stream.window(events.append):
        result = api.train_agent_classifier(
            place, "dev", "reversed", max_ms=100, previous=initial, research=True
        )
    assert result["research"]["exploratory"]
    assert len(result["research"]["methods"]) == 4
    assert not result["research"]["plan"]["publicSearch"]
    assert len(result["history"]) == 8
    assert result["decision"] == "blocked"
    assert result["research"]["source"] == program.emit(result["model"]["ops"])
    assert not any("train ticket" in f["text"] for f in events)
    assert result["validation"]["regressed"] == ["h"]
    with pytest.raises(Problem, match="separate"):
        api.train_agent_classifier(
            place, "dev", "overlap", research=True, previous=initial
        )


def test_recorded_research_loop(monkeypatch):
    monkeypatch.syspath_prepend(str(EXAMPLE))
    import research_loop as study

    folder = study.DATA
    selection = json.loads((folder / "selection.json").read_text())
    plan_record = json.loads((folder / "research.json").read_text())
    recorded = json.loads((folder / "report.json").read_text())
    cv = selection["cv"]
    rows, _ = study.development()
    assert len(rows) == sum(cv["sizes"]) == 816
    assert len({study.key(t["prompt"]) for t in rows}) == 816
    specs = program.synthesize(plan_record, 15)
    more = program.transfer(
        specs,
        {
            "ranking": [
                t["name"]
                for t in sorted(
                    cv["rounds"][:16], key=lambda t: (-t["correct"], -t["worst"])
                )
            ]
        },
        "P3 refit",
    )
    assert len(specs) == 15 and len(more) == 7
    assert set(specs) | set(more) == {t["name"] for t in selection["history"]}
    assert selection["chosen"] == next(
        t["name"] for t in selection["history"] if t["eligible"]
    )
    assert recorded["selected"] == selection["chosen"]
    pairs = study.checked(folder / "fresh.json", study.FRESH)
    assert len(pairs) == 120
    assert not {study.key(q) for q, _ in pairs} & {study.key(r["prompt"]) for r in rows}

    def failed(k):
        return {
            f"RESERVED-{i:03}"
            for i, ((_, y), a) in enumerate(
                zip(pairs, recorded["answers"][k], strict=True), 1
            )
            if y != a
        }

    old, new = failed("before"), failed("after")
    fresh = recorded["live"]["fresh"]
    assert len(pairs) - len(old) == fresh["before"] == 113
    assert len(pairs) - len(new) == fresh["after"] == 115
    assert len(pairs) - len(failed("refit")) == fresh["refitCorrect"] == 115
    assert sorted(old - new) == fresh["fixed"]
    assert sorted(new - old) == fresh["regressed"] == ["RESERVED-078"]
    assert recorded["decision"] == "blocked"
