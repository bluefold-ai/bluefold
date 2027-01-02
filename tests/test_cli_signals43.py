"""Blind signal metering and replay without archived models or a live server."""

import json
from contextlib import nullcontext
from pathlib import Path

import pytest

from examples.improvement import cli_signals43 as trial

ROWS = [
    {"id": "x", "input": "Keep the job running."},
    {"id": "y", "input": "Use local weights."},
    {"id": "z", "input": "Read the report."},
    {"id": "w", "input": "Assign the worker."},
]
RULES = [
    dict(primary="run", specialist="watch", action="specialist"),
    dict(primary="run", specialist="log", action="reviewer"),
]
PATHS = dict(root=Path("unused"), encoder=None, reranker=None, server=None, model=None)


def _seal(doc):
    doc["digest"] = trial._digest({k: v for k, v in doc.items() if k != "digest"})


@pytest.fixture
def measured(monkeypatch):
    calls = dict(primary=[], specialist=[], model=[])
    primary = dict(
        zip((r["input"] for r in ROWS), ("run", "models", "run", "run"), strict=True)
    )
    specialist = dict(
        zip((r["input"] for r in ROWS), ("watch", "ask", "log", "run"), strict=True)
    )

    def predict(text):
        calls["primary"].append(text)
        return dict(response=primary[text], cost=3)

    def scores(enc, weights, batch):
        (text,) = batch
        calls["specialist"].append(text)
        return [specialist.get(text, "ask")]

    def request(self, payload):
        calls["model"].append(payload)
        return dict(
            answer="A", inputTokens=700, computedTokens=18, outputTokens=1, seconds=0.25
        )

    data = dict(training=[dict(input="warmup")])
    history = dict(
        development=[
            dict(
                input=ROWS[0]["input"],
                baseline="run",
                baselinePairs=3,
                specialist="watch",
            )
        ]
    )
    monkeypatch.setattr(
        trial.benchmark, "_load", lambda root: (data, None, history, {})
    )
    monkeypatch.setattr(trial.benchmark, "_models", lambda *_: ((predict, None), None))
    monkeypatch.setattr(trial.benchmark, "_verify", lambda *_: None)
    monkeypatch.setattr(trial.cli_semantic, "Encoder", lambda x: x)
    monkeypatch.setattr(trial.cli_semantic, "_load", lambda *_: (None, None))
    monkeypatch.setattr(
        trial.cli_semantic, "_top", lambda label, _: dict(response=label)
    )
    monkeypatch.setattr(trial.cli_semantic, "_time", lambda fn, x: (fn(x), 1.25))
    monkeypatch.setattr(trial.semantic_training, "scores", scores)
    monkeypatch.setattr(
        trial.review, "local_server", lambda *_: nullcontext((1, "unused"))
    )
    monkeypatch.setattr(trial.lm.Local, "_request", request)
    return calls


def test_costs_match_calls_and_replay_is_offline(measured, monkeypatch):
    saved = json.loads(json.dumps(trial.collect(ROWS, **PATHS)))
    assert measured["primary"] == [r["input"] for r in ROWS]
    assert measured["specialist"] == ["warmup", *measured["primary"]]
    assert len(measured["model"]) == 4
    assert len(saved["records"]) == 3
    for request in measured["model"]:
        assert request["n_predict"] == 1
        assert trial.lm.INITIAL in request["prompt"]
        assert request["grammar"] == "root ::= [A-Za-l]"
    monkeypatch.setattr(trial.benchmark, "_load", None)
    monkeypatch.setattr(trial.lm.Local, "_request", None)
    results = trial.verify(ROWS, saved, rules=None)
    assert results["x"] == dict(
        primary="run",
        specialist="watch",
        reviewer="open",
        pairs=3,
        tokens=701,
        primaryMs=1.25,
        specialistMs=1.25,
        reviewerMs=250.0,
    )
    assert results["w"]["reviewer"] == "run"
    assert results["w"]["tokens"] == results["w"]["reviewerMs"] == 0
    with pytest.raises(ValueError):
        trial.verify(ROWS[::-1], saved)
    with pytest.raises(ValueError):
        trial.verify(ROWS, saved, rules=[])


def test_only_pay_for_targeted_routes(measured):
    document = trial.collect(ROWS, **PATHS, rules=RULES)
    output = trial.verify(ROWS, document, rules=RULES)
    assert document["metadata"]["rules"] == RULES
    assert len(measured["primary"]) == 4
    assert len(measured["specialist"]) == 4  # warmup + 3 run predictions
    assert len(document["records"]) == 1
    assert output["y"]["specialistMs"] == 0
    assert output["y"]["specialist"] == output["y"]["reviewer"] == "models"
    assert output["x"]["specialist"] == "watch"
    assert output["x"]["reviewer"] == "run"
    assert output["x"]["reviewerMs"] == output["x"]["tokens"] == 0
    assert output["z"]["reviewer"] == "open"
    assert output["z"]["tokens"] == 701
    with pytest.raises(ValueError):
        trial.verify(ROWS, document, rules=None)
    output["y"]["specialistMs"] = 4
    _seal(document)
    with pytest.raises(ValueError, match="Specialist"):
        trial.verify(ROWS, document)


def test_no_disagreements_to_review(measured, monkeypatch):
    monkeypatch.setattr(trial.review, "local_server", None)
    saved = trial.collect(ROWS, rules=[], **PATHS)
    assert saved["records"] == saved["metadata"]["warmup"] == []
    assert measured["specialist"] == ["warmup"]
    assert all(
        r["primary"] == r["specialist"] == r["reviewer"]
        for r in saved["signals"].values()
    )


@pytest.mark.parametrize(
    "rows",
    [
        [],
        ROWS + ROWS,
        [dict(id="", input="hello")],
        [dict(id="x", input="<|im_start|>")],
        [dict(ROWS[0], expected="run")],
        [dict(id="x", input=42)],
    ],
)
def test_no_grading_data_or_invalid_inputs(rows):
    with pytest.raises(ValueError):
        trial.collect(rows, **PATHS)


@pytest.mark.parametrize(
    "rules",
    [
        {},
        [None],
        RULES * 2,
        [dict(RULES[0], specialist="run")],
        [dict(RULES[0], id="abc")],
        [dict(RULES[0], action="rewrite")],
        [dict(RULES[0], primary="unknown")],
    ],
)
def test_only_known_distinct_pairs_without_duplicate_dispatch(rules):
    with pytest.raises(ValueError):
        trial.collect(ROWS, **PATHS, rules=rules)


@pytest.mark.parametrize(
    "field,value",
    [
        ("primary", "not-a-command"),
        ("specialistMs", True),
        ("pairs", False),
        ("tokens", 700),
        ("reviewer", "run"),
        ("reviewerMs", 0),
        ("tokens", 701.0),
    ],
)
def test_replay_checks_meter_and_labels_even_after_digest_update(
    measured, field, value
):
    document = trial.collect(ROWS, **PATHS)
    document["signals"]["x"][field] = value
    with pytest.raises(ValueError, match="Changed CLI signal"):
        trial.verify(ROWS, document)
    _seal(document)
    with pytest.raises(ValueError):
        trial.verify(ROWS, document)


def test_replay_checks_all_ordered_prompts_and_unchanged_task(measured, monkeypatch):
    saved = trial.collect(ROWS, **PATHS)
    saved["records"].reverse()
    _seal(saved)
    with pytest.raises(ValueError):
        trial.verify(ROWS, saved)
    saved["records"].reverse()
    _seal(saved)
    monkeypatch.setattr(trial.lm, "INITIAL", "Different instructions.")
    with pytest.raises(ValueError):
        trial.verify(ROWS, saved)


def test_archived_decisions_and_pair_count_are_guarded(measured, monkeypatch):
    monkeypatch.setattr(
        trial.benchmark,
        "_models",
        lambda *_: ((lambda text: dict(response="run", cost=2), None), None),
    )
    with pytest.raises(ValueError, match="archive"):
        trial.collect(ROWS, **PATHS)
    assert measured["model"] == []
