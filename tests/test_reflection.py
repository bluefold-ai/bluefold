"""Check separation, admission and accounting in GEPA's actual mutation loop."""

import json
from copy import deepcopy

import pytest

from yoomi import reflection as engine


def _rows(prefix, n, expected):
    return [
        dict(id=f"{prefix}-{i}", input=f"{prefix} input {i}", expected=expected)
        for i in range(n)
    ]


def run(**overrides):
    params = dict(
        initial="old",
        training=_rows("train", 5, "new"),
        validation=_rows("validation", 3, "new"),
        template="Improve <curr_param>\n<side_info>",
        evaluate=lambda candidate, inputs: [candidate] * len(inputs),
        reflect=lambda prompt: "new",
        rounds=2,
        batch_size=2,
        seed=42,
    )
    return engine.optimize(**(params | overrides))


@pytest.mark.parametrize(
    "invalid",
    [
        {"initial": ""},
        {"template": "<side_info>"},
        {"template": "<curr_param>"},
        {"selection": "alternate"},
        {"seed": True},
        {"seconds": False},
        {"seconds": float("nan")},
        {"seconds": float("inf")},
        {"rounds": 0},
        {"batch_size": True},
        {"batch_size": 6},
        {"evaluate": None},
        {"reflect": "remote-model"},
        {"training": []},
        {"validation": []},
        {"validation": [dict(id="1", input="x")]},
        {"training": [dict(id="train", input="hi", expected=None)]},
        {"validation": [dict(id="Train-0", input="other", expected="yes")]},
        {"validation": [dict(id="x", input=" ＴRAIN  Input   0", expected="yes")]},
        {"validation": _rows("val", 1, "y") * 2},
    ],
)
def test_invalid_setup_rejected_before_loading_model(invalid, monkeypatch):
    monkeypatch.setattr(engine, "_upstream", lambda: pytest.fail("model loaded"))
    with pytest.raises(ValueError):
        run(**invalid)


@pytest.mark.parametrize("release", ["0.0.0", None])
def test_no_fallback_when_gepa_missing_or_unsupported(monkeypatch, release):
    def version(name):
        if release is None:
            raise engine.PackageNotFoundError(name)
        return release

    monkeypatch.setattr(engine, "version", version)
    with pytest.raises(RuntimeError, match="gepa==0.1.4"):
        run()


def test_real_gepa_reflects_only_on_training_and_scores_admitted_children(capsys):
    pytest.importorskip("gepa")
    training = _rows("train", 5, "new")
    original = deepcopy(training)
    validation = _rows("validation", 3, "new")
    validation[0]["expected"] = "withheld"
    prompts = []

    def predict(candidate, inputs):
        assert all(isinstance(x, str) for x in inputs)
        assert "withheld" not in str(inputs)
        return [candidate] * len(inputs)

    def reflect(prompt):
        prompts.append(prompt)
        return "new"

    result = run(
        training=training, validation=validation, evaluate=predict, reflect=reflect
    )
    assert training == original
    assert len(prompts) == result["reflections"] == 2
    assert prompts[0].startswith("Improve old")
    assert "## input\ntrain input " in prompts[0]
    assert "## expected\nnew" in prompts[0]
    assert "## prediction\nold" in prompts[0] and "## passed\nFalse" in prompts[0]
    assert "## passed\nTrue" in prompts[1]
    assert "validation" not in str(prompts) and "withheld" not in str(prompts)
    assert result["scores"] == [0, 2 / 3]
    assert result["best"] == "new" and result["selected"] == 1
    assert result["parents"] == [[None], [0]]
    assert result["candidates"] == ["old", "new"]
    # The second proposal ties on its training batch and gets no full evaluation.
    assert result["calls"] == 14 < result["maxCalls"] == 17
    assert [r["split"] for r in result["batches"]] == [
        "validation",
        "training",
        "training",
        "validation",
        "training",
        "training",
    ]
    assert [r["passed"] for r in result["batches"]] == [0, 0, 2, 2, 2, 2]
    assert "withheld" not in json.dumps(result, allow_nan=False)
    assert capsys.readouterr() == ("", "")


def test_validation_chooses_seed_when_training_fix_regresses():
    pytest.importorskip("gepa")
    result = run(validation=_rows("val", 3, "old"), rounds=1)
    assert result["selected"] == 0 and result["best"] == "old"
    assert result["scores"] == [1, 0]
    assert result["calls"] == result["maxCalls"] == 10


def test_same_batches_across_selectors_seeds_and_epochs():
    pytest.importorskip("gepa")

    def batches(selector, seed):
        result = run(selection=selector, rounds=9, seed=seed)
        history = [
            r["idsSHA256"] for r in result["batches"] if r["split"] == "training"
        ]
        assert len(history) == 18 and history[::2] == history[1::2]
        return history

    assert batches("pareto", 42) == batches("current_best", 42) != batches("pareto", 41)


@pytest.mark.parametrize("predictions", [[], [True] * 3, [" "] * 3, "abc"])
def test_malformed_predictions_abort_before_reflection(predictions):
    pytest.importorskip("gepa")
    with pytest.raises(ValueError, match="one text prediction"):
        run(evaluate=lambda *_: predictions, reflect=lambda _: pytest.fail("reflected"))


def test_failed_reflection_is_never_retried_or_silently_ignored():
    pytest.importorskip("gepa")
    calls = []

    def broken(prompt):
        calls.append(prompt)
        raise OSError("missing model")

    with pytest.raises(OSError, match="missing model"):
        run(reflect=broken)
    assert len(calls) == 1


@pytest.mark.parametrize("invalid", [" ", None, "```\n```"])
def test_invalid_reflection_fails_closed(invalid):
    pytest.importorskip("gepa")
    with pytest.raises(ValueError):
        run(reflect=lambda _: invalid)


def test_timeout_invalidates_inflight_calls_before_more_inference(monkeypatch):
    pytest.importorskip("gepa")
    t = [0]
    monkeypatch.setattr(engine, "perf_counter", lambda: t[0])

    def predict(_, inputs):
        t[0] = 2
        return ["new"] * len(inputs)

    with pytest.raises(TimeoutError):
        run(seconds=1, evaluate=predict, reflect=lambda _: pytest.fail("reflected"))
