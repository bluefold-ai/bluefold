"""Training checkpoints are selected on development outcomes only."""

import json
from pathlib import Path

import pytest

from yoomi import adapter_training, retention

GROUPS = {
    "a": "pair",
    "b": "pair",
    "c": "other",
    "d": "other",
    "e": "single",
    "f": "other",
}


def _flags(state):
    return {k: k in state["answers"] for k in GROUPS}


def _trial(*answers):
    def start(state):
        assert state == dict(answers="a", steps=0)
        stream = iter(answers)

        def advance(n):
            state["steps"] += n
            state["answers"] = next(stream)
            return state, 1 / state["steps"]

        return advance

    return start


def test_lost_answer_stops_training_even_when_workflow_score_rises():
    original = dict(answers="a", steps=0)
    state, report = retention.run(
        original,
        {"regress": _trial("bcde"), "safe": _trial("ab", "acde")},
        _flags,
        groups=GROUPS,
        monitor=lambda s: dict(old=100 - s["steps"]),
    )
    assert original == dict(answers="a", steps=0)
    assert state == dict(answers="ab", steps=5)
    assert report["selected"]["complete"] == 1
    assert report["selected"]["metrics"]["old"] == 95
    first, second = report["trials"]
    assert first["checks"][0]["lost"] == ["a"]
    assert second["checks"][1]["lost"] == ["b"]
    assert second["stop"] == "regression" and second["bestStep"] == 5
    assert report["steps"] == 15
    retention.verify(json.loads(json.dumps(report)), GROUPS)


def test_complete_workflows_win_and_unused_fraction_of_budget_is_checked():
    state, report = retention.run(
        dict(answers="a", steps=0),
        {"more": _trial("acd", "abcd"), "whole": _trial("abe", "abe")},
        _flags,
        groups=GROUPS,
        every=3,
        max_steps=5,
    )
    assert state == dict(answers="abe", steps=3)
    assert report["steps"] == 10
    assert report["trials"][0]["stop"] == "budget"
    assert report["trials"][0]["checks"][-1]["step"] == 5
    retention.verify(report, GROUPS)


def test_one_case_plateau_keeps_initial_despite_falling_loss():
    state, report = retention.run(
        dict(answers="a", steps=0),
        {"plateau": _trial("a", "a")},
        lambda _: {"a": True},
        groups={"a": "only"},
        patience=2,
    )
    assert state["steps"] == 0 and report["decision"] == "keep_initial"
    assert report["trials"][0]["stop"] == "plateau"
    assert report["steps"] == 10


def test_extra_protection_vetoes_gains_and_detects_tampering():
    state, report = retention.run(
        dict(answers="a", steps=0),
        {"fast": _trial("abcde")},
        _flags,
        groups=GROUPS,
        protect=lambda s: {"prior": s["steps"] == 0},
    )
    assert state["steps"] == 0 and report["initial"]["correct"] == 1
    ck = report["trials"][0]["checks"][0]
    assert ck["protectedLost"] == ["prior"]
    retention.verify(report, GROUPS)
    report["selected"] = ck
    with pytest.raises(ValueError):
        retention.verify(report, GROUPS)


@pytest.mark.parametrize(
    "options",
    [
        dict(every=True),
        dict(max_steps=-1),
        dict(patience=0),
        dict(evaluate=lambda _: dict(a=True)),
        dict(evaluate=lambda _: dict.fromkeys(GROUPS, 1)),
        dict(monitor=lambda _: {"bad": float("inf")}),
        dict(protect=lambda _: {"a": True}),
        dict(protect=lambda _: {"old": False}),
        dict(protect=lambda s: {} if s["steps"] else {"old": True}),
        dict(methods={"invalid": lambda s: lambda n: (s, float("nan"))}),
    ],
)
def test_invalid_or_changing_inputs(options):
    args = dict(
        initial=dict(answers="a", steps=0),
        methods={"one": _trial("a")},
        evaluate=_flags,
        groups=GROUPS,
        max_steps=1,
    )
    with pytest.raises(ValueError):
        retention.run(**(args | options))


@pytest.mark.parametrize("method", ["dpo", "reward", "dpo_kl"])
def test_checks_preserve_optimizer_and_reference(method):
    mx = pytest.importorskip("mlx.core")
    from examples.improvement import retention54 as cli

    features = dict(x=mx.eye(3), h=mx.eye(3), readout=mx.eye(3), norm=mx.ones(3))
    initial = dict(a=mx.eye(3), b=mx.zeros((3, 3)))
    targets = [1, 2, 0]
    prefs = {0: 2, 1: 1}
    workflows = [[0, 1], [2]]
    args = (method, initial, features, targets, prefs, workflows)
    advance = cli._learner(*args)
    advance(3)
    retained, loss = advance(5)
    if method == "dpo_kl":
        expected, target_loss = cli._learner(*args)(8)
    else:
        expected, stats = adapter_training.fit(
            features,
            targets,
            rank=3,
            steps=8,
            rate=cli.RATE,
            initial=initial,
            preferences=prefs if method == "dpo" else None,
            verified_groups=workflows if method == "reward" else None,
        )
        target_loss = stats["final"]
    assert loss == pytest.approx(target_loss, abs=1e-7)
    for k in initial:
        assert mx.allclose(retained[k], expected[k], atol=1e-7).item()


def test_archived_retention_and_saved_checkpoint(tmp_path):
    pytest.importorskip("mlx.core")
    archive = Path(__file__).resolve().parents[1] / "dist/p50"
    if not (archive / "frozen.json").exists():
        pytest.skip("Requires the local frozen training archive.")
    from examples.improvement import retention54 as cli

    folder = tmp_path / "retained"
    report = cli.run(
        archive, folder, methods=tuple(cli.RATES), every=1, protect_training=True
    )
    assert len(report["protected"]) == 1866
    assert report["initial"]["correct"] == 51
    assert not report["selected"]["lost"] and not report["selected"]["protectedLost"]
    assert report["training"]["development"] == 88
    (folder / "selected.safetensors").write_bytes(b"corrupt")
    with pytest.raises(ValueError, match="artifacts"):
        cli.verify(archive, folder)
