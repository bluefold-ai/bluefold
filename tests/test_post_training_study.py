"""Regression vetoes apply before accessing independent workflows."""

from pathlib import Path

import pytest

from examples.improvement import post_training_study as study


def _calls(labels, ms=1):
    return {str(i): dict(label=v, ms=ms) for i, v in enumerate(labels)}


@pytest.mark.parametrize(
    ("selected", "cost", "reason"),
    [
        ("abc", 1, "eligible"),
        ("abb", 1, "regression"),
        ("abc", 1.2, "over_budget"),
    ],
)
def test_protect_even_a_previous_candidate_that_was_never_promoted(
    selected, cost, reason
):
    expected = {"0": "a", "1": "b", "2": "c"}
    result = study.assess(
        expected, expected, _calls(selected, cost), _calls("aaa"), _calls("aac")
    )
    assert result["reason"] == reason
    if reason == "regression":
        assert result["losses"] == ["2"]
        assert not result["comparisons"]["baseline"]["lost"]


def test_no_extra_complete_group():
    result = study.assess(
        {"0": "a", "1": "b"},
        {"0": "g", "1": "g"},
        _calls("aa"),
        _calls("cc"),
        _calls("cc"),
    )
    assert result["reason"] == "no_group_gain"


@pytest.mark.parametrize("keep", [True, False])
def test_do_not_open_new_panel_on_known_loss(monkeypatch, tmp_path, keep):
    monkeypatch.setattr(study, "preflight", lambda *_: dict(eligible=keep))
    calls = []
    monkeypatch.setattr(study.cli_check50, "check", lambda *a, **kw: calls.append(a))
    before = set(tmp_path.iterdir())
    result = study.check(tmp_path, "digest")
    assert bool(calls) == keep
    if not keep:
        assert result["decision"] == "blocked_on_development"
        assert set(tmp_path.iterdir()) == before


def test_older_correct_answer_vetoes_a_development_winner(monkeypatch):
    plan = dict(
        mode="selective", model="tiny", rules=[dict(source="a", target="b", margin=0)]
    )
    monkeypatch.setattr(study.cli_joint50, "verify", lambda *_: (plan, None))
    monkeypatch.setattr(study.cli_check45, "verify", lambda *_: None)
    monkeypatch.setattr(
        study.cli_training49, "panel", lambda *_: ({"0": "b"}, {"0": "g"})
    )
    monkeypatch.setattr(
        study.cli_frame45,
        "panels",
        lambda *_: {"original": [dict(id="1", expected="b")]},
    )
    monkeypatch.setattr(
        study.cli_demos47,
        "demos",
        lambda: [dict(id="demo", source="1", variant="seed")],
    )
    docs = {
        "search.json": dict(winner="a", arms=dict(a=dict(search=dict(rules=[])))),
        "history.json": dict(routes=dict(previous={"1": "b"})),
        "predictions.json": {"a": dict(records={})},
        "blind.json": dict(routes=dict(selected={"0": "a"})),
        "baseline.json": _calls("aa", 10),
        "students.json": dict(
            tiny=dict(
                records={
                    "0": dict(label="b", margin=1, ms=0.1),
                    "demo": dict(label="a", margin=1, ms=0.1),
                }
            )
        ),
    }
    monkeypatch.setattr(study, "_read", lambda p: docs[p.name])
    report = study.preflight(Path("local"), "digest", Path("old"))
    assert not report["eligible"]
    assert report["groupGain"] == 1 and not report["losses"]
    assert report["historicalLosses"] == dict(baseline=[], previous=["1"])
