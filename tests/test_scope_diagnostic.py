"""Keep the historical scope check independent of the new evaluation."""

from pathlib import Path

import pytest

EXAMPLE = Path(__file__).resolve().parents[1] / "examples/inference/docs-assistant"


@pytest.fixture
def diagnostic(monkeypatch):
    monkeypatch.syspath_prepend(str(EXAMPLE))
    import scope_diagnostic

    return scope_diagnostic


def test_replay_frozen_adaptive_and_scope(diagnostic):
    pytest.importorskip("numpy")
    result = diagnostic.run()
    assert result["development"] == 1992 and result["scopeExtra"] == 360
    general, hard = result["general"], result["challenge"]
    assert (
        general["scores"]["before"] == general["scores"]["after"] == dict(correct=117)
    )
    assert general["answers"]["before"] == general["answers"]["after"]
    assert hard["scores"]["before"] == dict(correct=98, both=45)
    assert hard["scores"]["after"] == dict(correct=99, both=45)
    assert hard["fixed"] == ["SWITCH-098"] and not hard["regressed"]
    cases = result["cases"]
    for index in (98, 101):
        case = cases[f"SWITCH-{index:03}"]
        assert case["before"]["reason"] == "override"
        assert case["before"]["answer"] == "stop"
        for arm in ("before", "after"):
            assert case[arm]["answer"] == hard["answers"][arm][index - 1]
    assert cases["SWITCH-101"]["after"]["reason"] == "override"
    for name, target, protected, answer in (
        ("SWITCH-098", "transfer", "training", "tasks"),
        ("reversed", "training", "transfer", "stop"),
    ):
        vote = cases[name]["after"]
        assert vote["answer"] == cases[name]["expected"] == answer
        assert vote["protected"] == [f"leave the {protected} alone"]
        assert vote["clause"] == f"how can i cancel the {target}"


@pytest.mark.parametrize("field", ["prompt", "target", "protected"])
def test_reject_normalized_overlap(diagnostic, monkeypatch, field):
    duplicate = dict(prompt="q", target="a", protected="b")
    duplicate[field] = diagnostic.REVERSE.upper().rstrip("?")
    monkeypatch.setattr(diagnostic, "_rebuild", lambda _: ({}, {}, [duplicate]))
    with pytest.raises(ValueError, match="overlaps"):
        diagnostic.run()
