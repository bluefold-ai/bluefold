"""Safety and replay boundaries, with toy decisions and no live model calls."""

from copy import deepcopy

import pytest

from bluefold.engine import Problem
from examples.improvement import cli_check45 as check
from examples.improvement import cli_frame45 as training
from examples.improvement import cli_trial45 as trial
from examples.improvement.cli_discovery import _read, _save
from yoomi import structured_intent as frames


def _search(*, limit=2, cap=110, evaluation=None):
    expected = dict(a="read", b="write", c="read", d="write")
    previous = dict(a="read", b="read", c="write", d="write")
    baseline = dict(a="write", b="write", c="write", d="write")
    scores = {
        k: dict(label=v, margin=m)
        for k, v, m in [
            ("a", "write", 0.05),
            ("b", "write", 0.22),
            ("c", "read", 0.16),
            ("d", "write", 0.8),
        ]
    }

    def observe(submitted, active):
        flags = {k: v == expected[k] for k, v in submitted.items()}
        return dict(answers=flags, workflows=flags, cost=100 + 4 * len(active))

    return frames.calibrate(
        baseline,
        previous,
        scores,
        expected,
        set(expected),
        evaluation or observe,
        dict(a="first", b="first", c="second", d="second"),
        margins=[0.04, 0.1, 0.2],
        cap=cap,
        max_rules=limit,
    )


def test_preserve_both_baselines_and_require_whole_pair():
    result = _search()
    assert not result["unrecovered"]
    assert result["rules"] == [
        dict(source="read", target="write", threshold=0.2),
        dict(source="write", target="read", threshold=0.1),
    ]
    assert result["comparedToPrevious"]["selected"]["complete"] == 2
    assert any(t["status"] == "regression" for t in result["trials"])
    assert not result["comparedToPrevious"]["changes"]["answers"]["lost"]


def test_failed_recovery_is_explicit_and_partial_fixes_do_not_earn_group_credit():
    result = _search(cap=102)
    assert result["unrecovered"] == ["b"]
    assert not result["rules"]
    assert {t["status"] for t in result["trials"]} == {"regression", "over_budget"}
    limited = _search(limit=1)
    assert limited["comparedToPrevious"]["selected"]["complete"] == 1


def test_no_partial_credit_when_one_partner_remains_wrong():
    expected = dict(a="L", b="R")
    previous = dict(a="R", b="L")

    def measure(submitted, active):
        flags = {k: v == expected[k] for k, v in submitted.items()}
        return dict(answers=flags, workflows=flags, cost=12)

    result = frames.calibrate(
        previous,
        previous,
        dict(a=dict(label="L", margin=0.5), b=dict(label="L", margin=0.8)),
        expected,
        set(expected),
        measure,
        dict(a="pair", b="pair"),
        margins=[0.2],
        cap=15,
        max_rules=1,
    )
    assert not result["rules"]
    assert result["trials"][0]["status"] == "no_group_gain"


@pytest.mark.parametrize(
    "kw",
    [
        dict(limit=0),
        dict(cap=float("inf")),
        dict(evaluation=lambda *_: dict(answers={})),
    ],
)
def test_bad_budget_or_answer_mask(kw):
    with pytest.raises(Problem):
        _search(**kw)


def test_template_families_and_background_pair_stay_together():
    parts = training.split()
    a, b = parts["practice"], parts["probe"]
    assert len(a) == 472 and len(b) == 96
    assert not {r["family"] for r in a} & {r["family"] for r in b}
    aug = training.contextualize(a)
    for i, (original, row) in enumerate(zip(a, aug, strict=True)):
        assert row["input"].endswith(original["input"])
        assert row["input"].removesuffix(original["input"]) == aug[i ^ 1][
            "input"
        ].removesuffix(a[i ^ 1]["input"])
        for name, (x, y) in row["spans"].items():
            start, end = original["spans"][name]
            assert row["input"][x:y] == original["input"][start:end]


def test_delegation_only_meters_eligible_inputs_and_charges_abstention(monkeypatch):
    rows = [dict(id=k, input="abc") for k in "abc"]
    controls = dict(previous=dict(a="log", b="curves", c="log"))
    monkeypatch.setattr(
        check.cli_routes45,
        "replay",
        lambda *_: (deepcopy(controls), dict(previous=dict(totalMs=7))),
    )
    rules = [dict(source="log", target="curves", threshold=0.2)]

    def record(gap):
        score = dict(label="curves", runnerUp="log", margin=gap)
        return dict(
            flat=score, structured=score, offsets=[[0, 3]], ms=3, tags=["object"]
        )

    measured = dict(
        requests=training._digest([rows[0], rows[2]]),
        model=training._digest({}),
        records=dict(a=record(0.19), c=record(0.20)),
    )
    doc = dict(controls={}, predictions=measured)
    routes, costs = check._routes(rows, ({}, {}, rules), doc)
    assert routes["selected"] == dict(a="log", b="curves", c="curves")
    assert costs["selected"] == dict(totalMs=13, structured=2, structuredMs=6)
    measured["records"]["b"] = record(0.4)
    with pytest.raises(ValueError, match="request list"):
        check._routes(rows, ({}, {}, rules), doc)


def test_no_winner_or_used_lock_keeps_new_tasks_closed(tmp_path, monkeypatch):
    monkeypatch.setattr(trial, "verify", lambda *_: dict(winner=None))
    monkeypatch.setattr(check, "_inputs", lambda *_: pytest.fail("opened fresh tasks"))
    with pytest.raises(ValueError, match="sealed"):
        check.check(tmp_path, "digest")
    lock = tmp_path / "acceptance.lock"
    assert not lock.exists()
    lock.write_text("used")
    monkeypatch.setattr(check, "_load", lambda *_: ({}, {}, []))
    with pytest.raises(FileExistsError):
        check.check(tmp_path, "digest")


def test_changed_artifacts_do_not_reach_calibration(tmp_path, monkeypatch):
    _save(tmp_path / "predictions.json", {})
    monkeypatch.setattr(trial, "plan", lambda *_: {"goal": "choose one label"})
    monkeypatch.setattr(
        trial, "optimize", lambda *args: ({"winner": "templates"}, {"runs": 2})
    )
    digest = trial.freeze(tmp_path)
    assert trial.verify(tmp_path, digest) == _read(tmp_path / "search.json")
    with pytest.raises(FileExistsError):
        trial.freeze(tmp_path)
    with pytest.raises(ValueError, match="digest"):
        trial.verify(tmp_path, "bad")
    _save(tmp_path / "ledger.json", {"runs": 3})
    with pytest.raises(ValueError, match="Changed"):
        trial.verify(tmp_path, digest)
