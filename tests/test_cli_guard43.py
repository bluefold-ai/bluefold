"""Exercise the whole protection path without needing model weights."""

import pytest

from examples.improvement import cli_acceptance43 as holdout
from examples.improvement import cli_check43 as check
from examples.improvement import cli_guard43 as study
from examples.improvement import cli_search43 as trial
from yoomi import protected_search as guard


def _signals():
    return {
        key: dict(
            primary=p,
            specialist=s,
            reviewer=r,
            primaryMs=100,
            specialistMs=1,
            reviewerMs=2,
            tokens=50,
            pairs=4,
        )
        for key, p, s, r in [
            ("original/x", "results", "compare", "log"),
            ("replica/x", "results", "compare", "log"),
            ("development/y", "results", "runs", "runs"),
            ("legacy/z", "runs", "compare", "compare"),
        ]
    }


def test_local_scope_uses_only_decisions_and_counts_partial_matches():
    signals = _signals()
    cases = {k: [dict(id=k + "/x", expected="unseen label")] for k in trial.PANELS}
    edits = trial.proposals(signals, cases)
    assert edits == [
        guard.Rule("results", "compare", src) for src in ("specialist", "reviewer")
    ]
    policy = guard.Policy(study.CONTRACT, (edits[1],))
    answers, cost = study.routing(policy, signals)
    assert list(answers.values()) == ["log", "log", "results", "runs"]
    assert (cost["specialist"], cost["reviewer"], cost["tokens"]) == (3, 2, 100)
    assert cost["pairs"] == 16 and cost["totalMs"] == 407


def test_search_never_reads_acceptance_and_replays_frozen_decisions(
    tmp_path, monkeypatch
):
    data = {
        k: [dict(id=k + "/x", task="flow", expected="compare")] for k in trial.PANELS
    }
    data.update(
        development=[dict(id="development/y", expected="results")],
        legacy=[dict(id="legacy/z", expected="runs")],
    )
    for file in ("measurements.json", "signals.json"):
        trial._save(tmp_path / file, {})
    trial._save(
        tmp_path / "signals.json", dict(records=[], metadata=dict(elapsedSeconds=1))
    )
    monkeypatch.setattr(
        holdout, "requests", lambda: pytest.fail("holdout reached during selection")
    )
    monkeypatch.setattr(study, "cases", lambda folder: data)
    monkeypatch.setattr(study, "requests", lambda records: [])
    monkeypatch.setattr(trial.cli_signals43, "verify", lambda *a, **k: _signals())

    class Judge:
        def __init__(self, records=None):
            self.calls = []

        def evaluate(self, panel, commands):
            self.calls.append([panel, commands])
            return {"flow": commands["x"] == "compare"}

        def finish(self):
            return self.calls

    monkeypatch.setattr(trial.cli_ledger43, "Ledger", Judge)
    digest = trial.search(tmp_path)
    result = trial.verify(tmp_path, digest)
    assert result["search"]["rules"] == [
        dict(primary="results", specialist="compare", action="specialist")
    ]
    assert result["search"]["selected"]["complete"] == 1
    assert not result["search"]["changes"]["answers"]["lost"]
    with pytest.raises(FileExistsError):
        trial.search(tmp_path)
    with pytest.raises(ValueError, match="original frozen"):
        check.check(tmp_path, "bad")
    assert not (tmp_path / "acceptance.lock").exists()
    trial._save(tmp_path / "search.json", {})
    with pytest.raises(ValueError, match="changed"):
        check.check(tmp_path, digest)


def _comparison(*, original, new, passed):
    routes = dict(baseline={"one": original}, selected={"one": new})
    costs = dict(baseline=dict(totalMs=100), selected=dict(totalMs=103))
    evidence = {
        k: {"one": dict(expected="compare", prediction=v["one"], passed=passed[i])}
        for i, (k, v) in enumerate(routes.items())
    }
    return routes, costs, evidence


@pytest.mark.parametrize(
    "original,new,passed,decision",
    [
        ("log", "results", [False, False], "no_gain"),
        ("compare", "results", [True, False], "regression"),
        ("compare", "compare", [True, False], "regression"),
        ("results", "compare", [False, True], "improved"),
    ],
)
def test_adjudication_uses_commands_and_actual_workflow(
    original, new, passed, decision
):
    report = check._report(*_comparison(original=original, new=new, passed=passed))
    assert not report["deployed"]
    assert report["paired"]["decision"] == decision
    assert (report["disposition"] == "keep_baseline") == (decision != "improved")


def test_changed_grading_key_is_detected():
    routes, costs, evidence = _comparison(
        original="compare", new="results", passed=[True, True]
    )
    with pytest.raises(ValueError, match="verdict"):
        check._report(routes, costs, evidence)
    evidence["selected"]["one"]["expected"] = "results"
    with pytest.raises(ValueError, match="verdict"):
        check._report(routes, costs, evidence)


def test_one_shot_check_seals_all_predictions_before_grading(tmp_path, monkeypatch):
    calls = []
    monkeypatch.setattr(trial, "verify", lambda *a: dict(search={"rules": []}))
    monkeypatch.setattr(holdout, "requests", lambda: [dict(id="task", input="one")])
    monkeypatch.setattr(check, "_inputs", lambda f, r: r)
    monkeypatch.setattr(check.cli_signals43, "collect", lambda *a, **k: {})
    monkeypatch.setattr(
        check.cli_signals43,
        "verify",
        lambda *a, **k: {"task": next(iter(_signals().values()))},
    )

    def judge(choices):
        assert trial._read(tmp_path / "blind.json")["routes"] == {
            "baseline": choices,
            "selected": choices,
        }
        calls.append(choices)
        return {
            "task": dict(prediction=choices["task"], expected="results", passed=True)
        }

    monkeypatch.setattr(holdout, "evaluate", judge)
    report = check.check(tmp_path, "valid")
    assert report["disposition"] == "keep_baseline"
    assert len(calls) == 2
    with pytest.raises(FileExistsError):
        check.check(tmp_path, "valid")
    assert check.verify(tmp_path, "valid") == report and len(calls) == 2
    trial._save(tmp_path / "blind.json", {})
    with pytest.raises(ValueError, match="Changed"):
        check.verify(tmp_path, "valid")
