"""Small synthetic checks for the full three-arm policy and evidence contract."""

import pytest

from examples.improvement import cli_check44 as check
from examples.improvement import cli_fit44 as fit
from examples.improvement import cli_search44 as trial
from examples.improvement.cli_discovery import _save
from yoomi import protected_search as guard


def _signals():
    return {
        k: dict(
            primary=p,
            specialist=s,
            primaryMs=20,
            specialistMs=1,
            reviewerMs=0,
            pairs=2,
            tokens=0,
        )
        for k, p, s in [
            ("a", "results", "comparisons"),
            ("b", "results", "comparisons"),
            ("c", "ask", "compare"),
            ("d", "curves", "log"),
        ]
    }


def test_route_keeps_seed_outside_supported_confusions_and_charges_abstentions(
    monkeypatch,
):
    seed = guard.Policy(
        trial.study.CONTRACT, (guard.Rule("results", "comparisons", "specialist"),)
    )
    monkeypatch.setattr(fit, "seed", lambda _: seed)
    plan = dict(
        rules=dict(compare=0.15, watch=0.2),
        blocked=[],
        seed=seed.export(),
        sources=dict(compare=["results"], watch=["curves"]),
    )
    signals = _signals()
    scores = {
        k: dict(combined=dict(label="compare", runnerUp="results", margin=m), ms=1.5)
        for k, m in zip("abd", [0.15, 0.14, 0.8], strict=True)
    }
    preds, charge = trial.route(plan, signals, scores)
    assert preds == dict(a="compare", b="comparisons", c="ask", d="curves")
    assert charge["semantic"] == 3
    assert charge["specialist"] == 2
    assert charge["totalMs"] == 86.5
    plan["blocked"] = [["results", "compare"]]
    assert trial.route(plan, signals, scores)[0]["a"] == "comparisons"


def _data(before="00", seed="00", chosen="11", cost=106):
    routes, costs, records = {}, {}, {}
    for name, flags, ms in zip(
        check.NAMES, (before, seed, chosen), (100, 102, cost), strict=True
    ):
        routes[name] = {
            str(i): "log" if b == "1" else "curves" for i, b in enumerate(flags)
        }
        costs[name] = dict(totalMs=ms)
        records[name] = {
            k: dict(
                expected="log",
                prediction=v,
                passed=v == "log",
                expectedExit=1,
                exitCode=1 if v == "log" else None,
                group="example",
                source="literal",
                stage="passed" if v == "log" else "routing",
            )
            for k, v in routes[name].items()
        }
    return routes, costs, records


def test_old_policy_gain_cannot_be_bought_with_a_seed_loss():
    report = check._report(*_data(seed="01", chosen="10"))
    assert report["paired"]["decision"] == "improved"
    assert report["againstSeed"]["decision"] == "regression"
    assert report["disposition"] == "keep_baseline"
    assert report["groups"]["example"] == dict(total=2, baseline=0, seed=1, selected=1)


def test_strict_decision_includes_all_charges():
    assert check._report(*_data(cost=111))["disposition"] == "keep_baseline"
    assert check._report(*_data(cost=110))["disposition"] == "independent_gain"
    assert check._report(*_data(chosen="00"))["disposition"] == "keep_baseline"


@pytest.mark.parametrize(
    "key,value",
    [
        ("group", "changed"),
        ("source", "changed"),
        ("exitCode", 0),
        ("stage", "verification"),
    ],
)
def test_record_must_match_execution_contract(key, value):
    routes, costs, evidence = _data()
    evidence["selected"]["0"][key] = value
    with pytest.raises(ValueError, match="execution"):
        check._report(routes, costs, evidence)


def test_changed_heads_and_partial_records_fail_closed():
    rows = [dict(id="a", input="input")]
    heads = dict(combined={})
    empty = fit.predict(None, heads, [])
    assert fit.checked(heads, [], empty) == {}
    with pytest.raises(ValueError, match="Changed head"):
        fit.checked(dict(combined={"v": 1}), [], empty)
    with pytest.raises(ValueError, match="prediction"):
        fit.checked(heads, rows, dict(empty, requests=fit._digest(rows)))
    with pytest.raises(ValueError, match="elapsed"):
        fit.checked(
            heads,
            rows,
            dict(
                empty,
                requests=fit._digest(rows),
                records={"a": dict(combined={}, ms=-1)},
            ),
        )


def test_changed_freeze_and_second_submission_never_reach_models(tmp_path, monkeypatch):
    _save(tmp_path / "frozen.json", {})
    with pytest.raises(ValueError, match="digest"):
        check.check(tmp_path, "wrong")
    assert not (tmp_path / "acceptance.lock").exists()
    (tmp_path / "acceptance.lock").write_text("used")
    monkeypatch.setattr(check, "_setup", lambda *args: ({}, {}))
    with pytest.raises(FileExistsError):
        check.check(tmp_path, "same")


def test_acceptance_does_not_grade_before_all_predictions_or_score_twice(
    tmp_path, monkeypatch
):
    from examples.improvement import cli_acceptance44 as source
    from examples.improvement.cli_discovery import _read

    routes, costs, records = _data()
    calls = []
    monkeypatch.setattr(check, "_setup", lambda *_: (dict(seed=[], sources={}), {}))
    monkeypatch.setattr(source, "requests", lambda: [])
    monkeypatch.setattr(check, "_inputs", lambda folder, rows: rows)
    monkeypatch.setattr(
        check.cli_signals43, "collect", lambda *args, **kw: dict(signals={})
    )
    monkeypatch.setattr(check, "_routes", lambda *_: (routes, costs))

    def execute(choices):
        assert _read(tmp_path / "blind.json")["routes"] == routes
        name = check.NAMES[len(calls)]
        assert choices == routes[name]
        calls.append(name)
        return records[name]

    monkeypatch.setattr(source, "evaluate", execute)
    report = check.check(tmp_path, "digest", encoder=None)
    assert report == check.verify(tmp_path, "digest")
    assert tuple(calls) == check.NAMES
    with pytest.raises(FileExistsError):
        check.check(tmp_path, "digest", encoder=None)
    _save(tmp_path / "evidence.json", {})
    with pytest.raises(ValueError, match="Changed acceptance records"):
        check.verify(tmp_path, "digest")


def test_search_replay_rejects_changes_before_reading_holdout(tmp_path, monkeypatch):
    monkeypatch.setattr(trial, "identity", lambda _: {"goal": "frozen"})

    def optimize(folder, records=None):
        return {"selected": "frozen"}, {"jobs": 1}

    monkeypatch.setattr(trial, "optimize", optimize)
    _save(tmp_path / "scores.json", {})
    digest = trial.search(tmp_path)
    assert trial.verify(tmp_path, digest) == {"selected": "frozen"}
    with pytest.raises(FileExistsError):
        trial.search(tmp_path)
    _save(tmp_path / "ledger.json", {"jobs": 2})
    with pytest.raises(ValueError, match="Frozen experiment changed"):
        trial.verify(tmp_path, digest)
