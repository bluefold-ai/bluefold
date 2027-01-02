"""Exercise both sides of the freeze with deterministic local stand-ins."""

from contextlib import nullcontext

import pytest

from examples.improvement import cli_reflection_check as check
from examples.improvement import cli_reflection_trial as trial
from examples.improvement import cli_reflector as lm


def _fake(self, payload):
    return dict(
        answer="A" if "grammar" in payload else "Use the letter for the action.",
        inputTokens=30,
        computedTokens=12,
        outputTokens=1,
        seconds=0.1,
    )


def test_paired_batches_never_reuse_a_development_group():
    training, validation = trial.split()
    assert (len(training), len(validation)) == (103, 49)
    assert not {r["group"] for r in training} & {r["group"] for r in validation}
    panels = check.inputs()
    assert len(panels["replica"]) == len(panels["original"]) == 43


def test_prompt_replay_requires_same_role_text_and_length(monkeypatch):
    monkeypatch.setattr(lm.Local, "_request", _fake)
    model = lm.Local((1234, "unused"))
    assert model.predict(lm.INITIAL, ["one"]) == ["open"]
    model.reflect("trace")
    replay = lm.Local(replay=model.calls)
    replay.predict(lm.INITIAL, ["one"])
    with pytest.raises(ValueError, match="Unused"):
        replay.cost()
    replay.reflect("trace")
    assert replay.cost() == model.cost()
    with pytest.raises(ValueError, match="Incomplete"):
        replay.reflect("trace")
    with pytest.raises(ValueError, match="Unexpected"):
        lm.Local(replay=model.calls).predict("different", ["one"])
    with pytest.raises(ValueError, match="Unexpected"):
        lm.Local(replay=model.calls).reflect("one")
    with pytest.raises(ValueError, match="marker"):
        model.predict("<|im_start|>", ["one"])


@pytest.mark.parametrize(
    "mutant",
    [
        {"answer": "42"},
        {"teacher": True},
        {"computedTokens": 31},
        {"inputTokens": lm.CONTEXT},
        {"seconds": float("nan")},
        {"outputTokens": 2},
    ],
)
def test_invalid_choices_or_costs(monkeypatch, mutant):
    monkeypatch.setattr(lm.Local, "_request", _fake)
    model = lm.Local((1, "key"))
    model.predict("task", ["one"])
    with pytest.raises(ValueError):
        lm.Local(replay=[model.calls[0] | mutant]).predict("task", ["one"])


def test_disagreement_review_and_duplicate_commands(monkeypatch):
    monkeypatch.setattr(lm.Local, "_request", _fake)
    model = lm.Local((1, "unused"))
    panels = check.inputs()
    check._predict(model, "first", panels)
    references = {
        p: {r["id"]: ["runs", "runs"] for r in rows} for p, rows in panels.items()
    }
    references["original"]["wf-01"][1] = "serve"
    winners = {"initial": "first", "tie": "first"}
    records = {lm._hash("first"): model.calls}
    routes, costs = check._routes(winners, records, references)
    assert costs[lm._hash("first")]["calls"] == 86
    assert routes["original"]["review-initial"]["wf-01"] == "open"
    assert routes["replica"]["review-initial"]["wf-01"] == "runs"
    assert routes["original"]["p28"]["wf-01"] == "runs"
    assert sum(k == unique for _, k, unique, _ in check._jobs(routes)) == 5
    with pytest.raises(ValueError, match="each distinct"):
        check._routes(winners, {}, None)
    del references["original"]["wf-01"]
    with pytest.raises(ValueError, match="reference"):
        check._routes(winners, records, references)


def test_robust_counts_workflow_once():
    group = {"initial": {"task1": True, "task2": False}}
    group.update(
        {f"{a}-{s}": {"task1": True, "task2": True} for a, s in trial._order()}
    )
    replica = dict(group, initial={"task1": False, "task2": True})
    report = check._summarize(dict(original=group, replica=replica))
    assert report["both"]["passes"]["initial"] == 0
    assert report["both"]["means"]["yoomi"] == 2
    assert report["replica"]["comparisons"]["gepa-initial"]["meanTasks"] == 1
    assert report["both"]["comparisons"]["yoomi-gepa"]["taskInterval95"] == [0, 0]


def _record(answers):
    tasks = check.review._tasks()
    cases = [
        dict(id=k, passed=False, steps=[dict(command=answers[i]) for i in steps])
        for k, steps in tasks["work"].items()
    ]
    rows = [dict(id=k, passed=False, predicted=answers[k]) for k in tasks["wf"]]
    return dict(
        work=dict(cases=cases, passed=0, total=len(cases)),
        wf=dict(rows=rows, passed=0, total=len(rows)),
    )


def test_live_engine_with_fake_model_replay_and_tamper_guards(monkeypatch, tmp_path):
    pytest.importorskip("gepa")
    folder = tmp_path / "trial"
    monkeypatch.setattr(lm.Local, "_request", _fake)
    monkeypatch.setattr(
        trial.review, "local_server", lambda *_: nullcontext((1, "unused"))
    )
    monkeypatch.setattr(check, "_execute", _record)
    server = tmp_path / "server"
    server.write_bytes(b"offline")
    trial.search(folder, server, None)
    digest = trial._digest(folder / "frozen.json")
    with pytest.raises(ValueError, match="digest"):
        check.assess(folder, "wrong", server, None)
    assert not (folder / "assessment.lock").exists()
    report = check.assess(folder, digest, server, None)
    assert len(report["runs"]) == 2
    assert report["selectionAudit"]["candidates"] == 1
    assert check.verify(folder, digest) == report
    with pytest.raises(FileExistsError):
        check.assess(folder, digest, server, None)
    path = folder / "runs" / "replica-initial.json"
    trace = trial._read(path)
    trace["work"]["cases"][0]["steps"][0]["command"] = "regression"
    trial._save(path, trace)
    with pytest.raises(ValueError, match="mismatch"):
        check.verify(folder, digest)
    path = folder / "gepa-4200.json"
    trial._save(path, dict(trial._read(path), cost={}))
    with pytest.raises(ValueError, match="diverged"):
        trial.verify(folder, digest)
