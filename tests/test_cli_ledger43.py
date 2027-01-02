"""Use synthetic execution evidence only. Never launch a CLI during these checks."""

import json

import pytest

from examples.improvement import cli_ledger43 as mod


@pytest.fixture(autouse=True)
def guard(monkeypatch):
    def blocked(*args):
        pytest.fail("Unexpected fixture execution")

    monkeypatch.setattr(mod.cli_metric_execution, "_execute", blocked)
    monkeypatch.setattr(mod.cli_tasks, "_execute", blocked)


def _fake(job):
    group, task, commands = job
    if group == "wf":
        t = next(t for t in mod.cli_workflows._tasks() if t["id"] == task)
        reject = t["case"] in mod.cli_workflows._REJECTIONS
        ok = commands[0] == t["expected"]
        return dict(
            id=task,
            expected=t["expected"],
            predicted=commands[0],
            rejection=reject,
            passed=ok,
            stage="passed" if ok else "routing",
            evidence={"check": True} if ok else None,
            exitCode=int(reject) if ok else None,
        )
    t = next(t for t in mod.cli_tasks._tasks() if t["id"] == task)
    kind = t["fixture"]
    success = mod.cli_tasks._REJECTIONS.get(kind, (int(kind == "agent-loss"),))[0]
    steps = []
    prev = True
    for text, action, target in zip(
        t["input"].split(". Then "), commands, t["expected"], strict=True
    ):
        step = dict(
            request=text,
            command=action,
            expected=target,
            passed=False,
            evidence=None,
            exitCode=None,
        )
        if not prev:
            step.update(reason="previous step failed")
        elif action == target:
            step.update(passed=True, evidence={"check": True}, exitCode=success)
        elif action == "runs":
            step.update(reason="wrong command", exitCode=0)
        else:
            step.update(reason="unsupported command or missing input")
        steps.append(step)
        prev = step["passed"]
    return dict(id=task, input=t["input"], passed=prev, steps=steps)


def _answers():
    return {r["id"]: r["expected"] for r in mod.panels()["original"]}


def test_aligned_panels():
    panels = mod.panels()
    assert list(panels) == ["original", "replica"]
    a, b = panels.values()
    assert len(a) == len(b) == len(_answers()) == 43
    assert len({r["task"] for r in a}) == 34
    for left, right in zip(a, b, strict=True):
        assert left.keys() == {"input", "expected", "id", "task"}
        assert left["input"] != right["input"]
        assert left == dict(right, input=left["input"])


def test_cache_only_exact_workflow_and_sequence_then_replay_in_order(monkeypatch):
    seen = []

    def logged(job):
        seen.append(job)
        return _fake(job)

    answers = _answers()
    wrong = {**answers, "work-01-1": "open", "work-03-0": "runs", "wf-05": "open"}

    def run(ledger):
        first = ledger.evaluate("original", answers)
        assert len(first) == 34 and all(first.values())
        assert ledger.evaluate("replica", dict(reversed(answers.items()))) == first
        second = ledger.evaluate("replica", wrong)
        assert {k for k, v in second.items() if not v} == {
            "work-01",
            "work-03",
            "wf-05",
        }
        assert ledger.evaluate("original", wrong) == second
        return ledger.finish()

    with monkeypatch.context() as mp:
        mp.setattr(mod.cli_metric_execution, "_execute", logged)
        doc = json.loads(json.dumps(run(mod.Ledger()), allow_nan=False))
    assert len(doc["records"]) == len(seen) == len(set(seen)) == 37
    assert run(mod.Ledger(doc)) == doc
    with pytest.raises(ValueError):
        mod.Ledger(doc).evaluate("replica", answers)
    with pytest.raises(ValueError):
        mod.Ledger(doc).evaluate("original", wrong)
    partial = mod.Ledger(doc)
    partial.evaluate("original", answers)
    with pytest.raises(ValueError):
        partial.finish()


def test_validate_before_dispatch():
    ledger, answers = mod.Ledger(), _answers()
    for invalid in [
        None,
        {},
        {**answers, "extra": "run"},
        {**answers, "wf-01": []},
        {**answers, "wf-01": "runs --json"},
    ]:
        with pytest.raises(ValueError):
            ledger.evaluate("original", invalid)
    with pytest.raises(ValueError):
        ledger.evaluate("other", answers)
    with pytest.raises(ValueError):
        ledger.finish()


@pytest.mark.parametrize(
    "issue",
    ["state", "infrastructure", "evidence", "early", "setup", "status", "command"],
)
def test_bad_execution_invalidates_whole_evaluation(monkeypatch, issue):
    def broken(job):
        row = _fake(job)
        if row["id"] == "work-01":
            first, second = row["steps"]
            if issue == "state":
                row["passed"] = True
            if issue == "infrastructure":
                second["reason"] = "CLI execution or artifact validation failed"
            if issue == "evidence":
                first["evidence"] = None
            if issue == "early":
                first.update(
                    passed=False, evidence=None, reason="output or state mismatch"
                )
            if issue == "command":
                first["command"] = "open"
        if row["id"] == "wf-04":
            if issue == "setup":
                row["stage"] = "setup"
            if issue == "status":
                row["exitCode"] = 0
        return row

    monkeypatch.setattr(mod.cli_metric_execution, "_execute", broken)
    ledger = mod.Ledger()
    with pytest.raises(ValueError):
        ledger.evaluate("original", {**_answers(), "work-01-1": "open"})
    assert ledger.cache == {}


@pytest.mark.parametrize(
    "issue", ["checksum", "missing", "extra", "swap", "truncated", "extra-call"]
)
def test_replay_never_falls_back_to_execution(monkeypatch, issue):
    with monkeypatch.context() as mp:
        mp.setattr(mod.cli_metric_execution, "_execute", _fake)
        ledger = mod.Ledger()
        ledger.evaluate("original", _answers())
        doc = ledger.finish()
    rows = doc["records"]
    if issue == "checksum":
        rows[0]["steps"][0]["evidence"]["check"] = False
    elif issue == "missing":
        rows.pop()
    elif issue == "extra":
        rows.append(rows[0])
    elif issue == "swap":
        rows.reverse()
    elif issue == "truncated":
        rows[0].pop("steps")
    else:
        doc["calls"] *= 2
    if issue != "checksum":
        doc["sha256"] = mod._digest([mod.panels(), rows, doc["calls"]])
    with pytest.raises(ValueError):
        replay = mod.Ledger(doc)
        replay.evaluate("original", _answers())
        replay.finish()
