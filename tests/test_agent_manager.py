"""One shared manager, four disjoint specialist scopes and no implicit knowledge sharing."""

import json
from unittest.mock import Mock

import pytest

from bluefold import (
    agent_accounts,
    agent_reviews,
    agents,
    api,
    projects,
    server,
    traces,
)
from bluefold.agent_store import Store
from bluefold.engine import Problem
from bluefold.engine.files import home
from bluefold.engine.project import Project

from .conftest import write
from .test_agent_runs import consent, key, local, proposal  # noqa: F401
from .test_agent_sessions import approve, interrupt
from .test_research_answers import offline, selection  # noqa: F401
from .test_research_runs import finish, read, start

REVIEW = dict(action="review", purpose="", nextStep="Check another sample.")


def test_catalog_is_local_and_describes_four_read_only_specialists(monkeypatch):
    assert {"agent_capabilities", "agent_memory"} <= server.CALLS
    monkeypatch.setattr(agents, "wanted", Mock(side_effect=AssertionError("Unrequested discovery")))
    skills = api.agent_capabilities()
    assert {s["name"]: s["tools"] for s in skills} == {
        "inference": ["quality", "performance", "ranking"], "research": ["read_passage"],
        "training": ["training_signals", "practice_scores"], "evaluation": ["case_outcomes", "tool_reliability"],
    }
    assert all(s["readOnly"] and s["limits"] == dict(requests=6, tools=5, seconds=300) for s in skills)
    skills[0]["tools"].append("write")
    assert "write" not in json.dumps(api.agent_capabilities())


@pytest.mark.parametrize("run", ["training:../run-0001", "training:run-0001", "training:", "evaluation:", "evaluation:x",
                                 "training", "research", "transfer", False, {}])
def test_unsupported_or_unscoped_requests_do_not_launch(local, run):  # noqa: F811
    with pytest.raises(Problem):
        consent(run=run)
    assert not local.provider.called and not local.begin.called


def test_investigation_pins_the_chat_account_across_resume(local, monkeypatch):  # noqa: F811
    account = agent_accounts.add("codex", "Lab")["accounts"][-1]["id"]
    request = consent(account=account)
    scope = key(request)
    api.start_agent_run(**request)
    interrupt(local, monkeypatch, scope, proposal("quality"))
    assert api.preview_agent_resume(**scope)["recipient"]["profile"] == "Lab"
    api.resume_agent_run(**approve(scope))

    def finish_as_selected(*args, **kwargs):
        assert agents.active_profile("codex").id == account
        return dict(answer=proposal("keep_baseline"))

    local.provider.side_effect = finish_as_selected
    local.perform()
    assert api.agent_run_status(**scope)["state"] == "done"
    assert agents.active_profile("codex").id == "default"
    agent_accounts.forget("codex", account)
    with pytest.raises(Problem):
        consent(account=account)
    assert local.provider.call_count == 3


def test_training_checks_never_see_test_rows_or_raw_logs(local, place, new):  # noqa: F811
    new("--system", "PRIVATE")
    projects.remember(place)
    p = Project(place)
    with p.lock():
        p.add("answered", "run-0001", part="practice", rows=30, matches=18, note="PRIVATE")
        p.add("answered", "run-0001", part="test", rows=934, matches=913)
    write(p.folder("run-0001") / "metrics.jsonl",
          [dict(step=n, loss=1 / n, evalLoss=v, PRIVATE=841) for n, v in [(1, 2), (3, 1), (5, 1.2), (10, 1.4)]])
    inputs = {f: f.stat().st_mtime_ns for f in p.root.rglob("*") if f.is_file() and not f.is_relative_to(home())}
    args = dict(run="training:run-0001", project=str(place))
    request = consent(**args)
    api.start_agent_run(**request)
    local.perform("training_signals", REVIEW, "practice_scores", REVIEW)
    row = api.agent_run_status(**key(request))
    assert row["specialist"] == "training" and row["state"] == "done" and row["requests"] == 4
    assert row["corrections"][0]["request"] == 2 and "18 of 30" in row["result"]["summary"]
    inputs_after = {f: f.stat().st_mtime_ns for f in p.root.rglob("*") if f.is_file() and not f.is_relative_to(home())}
    assert inputs_after == inputs
    turns = [json.loads(c.args[1]) for c in local.provider.call_args_list]
    assert not turns[0]["evidence"] and "practice_scores" in turns[2]["feedback"]
    assert set(turns[1]["evidence"]) == {"training_signals"}
    assert turns[-1]["evidence"]["practice_scores"]["data"]["practice"] == {"practice": {"rows": 30, "matches": 18}}
    for term in (str(place), "run-0001", "PRIVATE", "934", "913", "841"):
        assert term not in json.dumps(turns)


def test_evaluation_limits_reads_to_grade_and_tool_totals(local, place):  # noqa: F811
    projects.remember(place)
    api.example_traces(place)
    args = dict(project=str(place), run="evaluation:1.7")
    snapshot = api.preview_agent_run("Where are the errors?", agent="codex", **args)["snapshot"]
    assert snapshot == dict(simulated=True, cases=8, passed=6, failed=2, unknown=0, calls=11, errors=5, affected=3)
    request = consent(**args)
    api.start_agent_run(**request)
    local.perform("tool_reliability", "case_outcomes", REVIEW)
    row = api.agent_run_status(**key(request))
    assert row["specialist"] == "evaluation" and row["result"]["verdict"] == "review" and row["simulated"]
    assert "6 of 8" in row["result"]["summary"] and "5 errors" in row["result"]["summary"]
    encoded = json.dumps([c.args[1] for c in local.provider.call_args_list])
    assert not any(text in encoded for text in ("RF-", "refund", "settled", "PRIVATE", "1.7", str(place)))
    assert api.agent_memory(**args)[0]["summary"] == row["result"]["summary"]
    assert not api.agent_memory(run="evaluation:1.8", project=str(place))
    assert not api.agent_memory(run="example", project=str(place))


def test_evaluation_respects_external_checks_even_for_matching_answers(local, place):  # noqa: F811
    projects.remember(place)
    cases = [dict(id=f"T{i}", prompt=f"Case {i}", expected="ok", response="ok", verdict=verdict)
             for i, verdict in enumerate(("fail", "unknown", "pass"))]
    saved = api.import_agent_run(place, "base", cases)
    assert saved["counts"] == {"pass": 1, "fail": 1, "unknown": 1}
    request = consent(run="evaluation:base", project=str(place))
    api.start_agent_run(**request)
    local.perform("case_outcomes", "tool_reliability", REVIEW)
    summary = api.agent_run_status(**key(request))["result"]["summary"]
    assert "1 of 3 cases passed, 1 failed, 1 ungraded." in summary
    assert "No tool calls were recorded." in summary


def test_evaluation_drift_blocks_followup_and_writes(local, place):  # noqa: F811
    projects.remember(place)
    api.example_traces(place)
    request = consent(run="evaluation:1.8", project=str(place))
    api.start_agent_run(**request)

    def change(*args, **kwargs):
        with traces.store(place, writing=True) as db:
            db.execute("DELETE FROM traces WHERE json_extract(summary,'$.version')='1.8'")
        return dict(answer=dict(action="case_outcomes", purpose="Check grades.", nextStep=""))

    local.provider.side_effect = change
    with pytest.raises(Problem):
        local.perform()
    row = api.agent_run_status(**key(request))
    assert row["state"] == "failed" and not row["steps"] and "changed" in row["reason"]
    assert local.provider.call_count == 1


@pytest.mark.parametrize("name", ["quality", "read_passage", "tool_reliability", "start_training", "read_file"])
def test_cross_skill_actions_are_denied(local, name):  # noqa: F811
    request = consent(run="training:example")
    api.start_agent_run(**request)
    with pytest.raises(Problem):
        local.perform(name)
    row = api.agent_run_status(**key(request))
    assert row["state"] == "failed" and not row["toolCalls"] and not row["steps"]


@pytest.mark.parametrize(("run", "first", "last"), [
    ("training:example", "training_signals", "practice_scores"),
    ("evaluation:1.7", "case_outcomes", "tool_reliability"),
])
def test_recovery_preserves_specialist_and_remaining_read_permissions(local, monkeypatch, place, run, first, last):  # noqa: F811
    projects.remember(place)
    api.example_traces(place)
    request = consent(run=run, project=str(place))
    api.start_agent_run(**request)
    scope = key(request)
    interrupt(local, monkeypatch, scope, dict(action=first, purpose="Check", nextStep=""))
    api.resume_agent_run(**approve(scope))
    local.perform(last, REVIEW)
    row = api.agent_run_status(**scope)
    assert row["attempt"] == 2 and row["requests"] == 4
    assert row["result"]["evidence"] == ["E1", "E2"]
    resumed = json.loads(local.provider.call_args_list[2].args[1])
    assert list(resumed["tools"]) == [last] and list(resumed["evidence"]) == [first]
    assert resumed["remaining"]["requests"] == 4


def test_research_memory_does_not_cross_sessions_or_survive_removal(local, selection):  # noqa: F811
    first = start(dict(selection, topic="Private first question"))
    local.perform(read("P1"), read("P2"), finish(*first["snapshot"]["passages"]))
    memory, = api.agent_memory("research")
    assert memory["id"] == first["id"] and memory["verdict"] == "supported"
    assert [e["id"] for e in memory["evidence"]] == ["E1", "E2"]
    assert first["snapshot"]["passages"][0]["text"] not in json.dumps(memory)
    assert not api.agent_memory("example")
    second = start(selection)
    local.perform(read("P2"), read("P1"), finish(*second["snapshot"]["passages"]))
    assert all("Private first question" not in c.args[1] for c in local.provider.call_args_list[3:])
    api.delete_agent_run(first["id"], "research")
    assert [x["id"] for x in api.agent_memory("research")] == [second["id"]]
    with Store(None, "research").transaction() as db:
        assert not db.execute("SELECT id FROM continuations").fetchall()


def test_invalid_skill_cannot_advertise_extra_permissions(local, monkeypatch):  # noqa: F811
    monkeypatch.setitem(agent_reviews.TRAINING, "unauthorized", "Run training")
    with pytest.raises(Problem):
        consent(run="training:example")
    assert not local.begin.called and not local.provider.called


def test_legacy_records_remain_readable_and_deletable_without_a_new_grant(local):  # noqa: F811
    store = Store(None, "example")
    row = dict(id="a" * 32, state="interrupted", startedAt="2025-01-01T00:00:00Z", agent="codex",
               question="Legacy", limits=dict(requests=6, tools=5, seconds=300), toolCalls=0, requests=0,
               steps=[], corrections=[], result=None, reason="Interrupted")
    with store.transaction(create=True, writing=True) as db:
        db.execute("DROP TABLE continuations")
        db.execute("INSERT INTO runs VALUES(?,?,?,?,?)", (row["id"], "example", "legacy", row["state"], json.dumps(row)))
    assert not api.latest_agent_run("example")["canResume"]
    assert api.agent_session_events(row["id"], "example")["cursor"] == 0
    with pytest.raises(Problem):
        api.preview_agent_resume(row["id"], "example")
    assert api.delete_agent_run(row["id"], "example") == {"deleted": True}
    request = consent()
    api.start_agent_run(**request)
    local.perform("quality", "keep_baseline")
    assert api.latest_agent_run("example")["state"] == "done"


def test_inference_review_cannot_start_training_even_for_the_same_example(local):  # noqa: F811
    request = consent()
    with pytest.raises(Problem, match="changed"):
        api.start_agent_run(**dict(request, run="training:example"))
    assert not local.provider.called and not local.begin.called
