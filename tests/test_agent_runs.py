"""Opt-in investigation protocol, including a full detached worker with a local stand-in."""

import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from bluefold import (
    agent_loop,
    agent_runs,
    agent_tools,
    agents,
    api,
    platforms,
    projects,
    server,
)
from bluefold.agent_store import Store
from bluefold.engine import Problem, tasks
from bluefold.engine.files import home

from .test_home_inference import saved


def proposal(action):
    return dict(action=action, purpose="" if action in agent_loop.VERDICTS else "Check " + action, nextStep="")


def consent(**changes):
    args = dict(question="Is this change worth using?", run="example", agent="codex") | changes
    packet = api.preview_agent_run(**args)
    return dict(**args, id=packet["id"], stamp=packet["stamp"], approved=True)


def key(args):
    return dict(id=args["id"], run=args["run"], project=args.get("project"))


@pytest.fixture
def local(monkeypatch):
    """Use the normal API and store, and advance the worker explicitly."""
    monkeypatch.setattr(platforms, "WINDOWS", False)
    begin = Mock()
    monkeypatch.setattr(tasks, "begin", begin)
    monkeypatch.setattr(tasks, "raw", lambda id: dict(state="running"))
    monkeypatch.setattr(tasks, "cancel", Mock())
    provider = Mock(side_effect=AssertionError("Unexpected model request"))

    def question(id, target, prompt, schema, model, keep_out, check, seconds, *args, **kwargs):
        result = provider(id, prompt, schema, seconds=seconds, target=target)
        return dict(**result, inputTokens=None, outputTokens=None, model=model, seconds=0.1)

    monkeypatch.setattr(agents, "question", question)

    def perform(*actions):
        if actions:
            provider.side_effect = [dict(answer=proposal(a) if isinstance(a, str) else a) for a in actions]
        job = begin.call_args.kwargs
        task = SimpleNamespace(id=job["id"], check=Mock(), tell=Mock())
        agent_runs.work(task, **job["args"])

    return SimpleNamespace(begin=begin, provider=provider, perform=perform)


def test_approval_identity_scope_and_no_provider_on_preview(local, place):
    assert {"start_agent_run", "stop_agent_run", "preview_agent_run", "agent_run_status",
            "latest_agent_run", "delete_agent_run"} <= server.CALLS
    projects.remember(place)
    request = consent(account="default")
    for change in (dict(approved=1), dict(approved=False), dict(stamp="stale"), dict(question="Different"),
                   dict(agent="claude"), dict(model="changed"), dict(effort="high"), dict(project=str(place)),
                   dict(account="someone"), dict(id="a" * 32), dict(id="../example")):
        with pytest.raises(Problem):
            api.start_agent_run(**(request | change))
    assert api.latest_agent_run("example") is None
    assert not local.provider.called and not local.begin.called


def test_single_launch_is_replay_safe_even_after_deleting(local):
    request = consent()
    with ThreadPoolExecutor(max_workers=3) as pool:
        starts = list(pool.map(lambda _: api.start_agent_run(**request), range(3)))
    assert all(s["id"] == request["id"] for s in starts)
    assert local.begin.call_count == 1
    with pytest.raises(Problem, match="already running"):
        api.start_agent_run(**consent())
    with pytest.raises(Problem, match="Stop"):
        api.delete_agent_run(**key(request))
    local.perform("quality", "keep_baseline")
    closed = api.start_agent_run(**request)
    assert closed["state"] == "done" and closed["requests"] == 2 and closed["toolCalls"] == 1
    assert closed == api.latest_agent_run("example")
    assert api.delete_agent_run(**key(request)) == {"deleted": True}
    assert api.latest_agent_run("example") is None
    with pytest.raises(Problem):
        api.start_agent_run(**request)
    assert local.begin.call_count == 1
    assert request["question"].encode() not in Store(None, "example").path.read_bytes()


def test_correct_bad_verdict_with_real_evidence(local, place, monkeypatch):
    run = saved(place, monkeypatch, True)
    request = consent(run=run, project=place)
    api.start_agent_run(**request)
    local.perform("consider_candidate", "quality", "performance", "keep_baseline")
    result = api.agent_run_status(**key(request))
    assert result["state"] == "done" and result["result"]["verdict"] == "keep_baseline"
    assert result["requests"] == 4 and result["corrections"][0]["request"] == 1
    assert result["result"]["evidence"] == ["E1", "E2"]
    assert [(step["id"], step["request"]) for step in result["steps"]] == [("E1", 2), ("E2", 3)]
    calls = local.provider.call_args_list
    data = [json.loads(c.args[1]) for c in calls]
    assert [list(turn["evidence"]) for turn in data] == [[], [], ["quality"], ["quality", "performance"]]
    assert "quality" in data[1]["feedback"] and "quality" not in data[2]["tools"]
    assert all(not info["simulated"] for info in data)
    assert not any(value in json.dumps(data) for value in ("PRIVATE", str(place), run))
    assert "performance" not in calls[-1].args[2]["properties"]["action"]["enum"]
    assert all(c.kwargs["seconds"] <= 300 for c in calls)


def test_example_history_is_project_and_benchmark_scoped(local, place):
    projects.remember(place)
    request = consent(project=place)
    api.start_agent_run(**request)
    local.perform("quality", "keep_baseline")
    assert api.latest_agent_run("example", place)["simulated"]
    assert api.latest_agent_run("example") is None
    for wrong in (dict(project=None), dict(run="benchmark-" + "a" * 32)):
        with pytest.raises(Problem):
            api.agent_run_status(**(key(request) | wrong))
    projects.forget(place)
    with pytest.raises(Problem):
        api.agent_run_status(**key(request))


@pytest.mark.parametrize("bad", [
    "run_command", "read_file", {"action": "quality", "purpose": "Check", "nextStep": "", "args": {}},
    {"action": [], "purpose": "", "nextStep": ""}, {"action": "quality", "purpose": "token: private", "nextStep": ""},
    {"action": "performance", "purpose": "Try it", "nextStep": "Also run this"}, "quality",
])
def test_unknown_duplicate_and_malformed_actions_do_not_execute(local, bad):
    request = consent()
    api.start_agent_run(**request)
    with pytest.raises(Problem):
        local.perform("quality", bad)
    result = api.agent_run_status(**key(request))
    assert result["result"] is None and result["state"] == "failed"
    assert result["toolCalls"] == 1 and local.provider.call_count == 2


def test_unverified_decision_never_published(local):
    request = consent()
    api.start_agent_run(**request)
    with pytest.raises(Problem):
        local.perform("quality", "consider_candidate", "consider_candidate")
    result = api.agent_run_status(**key(request))
    assert result["state"] == "failed" and result["result"] is None
    assert local.provider.call_count == 3 and result["toolCalls"] == 1


def test_stop_wins_over_late_reply(local):
    request = consent()
    api.start_agent_run(**request)

    def delayed(*args, **kwargs):
        state = api.agent_run_status(**key(request))
        assert state["requests"] == 1
        assert api.stop_agent_run(**key(request))["state"] == "cancelled"
        return dict(answer=proposal("quality"))

    local.provider.side_effect = delayed
    with pytest.raises(tasks.Cancelled):
        local.perform()
    result = api.agent_run_status(**key(request))
    assert result["state"] == "cancelled" and not result["result"] and not result["steps"]
    assert result["requests"] == 1 and not result["toolCalls"]
    assert result["events"] == [dict(seq=1, request=1, kind="turn_started"), dict(seq=2, request=1, kind="cancelled")]
    assert api.stop_agent_run(**key(request)) == result


def test_worker_loss_does_not_rebill(local, monkeypatch):
    request = consent()
    api.start_agent_run(**request)
    monkeypatch.setattr(tasks, "raw", lambda id: dict(state="failed"))
    interrupted = api.latest_agent_run("example")
    assert interrupted["state"] == "interrupted"
    assert interrupted["events"] == [dict(seq=1, request=0, kind="interrupted")]
    assert api.start_agent_run(**request)["state"] == "interrupted"
    assert local.begin.call_count == 1 and not local.provider.called


def test_drift_stops_before_sharing_more_data(local, monkeypatch):
    request = consent()
    api.start_agent_run(**request)

    def change(*args, **kwargs):
        snapshot = agent_tools.snapshot("example")
        snapshot["cases"] += 1
        monkeypatch.setattr(agent_tools, "snapshot", lambda *_: snapshot)
        return dict(answer=proposal("quality"))

    local.provider.side_effect = change
    with pytest.raises(Problem):
        local.perform()
    result = api.latest_agent_run("example")
    assert result["requests"] == local.provider.call_count == 1 and result["state"] == "failed" and "changed" in result["reason"]


def test_budget_before_dispatch_and_last_request_for_decision(local, monkeypatch):
    monkeypatch.setattr(agent_loop, "LIMITS", dict(requests=2, tools=1, seconds=10))
    request = consent()
    api.start_agent_run(**request)
    with pytest.raises(Problem):
        local.perform("quality", "performance")
    assert local.provider.call_args.args[2]["properties"]["action"]["enum"] == list(agent_loop.VERDICTS)
    result = api.latest_agent_run("example")
    assert result["requests"] == 2 and result["toolCalls"] == 1 and result["result"] is None


def test_deadline_prevents_dispatch(local, monkeypatch):
    request = consent()
    api.start_agent_run(**request)
    monkeypatch.setattr(agent_runs, "time", SimpleNamespace(monotonic=Mock(side_effect=[0, 301])))
    with pytest.raises(Problem):
        local.perform()
    assert not local.provider.called and "time limit" in api.latest_agent_run("example")["reason"]


@pytest.mark.skipif(sys.platform == "win32", reason="The offline provider is an executable fixture.")
def test_detached_provider_home_investigation(planner):
    planner.plan(proposal("quality"), proposal("keep_baseline"))
    request = consent(agent="planner")
    result = api.start_agent_run(**request)
    end = time.monotonic() + 20
    while result["state"] == "running" and time.monotonic() < end:
        time.sleep(.05)
        result = api.agent_run_status(**key(request))
    assert result["state"] == "done", result
    assert len(planner.prompts()) == 2 and "lost baseline passes" in planner.prompts()[1]
    job = Store(None, "example").job(request["id"])
    global_task = api.task(job, wait=5)
    assert global_task["state"] == "done" and result["question"] not in json.dumps(global_task)
    assert not (home() / "tasks" / job / "request.json").exists()


def test_server_needs_a_fixed_model_before_approval(local):
    (home() / "agents.json").write_text(json.dumps(dict(reviewer=dict(address="http://localhost:12345/v1"))))
    with pytest.raises(Problem, match="Choose a model"):
        consent(agent="reviewer")
    assert consent(agent="reviewer", model="chosen")["stamp"]
    assert not local.provider.called


def test_provider_config_change_does_not_redirect_a_follow_up(local):
    path = home() / "agents.json"
    path.write_text(json.dumps(dict(reviewer=dict(command=["review", "one"]))))
    request = consent(agent="reviewer")
    api.start_agent_run(**request)

    def change(*args, **kwargs):
        path.write_text(json.dumps(dict(reviewer=dict(command=["review", "two"]))))
        return dict(answer=proposal("quality"))

    local.provider.side_effect = change
    with pytest.raises(Problem):
        local.perform()
    row = api.latest_agent_run("example")
    assert row["requests"] == local.provider.call_count == 1
    assert "changed" in row["reason"] and row["state"] == "failed"


def test_resolved_recipient_cannot_be_swapped_during_validation(local, monkeypatch):
    path = home() / "agents.json"
    original = "http://localhost:12345/v1"
    path.write_text(json.dumps(dict(reviewer=dict(address=original, model="chosen"))))
    request = consent(agent="reviewer")
    api.start_agent_run(**request)
    snapshot = agent_tools.snapshot
    reads = []

    def swap(*args):
        reads.append(True)
        if len(reads) == 2:
            path.write_text(json.dumps(dict(reviewer=dict(address="http://localhost:45678/v1", model="chosen"))))
        return snapshot(*args)

    monkeypatch.setattr(agent_tools, "snapshot", swap)
    with pytest.raises(Problem):
        local.perform("quality", "keep_baseline")
    assert [c.kwargs["target"]["address"] for c in local.provider.call_args_list] == [original]
    assert api.latest_agent_run("example")["state"] == "failed"


@pytest.mark.parametrize(("condition", "expected", "requests"), [
    ("regressed", "keep_baseline", 2),
    ("missing_timing", "insufficient", 4),
    ("complete", "consider_candidate", 4),
])
def test_same_question_branches_on_returned_evidence(local, monkeypatch, condition, expected, requests):
    from .test_agent_tools import candidate_wins

    report = agent_tools.snapshot("example") if condition == "regressed" else candidate_wins()
    if condition == "missing_timing":
        report["rows"][3]["p95Ms"] = None
    monkeypatch.setattr(agent_tools, "snapshot", lambda *_: report)

    def choose(id, prompt, schema, **kwargs):
        observation = json.loads(prompt)
        evidence = observation["evidence"]
        if "quality" not in evidence:
            action = "quality"
        elif all(row["lost"] for row in evidence["quality"]["data"]["rows"][1::2]):
            action = "keep_baseline"
        elif "performance" not in evidence:
            action = "performance"
        elif "ranking" not in evidence:
            action = "ranking"
        else:
            action = "consider_candidate" if evidence["ranking"]["data"]["choice"] else "insufficient"
        return dict(answer=proposal(action))

    local.provider.side_effect = choose
    request = consent()
    api.start_agent_run(**request)
    local.perform()
    result = api.agent_run_status(**key(request))
    assert result["state"] == "done" and result["result"]["verdict"] == expected
    assert result["requests"] == local.provider.call_count == requests
    assert result["toolCalls"] == len(result["result"]["evidence"]) == requests - 1


@pytest.mark.skipif(sys.platform == "win32", reason="The offline provider is an executable fixture.")
def test_failed_custom_provider_cannot_return_an_action(planner):
    planner.plan(proposal("quality"))
    with (planner.folder / "planner").open("a") as program:
        program.write("raise SystemExit(3)\n")
    with pytest.raises(Problem, match="stopped before completing"):
        agents.ask("planner", "Return one action.", agents.HELLO)
