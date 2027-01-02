"""Resume only approved investigations and follow their ordered, scoped activity log."""

import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import pytest

from bluefold import agent_loop, agent_runs, agent_tools, api, server
from bluefold.agent_store import Store
from bluefold.engine import Problem, tasks
from bluefold.engine.files import home
from bluefold.engine.tasks import begin as launch_worker
from bluefold.engine.tasks import raw as task_status

from .test_agent_runs import consent, key, local, proposal  # noqa: F401
from .test_home_inference import saved
from .test_research_answers import offline, selection  # noqa: F401
from .test_research_runs import finish, read, start
from .test_studies import FIRST, SECOND, TOPIC


def interrupt(worker, patch, scope, *answers):
    """Lose the process after the host reserves the next request."""
    worker.provider.side_effect = [*(dict(answer=a) for a in answers), SystemExit()]
    with pytest.raises(SystemExit):
        worker.perform()
    with patch.context() as lost:
        lost.setattr(tasks, "raw", lambda id: dict(state="failed"))
        row = api.agent_run_status(**scope)
    assert row["state"] == "interrupted" and row["events"][-1]["kind"] == "interrupted"
    return row


def approve(scope):
    preview = api.preview_agent_resume(**scope)
    return dict(scope, stamp=preview["stamp"], approved=True)


def test_resumed_benchmark_keeps_evidence_and_continues_the_event_cursor(local, monkeypatch):  # noqa: F811
    assert {"list_agent_sessions", "agent_session_events", "preview_agent_resume", "resume_agent_run"} <= server.CALLS
    request = consent()
    scope = key(request)
    initial = api.start_agent_run(**request)
    assert initial["attempt"] == 1 and not initial["canResume"]
    assert api.agent_session_events(**scope) == dict(id=initial["id"], state="running", events=[], cursor=0)
    paused = interrupt(local, monkeypatch, scope, proposal("quality"))
    assert paused["canResume"] and paused["requests"] == 2 and paused["toolCalls"] == 1
    page = api.agent_session_events(**scope)
    assert page["state"] == "interrupted" and page["events"] == paused["events"]
    assert page["cursor"] == page["events"][-1]["seq"]
    preview = api.preview_agent_resume(**scope)
    assert preview["id"] == request["id"] and preview["stamp"] != request["stamp"]
    assert preview["question"] == request["question"] and preview["snapshot"] == agent_tools.snapshot("example")
    assert preview["uncertain"] and preview["attempt"] == 1
    assert preview["limits"] == initial["limits"] and preview["remaining"]["requests"] == 4
    assert preview["remaining"]["tools"] == 4
    assert 0 < preview["remaining"]["seconds"] <= initial["limits"]["seconds"]
    assert {"name", "kind", "origin", "model", "profile"} <= preview["recipient"].keys()
    assert local.begin.call_count == 1 and local.provider.call_count == 2

    resumed = api.resume_agent_run(**scope, stamp=preview["stamp"], approved=True)
    assert resumed["id"] == paused["id"] and resumed["attempt"] == 2 and resumed["state"] == "running"
    assert resumed["startedAt"] == initial["startedAt"] and resumed["steps"] == paused["steps"]
    local.perform("keep_baseline")
    done = api.agent_run_status(**scope)
    assert done["state"] == "done" and not done["canResume"] and done["result"]["verdict"] == "keep_baseline"
    assert done["requests"] == local.provider.call_count == 3 and done["toolCalls"] == 1
    turns = [json.loads(call.args[1]) for call in local.provider.call_args_list]
    assert turns[2]["evidence"] == turns[1]["evidence"] and "quality" in turns[2]["evidence"]
    assert turns[2]["remaining"]["requests"] == 4 and "quality" not in turns[2]["tools"]
    assert "quality" not in local.provider.call_args.args[2]["properties"]["action"]["enum"]
    tail = api.agent_session_events(**scope, after=page["cursor"])
    assert tail["state"] == "done" and [e["kind"] for e in tail["events"]] == ["resumed", "turn_started", "done"]
    assert page["events"] + tail["events"] == done["events"]
    assert [e["seq"] for e in done["events"]] == list(range(1, tail["cursor"] + 1))
    assert [e["request"] for e in done["events"] if e["kind"] == "turn_started"] == [1, 2, 3]
    end = api.agent_session_events(**scope, after=tail["cursor"])
    assert not end["events"] and end["cursor"] == tail["cursor"]
    with pytest.raises(Problem):
        api.preview_agent_resume(**scope)


@pytest.mark.parametrize(("first", "remaining"), [
    ("quality", ("keep_baseline",)),
    ("consider_candidate", ("quality", "keep_baseline")),
])
def test_known_checkpoint_restores_evidence_or_pending_feedback(local, monkeypatch, first, remaining):  # noqa: F811
    request = consent()
    scope = key(request)
    api.start_agent_run(**request)
    save = Store.save

    def stop_after_write(store, row):
        save(store, row)
        if row["steps"] or row["corrections"]:
            raise SystemExit

    with monkeypatch.context() as lost:
        lost.setattr(Store, "save", stop_after_write)
        with pytest.raises(SystemExit):
            local.perform(first)
        lost.setattr(tasks, "raw", lambda id: dict(state="failed"))
        summary, = api.list_agent_sessions("example")
    assert summary["state"] == "interrupted"
    packet = api.preview_agent_resume(**scope)
    assert not packet["uncertain"] and packet["remaining"]["requests"] == 5
    api.resume_agent_run(**scope, stamp=packet["stamp"], approved=True)
    local.perform(*remaining)
    row = api.agent_run_status(**scope)
    assert row["state"] == "done" and row["requests"] == local.provider.call_count == 1 + len(remaining)
    assert row["toolCalls"] == 1
    turns = [json.loads(call.args[1]) for call in local.provider.call_args_list]
    if first == "consider_candidate":
        assert turns[1]["feedback"] == row["corrections"][0]["reason"] and "feedback" not in turns[2]
    else:
        assert "quality" in turns[1]["evidence"]


def test_research_resume_restores_only_opened_passages_and_rechecks_quotes(local, selection, monkeypatch):  # noqa: F811
    preview = start(selection)
    scope = dict(id=preview["id"], run="research")
    first, second = preview["snapshot"]["passages"]
    paused = interrupt(local, monkeypatch, scope, read("P2"))
    assert not any(ref in json.dumps(paused) for ref in selection["refs"])
    review = api.preview_agent_resume(**scope)
    assert review["snapshot"] == preview["snapshot"] and review["recipient"] == preview["recipient"]
    assert review["uncertain"] and review["question"] == TOPIC
    api.resume_agent_run(**scope, stamp=review["stamp"], approved=True)
    bad = finish(first, second)
    bad["findings"][0]["evidence"][0]["quote"] = "Unsupported conclusion."
    local.perform(read("P1"), bad, finish(first, second))
    row = api.agent_run_status(**scope)
    assert row["state"] == "done" and row["result"]["verdict"] == "supported"
    assert row["requests"] == local.provider.call_count == 5 and row["toolCalls"] == 2
    assert [s["request"] for s in row["steps"]] == [1, 3] and row["corrections"][0]["request"] == 4
    assert row["result"]["findings"] == finish(first, second)["findings"]
    call = local.provider.call_args_list[2]
    prompt = json.loads(call.args[1])
    assert prompt["evidence"] == {"P2": paused["steps"][0]["data"]} and first["text"] not in call.args[1]
    assert "P2" not in call.args[2]["properties"]["passage"]["enum"] and prompt["remaining"]["requests"] == 4
    assert not any(value in call.args[1] for value in (FIRST, SECOND, *selection["refs"], review["stamp"]))
    logs = api.agent_session_events(**scope)
    assert all(e.keys() <= {"seq", "kind", "request", "tool"} for e in logs["events"])
    assert not any(text in json.dumps(logs) for text in (TOPIC, first["text"], second["text"], review["stamp"]))
    summaries = api.list_agent_sessions("research")
    assert [s["id"] for s in summaries] == [preview["id"]]
    assert not any(text in json.dumps(summaries) for text in (first["text"], second["text"], *selection["refs"]))


def test_changed_checkpoint_blocks_replay_and_stays_deletable(local, selection, monkeypatch):  # noqa: F811
    scope = dict(id=start(selection)["id"], run="research")
    interrupt(local, monkeypatch, scope, read("P1"))
    ticket = approve(scope)
    store = Store(None, "research")
    row = store.load(scope["id"])
    row["steps"][0]["data"]["text"] = "An unrelated passage never reviewed by the reader."
    with store.transaction(writing=True) as db:
        db.execute("UPDATE runs SET body=? WHERE id=?", (json.dumps(row), scope["id"]))
    with pytest.raises(Problem):
        api.resume_agent_run(**ticket)
    with pytest.raises(Problem):
        api.preview_agent_resume(**scope)
    api.delete_agent_run(**scope)
    assert not api.list_agent_sessions("research") and local.begin.call_count == 1 and local.provider.call_count == 2


def test_resume_does_not_restore_spent_read_permission(local, selection, monkeypatch):  # noqa: F811
    scope = dict(id=start(selection)["id"], run="research")
    interrupt(local, monkeypatch, scope, read("P1"))
    api.resume_agent_run(**approve(scope))
    with pytest.raises(Problem):
        local.perform(read("P1"))
    row = api.agent_run_status(**scope)
    assert row["state"] == "failed" and not row["canResume"] and row["result"] is None
    assert len(row["steps"]) == row["toolCalls"] == 1 and row["requests"] == 3
    with pytest.raises(Problem):
        api.preview_agent_resume(**scope)


def test_fresh_approval_binds_attempt_and_concurrent_clicks_start_once(local, monkeypatch):  # noqa: F811
    request = consent()
    scope = key(request)
    api.start_agent_run(**request)
    original = local.begin.call_args.kwargs
    interrupt(local, monkeypatch, scope)
    ticket = approve(scope)
    for patch in (dict(approved=False), dict(approved=1), dict(stamp=request["stamp"]), dict(stamp="unknown")):
        with pytest.raises(Problem):
            api.resume_agent_run(**(ticket | patch))
    assert local.begin.call_count == local.provider.call_count == 1

    def click(_):
        try:
            return api.resume_agent_run(**ticket)
        except Problem:
            return None

    with ThreadPoolExecutor(max_workers=3) as pool:
        results = list(pool.map(click, range(3)))
    assert any(results) and all(r["attempt"] == 2 and r["id"] == request["id"] for r in results if r)
    assert local.begin.call_count == 2 and local.provider.call_count == 1
    assert local.begin.call_args.kwargs["id"] != original["id"]
    with pytest.raises(tasks.Cancelled):
        agent_runs.work(SimpleNamespace(id=original["id"]), **original["args"])
    assert api.agent_run_status(**scope)["state"] == "running"
    paused = interrupt(local, monkeypatch, scope)
    assert paused["attempt"] == 2 and paused["requests"] == 2
    click(None)
    assert api.agent_run_status(**scope)["state"] == "interrupted" and local.begin.call_count == 2
    current = approve(scope)
    assert current["stamp"] != ticket["stamp"]
    assert api.resume_agent_run(**current)["attempt"] == 3
    stopped = api.stop_agent_run(**scope)
    assert stopped["state"] == "cancelled" and not stopped["canResume"]
    with pytest.raises(tasks.Cancelled):
        local.perform("quality")
    with pytest.raises(Problem):
        api.preview_agent_resume(**scope)
    assert local.begin.call_count == 3 and local.provider.call_count == 2


def test_late_reply_from_the_lost_worker_cannot_settle_the_new_attempt(local, monkeypatch):  # noqa: F811
    request = consent()
    scope = key(request)
    api.start_agent_run(**request)

    def late(*args, **kwargs):
        with monkeypatch.context() as lost:
            lost.setattr(tasks, "raw", lambda id: dict(state="failed"))
            assert api.agent_run_status(**scope)["state"] == "interrupted"
        assert api.resume_agent_run(**approve(scope))["attempt"] == 2
        return dict(answer=proposal("quality"))

    local.provider.side_effect = late
    with pytest.raises(tasks.Cancelled):
        local.perform()
    row = api.agent_run_status(**scope)
    assert row["state"] == "running" and row["attempt"] == 2 and row["requests"] == 1
    assert not row["steps"] and row["events"][-1]["kind"] == "resumed"
    local.perform("quality", "keep_baseline")
    done = api.agent_run_status(**scope)
    assert done["state"] == "done" and done["requests"] == 3 and done["toolCalls"] == 1


@pytest.mark.parametrize("stage", ["review", "worker"])
@pytest.mark.parametrize("change", ["passage", "account", "endpoint"])
def test_resume_rechecks_sources_and_recipients(local, selection, monkeypatch, change, stage):  # noqa: F811
    if change == "endpoint":
        config = home() / "agents.json"
        settings = dict(name="Reader", address="https://x:PRIVATE@example.org:9443/v1?token=PRIVATE", model="chosen")
        config.write_text(json.dumps(dict(reader=settings)))
        selection["agent"] = "reader"
    scope = dict(id=start(selection)["id"], run="research")
    interrupt(local, monkeypatch, scope, read("P1"))
    packet = api.preview_agent_resume(**scope)
    ticket = dict(scope, stamp=packet["stamp"], approved=True)
    if stage == "worker":
        api.resume_agent_run(**ticket)
    if change == "passage":
        row = next(p for p in api.paper_library() if p["id"] == SECOND)
        api.remove_paper(SECOND, row["revision"])
    elif change == "account":
        accounts = api.add_agent_account("codex", "Other")
        api.switch_agent_account("codex", accounts["accounts"][-1]["id"])
    else:
        assert packet["recipient"]["origin"] == "https://example.org:9443" and "PRIVATE" not in json.dumps(packet)
        settings["address"] = "https://example.org:9443/other"
        config.write_text(json.dumps(dict(reader=settings)))
    if stage == "worker":
        with pytest.raises(Problem):
            local.perform(read("P2"))
        assert api.agent_run_status(**scope)["state"] == "failed"
    else:
        with pytest.raises(Problem):
            api.resume_agent_run(**ticket)
        assert local.begin.call_count == 1
    assert local.provider.call_count == 2


def test_scope_cursor_history_and_deleted_session(local, place, monkeypatch):  # noqa: F811
    run = saved(place, monkeypatch, True)
    request = consent(run=run, project=place)
    scope = key(request)
    api.start_agent_run(**request)
    paused = interrupt(local, monkeypatch, scope, proposal("quality"))
    ticket = approve(scope)
    summary, = api.list_agent_sessions(run, place)
    assert all(summary[k] == paused[k] for k in ("id", "question", "agent", "state", "startedAt"))
    assert "PRIVATE" not in json.dumps(summary) and "steps" not in summary and "events" not in summary
    assert not api.list_agent_sessions("example", place) and not api.list_agent_sessions("research")
    for wrong in (dict(project=None), dict(run="example"), dict(run="research", project=None),
                  dict(run="benchmark-" + "a" * 32)):
        for method in (api.agent_session_events, api.preview_agent_resume):
            with pytest.raises(Problem):
                method(**(scope | wrong))
        with pytest.raises(Problem):
            api.resume_agent_run(**(ticket | wrong))
    for bad in (-1, True, "1", 1.5, len(paused["events"]) + 1):
        with pytest.raises(Problem):
            api.agent_session_events(**scope, after=bad)
    next_request = consent(run=run, project=place, question="Another investigation")
    api.start_agent_run(**next_request)
    with pytest.raises(Problem):
        api.resume_agent_run(**ticket)
    assert [s["id"] for s in api.list_agent_sessions(run, place)] == [next_request["id"], request["id"]]
    api.stop_agent_run(**key(next_request))
    api.delete_agent_run(**scope)
    assert [s["id"] for s in api.list_agent_sessions(run, place)] == [next_request["id"]]
    for method in (api.agent_session_events, api.preview_agent_resume):
        with pytest.raises(Problem):
            method(**scope)
    with pytest.raises(Problem):
        api.resume_agent_run(**ticket)
    assert local.begin.call_count == 2


@pytest.mark.parametrize("limit", [2, 3])
def test_unanswered_request_consumes_budget_and_last_turn_is_only_for_a_decision(local, monkeypatch, limit):  # noqa: F811
    monkeypatch.setattr(agent_loop, "LIMITS", dict(requests=limit, tools=2, seconds=300))
    request = consent()
    api.start_agent_run(**request)
    paused = interrupt(local, monkeypatch, key(request), proposal("quality"))
    assert local.begin.call_count == 1 and local.provider.call_count == 2
    assert paused["requests"] == 2 and paused["canResume"] is (limit == 3)
    if limit == 2:
        with pytest.raises(Problem):
            api.preview_agent_resume(**key(request))
    else:
        api.resume_agent_run(**approve(key(request)))
        local.perform("keep_baseline")
        prompt = json.loads(local.provider.call_args.args[1])
        assert prompt["remaining"] == dict(requests=1, tools=0) and not prompt["tools"]
        assert api.agent_run_status(**key(request))["state"] == "done" and local.provider.call_count == 3


def test_time_spent_interrupted_counts_against_the_original_deadline(local, monkeypatch):  # noqa: F811
    now = time.time()
    monkeypatch.setattr(agent_runs, "time", SimpleNamespace(time=lambda: now, monotonic=time.monotonic))
    request = consent()
    scope = key(request)
    api.start_agent_run(**request)
    interrupt(local, monkeypatch, scope)
    now += 180
    review = api.preview_agent_resume(**scope)
    assert review["remaining"]["seconds"] == 120
    now += 10
    api.resume_agent_run(**scope, stamp=review["stamp"], approved=True)
    interrupt(local, monkeypatch, scope)
    assert local.provider.call_args.kwargs["seconds"] == 110
    ticket = approve(scope)
    now += 111
    assert not api.agent_run_status(**scope)["canResume"]
    with pytest.raises(Problem):
        api.resume_agent_run(**ticket)
    assert local.begin.call_count == local.provider.call_count == 2


@pytest.mark.skipif(sys.platform == "win32", reason="The offline provider is an executable fixture.")
def test_detached_worker_picks_up_saved_evidence_without_repeating_old_requests(local, planner, monkeypatch):  # noqa: F811
    request = consent(agent="planner")
    scope = key(request)
    api.start_agent_run(**request)
    interrupt(local, monkeypatch, scope, proposal("quality"))
    planner.plan(proposal("keep_baseline"))
    monkeypatch.setattr(tasks, "begin", launch_worker)
    monkeypatch.setattr(tasks, "raw", task_status)
    row = api.resume_agent_run(**approve(scope))
    end = time.monotonic() + 20
    while row["state"] == "running" and time.monotonic() < end:
        time.sleep(.05)
        row = api.agent_run_status(**scope)
    assert row["state"] == "done" and row["attempt"] == 2 and row["requests"] == 3, row
    prompt, = planner.prompts()
    assert "lost baseline passes" in prompt and row["toolCalls"] == 1
    job = Store(None, "example").job(request["id"], attempt=2)
    task = api.task(job, wait=5)
    assert task["state"] == "done" and request["question"] not in json.dumps(task)
    assert not (home() / "tasks" / job / "request.json").exists()
