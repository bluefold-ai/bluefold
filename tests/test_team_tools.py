"""Team tools use a real Git workspace and supervised commands. Only the model is scripted."""

import json
import os
import shutil
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from pathlib import Path

import pytest

from bluefold import team, team_git, team_plan, team_store, team_tools, team_worker
from bluefold.engine import Problem, tasks

from .test_team import AFTER, BEFORE, EDIT, desk  # noqa: F401

pytestmark = pytest.mark.skipif(os.name != "posix" or not shutil.which("git"), reason="needs POSIX Git")


@pytest.fixture
def worker(desk, monkeypatch):  # noqa: F811
    monkeypatch.setattr(team_tools, "_REVIEW_SECONDS", 15)
    desk.request["workers"][0]["tools"] = True
    return desk


def ask(name, argument="", edits=None):
    return dict(message="Check the limit", edits=edits or [], tool=dict(name=name, argument=argument))


def calls(worker):
    return [e for e in worker.status()["events"] if e["type"] == "tool"]


def wait_for(worker, state, output=""):
    stop = time.monotonic() + 12
    while time.monotonic() < stop:
        log = calls(worker)
        if log and log[-1]["state"] == state and output in log[-1].get("output", ""):
            return log[-1]
        time.sleep(.03)
    pytest.fail(f"Did not reach {state}")


@contextmanager
def waiting(worker):
    with ThreadPoolExecutor() as pool:
        future = pool.submit(worker.run)
        try:
            yield wait_for(worker, "pending"), future
        finally:
            if not future.done() and worker.status()["state"] == "running":
                team.team_control(*worker.worker(), "stop")


def test_option_bound_to_plan_and_followup(worker):
    preview = team_plan.team_preview(**worker.request)
    worker.request["workers"][0]["tools"] = "yes"
    with pytest.raises(Problem):
        team_plan.team_preview(**worker.request)
    worker.request["workers"][0]["tools"] = False
    with pytest.raises(Problem, match="changed"):
        team.start_team(**worker.request, approved=True, stamp=preview["stamp"])
    worker.start()
    worker.run()
    key = worker.worker()
    current = team.team_context(*key)
    assert not current["tools"]
    with pytest.raises(Problem, match="changed"):
        team.team_control(*key, "send", "Find limit", stamp=current["stamp"], tools=True, approved=True)
    preview = team.team_context(*key, tools=True)
    team.team_control(*key, "send", "Find limit", stamp=preview["stamp"], tools=True, approved=True)
    worker.reply = lambda data, **kw: ask("finish")
    worker.run()
    assert worker.calls[-1]["prompt"]["toolsRemaining"] == 4


@pytest.mark.parametrize("provider", ["claude", "codex"])
def test_scoped_snapshot_search_read_edit_and_steer(worker, provider):
    worker.request["workers"][0].update(agent=provider)
    worker.start()

    def reply(data, **kw):
        if not data["toolResults"]:
            assert data["availableFiles"] == ["agent.py"] and data["files"] == {}
            kw["emit"](dict(type="status", text="Responding", canSteer=True))
            team.team_control(*worker.worker(), "steer", "Only change the limit", approved=True)
            kw["emit"](dict(type="steer", id=kw["pending"]()["id"], accepted=True))
            return ask("search", "limit")
        assert not kw["pending"]()
        assert data["history"][-1]["text"] == "Only change the limit"
        assert data["toolResults"][0]["hits"] == [dict(path="agent.py", line=1, snippet="limit = 1")]
        assert not worker.status()["stream"]
        if not data["files"]:
            return ask("read_file", "agent.py")
        assert data["files"] == {"agent.py": BEFORE}
        return ask("finish", edits=[EDIT])

    worker.reply = reply
    worker.run()
    search, read = calls(worker)
    assert all(e["state"] == "done" and e["endedAt"] for e in (search, read))
    assert read["result"] == "1 line" and search["result"] == "1 matching line"
    assert team.team_file(*worker.worker(), "agent.py")["text"] == AFTER
    assert "unshared" not in json.dumps(worker.calls)
    assert all(e["type"] != "tool" for e in team.team_context(*worker.worker())["history"])


@pytest.mark.parametrize(("name", "arg", "edit"), [
    ("read_file", "../agent.py", True), ("read_file", "serve.py", True), ("shell", "true", True),
    ("run_command", "true", False), ("compare_versions", "true", True), ("run_command", "pwd\nls", True),
    ("run_command", "echo password=abc", True), ("finish", "secret", True),
])
def test_reject_invalid_or_unavailable_tool(worker, name, arg, edit):
    worker.request["workers"][0]["edit"] = edit
    worker.start()
    worker.reply = lambda data, **kw: ask(name, arg)
    with pytest.raises(Problem):
        worker.run()
    assert not calls(worker) and worker.status()["state"] == "failed"


def test_only_files_read_may_be_edited(worker):
    worker.start()
    worker.reply = lambda data, **kw: ask("finish", edits=[EDIT])
    with pytest.raises(Problem):
        worker.run()
    assert not team.team_diff(*worker.worker())["files"]


def test_no_opt_in_no_tools(worker):
    worker.request["workers"][0].pop("tools")
    worker.start()
    worker.reply = lambda data, **kw: ask("run_command", "true")
    with pytest.raises(Problem):
        worker.run()
    assert len(worker.calls) == 1 and not calls(worker)


def test_budget_limits_turn_and_counts_are_never_invented(worker):
    worker.start()
    worker.reply = lambda data, **kw: ask("search", str(data["toolsRemaining"])) if data["toolsRemaining"] else dict(message="Finished", edits=[])
    worker.run()
    assert len(calls(worker)) == 4 and len(worker.calls) == 5
    usage = dict(scope="turn", inputTokens=2, outputTokens=7)
    assert team_worker._usage([usage], usage) == dict(scope="turn", inputTokens=4, outputTokens=14)
    assert team_worker._usage([{}], usage)["scope"] == "request"


def test_remembered_command_is_exact_and_revocable(worker):
    worker.start()
    key = worker.worker()
    command = "echo trusted"

    def reply(data, **kw):
        if not data["toolResults"]:
            return ask("run_command", command)
        return ask("finish") if data["toolsRemaining"] else dict(message="Skipped", edits=[])

    worker.reply = reply
    with waiting(worker) as (request, future):
        for approved, stamp in ((False, request["stamp"]), (True, "wrong")):
            with pytest.raises(Problem):
                team.team_control(*key, "allow_task_check", approved=approved, stamp=stamp)
        team.team_control(*key, "allow_task_check", approved=True, stamp=request["stamp"])
        future.result(timeout=12)
    assert worker.status()["allowedCheckCount"] == 1 and "allowedChecks" not in worker.status()

    def repeat():
        team.team_control(*key, "send", "Check again", stamp=team.team_context(*key)["stamp"], approved=True)

    repeat()
    worker.run()
    assert calls(worker)[-1]["reused"] and calls(worker)[-1]["output"].strip() == "trusted"
    command = "echo trusted prefix"
    repeat()
    with waiting(worker) as (request, future):
        team.team_control(*key, "decline_tool", stamp=request["stamp"])
        future.result(timeout=12)
    command = "echo trusted"
    team_git.edit(worker.status()["tree"], {"agent.py": AFTER})
    repeat()
    with waiting(worker) as (request, future):
        team.team_control(*key, "decline_tool", stamp=request["stamp"])
        future.result(timeout=12)
    team_git.edit(worker.status()["tree"], {"agent.py": BEFORE})
    team.team_control(*key, "clear_check_permissions")
    assert not worker.status().get("allowedCheckCount")
    repeat()
    with waiting(worker) as (request, future):
        team.team_control(*key, "decline_tool", stamp=request["stamp"])
        future.result(timeout=12)


def test_approved_command_streams_once_in_fresh_tree_and_keeps_output_local(worker):
    worker.start()
    key = worker.worker()
    command = "cat serve.py && echo local > agent.py && sleep 1 && exit 7"
    worker.reply = lambda data, **kw: ask("finish") if data["toolResults"] else ask("run_command", command)
    with waiting(worker) as (request, future):
        assert request["argument"] == command and not worker.status()["canSteer"]
        assert "awaiting review" in team.team_status(*worker.key)["summary"]
        with pytest.raises(Problem, match="approve"):
            team.team_control(*key, "approve_tool", stamp=request["stamp"])
        with pytest.raises(Problem, match="changed"):
            team.team_control(*key, "approve_tool", approved=True, stamp="other")
        team.team_control(*key, "approve_tool", approved=True, stamp=request["stamp"])
        with pytest.raises(Problem, match="changed"):
            team.team_control(*key, "approve_tool", approved=True, stamp=request["stamp"])
        assert wait_for(worker, "running", "unshared")["stage"] == "candidate"
        future.result(timeout=12)
    tool, = calls(worker)
    assert tool["state"] == "failed" and tool["runs"]["candidate"]["code"] == 7 and tool["output"] == "unshared = 1\n"
    assert tool["startedAt"] and tool["endedAt"]
    assert team.team_file(*key, "agent.py")["text"] == BEFORE
    assert not team_store.load(*worker.key)["workers"][0]["scratch"]
    assert "unshared" not in json.dumps(worker.calls) and "unshared" not in json.dumps(team.team_context(*key))
    assert worker.calls[-1]["prompt"]["toolResults"][0]["result"] == "Exit 7"


def test_compare_real_revisions_and_publish_codes(worker):
    worker.start()
    key = worker.worker()
    worker.reply = lambda data, **kw: ask("finish", edits=[EDIT]) if data["files"] else ask("read_file", "agent.py")
    worker.run()
    team.team_control(*key, "send", "Check change", stamp=team.team_context(*key)["stamp"], approved=True)
    worker.reply = lambda data, **kw: ask("finish") if data["toolResults"] else ask("compare_versions", "cat agent.py && grep -q 'limit = 2' agent.py")
    with waiting(worker) as (request, future):
        team.team_control(*key, "approve_tool", approved=True, stamp=request["stamp"])
        future.result(timeout=12)
    tool = calls(worker)[-1]
    assert tool["state"] == "done" and tool["runs"]["baseline"]["code"] == 1 and tool["runs"]["candidate"]["code"] == 0
    assert worker.status()["comparisons"][0]["candidate"]["output"] == AFTER
    assert "output" not in worker.calls[-1]["prompt"]["toolResults"][0]


def test_changed_patch_blocks_approval(worker):
    worker.start()
    worker.reply = lambda data, **kw: ask("run_command", "true") if not data["toolResults"] else dict(message="Skipped", edits=[])
    with waiting(worker) as (request, future):
        team_git.edit(worker.status()["tree"], {"serve.py": "changed = 1\n"})
        with pytest.raises(Problem, match="patch changed"):
            team.team_control(*worker.worker(), "approve_tool", approved=True, stamp=request["stamp"])
        team.team_control(*worker.worker(), "decline_tool", stamp=request["stamp"])
        future.result(timeout=10)
    assert calls(worker)[0]["state"] == "declined"


@pytest.mark.parametrize("action", ["stop", "pause", "decline_tool", "expire", "lost"])
def test_unapproved_command_never_runs(worker, monkeypatch, action):
    worker.start()
    key = worker.worker()
    marker = Path(worker.status()["tree"]).parent / "never"
    command = f"touch '{marker}'"
    worker.reply = lambda data, **kw: ask("run_command", command) if not data["toolResults"] else dict(message="Skipped", edits=[])
    if action == "expire":
        monkeypatch.setattr(team_tools, "_REVIEW_SECONDS", 0)
        worker.run()
        request = calls(worker)[0]
    else:
        with waiting(worker) as (request, future):
            if action == "lost":
                worker.jobs[next(iter(worker.jobs))]["state"] = "done"
                assert worker.status()["state"] == "failed"
            else:
                team.team_control(*key, action, stamp=request["stamp"] if action == "decline_tool" else None)
            if action == "decline_tool":
                future.result(timeout=10)
            else:
                with pytest.raises(tasks.Cancelled):
                    future.result(timeout=10)
    if action in ("decline_tool", "expire"):
        assert len(worker.calls) == 2 and worker.calls[-1]["prompt"]["toolsRemaining"] == 0
    else:
        assert len(worker.calls) == 1
    last = calls(worker)[0]
    assert last["endedAt"] and last["state"] in ("declined", "expired", "failed", "stopped")
    with pytest.raises(Problem, match="changed"):
        team.team_control(*key, "approve_tool", approved=True, stamp=request["stamp"])
    assert not marker.exists()


def test_stop_during_execution_cleans_checkout_without_another_model_request(worker):
    worker.start()
    key = worker.worker()
    worker.reply = lambda data, **kw: ask("run_command", "echo 'check started' && sleep 30")
    with waiting(worker) as (request, future):
        team.team_control(*key, "approve_tool", stamp=request["stamp"], approved=True)
        assert wait_for(worker, "running", "check started")["startedAt"]
        team.team_control(*key, "stop")
        with pytest.raises(tasks.Cancelled):
            future.result(timeout=12)
    tool, = calls(worker)
    assert tool["state"] == "stopped" and tool["endedAt"] and "check started" in tool["output"]
    assert len(worker.calls) == 1 and not team_store.load(*worker.key)["workers"][0]["scratch"]


def test_stale_files_block_source_tool_and_final_edit(worker):
    worker.start()

    def reply(data, **kw):
        team_git.edit(worker.status()["tree"], {"agent.py": AFTER})
        return ask("read_file", "agent.py")

    worker.reply = reply
    with pytest.raises(Problem, match="files changed"):
        worker.run()
    assert not calls(worker) and len(worker.calls) == 1


def test_literal_search_bounds_hits_and_retention():
    hits, summary = team_tools._search({"app.py": ("print('.*')\n" * 15) + "other"}, ".*")
    assert len(hits) == 12 and "15 matching lines" in summary
    row = dict(events=[], reason="Searching")
    for i in range(10):
        team_tools._append(row, dict(type="tool", id=i, state="done", hits=hits))
    entries = [item for item in row["events"] if item["type"] == "tool"]
    assert sum("hits" in item for item in entries) == 8
    assert all(item.get("pruned") for item in entries[:2])


def test_read_only_worker_can_read_two_files_and_finish_on_the_last_request(worker):
    worker.request["workers"][0].update(edit=False, budget=2)
    worker.request["files"] = ["agent.py", "serve.py"]
    worker.start()

    def reply(data, **kw):
        assert not data["allowEdits"]
        for path in ("agent.py", "serve.py"):
            if path not in data["files"]:
                return ask("read_file", path)
        return dict(message="Checked both files.", edits=[])

    worker.reply = reply
    worker.run()
    prompts = [c["prompt"] for c in worker.calls]
    assert [p["toolsRemaining"] for p in prompts] == [2, 1, 0]
    assert [p["files"] for p in prompts] == [{}, {"agent.py": BEFORE}, {"agent.py": BEFORE, "serve.py": "unshared = 1\n"}]
    reads = calls(worker)
    assert [e["argument"] for e in reads] == ["agent.py", "serve.py"]
    # Local event IDs, timestamps and descriptions stay off the wire.
    visible = [{k: e[k] for k in ("name", "argument", "state", "result")} for e in reads]
    assert [p["toolResults"] for p in prompts] == [[], visible[:1], visible]
    assert worker.status()["state"] == "done" and not team.team_diff(*worker.worker())["files"]


def test_read_only_worker_cannot_request_another_file_on_the_final_turn(worker):
    worker.request["workers"][0].update(edit=False, budget=1)
    worker.request["files"] = ["agent.py", "serve.py"]
    worker.start()
    worker.reply = lambda data, **kw: ask("read_file", "serve.py" if data["files"] else "agent.py")
    with pytest.raises(Problem) as error:
        worker.run()
    assert error.value.code == "agent_reply"
    assert [c["prompt"]["toolsRemaining"] for c in worker.calls] == [1, 0]
    assert [e["argument"] for e in calls(worker)] == ["agent.py"]
    assert worker.status()["state"] == "failed"
