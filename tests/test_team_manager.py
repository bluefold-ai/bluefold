"""Coordination across detached workers, approvals and isolated Git worktrees."""

import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Barrier
from types import SimpleNamespace

import pytest

from bluefold import team, team_manager, team_plan, team_store, team_worker
from bluefold.engine import Problem, tasks

from . import test_team

desk = test_team.desk
pytestmark = test_team.pytestmark


def manager(desk):
    return team.team_status(*desk.key)["manager"]


def run_manager(desk):
    job = next(k for k, v in reversed(desk.jobs.items()) if v["args"]["worker"] == "manager")
    entry = desk.jobs[job]
    task = SimpleNamespace(id=job, check=lambda: None)
    try:
        team_worker.work(task, **entry["args"])
    finally:
        entry["state"] = "done"


def test_managed_plan_is_bound_to_approval_and_legacy_teams_stay_parallel(desk):
    for indexes in ([-1], [2], [True], ["1"], [0, 1], [1, 1]):
        with pytest.raises(Problem):
            team_plan.team_preview(**desk.request, manager={"reviewers": indexes})
    with pytest.raises(Problem):
        team_plan.team_preview(**dict(desk.request, workers=desk.request["workers"] * 2), manager={"reviewers": [1, 1]})
    preview = team_plan.team_preview(**desk.request, manager={"reviewers": [1]})
    for action in (team.start_team, team_plan.team_refine):
        for changed in (None, {"reviewers": []}, {"reviewers": [0]}):
            with pytest.raises(Problem):
                action(**desk.request, manager=changed, stamp=preview["stamp"], approved=True)
    assert not desk.jobs and not desk.calls

    session = desk.start(2)
    assert "manager" not in session and len(desk.jobs) == 2
    desk.run(0)
    desk.run(1)
    assert len(desk.jobs) == len(desk.calls) == 2


def test_single_member_reuses_the_answer(desk):
    desk.request["manager"] = {"reviewers": []}
    desk.start()
    desk.run()
    status = manager(desk)
    assert status["phase"] == "complete"
    assert status["events"][-1]["text"] == "Reviewed."
    assert len(desk.calls) == len(desk.jobs) == 1


def test_two_waves_share_only_reports_and_summarize_once(desk):
    maker, reviewer = desk.request["workers"]
    desk.request["workers"] = [maker, reviewer, dict(maker, instruction="Try a different limit."), reviewer]
    desk.request["manager"] = {"reviewers": [1, 3]}
    desk.start(4)
    assert manager(desk)["phase"] == "working"
    assert len(desk.jobs) == 2
    for index in (1, 3):
        row = desk.status(index)
        assert row["state"] == "waiting" and row["deferred"]
        assert team_store.load(*desk.key)["workers"][index]["job"] is None

    with team_store.transaction(*desk.key) as session:
        team_store.event(session["workers"][0], "tool", "Read log", output="Private terminal log", endedAt=1)

    barrier = Barrier(2, timeout=10)

    def respond(prompt, **kw):
        assert "Private terminal log" not in json.dumps(prompt)
        if "reports" in prompt:
            # A second delivery of the same task while the provider is running is a no-op.
            job = next(reversed(desk.jobs))
            assert len(desk.calls) == 5
            team_worker.work(SimpleNamespace(id=job, check=lambda: None), **desk.jobs[job]["args"])
            assert [r["member"] for r in prompt["reports"]] == [1, 2, 3, 4]
            assert [r["review"] for r in prompt["reports"]] == [False, True, False, True]
            assert prompt["request"] == desk.plan["goal"]
            return dict(message="Choose the smaller patch.")
        barrier.wait()
        if prompt["allowEdits"]:
            assert not prompt["handoff"]
            limit = 2 if prompt["assignment"] == maker["instruction"] else 3
            return dict(message=f"Try {limit}", edits=[dict(test_team.EDIT, new=f"limit = {limit}\n")])
        reports = json.loads(prompt["handoff"])
        assert [r["message"] for r in reports] == ["Try 2", "Try 3"]
        assert "+limit = 2" in reports[0]["diff"] and "+limit = 3" in reports[1]["diff"]
        assert prompt["files"] == {"agent.py": test_team.BEFORE}
        return dict(message="Prefer 2.", edits=[])

    desk.reply = respond
    with ThreadPoolExecutor(max_workers=2) as pool:
        list(pool.map(desk.run, [0, 2]))
        assert manager(desk)["phase"] == "reviewing" and len(desk.jobs) == 4
        list(pool.map(desk.run, [1, 3]))
    assert manager(desk)["phase"] == "summarizing" and len(desk.jobs) == 5
    run_manager(desk)
    status = manager(desk)
    assert status["phase"] == "complete"
    assert [e["text"] for e in status["events"] if e["type"] == "agent"] == ["Choose the smaller patch."]
    assert len(desk.calls) == 5
    assert (desk.root / "agent.py").read_text() == test_team.BEFORE


@pytest.mark.parametrize("identical", [True, False])
def test_large_candidates_share_only_the_exact_same_patch(desk, identical):
    maker, reviewer = desk.request["workers"]
    desk.request["workers"] = [maker, reviewer, dict(maker, role="Test engineer")]
    desk.request["manager"] = {"reviewers": [1]}
    desk.start(3)
    # Generate a real unified diff of about 25k characters per isolated worktree.
    table = "limits = (\n" + "".join(f"    {n},\n" for n in range(1000, 3300)) + ")\n"
    objection = "The old limit is missing. Replay that boundary case before shipping."

    def respond(prompt, **kw):
        if "reports" in prompt:
            return dict(message="Hold for the boundary check.")
        if prompt["allowEdits"]:
            second = prompt["role"] == "Test engineer"
            new = table if identical or not second else table.replace("1000,", "9999,")
            return dict(message="Hold" if second else "Ship", edits=[dict(test_team.EDIT, new=new)])
        return dict(message=objection, edits=[])

    desk.reply = respond
    desk.run(2)
    desk.run(0)  # Finish out of order. References use member numbers from the plan.
    left, right = (team.team_diff(*desk.worker(i)) for i in (0, 2))
    assert 24000 < len(left["diff"]) == len(right["diff"]) < 26000
    assert left["stamp"] != right["stamp"]
    if not identical:
        assert manager(desk)["phase"] == "blocked"
        assert len(desk.jobs) == len(desk.calls) == 2
        return

    assert manager(desk)["phase"] == "reviewing"
    desk.run(1)
    review = desk.calls[-1]["prompt"]
    assert not review["allowEdits"] and review["files"] == {"agent.py": test_team.BEFORE}
    handoff = json.loads(review["handoff"])
    assert handoff == [
        dict(member=1, role=maker["role"], review=False, message="Ship", diff=left["diff"]),
        dict(member=3, role="Test engineer", review=False, message="Hold", samePatchAs=1),
    ]
    run_manager(desk)
    reports = desk.calls[-1]["prompt"]["reports"]
    assert reports == [handoff[0], dict(member=2, role=reviewer["role"], review=True, message=objection, diff=""), handoff[1]]
    team.team_manager_control(*desk.key, "ask", manager(desk)["stamp"], text="What blocks shipping?", approved=True)
    run_manager(desk)
    assert desk.calls[-1]["prompt"]["reports"] == reports
    assert len(desk.calls) == 5
    assert team.team_diff(*desk.worker(2))["diff"] == left["diff"]
    with pytest.raises(Problem):
        team.team_patch(*desk.worker(2), "apply", left["stamp"], approved=True)
    assert (desk.root / "agent.py").read_text() == test_team.BEFORE


def test_distinct_or_unidentified_reports_keep_their_own_diff():
    workers = [dict(id=i, role="Engineer") for i in range(4)]
    reports = {
        0: dict(candidate="a", diff="shown", message="One"),
        1: dict(candidate="b", diff="shown", message="Two"),
        2: dict(candidate="a", diff="different", message="Three"),
        3: dict(diff="shown", message="Legacy"),
    }
    session = dict(workers=workers, manager=dict(reports=reports, reviewers=[]))
    assert [r["diff"] for r in team_manager._reports(session)] == ["shown", "shown", "different", "shown"]
    for row in reports.values():
        row.update(candidate="a", diff="")
    assert [r["diff"] for r in team_manager._reports(session)] == [""] * 4


def test_stop_cancels_active_and_deferred_members(desk):
    desk.request["manager"] = {"reviewers": [1]}
    desk.start(2)
    with pytest.raises(Problem):
        team.team_control(*desk.worker(1), "queue", "Start early", approved=True)
    stamp = manager(desk)["stamp"]
    team.team_manager_control(*desk.key, "stop", stamp)
    assert desk.status(1)["state"] == "stopped"
    with pytest.raises(tasks.Cancelled):
        desk.run()
    assert desk.status()["state"] == "stopped"
    assert manager(desk)["phase"] == "stopped"
    assert not desk.calls and len(desk.jobs) == 1


def test_failed_member_prevents_handoff_and_summary(desk):
    desk.request["manager"] = {"reviewers": [1]}
    desk.start(2)
    desk.reply = lambda prompt, **kw: dict(message="Invalid edit", edits=[dict(test_team.EDIT, path="serve.py")])
    with pytest.raises(Problem):
        desk.run()
    status = manager(desk)
    assert status["phase"] == "blocked" and not status["canRetry"]
    assert desk.status()["state"] == "failed" and desk.status(1)["state"] == "stopped"
    with pytest.raises(Problem):
        team.team_manager_control(*desk.key, "retry", status["stamp"], approved=True)
    assert len(desk.jobs) == 1


def test_summary_retry_and_question_reuse_reports_and_discard_late_reply(desk):
    desk.request["manager"] = {"reviewers": []}
    desk.start(2)
    desk.run()
    desk.run(1)
    # A worker-shaped response with edits is invalid for this read-only request.
    desk.reply = lambda prompt, **kw: dict(message="Untrusted response", edits=[test_team.EDIT])
    with pytest.raises(Problem):
        run_manager(desk)
    status = manager(desk)
    assert status["phase"] == "blocked" and status["canRetry"]
    with pytest.raises(Problem):
        team.team_manager_control(*desk.key, "retry", status["stamp"])
    team.team_manager_control(*desk.key, "retry", status["stamp"], approved=True)
    with pytest.raises(Problem):
        team.team_manager_control(*desk.key, "retry", status["stamp"], approved=True)
    desk.reply = lambda prompt, **kw: dict(message="Summary")
    run_manager(desk)
    status = manager(desk)
    assert status["phase"] == "complete" and not status["canRetry"]
    assert desk.calls[-2]["prompt"]["reports"] == desk.calls[-1]["prompt"]["reports"]
    assert "Untrusted response" not in str(status)
    assert (desk.root / "agent.py").read_text() == test_team.BEFORE

    question = "Did both agree?"
    with pytest.raises(Problem):
        team.team_manager_control(*desk.key, "ask", status["stamp"], text=question)
    team.team_manager_control(*desk.key, "ask", status["stamp"], text=question, approved=True)
    assert manager(desk)["phase"] == "answering"

    def late_reply(prompt, **kw):
        kw["emit"](dict(type="delta", text="Draft answer"))
        assert manager(desk)["stream"] == "Draft answer"
        assert prompt["request"] == question
        assert prompt["history"][-1] == dict(type="agent", text="Summary")
        team.team_manager_control(*desk.key, "stop", manager(desk)["stamp"])
        return dict(message="Late answer")

    desk.reply = late_reply
    with pytest.raises(tasks.Cancelled):
        run_manager(desk)
    status = manager(desk)
    assert status["phase"] == "stopped" and "Late answer" not in str(status)
    assert status["canRetry"] and "Draft answer" not in str(status)
    assert len(desk.jobs) == len(desk.calls) == 5


def test_unapproved_changes_between_workers_block_automatic_review(desk):
    maker, reviewer = desk.request["workers"]
    desk.request["workers"] = [maker, maker, reviewer]
    desk.request["manager"] = {"reviewers": [2]}
    desk.start(3)
    desk.run()
    assert manager(desk)["phase"] == "working" and len(desk.jobs) == 2
    (Path(desk.status()["tree"]) / "agent.py").write_text("private = 3\n")
    desk.run(1)
    assert manager(desk)["phase"] == "blocked"
    assert desk.status(2)["state"] == "stopped"
    assert len(desk.jobs) == len(desk.calls) == 2
    assert "private = 3" not in json.dumps(desk.calls)


def test_reconnecting_cannot_replay_an_interrupted_summary(desk):
    desk.request["manager"] = {"reviewers": [1]}
    desk.start(2)
    desk.run()
    desk.run(1)
    job = next(reversed(desk.jobs))
    assert desk.jobs[job]["args"]["worker"] == "manager"
    assert team.team_status(*desk.key)["active"] == 1
    with pytest.raises(Problem):
        team.archive_team(*desk.key, approved=True)
    desk.jobs[job]["state"] = "failed"
    for _ in range(2):
        status = manager(desk)
        assert status["phase"] == "blocked" and status["canRetry"]
    assert len(desk.jobs) == 3 and len(desk.calls) == 2
    team.team_manager_control(*desk.key, "retry", status["stamp"], approved=True)
    new_job = next(reversed(desk.jobs))
    desk.jobs[new_job]["state"] = "failed"
    assert manager(desk)["stamp"] != status["stamp"]
    with pytest.raises(Problem):
        team.team_manager_control(*desk.key, "retry", status["stamp"], approved=True)
    assert len(desk.jobs) == 4


def test_private_queue_ends_automatic_sharing_before_delivery(desk):
    desk.request["manager"] = {"reviewers": [1]}
    desk.start(2)
    team.team_control(*desk.worker(), "queue", text="Private correction", approved=True)
    assert manager(desk)["phase"] == "blocked"
    desk.run()
    assert len(desk.jobs) == 1 and len(desk.calls) == 2
    assert desk.calls[-1]["prompt"]["request"] == "Private correction"
    assert desk.status(1)["state"] == "stopped"
    assert "Private correction" not in json.dumps(manager(desk))
