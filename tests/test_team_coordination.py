"""Exercise dependency dispatch and bounded repair using real isolated Git worktrees."""

import json
from pathlib import Path

import pytest

from bluefold import team, team_plan
from bluefold.engine import Problem, tasks

from . import test_team
from .test_team_manager import manager, run_manager

desk = test_team.desk
pytestmark = test_team.pytestmark


def _plan(desk, *, repair=True):
    maker, reviewer = desk.request["workers"]
    desk.request.update(
        workers=[
            dict(maker, role="Author North", instruction="Private plan North"),
            dict(maker, role="Author South", instruction="Private plan South"),
            dict(reviewer, role="First reviewer"),
            dict(reviewer, role="Second reviewer"),
        ],
        manager=dict(reviewers=[2, 3], dependencies=[[], [], [0], [1]], blind=True, repair=repair),
    )


def _dispatches(desk):
    names = {desk.worker(i)[-1]: i for i in range(4)}
    names["manager"] = "summary"
    return [names[entry["args"]["worker"]] for entry in desk.jobs.values()]


def _edit(desk, index, limit, *, before=1):
    def reply(prompt, **options):
        assert prompt["allowEdits"] and prompt["files"] == {"agent.py": f"limit = {before}\n"}
        update = dict(path="agent.py", old=prompt["files"]["agent.py"], new=f"limit = {limit}\n")
        return dict(message="Author verdict Ship it", edits=[update])

    desk.reply = reply
    desk.run(index)


def _review(desk, index, limit, *, object_to_change=False, also=None):
    def reply(prompt, **options):
        assert not prompt["allowEdits"]
        assert prompt["files"] == {"agent.py": test_team.BEFORE}
        assert prompt["history"] == []
        assert all(marker not in json.dumps(prompt) for marker in ("Author North", "Author South", "Private plan", "Author verdict"))
        candidates = json.loads(prompt["handoff"])
        expected = [limit] if also is None else [limit, also]
        for item, value in zip(candidates, expected, strict=True):
            assert item.keys() == {"candidate", "diff"}
            assert item["candidate"] and f"+limit = {value}" in item["diff"]
        assert len({item["candidate"] for item in candidates}) == len(expected)
        if not object_to_change:
            return dict(message="No blocker.", edits=[], findings=[])
        finding = dict(candidate=candidates[0]["candidate"], path="agent.py", case=f"Send {limit + 1} requests at once.",
                       expected="At least five requests can proceed.", observed=f"Only {limit} can proceed.")
        return dict(message="Concurrency regression.", edits=[], findings=[finding])

    desk.reply = reply
    desk.run(index)


def _summarize(desk, expected_requests, unresolved):
    assert manager(desk)["phase"] == "summarizing"
    assert _dispatches(desk).count("summary") == 1
    assert manager(desk)["requestsUsed"] == expected_requests - 1
    desk.reply = lambda prompt, **kw: dict(message="Keep the baseline.")
    run_manager(desk)
    summary = desk.calls[-1]["prompt"]
    assert unresolved in json.dumps(summary)
    status = manager(desk)
    assert status["phase"] == "complete" and status["requestsUsed"] == expected_requests
    assert status["events"][-1]["text"] == "Keep the baseline."
    assert len(desk.jobs) == len(desk.calls) == expected_requests
    assert (desk.root / "agent.py").read_text() == test_team.BEFORE


def test_routing_and_repair_require_the_reviewed_plan(desk):
    _plan(desk)
    stamp = team_plan.team_preview(**desk.request)["stamp"]
    for patch in (dict(repair=False), dict(blind=False), dict(dependencies=[[], [], [1], [0]])):
        changed = dict(desk.request, manager=desk.request["manager"] | patch)
        with pytest.raises(Problem):
            team.start_team(**changed, stamp=stamp, approved=True)
    for invalid in ([[], [], [3], [2]], [[], [], [0, 0], [1]], [[], [], [True], [1]]):
        with pytest.raises(Problem):
            team_plan.team_preview(**dict(desk.request, manager=desk.request["manager"] | dict(dependencies=invalid)))
    assert not desk.jobs and not desk.calls


def test_early_blind_review_repairs_only_the_affected_candidate_once(desk):
    _plan(desk)
    status = desk.start(4)["manager"]
    assert status["requestLimit"] == 9 and status["requestsUsed"] == 0
    assert _dispatches(desk) == [0, 1]
    _edit(desk, 1, 3)
    assert _dispatches(desk) == [0, 1, 3]
    assert desk.status(2)["deferred"]
    _review(desk, 3, 3, object_to_change=True)
    assert _dispatches(desk) == [0, 1, 3]
    _edit(desk, 0, 2)
    assert _dispatches(desk) == [0, 1, 3, 2]
    _review(desk, 2, 2)
    assert manager(desk)["phase"] == "repairing"
    assert _dispatches(desk) == [0, 1, 3, 2, 1]
    _edit(desk, 1, 4, before=3)
    assert "Send 4 requests at once." in json.dumps(desk.calls[-1]["prompt"])
    assert manager(desk)["phase"] == "rechecking"
    assert _dispatches(desk) == [0, 1, 3, 2, 1, 3]
    _review(desk, 3, 4, object_to_change=True)
    assert "Send 4 requests at once." not in json.dumps(desk.calls[-1]["prompt"])
    _summarize(desk, 7, "Send 5 requests at once.")
    assert "+limit = 2" in team.team_diff(*desk.worker(0))["diff"]
    assert "+limit = 4" in team.team_diff(*desk.worker(1))["diff"]


def test_clean_recheck_of_unchanged_patch_preserves_initial_objection(desk):
    _plan(desk)
    desk.start(4)
    _edit(desk, 0, 2)
    _edit(desk, 1, 3)
    _review(desk, 2, 2, object_to_change=True)
    _review(desk, 3, 3)
    desk.reply = lambda prompt, **kw: dict(message="No edit warranted.", edits=[])
    desk.run(0)
    _review(desk, 2, 2)
    _summarize(desk, 7, "Send 3 requests at once.")
    status = manager(desk)
    assert status["openFindings"] == 1
    assert status["findings"][0]["member"] == 1
    assert status["findings"][0]["case"] == "Send 3 requests at once."


def test_findings_without_repair_go_straight_to_summary(desk):
    _plan(desk, repair=False)
    desk.request["manager"]["dependencies"][3] = [0, 1]
    assert desk.start(4)["manager"]["requestLimit"] == 5
    _edit(desk, 0, 2)
    _review(desk, 2, 2, object_to_change=True)
    assert _dispatches(desk) == [0, 1, 2]
    assert desk.status(3)["deferred"]
    _edit(desk, 1, 3)
    assert _dispatches(desk) == [0, 1, 2, 3]
    _review(desk, 3, 2, also=3)
    _summarize(desk, 5, "Send 3 requests at once.")


def test_stop_during_overlapping_work_and_review_cancels_both(desk):
    _plan(desk)
    desk.start(4)
    _edit(desk, 0, 2)
    assert _dispatches(desk) == [0, 1, 2]
    team.team_manager_control(*desk.key, "stop", manager(desk)["stamp"])
    assert desk.status(3)["state"] == "stopped"
    for index in (1, 2):
        with pytest.raises(tasks.Cancelled):
            desk.run(index)
        assert desk.status(index)["state"] == "stopped"
    assert manager(desk)["phase"] == "stopped"
    assert _dispatches(desk) == [0, 1, 2] and len(desk.calls) == 1


def test_private_intervention_ends_automatic_sharing_in_mixed_stage(desk):
    _plan(desk)
    desk.start(4)
    _edit(desk, 0, 2)
    private = "Private local direction"
    team.team_control(*desk.worker(1), "queue", text=private, approved=True)
    assert manager(desk)["phase"] == "blocked"
    assert desk.status(3)["state"] == "stopped"
    desk.reply = lambda prompt, **kw: dict(message="Private reply", edits=[])
    desk.run(1)
    assert desk.calls[-1]["prompt"]["request"] == private
    assert _dispatches(desk) == [0, 1, 2]
    assert private not in json.dumps(manager(desk))
    assert private not in json.dumps(desk.status(2))
    # A previously dispatched reviewer may still finish, but cannot see or relay private turns.
    _review(desk, 2, 2, object_to_change=True)
    assert private not in json.dumps(desk.calls[-1]["prompt"])
    assert "Private reply" not in json.dumps(desk.calls[-1]["prompt"])
    assert _dispatches(desk) == [0, 1, 2]


def test_unapproved_change_before_repair_stops_dispatch(desk):
    _plan(desk)
    desk.start(4)
    _edit(desk, 0, 2)
    _edit(desk, 1, 3)
    _review(desk, 2, 2, object_to_change=True)
    changed = Path(desk.status(0)["tree"]) / "agent.py"
    changed.write_text("private_limit = 99\n")
    _review(desk, 3, 3)
    assert manager(desk)["phase"] == "blocked"
    assert len(desk.jobs) == len(desk.calls) == 4
    assert "private_limit" not in json.dumps(desk.calls)
    assert changed.read_text() == "private_limit = 99\n"


def test_reviewer_cannot_target_another_reviewers_candidate(desk):
    _plan(desk)
    desk.request["manager"]["dependencies"] = [[], [], [0, 1], [0]]
    desk.start(4)
    _edit(desk, 1, 3)
    _edit(desk, 0, 2)
    _review(desk, 2, 2, also=3)
    unrelated = json.loads(desk.calls[-1]["prompt"]["handoff"])[1]["candidate"]

    def reply(prompt, **options):
        assert all(item["candidate"] != unrelated for item in json.loads(prompt["handoff"]))
        finding = dict(candidate=unrelated, path="agent.py", case="Send three simultaneous requests.",
                       expected="All three proceed.", observed="Only two proceed.")
        return dict(message="Wrong candidate.", edits=[], findings=[finding])

    desk.reply = reply
    with pytest.raises(Problem):
        desk.run(3)
    assert desk.status(3)["state"] == "failed"
    assert manager(desk)["phase"] == "blocked"
    assert _dispatches(desk) == [0, 1, 2, 3]
