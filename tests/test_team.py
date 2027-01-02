"""Exercise the desktop API and detached workers against real disposable Git checkouts.

Only process dispatch and provider responses are stand-ins. Worktrees, approval
stamps, inboxes, task recovery and follow-ups all use their on-disk paths.
"""

import json
import os
import shutil
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Barrier
from types import SimpleNamespace

import pytest

from bluefold import (
    agent_accounts,
    team,
    team_git,
    team_plan,
    team_runtime,
    team_store,
    team_worker,
)
from bluefold.engine import Problem, tasks

from .role_answers import solve

pytestmark = pytest.mark.skipif(os.name != "posix" or not shutil.which("git"), reason="needs POSIX Git")

BEFORE = "limit = 1\n"
AFTER = "limit = 2\n"
EDIT = dict(path="agent.py", old=BEFORE, new=AFTER)


def git(root, *args):
    return subprocess.check_output(
        ["git", "-c", "core.hooksPath=/dev/null", "-c", "commit.gpgSign=false", "-c", "user.email=test@example.org",
         "-c", "user.name=Test", *args], cwd=root,
        env={"GIT_CONFIG_GLOBAL": os.devnull, "GIT_CONFIG_NOSYSTEM": "1", "PATH": os.environ["PATH"]},
    ).decode()


class Dispatch:
    def __init__(self, project, root):
        self.root = root
        self.project = str(project)
        self.jobs, self.calls, self.checks = {}, [], []
        self.qualify = solve
        self.reply = lambda prompt, **options: dict(message="Reviewed.", edits=[])
        self.plan = dict(project=self.project, root=str(root), goal="Make agent.py faster and cheaper", area="agent")
        local = team_plan.team_plan(**self.plan)
        self.request = dict(self.plan, head=local["head"], workers=local["workers"], files=["agent.py"])

    def begin(self, kind, about, args, id, reason):
        assert kind == "team" and args["worker"] == about["worker"] and args["id"] == about["team"]
        assert id not in self.jobs and not args["terminal"]
        self.jobs[id] = dict(state="running", args=args)

    def raw(self, id):
        if id not in self.jobs:
            raise Problem("Lost worker", "not_found")
        return self.jobs[id]

    def invoke(self, profile, prompt, schema, role, model, effort, **options):
        data = json.loads(prompt)
        call = dict(agent=profile.agent, account=profile.id, model=model, effort=effort, prompt=data, role=role)
        if "roleCheck" in data:
            self.checks.append(call)
            return dict(answer=self.qualify(data["roleCheck"]))
        self.calls.append(call)
        assert str(self.root) in map(str, options["keep_out"])
        return dict(answer=self.reply(data, **options))

    def start(self, count=1):
        self.request["workers"] = self.request["workers"][:count]
        approval = team_plan.team_preview(**self.request)
        self.session = team.start_team(**self.request, stamp=approval["stamp"], approved=True)
        self.key = (self.project, self.session["id"])
        return self.session

    def worker(self, index=0):
        return *self.key, self.session["workers"][index]["id"]

    def status(self, index=0):
        return team.team_status(*self.key)["workers"][index]

    def run(self, index=0):
        worker = self.worker(index)[-1]
        job = next(k for k, v in reversed(self.jobs.items()) if v["args"]["worker"] == worker)
        entry = self.jobs[job]
        task = SimpleNamespace(id=job, tell=lambda **kw: None, check=lambda: None)
        try:
            team_worker.work(task, **entry["args"])
        finally:
            entry["state"] = "done"


@pytest.fixture
def desk(place, monkeypatch):
    root, project = place / "repo", place / "project"
    project.mkdir()
    root.mkdir()
    git(root, "init", "-q")
    (root / "agent.py").write_text(BEFORE)
    (root / "serve.py").write_text("unshared = 1\n")
    git(root, "add", ".")
    git(root, "commit", "-qm", "baseline")
    dispatch = Dispatch(project, root)
    monkeypatch.setattr(tasks, "begin", dispatch.begin)
    monkeypatch.setattr(tasks, "raw", dispatch.raw)
    monkeypatch.setattr(team_runtime, "invoke", dispatch.invoke)
    return dispatch


def test_review_local_plan_and_constrain_refinement(desk):
    for area in ("agent", "inference", "training"):
        plan = team_plan.team_plan(**dict(desk.plan, area=area, goal="Read-only review of agent.py for latency and cost"))
        assert not any(worker["edit"] for worker in plan["workers"])
        assert plan["selected"][0] == "agent.py"
        assert len(plan["checks"]) >= 4
    (desk.root / "agent.py").write_text("uncommitted\n")
    preview = team_plan.team_preview(**desk.request)
    assert preview["sources"] == {"agent.py": BEFORE}
    approved = dict(desk.request, stamp=preview["stamp"])
    for action in (team.start_team, team_plan.team_refine):
        with pytest.raises(Problem):
            action(**approved)
        with pytest.raises(Problem):
            action(**dict(approved, goal="changed"), approved=True)
    assert not desk.jobs and not desk.calls and not team.team_list(desk.project)
    roles = [dict(role="Maker", instruction="Test the limit"), dict(role="Reviewer", instruction="Compare costs")]
    desk.reply = lambda prompt, **kw: dict(workers=roles)
    improved = team_plan.team_refine(**approved, approved=True)
    assert improved == [dict(w, **r) for w, r in zip(approved["workers"], roles, strict=True)]
    assert desk.calls[0]["prompt"]["files"] == preview["sources"]
    assert desk.calls[0]["prompt"]["checks"] == team_plan.team_plan(**desk.plan)["checks"]
    assert desk.calls[0]["agent"] == approved["workers"][0]["agent"]
    roles[1]["edit"] = True
    with pytest.raises(Problem):
        team_plan.team_refine(**approved, approved=True)
    with pytest.raises(Problem):
        team.start_team(**dict(approved, workers=improved), approved=True)
    assert not desk.jobs


@pytest.mark.parametrize(("area", "cause", "challenge"), [
    ("agent", "unavailable action", "final state"),
    ("inference", "bottlenecks", "output caps"),
    ("training", "example coverage", "split leakage"),
])
def test_team_shares_the_same_pilot_and_independent_checks(desk, area, cause, challenge):
    desk.plan["area"] = desk.request["area"] = area
    plan = team_plan.team_plan(**desk.plan)
    maker, reviewer = desk.request["workers"] = plan["workers"]
    assert cause in maker["instruction"] and maker["edit"]
    assert challenge in reviewer["instruction"] and not reviewer["edit"]
    checks = " ".join(plan["checks"])
    assert all(term in checks for term in ("baseline", "upper bound", "counterexample", "independent cases", "P95", "cost"))
    assert not desk.calls and not desk.jobs
    desk.start(2)
    for i in range(2):
        desk.run(i)
        prompt = desk.calls[-1]["prompt"]
        assert prompt["checks"] == plan["checks"]
        assert prompt["assignment"] == plan["workers"][i]["instruction"]
        assert prompt["allowEdits"] == (i == 0)


def test_hardware_plan_checks_device_costs_and_numerical_error(desk):
    plan = team_plan.team_plan(**dict(desk.plan, area="inference", goal="Optimize GPU memory and inference speed"))
    checks = " ".join(plan["checks"])
    assert all(term in checks for term in ("transfers", "numerical error", "peak memory", "batch shapes"))


def test_concurrent_workers_pin_accounts_and_isolate_edits(desk):
    work = agent_accounts.add("codex", "Work")["accounts"][-1]["id"]
    workers = desk.request["workers"]
    workers[0].update(account=work, model="chosen", effort="low")
    workers[1].update(agent="codex")
    session = desk.start(2)
    assert session["active"] == 2 and len(desk.jobs) == 2
    assert all(not {"job", "binding", "approvedFiles", "steers"}.intersection(w) for w in session["workers"])
    assert all("goal" not in v["args"] and "files" not in v["args"] for v in desk.jobs.values())
    assert desk.status()["accountName"] == "Work"
    agent_accounts.select("codex", work)
    gate = Barrier(2, timeout=10)

    def answer(prompt, **options):
        assert prompt["files"] == {"agent.py": BEFORE}
        assert not prompt.get("handoff")
        gate.wait()
        return dict(message="Independent reply", edits=[EDIT] if prompt["allowEdits"] else [])

    desk.reply = answer
    with ThreadPoolExecutor(2) as pool:
        list(pool.map(desk.run, (0, 1)))
    calls = {c["account"]: c for c in desk.calls}
    assert set(calls) == {work, "default"} and calls[work]["model"] == "chosen" and calls[work]["effort"] == "low"
    assert team.team_file(*desk.worker(), "agent.py")["text"] == AFTER
    assert team.team_file(*desk.worker(1), "agent.py")["text"] == BEFORE
    assert (desk.root / "agent.py").read_text() == BEFORE
    assert team.team_list(desk.project)[0]["active"] == 0
    assert not team.team_list(str(desk.root))
    with pytest.raises(Problem):
        team.team_status(str(desk.root), session["id"])


def test_steer_receipts_and_queued_followup_use_current_files(desk):
    desk.start()
    key = desk.worker()
    with pytest.raises(Problem):
        team.team_control(*key, "queue", "No approval")
    with pytest.raises(Problem):
        team.team_control(*key, "steer", "Too soon", approved=True)

    def answer(prompt, emit, pending, **kw):
        if len(desk.calls) == 2:
            assert prompt["files"] == {"agent.py": AFTER}
            assert prompt["request"] == "Verify the change"
            assert dict(type="steer", text="Use two") in prompt["history"]
            assert "Lost" not in str(prompt["history"]) and "Rejected" not in str(prompt["history"])
            return dict(message="Reviewed", edits=[])
        emit(dict(type="status", canSteer=True, text="Working"))
        emit(dict(type="delta", text="Partial"))
        assert desk.status()["stream"] == "Partial"
        emit(dict(type="usage", usage=dict(scope="message", inputTokens=5, outputTokens=2)))
        for text, accepted in (("Use two", True), ("Rejected", False)):
            team.team_control(*key, "steer", text, approved=True)
            update = pending()
            queued = desk.status()
            assert update["text"] == text and queued["pending"] == [text]
            assert not queued["canSteer"] and queued["delivery"]["requestedAt"] and not queued["delivery"]["sentAt"]
            with pytest.raises(Problem, match="unavailable"):
                team.team_control(*key, "steer", "Duplicate", approved=True)
            emit(dict(type="sent", id=update["id"]))
            sent = desk.status()
            assert sent["delivery"]["sentAt"] and sent["pending"] == [text] and sent["reason"] == "Working"
            assert not any(e["type"] == "steer" and e["text"] == text for e in sent["events"])
            emit(dict(type="steer", id=update["id"], accepted=accepted))
            assert not pending()
        team.team_control(*key, "queue", "Verify the change", approved=True)
        team.team_control(*key, "steer", "Lost", approved=True)
        return dict(message="Changed the limit", edits=[EDIT])

    desk.reply = answer
    desk.run()
    row = desk.status()
    assert row["state"] == "done" and row["queue"] == row["pending"] == [] and not row["canSteer"]
    assert len(desk.calls) == 2 and len(desk.jobs) == 1
    assert "delivery" not in row
    turns = [e for e in row["events"] if e["type"] == "activity"]
    assert len(turns) == 2 and all(t["state"] == "done" and t["endedAt"] for t in turns)
    assert turns[0]["firstTextAt"] and "firstTextAt" not in turns[1]
    assert turns[0]["usage"] == dict(scope="message", inputTokens=5, outputTokens=2)
    assert turns[0]["steps"][0]["text"] == "Checked 1 selected file"
    assert turns[0]["steps"][-1]["text"] == "Updated 1 file in the worktree"
    assert [e["text"] for e in row["events"] if e["type"] == "steer"] == ["Use two"]
    assert [e["changedFiles"] for e in row["events"] if e["type"] == "agent"] == [["agent.py"], []]
    assert all(e["type"] != "activity" for e in desk.calls[1]["prompt"]["history"])
    assert sum(bool(e.get("unconfirmed")) for e in row["events"]) == 2
    assert any(e["type"] == "error" and "Rejected" in e["text"] for e in row["events"])
    assert any(e["type"] == "system" and "Lost" in e["text"] for e in row["events"])


def test_local_worker_checkins_do_not_refresh_provider_activity(desk, monkeypatch):
    desk.start()
    job = next(iter(desk.jobs))
    tasks.place(job).mkdir(parents=True, exist_ok=True)
    team_store.write_json(tasks.place(job) / "status.json", {})
    clock = SimpleNamespace(seconds=0)
    monkeypatch.setattr(team_worker, "time", SimpleNamespace(monotonic=lambda: clock.seconds))
    monkeypatch.setattr(team_worker, "now", lambda: f"2026-01-01T10:00:{clock.seconds:02d}Z")

    def answer(prompt, check, **kw):
        check()
        first = desk.status()
        assert first["workerAt"] == "2026-01-01T10:00:00Z"
        clock.seconds = 4
        check()
        assert desk.status()["workerAt"] == first["workerAt"]
        clock.seconds = 5
        check()
        later = desk.status()
        assert later["workerAt"] == "2026-01-01T10:00:05Z"
        assert first["events"] == later["events"]
        return dict(message="Done", edits=[])

    desk.reply = answer
    team_worker.work(tasks.Task(job), **desk.jobs[job]["args"])
    assert "workerAt" not in desk.status()


def test_queue_controls_act_on_one_reviewed_position_and_never_replay_steers(desk):
    desk.start()
    key = desk.worker()

    def change(action, position, **kw):
        return team.team_control(*key, action, position=position, stamp=desk.status()["inboxStamp"], **kw)

    for text in ("Verify", "Verify", "Remove"):
        team.team_control(*key, "queue", text, approved=True)
    with pytest.raises(Problem):
        team.team_control(*key, "remove_queued", position=0)
    with pytest.raises(Problem):
        change("edit_queued", 1, text="Adjust")
    for position in (-1, True, 3, "0"):
        with pytest.raises(Problem):
            change("remove_queued", position)
    with pytest.raises(Problem):
        change("move_earlier", 0)
    stale = desk.status()["inboxStamp"]
    change("move_later", 0)
    with pytest.raises(Problem, match="queue changed"):
        team.team_control(*key, "remove_queued", position=1, stamp=stale)
    change("edit_queued", 1, text="Adjust", approved=True)
    change("move_earlier", 1)
    change("remove_queued", 2)
    with pytest.raises(Problem, match="unavailable"):
        change("steer_queued", 0, approved=True)
    assert desk.status()["queue"] == ["Adjust", "Verify"]

    def answer(prompt, emit, pending, **kw):
        nonlocal stale
        if len(desk.calls) == 1:
            emit(dict(type="status", canSteer=True, text="Working"))
            with pytest.raises(Problem):
                change("steer_queued", 0)
            change("steer_queued", 0, approved=True)
            assert desk.status()["queue"] == ["Verify"] and pending()["text"] == "Adjust"
            emit(dict(type="steer", id=pending()["id"], accepted=True))
            stale = desk.status()["inboxStamp"]
        else:
            assert prompt["request"] == "Verify" and "queue" not in prompt
            assert [m["text"] for m in prompt["history"] if m["type"] == "steer"] == ["Adjust"]
            with pytest.raises(Problem, match="queue changed"):
                team.team_control(*key, "queue", "Wrong turn", approved=True, stamp=stale)
        return dict(message="Checked", edits=[])

    desk.reply = answer
    desk.run()
    assert len(desk.calls) == 2 and not desk.status()["queue"]


def test_local_submission_receipts_are_bounded_private_and_independent_of_delivery(desk):
    desk.start()
    key = desk.worker()
    token = "a" * 32
    first = desk.status()["inboxStamp"]
    for invalid in (True, 42, "PRIVATE", "a" * 33):
        with pytest.raises(Problem):
            team.team_control(*key, "queue", "Ignored", approved=True, stamp=first, submissionId=invalid)
    with pytest.raises(Problem):
        team.team_control(*key, "queue", "Ignored", approved=True, submissionId=token)
    assert "recentSubmissions" not in desk.status()
    for n in range(9):
        team.team_control(*key, "queue", "Message", approved=True, stamp=desk.status()["inboxStamp"], submissionId=f"{n:032x}")
        team.team_control(*key, "discard_queue")
    assert desk.status()["recentSubmissions"] == [f"{n:032x}" for n in range(1, 9)]

    def answer(prompt, emit, pending, **kw):
        emit(dict(type="status", text="Working", canSteer=True))
        team.team_control(*key, "steer", "Only once", approved=True, stamp=desk.status()["inboxStamp"], submissionId=token)
        assert token in desk.status()["recentSubmissions"] and pending()["text"] == "Only once"
        assert not any(e["type"] == "steer" for e in desk.status()["events"])
        with pytest.raises(Problem, match="already received"):
            team.team_control(*key, "queue", "Duplicate", approved=True, stamp=desk.status()["inboxStamp"], submissionId=token)
        return dict(message="Ready", edits=[])

    desk.reply = answer
    desk.run()
    assert desk.status()["queue"] == [] and token in desk.status()["recentSubmissions"]
    assert token not in str(team.team_context(*key)) and token not in str(desk.calls)
    assert any(e.get("unconfirmed") for e in desk.status()["events"])


def test_hold_during_edit_survives_completion_and_requires_current_queue_review(desk):
    desk.start()
    key = desk.worker()
    team.team_control(*key, "queue", "Original", approved=True)
    team.team_control(*key, "queue", "Last", approved=True)
    original = desk.status()["inboxStamp"]
    held = team.team_control(*key, "hold_queue", stamp=original)["workers"][0]["queueHold"]
    with pytest.raises(Problem, match="queue changed"):
        team.team_control(*key, "discard_queue", stamp=original)
    desk.run()
    finished = desk.status()
    assert len(desk.calls) == 1 and finished["state"] == "done"
    assert finished["queue"] == ["Original", "Last"] and finished["queueHold"] == held
    with pytest.raises(Problem, match="Review"):
        team.team_control(*key, "resume_queue", stamp=finished["inboxStamp"], approved=True)
    stale = team.team_context(*key)
    assert stale["queueHeld"]
    team.team_control(*key, "edit_queued", "Edited", position=0, approved=True, stamp=finished["inboxStamp"])
    assert desk.status()["queueHold"] != held
    with pytest.raises(Problem, match="changed"):
        team.team_control(*key, "send_next", approved=True, stamp=stale["stamp"])
    preview = team.team_context(*key)
    assert preview["queue"] == ["Edited", "Last"]
    with pytest.raises(Problem):
        team.team_control(*key, "send_next", stamp=preview["stamp"])
    team.team_control(*key, "send_next", approved=True, stamp=preview["stamp"])
    assert "queueHold" not in desk.status()
    with pytest.raises(Problem):
        team.team_control(*key, "send_next", approved=True, stamp=preview["stamp"])
    desk.run()
    assert [c["prompt"]["request"] for c in desk.calls[1:]] == ["Edited", "Last"]
    assert "Original" not in str(desk.calls)


def test_resuming_held_queue_during_current_turn_only_releases_approved_followups(desk):
    desk.start()
    key = desk.worker()
    team.team_control(*key, "queue", "Verify", approved=True)
    team.team_control(*key, "hold_queue", stamp=desk.status()["inboxStamp"])
    stamp = desk.status()["inboxStamp"]
    with pytest.raises(Problem):
        team.team_control(*key, "resume_queue", stamp=stamp)
    team.team_control(*key, "resume_queue", stamp=stamp, approved=True)
    assert "queueHold" not in desk.status()
    desk.run()
    assert len(desk.calls) == 2 and desk.calls[-1]["prompt"]["request"] == "Verify"


def test_paused_turn_can_advance_after_review_without_replaying_interrupted_request(desk):
    desk.start()
    key = desk.worker()
    team.team_control(*key, "queue", "Next", approved=True)
    team.team_control(*key, "pause")
    with pytest.raises(tasks.Cancelled):
        desk.run()
    team.team_control(*key, "send_next", stamp=team.team_context(*key)["stamp"], approved=True)
    desk.run()
    assert [c["prompt"]["request"] for c in desk.calls] == ["Next"]


def test_pause_resume_then_stop_running_turn(desk):
    desk.start()
    key = desk.worker()
    team.team_control(*key, "queue", "Wait for me", approved=True)
    team.team_control(*key, "pause")
    with pytest.raises(tasks.Cancelled):
        desk.run()
    assert not desk.calls and desk.status()["state"] == "paused" and desk.status()["queue"] == ["Wait for me"]
    with pytest.raises(Problem):
        team.team_control(*key, "resume", approved=True)
    preview = team.team_context(*key)
    assert preview["queue"] == ["Wait for me"]
    team.team_control(*key, "edit_queued", "Updated", approved=True, position=0, stamp=desk.status()["inboxStamp"])
    with pytest.raises(Problem, match="changed"):
        team.team_control(*key, "resume", approved=True, stamp=preview["stamp"])
    team.team_control(*key, "resume", approved=True, stamp=team.team_context(*key)["stamp"])

    def answer(prompt, check, **kw):
        team.team_control(*key, "stop")
        check()
        pytest.fail("stop was ignored")

    desk.reply = answer
    with pytest.raises(tasks.Cancelled):
        desk.run()
    assert desk.status()["state"] == "stopped" and desk.status()["queue"] == []
    assert len(desk.jobs) == 2 and len(desk.calls) == 1


def test_explicit_handoff_followup_apply_and_undo(desk):
    desk.start(2)
    author, reviewer = desk.worker(), desk.worker(1)
    desk.reply = lambda prompt, **kw: dict(message="Try limit two", edits=[EDIT]) if prompt["allowEdits"] else dict(message="Verified", edits=[])
    with pytest.raises(Problem):
        team.archive_team(*desk.key, approved=True)
    desk.run()
    desk.run(1)
    assert desk.calls[1]["agent"] == "claude" and not desk.calls[1]["prompt"]["handoff"]
    with pytest.raises(Problem):
        team.team_context(*reviewer, fromWorker=reviewer[-1])
    public = team.team_context(*reviewer)
    private = team.team_context(*reviewer, fromWorker=author[-1])
    assert "Try limit two" in private["handoff"] and "+limit = 2" in private["handoff"]
    assert not public.get("handoff") and public["stamp"] != private["stamp"]
    with pytest.raises(Problem):
        team.team_control(*reviewer, "send", "Verify", approved=True, stamp=public["stamp"], fromWorker=author[-1])
    team.team_control(*reviewer, "send", "Verify", approved=True, stamp=private["stamp"], fromWorker=author[-1])
    desk.run(1)
    assert desk.calls[-1]["prompt"]["handoff"] == private["handoff"]
    assert desk.calls[-1]["prompt"]["files"] == {"agent.py": BEFORE}
    with pytest.raises(Problem):
        team.team_control(*reviewer, "send", "Check again", approved=True, stamp=public["stamp"])
    team.team_control(*reviewer, "send", "Check again", approved=True, stamp=team.team_context(*reviewer)["stamp"])
    desk.run(1)
    assert not desk.calls[-1]["prompt"]["handoff"]
    patch = team.team_diff(*author)
    assert patch["files"] == ["agent.py"] and desk.status()["changed"] == ["agent.py"]
    with pytest.raises(Problem):
        team.team_patch(*author, "apply", patch["stamp"])
    with pytest.raises(Problem):
        team.team_patch(*author, "apply", "wrong", approved=True)
    assert (desk.root / "agent.py").read_text() == BEFORE
    team.team_patch(*author, "apply", patch["stamp"], approved=True)
    assert (desk.root / "agent.py").read_text() == AFTER and desk.status()["applied"]
    with pytest.raises(Problem):
        team.team_context(*author)
    team.team_patch(*author, "undo", patch["stamp"], approved=True)
    assert (desk.root / "agent.py").read_text() == BEFORE and not desk.status()["applied"]
    assert team.archive_team(*desk.key, approved=True) and not team.team_list(desk.project)
    assert not Path(desk.session["workers"][0]["tree"]).exists()


def test_multiple_teammates_share_only_selected_results_for_one_turn(desk):
    engineer, reviewer = desk.request["workers"]
    desk.request["workers"] = [dict(w, role=role, instruction=instruction) for w, role, instruction in (
        (engineer, "Engineer", "Try a smaller change"), (engineer, "Engineer", "Try an alternative"),
        (reviewer, "Reviewer", "Review both proposals"), (reviewer, "Reviewer", "Private assessment"),
    )]
    desk.start(4)
    target = desk.worker(2)
    first, second, _, peer = (desk.worker(n)[-1] for n in range(4))
    senders = [second, first]
    for n in (0, 2, 3):
        desk.reply = lambda prompt, **kw: dict(message=prompt["assignment"], edits=[EDIT] if prompt["allowEdits"] else [])
        desk.run(n)
    with pytest.raises(Problem, match="finish"):
        team.team_context(*target, fromWorker=senders)
    desk.reply = lambda prompt, **kw: dict(message="Alternative", edits=[dict(EDIT, new="limit = 3\n")])
    desk.run(1)
    for invalid in ([], True, {}, [first, []], [first, first], [first, target[-1]], [first, "unknown"], [*senders, peer, peer]):
        with pytest.raises(Problem):
            team.team_context(*target, fromWorker=invalid)
    request = "Review these"
    preview = team.team_context(*target, fromWorker=senders, text=request)
    assert not preview["directSend"]
    assert [part["role"] for part in preview["handoffParts"]] == ["2 · Engineer", "1 · Engineer"]
    assert "+limit = 3" in preview["handoffParts"][0]["text"]
    assert "+limit = 2" in preview["handoffParts"][1]["text"]
    handoff = preview["handoff"]
    assert handoff.index("2 · Engineer") < handoff.index("+limit = 3") < handoff.index("1 · Engineer") < handoff.index("+limit = 2")
    assert first not in handoff and second not in handoff
    assert "Alternative" in handoff and "Try a smaller change" in handoff
    assert "Private assessment" not in handoff and peer not in handoff
    assert len(desk.calls) == 4
    for changed in (None, first, [first, peer], [first, second]):
        with pytest.raises(Problem, match="changed"):
            team.team_control(*target, "send", request, approved=True, stamp=preview["stamp"], fromWorker=changed)
    with pytest.raises(Problem, match="approve"):
        team.team_control(*target, "send", request, stamp=preview["stamp"], fromWorker=senders)
    with pytest.raises(Problem, match="new message"):
        team.team_control(*target, "send_next", approved=True, stamp=preview["stamp"], fromWorker=senders)
    assert len(desk.jobs) == 4
    team.team_control(*target, "send", request, approved=True, stamp=preview["stamp"], fromWorker=senders)
    assert "handoff" not in desk.status(2)
    desk.reply = lambda *args, **kw: dict(message="Reviewed both", edits=[])
    desk.run(2)
    assert desk.calls[-1]["prompt"]["handoff"] == handoff
    assert desk.calls[-1]["prompt"]["files"] == {"agent.py": BEFORE}
    assert any(e["text"] == "Included findings from 2 · Engineer, 1 · Engineer" for e in desk.status(2)["events"])
    public = team.team_context(*target, text="Finish")
    assert not public.get("handoff") and public["directSend"]
    team.team_control(*target, "send", "Finish", approved=True, stamp=public["stamp"])
    desk.run(2)
    assert not desk.calls[-1]["prompt"]["handoff"]


def test_teammate_selection_binds_each_report_and_diff_with_one_combined_limit(desk):
    engineer, reviewer = desk.request["workers"]
    desk.request["workers"] = [engineer, dict(engineer, role="Second engineer"), reviewer]
    desk.start(3)
    for n in range(3):
        desk.run(n)
    target = desk.worker(2)
    senders = [desk.worker(i)[-1] for i in (0, 1)]
    args = dict(fromWorker=senders, approved=True)
    stamp = team.team_context(*target, fromWorker=senders)["stamp"]
    team.team_control(*desk.worker(), "send", "Recheck", approved=True, stamp=team.team_context(*desk.worker())["stamp"])
    desk.reply = lambda *a, **kw: dict(message="Changed report", edits=[])
    desk.run()
    with pytest.raises(Problem, match="changed"):
        team.team_control(*target, "send", "Review", stamp=stamp, **args)
    stamp = team.team_context(*target, fromWorker=senders)["stamp"]
    (Path(desk.status(1)["tree"]) / "agent.py").write_text("# " + "b" * 17000)
    with pytest.raises(Problem, match="changed"):
        team.team_control(*target, "send", "Review", stamp=stamp, **args)
    (Path(desk.status()["tree"]) / "agent.py").write_text("# " + "a" * 17000)
    for sender in senders:
        assert team.team_context(*target, fromWorker=[sender]) == team.team_context(*target, fromWorker=sender)
    with pytest.raises(Problem, match="32,000"):
        team.team_context(*target, fromWorker=senders)
    assert len(desk.jobs) == 4


def test_reject_edits_outside_scope_and_read_only_worker(desk):
    desk.start(2)
    for index, edits in enumerate(([EDIT, dict(path="serve.py", old="1", new="2")], [EDIT])):
        desk.reply = lambda prompt, edits=edits, **kw: dict(message="Unauthorized", edits=edits)
        with pytest.raises(Problem) as error:
            desk.run(index)
        assert error.value.code == "agent_reply"
        assert desk.status(index)["state"] == "failed"
        assert not team.team_diff(*desk.worker(index))["files"]


def test_reviewed_files_must_match_before_and_after_provider(desk):
    desk.start()
    key = desk.worker()
    source = Path(desk.status()["tree"]) / "agent.py"
    source.write_text("manual change\n")
    with pytest.raises(Problem) as error:
        desk.run()
    assert error.value.code == "changed" and not desk.calls
    preview = team.team_context(*key)
    saved = team.team_file(*key, "agent.py")
    assert "agent.py" in team.team_files(*key)
    team.save_team_file(*key, "agent.py", BEFORE, saved["stamp"], approved=True)
    with pytest.raises(Problem):
        team.save_team_file(*key, "agent.py", AFTER, saved["stamp"], approved=True)
    with pytest.raises(Problem):
        team.team_control(*key, "resume", approved=True, stamp=preview["stamp"])
    team.team_control(*key, "resume", approved=True, stamp=team.team_context(*key)["stamp"])

    def reply(prompt, **kw):
        source.write_text("new manual change\n")
        return dict(message="Proposed", edits=[EDIT])

    desk.reply = reply
    with pytest.raises(Problem) as error:
        desk.run()
    assert error.value.code == "changed" and source.read_text() == "new manual change\n"
    assert desk.status()["state"] == "failed" and (desk.root / "agent.py").read_text() == BEFORE


def test_lost_jobs_are_recovered_without_replaying_requests(desk):
    desk.start(2)
    first, second = desk.jobs
    desk.jobs.pop(first)
    desk.jobs[second]["state"] = "failed"
    assert team.team_list(desk.project)[0]["active"] == 0
    for _ in range(2):
        for row in team.team_status(*desk.key)["workers"]:
            assert row["state"] == "failed" and sum(e["type"] == "error" for e in row["events"]) == 1
    assert list(desk.jobs) == [second] and not desk.calls
    key = desk.worker()
    team.team_control(*key, "resume", approved=True, stamp=team.team_context(*key)["stamp"])
    desk.run()
    assert len(desk.calls) == 1 and desk.status()["state"] == "done" and desk.status(1)["state"] == "failed"


def test_deleted_profile_blocks_dispatch_without_fallback(desk):
    work = agent_accounts.add("codex", "Work")["accounts"][-1]["id"]
    desk.request["workers"][0].update(account=work)
    desk.start()
    agent_accounts.forget("codex", work)
    with pytest.raises(Problem):
        desk.run()
    assert not desk.calls and desk.status()["state"] == "failed"
    with pytest.raises(Problem):
        team.team_context(*desk.worker())


def test_failed_setup_removes_partial_worktrees_before_dispatch(desk, monkeypatch):
    create = team_git.create
    trees = []

    def fail_second(root, head, tree):
        if trees:
            raise Problem("Checkout failed")
        create(root, head, tree)
        trees.append(Path(tree))

    monkeypatch.setattr(team_git, "create", fail_second)
    with pytest.raises(Problem, match="Checkout failed"):
        desk.start(2)
    assert trees and not trees[0].exists()
    assert not desk.jobs and not desk.calls and not team.team_list(desk.project)


def test_activity_capped_and_closed_on_interruption():
    row = dict(events=[], steers=[])
    team_store.event(row, "user", "Run this")
    team_store.progress(row, "Prepared task context")
    for i in range(60):
        team_store.progress(row, f"Step {i}")
        team_store.progress(row, f"Step {i}")
    team_store.settle(row, "paused", "Paused")
    _, entry, _ = row["events"]
    assert len(entry["steps"]) == 32 and entry["omitted"] == 29
    assert entry["state"] == "paused" and entry["endedAt"]
    assert entry["steps"][0]["text"] == "Prepared task context"
    assert entry["steps"][-1]["text"] == "Step 59"
    assert team_store.history(row) == [{"type": "user", "text": "Run this"}]


def test_publish_buffered_draft_when_the_provider_stops_streaming(desk, monkeypatch):
    desk.start()
    at = [1.0]
    monkeypatch.setattr(team_worker, "time", SimpleNamespace(monotonic=lambda: at[0]))

    def reply(prompt, emit, check, **kwargs):
        emit(dict(type="status", text="Receiving response", canSteer=True))
        emit(dict(type="delta", text="A "))
        emit(dict(type="delta", text="partial reply"))
        assert desk.status()["stream"] == "A "
        at[0] += .2
        check()
        row = desk.status()
        assert row["stream"] == "A partial reply"
        steps = row["events"][-1]["steps"]
        assert len(steps) == 3
        assert steps[1]["text"].startswith("Checking role on ")
        return dict(message="Final reply", edits=[])

    desk.reply = reply
    desk.run()
    assert desk.status()["stream"] == ""


def test_managed_reviews_keep_assignments_and_split_only_identical_briefs(desk):
    maker, reviewer = desk.request["workers"]
    first = dict(reviewer, instruction="Review the patch.")
    second = dict(reviewer, instruction="Review  the patch.")
    third = dict(reviewer, instruction="Check the queue limit.")
    desk.request.update(workers=[first, maker, second, third], manager={"reviewers": [3, 2, 0]})
    desk.start(4)
    for i in (1, 0, 2, 3):
        desk.run(i)
    work, *reviews = desk.calls
    assert "samePatchAs" not in work["role"]
    assert [r["prompt"]["assignment"] for r in reviews] == [w["instruction"] for w in (first, second, third)]
    assert all("samePatchAs" in r["role"] and "reproducible case" in r["role"] for r in reviews)
    assert "correctness counterexample" in reviews[0]["role"]
    assert "confounder" in reviews[1]["role"]
    assert "focus open" not in reviews[2]["role"]
    assert "Check the queue limit." not in str(reviews[:2])


def test_managed_rerun_uses_approved_changes_without_private_experiment_history(desk):
    desk.request["manager"] = {"reviewers": []}
    desk.start()
    desk.reply = lambda *a, **kw: dict(message="Reduced the limit.", edits=[EDIT])
    desk.run()
    with team_store.transaction(*desk.key) as session:
        team_store.event(session["workers"][0], "experiment", "Private metric 193")
    manager = team.team_status(*desk.key)["manager"]
    assert manager["canRun"]
    args = dict(action="run", stamp=manager["stamp"], text="Check edge cases.", approved=True)
    with pytest.raises(Problem):
        team.team_manager_control(*desk.key, **dict(args, approved=False))
    team.team_manager_control(*desk.key, **args)
    with pytest.raises(Problem):
        team.team_manager_control(*desk.key, **args)
    desk.reply = lambda *a, **kw: dict(message="Checked.", edits=[])
    desk.run()
    data = desk.calls[-1]["prompt"]
    assert data["files"] == {"agent.py": AFTER}
    assert data["request"] == "Check edge cases." and "Private metric" not in json.dumps(data)
    status = team.team_status(*desk.key)
    assert status["manager"]["round"] == 2 and status["manager"]["phase"] == "complete"
    assert len(desk.calls) == 2
    (Path(status["workers"][0]["tree"]) / "agent.py").write_text("private = 3\n")
    assert not team.team_status(*desk.key)["manager"]["canRun"]
    with pytest.raises(Problem):
        team.team_manager_control(*desk.key, **dict(args, stamp=status["manager"]["stamp"]))
    assert len(desk.jobs) == 2


def test_private_worker_interruption_does_not_cancel_manager_question(desk):
    desk.request["manager"] = {"reviewers": []}
    desk.start()
    desk.run()
    manager = team.team_status(*desk.key)["manager"]
    team.team_manager_control(*desk.key, "ask", manager["stamp"], text="Explain the conclusion.", approved=True)
    context = team.team_context(*desk.worker())
    team.team_control(*desk.worker(), "send", text="Private request", approved=True, stamp=context["stamp"])
    team.team_control(*desk.worker(), "stop")
    with pytest.raises(tasks.Cancelled):
        desk.run()
    assert team.team_status(*desk.key)["manager"]["phase"] == "answering"
    job, entry = next((job, entry) for job, entry in desk.jobs.items() if entry["args"]["worker"] == "manager")
    desk.reply = lambda *a, **kw: dict(message="Evidence is incomplete.")
    team_worker.work(SimpleNamespace(id=job, check=lambda: None, tell=lambda **kw: None), **entry["args"])
    assert "Private request" not in json.dumps(desk.calls[-1]["prompt"])
    status = team.team_status(*desk.key)["manager"]
    assert status["phase"] == "complete" and not status["canRun"]
