"""Local checks run only on approval, and never enter subsequent provider prompts."""

import os
import shutil
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest

from bluefold import team
from bluefold.engine import Problem, tasks

from .test_team import AFTER, BEFORE, EDIT, desk, git  # noqa: F401

_REAL_BEGIN, _REAL_RAW = tasks.begin, tasks.raw

pytestmark = pytest.mark.skipif(os.name != "posix" or not shutil.which("git"), reason="needs POSIX Git")


@pytest.fixture
def console(desk, monkeypatch):  # noqa: F811
    def begin(kind, about, args, id, reason):
        desk.jobs[id] = dict(state="running", args=args)

    monkeypatch.setattr(tasks, "begin", begin)
    desk.reply = lambda prompt, **options: dict(message="Updated", edits=[EDIT])
    desk.start()
    desk.run()
    return desk


def test_paired_real_exit_codes_and_stale_diffs(console):
    worker = console.worker()
    preview = team.team_diff(*worker)
    command = "cat agent.py && grep -q 'limit = 2' agent.py"
    with pytest.raises(Problem, match="approve"):
        team.team_terminal(*worker, command, compare=True, stamp=preview["stamp"])
    with pytest.raises(Problem, match="Review"):
        team.team_terminal(*worker, command, compare=True, stamp="stale", approved=True)
    team.team_terminal(*worker, command, compare=True, stamp=preview["stamp"], approved=True)
    with pytest.raises(Problem, match="Wait"):
        team.team_patch(*worker, "apply", preview["stamp"], approved=True)
    console.run()
    record = console.status()["comparisons"][0]
    assert (record["baseline"]["code"], record["candidate"]["code"]) == (1, 0)
    assert record["baseline"]["output"] == BEFORE
    assert record["candidate"]["output"] == AFTER
    assert record["stamp"] == preview["stamp"]
    assert (console.root / "agent.py").read_text() == BEFORE
    assert git(console.root, "worktree", "list", "--porcelain").count("worktree ") == 2
    team.team_terminal(*worker, command, compare=True, stamp=preview["stamp"], approved=True)
    (Path(console.status()["tree"]) / "agent.py").write_text("limit = 99\n")
    with pytest.raises(Problem, match="changed"):
        console.run()
    assert len(console.status()["comparisons"]) == 1
    assert not console.status()["terminal"]["running"]


def test_terminal_stays_local_and_stops_group(console):
    worker = console.worker()
    team.team_terminal(*worker, "printf PRIVATE_OUTPUT; sleep 40", approved=True)
    with ThreadPoolExecutor(max_workers=1) as pool:
        run = pool.submit(console.run)
        for _ in range(150):
            if "PRIVATE_OUTPUT" in console.status()["terminal"]["output"]:
                break
            time.sleep(.03)
        team.team_control(*worker, "stop_terminal")
        with pytest.raises(tasks.Cancelled):
            run.result(timeout=8)
    terminal = console.status()["terminal"]
    assert not terminal["running"] and terminal["code"] is None
    assert "PRIVATE_OUTPUT" in terminal["output"]
    context = team.team_context(*worker)
    assert "PRIVATE_OUTPUT" not in str(context)
    team.team_control(*worker, "send", "Review again", stamp=context["stamp"], approved=True)
    console.reply = lambda prompt, **options: dict(message="Reviewed", edits=[])
    console.run()
    assert "PRIVATE_OUTPUT" not in str(console.calls)


def test_bounded_command_output_and_user_file_edit(console):
    worker = console.worker()
    team.team_terminal(*worker, "printf '%050000d' 1; exit 7", approved=True)
    console.run()
    terminal = console.status()["terminal"]
    assert len(terminal["output"]) == 32768 and terminal["code"] == 7
    file = team.team_file(*worker, "agent.py")
    assert file["text"] == AFTER
    team.save_team_file(*worker, "agent.py", BEFORE, file["stamp"], approved=True)
    assert team.team_diff(*worker)["files"] == []
    with pytest.raises(Problem, match="changed"):
        team.save_team_file(*worker, "agent.py", AFTER, file["stamp"], approved=True)


def test_worker_loss_reaps_shell_and_recovers_comparison(console, monkeypatch):
    """Run a real detached command and simulate losing the Bluefold worker."""
    import signal
    import subprocess

    from bluefold import team_store
    from bluefold.engine.files import read_json

    worker = console.worker()
    preview = team.team_diff(*worker)
    # The test adapter has already dispatched a turn. For this command use
    # the production dispatcher and read the process identity from its own file.
    monkeypatch.setattr(tasks, "begin", _REAL_BEGIN)
    monkeypatch.setattr(tasks, "raw", _REAL_RAW)
    ready = console.root.parent / "started"
    later = console.root.parent / "unexpected"
    command = f"echo ready > '{ready}'; sleep 1; echo survived > '{later}'"
    team.team_terminal(*worker, command, compare=True, stamp=preview["stamp"], approved=True)
    private = team_store.load(*console.key)["workers"][0]
    job = private["terminalJob"]
    for _ in range(160):
        if ready.exists():
            break
        time.sleep(.05)
    assert ready.exists()
    status = read_json(tasks.place(job) / "status.json")
    pid = status["worker"]
    assert pid > 1 and pid != os.getpid()
    assert str(job) in subprocess.check_output(["ps", "-ww", "-p", str(pid), "-o", "command="]).decode()
    os.kill(pid, signal.SIGKILL)
    for _ in range(100):
        if not console.status()["terminal"]["running"]:
            break
        time.sleep(.05)
    assert not console.status()["terminal"]["running"]
    assert git(console.root, "worktree", "list", "--porcelain").count("worktree ") == 2
    time.sleep(1.1)
    assert not later.exists()


def test_reuse_only_within_the_same_project_and_checkout(console):
    worker = console.worker()
    stamp = team.team_diff(*worker)["stamp"]
    cmd = "echo sensitive-output; grep -q 'limit = 2' agent.py"
    team.team_terminal(*worker, cmd, compare=True, stamp=stamp, approved=True)
    console.run()
    assert team.team_check_history(*console.key) == []
    console.request["goal"] = "Another goal"
    console.start()
    records = team.team_check_history(*console.key)
    record, = records
    assert record["command"] == cmd and record["baseline"] == 1 and record["candidate"] == 0
    assert "output" not in record
    other = console.root.parent / "different"
    other.mkdir()
    console.request["project"] = str(other)
    console.project = str(other)
    console.start()
    assert team.team_check_history(*console.key) == []
