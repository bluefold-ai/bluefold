"""Local, explicitly approved commands. Paired checks run on two fresh checkouts."""

import json
import os
import signal
import subprocess
import sys
import time
from contextlib import contextmanager, suppress
from pathlib import Path

from . import team_git, team_trials
from .engine import Problem, tasks
from .engine.files import now
from .team_store import changes, event, load, member, record_comparison, transaction

_LIMIT = 32768


def _command(command, tree, check, publish, *, limit=_LIMIT, service_tick=None):
    env = {name: os.environ[name] for name in ("HOME", "PATH", "LANG", "TMPDIR", "USER", "SHELL") if name in os.environ}
    env.update(PYTHONDONTWRITEBYTECODE="1", TERM="dumb", NO_COLOR="1")
    if service_tick:
        env.update(BROWSER="none", PYTHONUNBUFFERED="1")
    check()
    start = time.monotonic()
    helper = Path(__file__).resolve().with_name("team_shell.py")
    proc = subprocess.Popen([sys.executable, "-I", "-S", str(helper)], cwd=tree, env=env, start_new_session=True,
                            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    buf = b""
    try:
        proc.stdin.write((json.dumps(command) + "\n").encode())
        proc.stdin.flush()
        fd = proc.stdout.fileno()
        os.set_blocking(fd, False)
        while True:
            check()
            if not service_tick and time.monotonic() - start >= 180:
                raise Problem("Command exceeded three minutes and was stopped.", "timeout")
            done = proc.poll() is not None
            output = b""
            for _ in range(32):
                try:
                    chunk = os.read(fd, _LIMIT)
                except BlockingIOError:
                    break
                if not chunk:
                    break
                output = (output + chunk)[-limit:]
            if output:
                buf = (buf + output)[-limit:]
                if publish:
                    publish(buf.decode("utf-8", "replace"))
            if done:
                return dict(code=proc.returncode, output=buf.decode("utf-8", "replace"),
                            seconds=round(time.monotonic() - start, 3))
            if service_tick:
                service_tick(proc.pid)
            time.sleep(.1)
    finally:
        if service_tick and proc.poll() is None:
            # Give foreground servers time to release ports before reaping the group.
            with suppress(ProcessLookupError, subprocess.TimeoutExpired):
                os.killpg(proc.pid, signal.SIGTERM)
                proc.wait(timeout=2)
        with suppress(ProcessLookupError):
            os.killpg(proc.pid, signal.SIGKILL)
        proc.wait()
        proc.stdout.close()
        proc.stdin.close()


@contextmanager
def checkout(session, row, task, name):
    """Track each disposable worktree so recovery can clean it after process loss."""
    fresh = str(Path(row["tree"]).parent / (task.id + "-" + name))
    with transaction(session["project"], session["id"], recover=False) as active:
        member(active, row["id"]).setdefault("scratch", []).append(Path(fresh).name)
    team_git.create(session["root"], session["head"], fresh)
    try:
        yield fresh
    finally:
        team_git.remove(session["root"], fresh)
        with transaction(session["project"], session["id"], recover=False) as active:
            member(active, row["id"])["scratch"].remove(Path(fresh).name)


def checked_runs(session, row, task, command, check, publish, stamp, *, compare=True, stage=None):
    """Reproduce only the reviewed Git patch on disposable checkouts."""
    head = session["head"]
    tree = row["tree"]
    preview = team_git.diff(tree, head)
    if stamp != preview["stamp"]:
        raise Problem("The reviewed diff changed. Compare again.", "changed")
    patch = team_git.read(tree, preview["files"]) if preview["files"] else {}
    if preview != team_git.diff(tree, head):
        raise Problem("The reviewed diff changed. Compare again.", "changed")
    results = dict(stamp=preview["stamp"], command=command, at=now())
    for name in (("baseline", "candidate") if compare else ("candidate",)):
        check()
        if stage:
            stage(name)
        with checkout(session, row, task, name) as fresh:
            if name == "candidate" and patch:
                team_git.edit(fresh, patch)
                if team_git.diff(fresh, head)["diff"] != preview["diff"]:
                    raise Problem("Could not reproduce this diff. Check the selected files.", "changed")
            if not stage:
                task.tell(reason=f"Checking {name}")
                publish("Running " + name + "…")
            results[name] = _command(command, fresh, check, publish)
    if team_git.diff(tree, head)["stamp"] != preview["stamp"]:
        raise Problem("The worktree changed during the check. Compare again.", "changed")
    if compare and (evidence := team_trials.paired_evidence(results["baseline"], results["candidate"])):
        results["evidence"] = evidence
    return results


def run(task, project, id, worker):
    def check():
        task.check()
        row = member(load(project, id), worker)
        if row["terminalJob"] != task.id or row["terminalStop"]:
            raise tasks.Cancelled

    def publish(text):
        with transaction(project, id, recover=False) as session:
            row = member(session, worker)
            if row["terminalJob"] != task.id:
                raise tasks.Cancelled
            row["terminal"]["output"] = text

    result = comparison = experiment = None
    reason = "Command interrupted"
    try:
        session = load(project, id)
        row = member(session, worker)
        check()
        terminal = row["terminal"]
        command = terminal["command"]
        if terminal.get("loop"):
            from . import team_loop

            experiment = row["loop"]
            result, reason = team_loop.run(session, row, task, check)
        elif "stamp" in terminal:
            comparison = checked_runs(session, row, task, command, check, publish, terminal["stamp"])
            result = comparison["candidate"]
            reason = f"Baseline exit {comparison['baseline']['code']} · Candidate exit {result['code']}"
        else:
            team_git.list_files(row["tree"])  # Verify worktree ownership before spawning.
            result = _command(command, row["tree"], check, publish)
            reason = f"Command exited with code {result['code']}"
    except tasks.Cancelled:
        reason = "Command stopped"
        raise
    except (Problem, OSError) as error:
        reason = str(error)
        raise
    finally:
        with transaction(project, id, recover=False) as session:
            row = member(session, worker)
            if row["terminalJob"] == task.id:
                row["terminal"].update(running=False, **(result or {}))
                if row["terminal"].get("loop"):
                    if experiment:
                        row["loop"] = experiment
                    if not result:
                        row["loop"].update(state="stopped" if row["terminalStop"] else "failed", reason=reason, winner=None)
                    elif experiment:
                        event(row, "experiment", team_loop.report(experiment))
                if not result:
                    row["terminal"]["output"] += "\n" + reason
                if comparison:
                    record_comparison(session, row, comparison)
                event(row, "output" if result else "error", reason)
                changes(session, row)
