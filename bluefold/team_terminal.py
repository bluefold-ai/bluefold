"""Local, explicitly approved commands. Paired checks run on two fresh checkouts."""

import json
import os
import signal
import subprocess
import sys
import time
from contextlib import suppress
from pathlib import Path

from . import team_git
from .engine import Problem, tasks
from .engine.files import now
from .team_store import changes, event, load, member, transaction

_LIMIT = 32768


def _command(command, tree, check, publish):
    env = {name: os.environ[name] for name in ("HOME", "PATH", "LANG", "TMPDIR", "USER", "SHELL") if name in os.environ}
    env.update(PYTHONDONTWRITEBYTECODE="1", TERM="dumb", NO_COLOR="1")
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
            if time.monotonic() - start >= 180:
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
                output = (output + chunk)[-_LIMIT:]
            if output:
                buf = (buf + output)[-_LIMIT:]
                publish(buf.decode("utf-8", "replace"))
            if done:
                return dict(code=proc.returncode, output=buf.decode("utf-8", "replace"),
                            seconds=round(time.monotonic() - start, 3))
            time.sleep(.1)
    finally:
        with suppress(ProcessLookupError):
            os.killpg(proc.pid, signal.SIGKILL)
        proc.wait()
        proc.stdout.close()
        proc.stdin.close()


def _paired(session, row, task, command, check, publish):
    head = session["head"]
    tree = row["tree"]
    preview = team_git.diff(tree, head)
    if row["terminal"]["stamp"] != preview["stamp"]:
        raise Problem("The reviewed diff changed. Compare again.", "changed")
    patch = team_git.read(tree, preview["files"])
    if preview != team_git.diff(tree, head):
        raise Problem("The reviewed diff changed. Compare again.", "changed")
    results = dict(stamp=preview["stamp"], command=command, at=now())
    for name in ("baseline", "candidate"):
        check()
        fresh = str(Path(tree).parent / (task.id + "-" + name))
        with transaction(session["project"], session["id"], recover=False) as active:
            member(active, row["id"]).setdefault("scratch", []).append(Path(fresh).name)
        team_git.create(session["root"], head, fresh)
        try:
            if name == "candidate":
                team_git.edit(fresh, patch)
                if team_git.diff(fresh, head)["diff"] != preview["diff"]:
                    raise Problem("Could not reproduce this diff. Check the selected files.", "changed")
            task.tell(reason=f"Checking {name}")
            publish("Running " + name + "…")
            results[name] = _command(command, fresh, check, publish)
        finally:
            team_git.remove(session["root"], fresh)
            with transaction(session["project"], session["id"], recover=False) as active:
                member(active, row["id"])["scratch"].remove(Path(fresh).name)
    if team_git.diff(tree, head)["stamp"] != preview["stamp"]:
        raise Problem("The worktree changed during the check. Compare again.", "changed")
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

    result = comparison = None
    reason = "Command interrupted"
    try:
        session = load(project, id)
        row = member(session, worker)
        check()
        terminal = row["terminal"]
        command = terminal["command"]
        if "stamp" in terminal:
            comparison = _paired(session, row, task, command, check, publish)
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
                if not result:
                    row["terminal"]["output"] += "\n" + reason
                if comparison:
                    row["comparisons"] = [comparison, *row.get("comparisons", [])][:5]
                event(row, "output" if result else "error", reason)
                changes(session, row)
