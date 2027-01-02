"""Work that goes on when its caller closes: installing, downloading, answering, counting.

Each task is a folder in $BLUEFOLD_HOME/tasks, and one detached process that holds a lock in it. The lock tells every
other process whether the work is still going on.
"""

import contextlib
import datetime
import errno
import importlib
import os
import shutil
import signal
import subprocess
import sys
import time
import traceback
import uuid
from contextvars import ContextVar
from pathlib import Path

from ..task_notifications import notify
from . import Problem
from .files import home, is_locked, locked, now, processes, read_json, write_json

ENDED = ("done", "failed", "cancelled")
SHOWN = ("id", "kind", "state", "reason", "code", "detail", "link", "done", "total", "unit", "startedAt", "endedAt", "about", "result")
# What does the work of each kind: work() in one of our modules. With a dot in it, a name is the full name of a module,
# so that other programs can add kinds of their own.
WORK = {"team": "bluefold.team_worker", "install": "tools", "download": "models", "answer": "answers", "count": "ask", "ask": None}
LOST = "Its process disappeared. Start it again and it carries on"
_IN_WORKER = ContextVar("in_worker", default=False)


class Cancelled(Exception):
    pass


def place(id):
    if not id or id != Path(id).name or id.startswith("."):
        raise Problem(f"Not a task: {id}", "not_found")
    return home() / "tasks" / id


def alive(id, kind):
    return is_locked(home() / "asking.lock" if kind == "ask" else place(id) / "alive")


def raw(id):
    """The task's status. A task whose process is gone is written down as interrupted."""
    folder = place(id)
    status = read_json(folder / "status.json")
    if status is None:
        raise Problem(f"No task called {id}", "not_found")
    if status["state"] in ENDED or alive(id, status["kind"]):
        return status
    with locked(home() / "tasks" / f".{id}.lock"):
        status = read_json(folder / "status.json") or status
        if status["state"] in ENDED or alive(id, status["kind"]):
            return status
        end_group(status.get("worker"))
        if (folder / "cancel").exists():
            status.update(state="cancelled", code="cancelled", reason="Cancelled by you")
        else:
            status.update(state="failed", code="interrupted", reason=LOST)
        status["endedAt"] = now()
        write_json(folder / "status.json", status)
    notify(status)
    return status


def view(id):
    status = raw(id)
    return {k: status.get(k) for k in SHOWN}


def end_group(group, spare=None, wait=5):
    """End what a worker started. While the group exists, its number is not given to anyone else."""
    if not group:
        return
    ours = [p for p in processes(group) if p[0] != spare]
    if not any(str(home()) in c or "run.sh" in c or "bluefold.engine" in c for _, _, c in ours):
        return
    for sig, seconds in ((signal.SIGTERM, wait), (signal.SIGKILL, 2)):
        for pid, _, _ in ours:
            with contextlib.suppress(ProcessLookupError, PermissionError):
                os.kill(pid, sig)
        end = time.monotonic() + seconds
        while time.monotonic() < end:
            ours = [p for p in processes(group) if p[0] != spare]
            if not ours:
                return
            time.sleep(0.1)


def write_new(id, kind, about, args, total=None, unit=None, reason="Starting"):
    folder = place(id)
    folder.mkdir(parents=True, mode=0o700, exist_ok=True)
    for old in ("cancel", "log.txt"):
        (folder / old).unlink(missing_ok=True)
    write_json(folder / "request.json", args)
    write_json(folder / "status.json", dict(
        id=id, kind=kind, state="waiting", reason=reason, code=None, detail=None, link=None, done=None, total=total, unit=unit,
        nested=_IN_WORKER.get(),  # One notification for the parent, not its downloads or tool installs.
        startedAt=now(), endedAt=None, about=about, result=None, module=WORK[kind],  # the worker is a new process and may not know this kind
    ))
    return folder


def begin(kind, about, args, id=None, **shown):
    """Start a task, or return the same one if it is already going on."""
    tidy()
    id = id or f"{kind}-{uuid.uuid4().hex[:10]}"
    with contextlib.suppress(Problem):
        raw(id)  # settle an old one first
    with locked(home() / "tasks" / f".{id}.lock"):
        status = read_json(place(id) / "status.json")
        if status and status["state"] not in ENDED and alive(id, kind):
            return {k: status.get(k) for k in SHOWN}
        folder = write_new(id, kind, about, args, **shown)
        detach(["bluefold.engine.tasks", id], folder / "log.txt", lambda: alive(id, kind) or read_json(folder / "status.json")["state"] in ENDED)
    return view(id)


def detach(module, log, ready):
    """Start one of our own modules in a session of its own and wait until it has taken over."""
    with open(log, "a") as out:
        child = subprocess.Popen(
            [sys.executable, "-m", *module], start_new_session=True, stdin=subprocess.DEVNULL, stdout=out, stderr=out,
            cwd="/", env={**os.environ, "BLUEFOLD_HOME": str(home())},
        )
    end = time.monotonic() + 20
    while time.monotonic() < end and not ready() and child.poll() is None:
        time.sleep(0.03)
    if not ready():
        raise Problem("Yoomi could not start its helper process", "tool_failed", detail="\n".join(Path(log).read_text(errors="replace").splitlines()[-6:]))


def wait_for(id, seconds=0):
    end = time.monotonic() + (seconds or 0)
    while True:
        status = view(id)
        left = end - time.monotonic()
        if status["state"] in ENDED or left <= 0:
            return status
        time.sleep(min(0.2, left))


def cancel(id):
    status = raw(id)
    if status["state"] in ENDED:
        return view(id)
    (place(id) / "cancel").touch()
    if status["kind"] == "ask":
        with locked(home() / "tasks" / f".{id}.lock"):  # a question behind a long one need not wait for its turn
            status = read_json(place(id) / "status.json")
            if status["state"] == "waiting":
                write_json(place(id) / "status.json", dict(status, state="cancelled", code="cancelled", reason="Cancelled by you", endedAt=now()))
    return wait_for(id, 40)


def listing(kind=None):
    result = []
    for file in (home() / "tasks").glob("*/status.json"):
        with contextlib.suppress(Problem, ValueError):
            status = view(file.parent.name)
            if kind in (None, status["kind"]):
                result.append(status)
    return sorted(result, key=lambda s: s["startedAt"], reverse=True)


def tidy():
    """Questions asked more than a day ago are deleted."""
    old = datetime.datetime.now(datetime.UTC) - datetime.timedelta(days=1)
    for kind in ("ask", "count"):
        for folder in (home() / "tasks").glob(f"{kind}-*"):
            with contextlib.suppress(OSError, ValueError, TypeError, KeyError):
                status = read_json(folder / "status.json")
                if status["state"] in ENDED and datetime.datetime.fromisoformat(status["endedAt"]) < old:
                    shutil.rmtree(folder)
                    (folder.parent / f".{folder.name}.lock").unlink(missing_ok=True)


def failure(e):
    """Any error as plain fields for a status."""
    if isinstance(e, OSError):
        e = os_problem(e)
    if isinstance(e, Problem):
        return dict(reason=str(e), code=e.code, detail=e.detail, link=e.link)
    return dict(reason=f"Something in Yoomi went wrong ({type(e).__name__})", code="tool_failed", detail=traceback.format_exc()[-1500:])


def os_problem(e):
    if e.errno in (errno.ENOSPC, getattr(errno, "EDQUOT", errno.ENOSPC)):
        return Problem("The disk is full. Make some space and start it again", "no_space")
    return Problem(f"{e.strerror or e}: {e.filename}" if e.filename else str(e), "file_error")


class Task:
    """What a worker function gets: a place to write progress, and a way to run a command that can be cancelled."""

    def __init__(self, id):
        self.id, self.folder = id, place(id)
        self.status = read_json(self.folder / "status.json")
        self.written = 0.0

    def tell(self, reason=None, at_once=False, **values):
        if reason:
            values["reason"] = reason
        changed = {k for k, v in values.items() if self.status.get(k) != v}
        self.status.update(values)
        # Counting up is written at most five times a second.
        if changed and (at_once or changed - {"done", "result"} or time.monotonic() - self.written > 0.2):
            write_json(self.folder / "status.json", self.status)
            self.written = time.monotonic()

    def finish(self, **end):
        # A reader can start another task with this ID as soon as it sees the final state.
        remaining = []
        for name in ("request.json", "output.txt"):
            try:
                (self.folder / name).unlink(missing_ok=True)
            except OSError:
                remaining.append(name)
        if remaining:
            end["reason"] += " (could not remove " + ", ".join(remaining) + ")"
        self.tell(**end, endedAt=now(), at_once=True)

    def check(self):
        if (self.folder / "cancel").exists():
            raise Cancelled

    def run(self, command, line=None, tick=None, **options):
        """Run a command. `line` gets every output line. Returns (exit code, last lines)."""
        self.check()
        log = self.folder / "output.txt"
        with log.open("w") as out:
            child = subprocess.Popen(command, stdin=subprocess.DEVNULL, stdout=out, stderr=subprocess.STDOUT, **options)
        last = []
        with log.open(encoding="utf-8", errors="replace") as text:
            rest = ""
            while True:
                ended = child.poll() is not None
                *full, rest = (rest + text.read()).replace("\r", "\n").split("\n")
                for row in full + ([rest] if ended and rest else []):
                    if row.strip():
                        last = [*last[-39:], row]
                        if line:
                            line(row)
                if ended:
                    return child.returncode, last
                if tick:
                    tick()
                if (self.folder / "cancel").exists():
                    end_group(os.getpid(), spare=os.getpid())
                    child.wait()
                    raise Cancelled
                time.sleep(0.1)


def main(id):
    task = Task(id)
    with locked(task.folder / "alive", wait=2) as mark:  # someone may be looking at this very moment
        if not mark or task.status["state"] in ENDED:
            return
        task.tell(state="running", worker=os.getpid(), at_once=True)
        token = _IN_WORKER.set(True)
        try:
            name = task.status.get("module") or WORK[task.status["kind"]]
            module = importlib.import_module(name if "." in name else f"bluefold.engine.{name}")
            result = module.work(task, **read_json(task.folder / "request.json"))
            end = dict(state="done", reason="Done", result=result)
        except Cancelled:
            end = dict(state="cancelled", reason="Cancelled by you", code="cancelled", result=None)
        except Exception as e:  # noqa: BLE001 - whatever happened has to reach the person who is waiting
            end = dict(state="failed", result=None, **failure(e))
        finally:
            _IN_WORKER.reset(token)
        task.finish(**end)
    notify(task.status)


if __name__ == "__main__":
    # As the module itself: under the name __main__, Cancelled would be another class than the one tools.py looks for.
    importlib.import_module("bluefold.engine.tasks").main(sys.argv[1])
