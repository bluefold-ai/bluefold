"""Approved foreground services in the real checkout, independent of agent turns."""

import re
import shutil
import time
from pathlib import Path
from uuid import uuid4

from . import agents, code_files, project_commands, project_ports, team_terminal
from .agent_preview import CREDENTIAL
from .engine import Problem, tasks
from .engine.api import call
from .engine.files import digest, home, locked, read_json, write_json
from .team_plan import approved_only, project_path, require_stamp

tasks.WORK["project_run"] = __name__
_CHANGED = "The project or command changed. Review it again before starting."
_ANSI = re.compile(r"\x1b(?:\[[0-?]*[ -/]*[@-~]|\][^\x07]*(?:\x07|$))")
_SECRET = re.compile(r"(?i)(?:\b(?:bearer|cookie|authorization)\b|://[^/\s]+:[^/\s]+@|(?:key|token|secret|password|passwd)\s*[:=])")


def _record(root):
    return home() / "project-runs" / (digest(root) + ".json")


def _job(id):
    if not isinstance(id, str) or not re.fullmatch("project_run-[a-f0-9]{32}", id):
        raise Problem("Choose a project run.", "not_found")
    return tasks.place(id)


def _status(record):
    folder = _job(record["id"])
    status = tasks.raw(record["id"])
    running = status["state"] not in tasks.ENDED
    snapshot = read_json(folder / "service.json", {})
    ports = snapshot.get("ports") if running else []
    state = status["state"]
    if running:
        state = "stopping" if (folder / "cancel").exists() else "listening" if ports else "running" if snapshot else "starting"
    elif state == "cancelled":
        state = "stopped"
    return dict(**record, state=state, active=running, ports=ports, startedAt=status["startedAt"], endedAt=status["endedAt"],
                output=snapshot.get("output", ""), exitCode=snapshot.get("exitCode"),
                problem=status["reason"] if state == "failed" else None)


@call
def project_run_status(project=None, root=None, id=None):
    """A task-center click can reopen a specific run without exposing logs in the task list."""
    if id is not None:
        record = read_json(_job(id) / "location.json")
        if not record or record["id"] != id:
            raise Problem("This project run is no longer available.", "not_found")
        return _status(record)
    if not isinstance(root, str) or not root or not root.isprintable():
        return None
    record = read_json(_record(str(Path(root).expanduser().resolve())))
    if not record or record["project"] != project_path(project):
        return None
    return _status(record)


def _stamp(project, plan, previous, command, directory):
    return digest([project, plan["fingerprint"], previous, command, directory])


@call
def project_run_preview(project, root, command=None):
    """Inspect launch files locally. Bind each approval to exactly one option and run generation."""
    owner = project_path(project)
    plan = project_commands.inspect(root)
    previous = read_json(_record(plan["root"]), {})
    if previous and _status(previous)["active"]:
        raise Problem("This folder is already running. Open it in the task center.", "not_ready")
    if command is not None:
        project_commands.resolve(plan, command, ".")
        plan["options"] = [dict(command=command, directory=".", script="", missing=False)]
    for entry in plan["options"]:
        if command is None and not (entry.get("setup") or entry["missing"] or plan["scheduler"]):
            # A window can recognize a user-selected launcher across runs. The
            # actual start still needs a fresh, single-use stamp every time.
            entry["permission"] = digest([owner, plan["fingerprint"], entry["command"], entry["directory"]])
        entry["stamp"] = _stamp(owner, plan, previous.get("id"), entry["command"], entry["directory"])
    return dict(root=plan["root"], options=plan["options"], scheduler=plan["scheduler"])


@call
def start_project_run(project, root, command, directory, stamp, approved=False):
    approved_only(approved)
    owner = project_path(project)
    root = str(code_files._root(root, selecting=True))
    path = _record(root)
    with locked(path.with_suffix(".lock")):
        previous = read_json(path, {})
        if previous and _status(previous)["active"]:
            raise Problem("This folder is already running. Stop it before starting again.", "not_ready")
        plan = project_commands.inspect(root)
        if plan["root"] != root or require_stamp(stamp) != _stamp(owner, plan, previous.get("id"), command, directory):
            raise Problem(_CHANGED, "changed")
        project_commands.resolve(plan, command, directory)
        id = "project_run-" + uuid4().hex
        record = dict(id=id, project=owner, root=root, command=command, directory=directory)
        folder = _job(id)
        folder.mkdir(mode=0o700, parents=True)
        write_json(folder / "location.json", record)
        tasks.begin("project_run", about={}, args=dict(root=root, command=command, directory=directory,
                    fingerprint=plan["fingerprint"]), id=id, reason="Starting project")
        write_json(path, record)
        return _status(record)


@call
def stop_project_run(id):
    folder = _job(id)
    record = read_json(folder / "location.json")
    if not record or record.get("id") != id:
        raise Problem("Choose a project run.", "not_found")
    if _status(record)["active"]:
        (folder / "cancel").touch()
    return _status(record)


def _clean(text):
    text = _ANSI.sub("", text).replace("\r", "\n")
    lines = ["[redacted]" if CREDENTIAL.search(line) or _SECRET.search(line) else agents.scrub(line)
             for line in text.splitlines()]
    return "\n".join(lines)[-32768:]


def _diagnosis(code, output):
    if re.search(r"EADDRINUSE|address already in use|port .+ in use", output, re.I):
        return "The port is in use. Stop the other service or choose another port."
    if re.search(r"ModuleNotFoundError|Cannot find (?:module|package)|command not found|: not found|No module named", output, re.I):
        return "A dependency or executable is missing. Check the project environment and installed packages."
    if re.search(r"ECONNREFUSED|connection refused", output, re.I):
        return "A connection was refused. Check the required services and their ports."
    return f"The project exited with code {code}. Check the last lines of output."


def work(task, root, command, directory, fingerprint):
    task.check()
    plan = project_commands.inspect(root)
    if plan["fingerprint"] != fingerprint:
        raise Problem(_CHANGED, "changed")
    argv, cwd = project_commands.resolve(plan, command, directory)
    if "/" not in argv[0] and not shutil.which(argv[0]):
        raise Problem(f"Cannot find {argv[0]} on PATH. Check the project environment and restart Yoomi.")
    snapshot = dict(ports=[], output="")
    log = task.folder / "service.json"
    pending = ""
    next_scan = next_write = 0.0
    last = None

    def publish(output):
        nonlocal pending
        pending = output

    def tick(group):
        nonlocal next_scan, next_write, last
        now = time.monotonic()
        if now < next_write:
            return
        next_write = now + .4
        if now >= next_scan:
            snapshot["ports"] = project_ports.listeners(group)
            task.tell(reason="Listening on port " + str(snapshot["ports"][0]) if snapshot["ports"] else "Project running")
            next_scan = now + 2
        if last != (pending, snapshot["ports"]):
            snapshot["output"] = _clean(pending)
            write_json(log, snapshot)
            last = (pending, snapshot["ports"])

    try:
        result = team_terminal._command(argv, cwd, task.check, publish, service_tick=tick)
        snapshot["exitCode"] = result["code"]
    finally:
        snapshot.update(output=_clean(pending), ports=[])
        write_json(log, snapshot)
    if snapshot["exitCode"]:
        raise Problem(_diagnosis(snapshot["exitCode"], snapshot["output"]), "tool_failed")
    return dict(exitCode=0)
