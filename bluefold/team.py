"""Review, dispatch and manage isolated Codex and Claude Code assignments."""

import re
from contextlib import suppress
from pathlib import Path
from uuid import uuid4

from . import team_explore, team_git, team_manager, traces
from .engine import Problem, tasks
from .engine.api import call
from .engine.files import digest, locked, now
from .team_plan import (
    approved_only,
    profile_for,
    references,
    require_stamp,
    review,
    team_plan,
)
from .team_store import (
    ACTIVE,
    busy,
    changes,
    directory,
    event,
    folder,
    history,
    idle,
    inbox_stamp,
    load,
    member,
    save,
    scratch,
    settle,
    summary,
    transaction,
    view,
)


def _launch(session, row, *, terminal=False):
    job = "team-" + uuid4().hex
    if terminal:
        row.update(terminalJob=job, terminalStop=False)
    else:
        row.update(job=job, state="waiting", reason="Starting agent", canSteer=False, stream="")
    save(session)
    try:
        tasks.begin("team", about={"team": session["id"], "worker": row["id"]},
                    args=dict(project=session["project"], id=session["id"], worker=row["id"], terminal=terminal),
                    id=job, reason="Running a command" if terminal else "Starting agent")
    except (OSError, Problem):
        if terminal:
            row["terminal"]["running"] = False
            event(row, "error", "Could not start this command.")
        else:
            settle(row, "failed", "Could not start this worker. Check the project and resume.")


@call
def start_team(project, root, head, goal, area, files, workers, stamp, approved=False, evidence=None, memory=None, context=None, manager=None, includeProject=True):
    approved_only(approved)
    session, preview = review(project, root, head, goal, area, files, workers, require_stamp(stamp), evidence, memory, context, manager, includeProject)
    plan = team_plan(project, root, goal, area)
    session.update(id=uuid4().hex, createdAt=now(), checks=plan["checks"], objective=plan["objective"])
    base = folder(project, session["id"])
    base.mkdir(mode=0o700, parents=True)
    with locked(base.parent / (base.name + ".lock")):
        created = []
        try:
            for row in session["workers"]:
                worker = uuid4().hex
                tree = str(base / worker)
                team_git.create(session["root"], head, tree)
                created.append(tree)
                if team_git.read(tree, files) != preview["sources"]:
                    raise Problem("The checked out files differ from the approved version.", "changed")
                row.update(id=worker, tree=tree, state="waiting", reason="Ready to start", events=[], queue=[],
                           steers=[], stream="", canSteer=False, applied=False, changed=[], terminal=None, job=None,
                           lastRequest=row["instruction"], approvedFiles=digest(preview["sources"]), handoff=None)
                event(row, "user", row["instruction"])
        except (Problem, OSError):
            for tree in created:
                with suppress(Problem, OSError):
                    team_git.remove(session["root"], tree)
            with suppress(OSError):
                base.rmdir()
            raise
        if manager is not None:
            team_manager.start(session)
        else:
            for row in session["workers"]:
                _launch(session, row)
        save(session)
    return view(session)


@call
def team_list(project):
    result = []
    for base in directory(project).glob("*/session.json"):
        try:
            with transaction(project, base.parent.name, update=False) as session:
                result.append(summary(session))
        except Problem as error:
            if error.code != "not_found":
                raise
    return sorted(result, key=lambda item: item["updatedAt"], reverse=True)


@call
def team_status(project, id):
    with transaction(project, id, update=False) as session:
        # A user can also edit a private checkout outside Yoomi. Refresh evidence on
        # reconnect without persisting changes to the conversation or its timestamp.
        if not session.get("manager", {}).get("job") and not any(map(busy, session["workers"])):
            for row in session["workers"]:
                if session.get("manager") or row.get("comparisons") or any(e.get("diffStamp") or e.get("compareCommand") for e in row["events"]):
                    changes(session, row)
        return view(session)


@call
def team_check_history(project, id):
    """Offer commands from previous goals in this exact project and source checkout."""
    current = load(project, id)
    recent = {}
    for path in directory(project).glob("*/session.json"):
        if path.parent.name == id:
            continue
        try:
            other = load(project, path.parent.name)
        except Problem:
            continue  # A deleted or damaged session should not block new checks.
        if other["root"] != current["root"]:
            continue
        for row in other["workers"]:
            for check in row.get("comparisons", []):
                cmd = check["command"]
                if cmd not in recent or recent[cmd]["at"] < check["at"]:
                    recent[cmd] = dict(command=cmd, at=check["at"], goal=other["goal"], head=other["head"],
                                       baseline=check["baseline"]["code"], candidate=check["candidate"]["code"])
    return sorted(recent.values(), key=lambda entry: entry["at"], reverse=True)[:5]


def _handoff(session, row, sender):
    ids = [sender] if isinstance(sender, str) else sender
    workers = session["workers"]
    if (not isinstance(ids, list) or not 0 < len(ids) < len(workers)
            or not all(isinstance(key, str) for key in ids) or len(set(ids)) != len(ids)):
        raise Problem("Choose one or more distinct teammates.")
    parts, scope = [], []
    remaining = 32000
    for key in ids:
        other = member(session, key)
        if other is row:
            raise Problem("Choose another worker to share findings.")
        idle(other, applied=True)
        latest = next((e for e in reversed(other["events"]) if e["type"] == "agent"), None)
        report = latest["text"] if latest else ""
        patch = team_git.diff(other["tree"], session["head"])
        if not report and not patch["diff"]:
            raise Problem("This worker has no findings or changes to share yet.")
        remaining -= len(patch["diff"])
        if remaining < 0:
            raise Problem("The selected diffs exceed 32,000 characters. Choose fewer teammates or send a summary.")
        name = other["role"]
        if any(w is not other and w["role"] == name for w in workers):
            name = f"{workers.index(other) + 1} · {name}"
        parts.append(dict(role=name, text=f"{report}\n{patch['diff']}"))
        # Bind each approved contribution separately, even for identical reports.
        scope.append((key, latest and latest["at"], report, patch["stamp"]))
    return parts, scope


def _context(session, row, sender, tools=None, startup_text=None):
    idle(row)
    profile_for(row)
    sources = team_git.read(row["tree"], session["files"])
    if tools is None:
        tools = row.get("tools", False)
    if type(tools) is not bool or row["queue"] and tools != row.get("tools", False):
        raise Problem("Keep the current tool setting until the queue is empty.", "changed")
    payload = dict(sources=sources, history=history(row), briefing=session.get("briefing", []), tools=tools,
                   queue=row["queue"], queueHeld=bool(row.get("queueHold")))
    if scope := session.get("expertise"):
        role = scope["members"][session["workers"].index(row)]
        if role["status"] != "passed":
            payload["roleCheck"] = role["case"]["title"]
    if tools and session.get("context"):
        payload["references"] = references(row["tree"], session["head"], session["files"], session["context"])
        if digest(payload["references"]) != session["contextStamp"]:
            raise Problem("The approved references changed. Review the project again.", "changed")
    if startup_text and team_explore.startup_goal(startup_text):
        shared = set(sources) | set(payload.get("references", {}))
        extra = team_explore.startup_snapshot(row["tree"], session["head"], shared)
        if extra:
            payload.update(startupFiles=extra, startupRequest=startup_text)
    scope = None
    if sender is not None:
        parts, scope = _handoff(session, row, sender)
        payload["handoffParts"] = parts
        payload["handoff"] = "\n\n".join(f"{part['role']}\n{part['text']}" for part in parts)
    return dict(payload, stamp=digest([session["id"], row["id"], row["binding"], row["state"], inbox_stamp(row), scope, payload]))


@call
def team_context(project, id, worker, fromWorker=None, tools=None, text=None):
    with transaction(project, id, update=False) as session:
        row = member(session, worker)
        if text is not None:
            text = traces.field(text, 4000, "a message", multiline=True)
        preview = _context(session, row, fromWorker, tools, text)
        # Only ordinary continuations may use the Send click as approval. Fail closed for older sessions.
        if text is not None or row["state"] in ("paused", "stopped", "failed"):
            preview["inboxStamp"] = inbox_stamp(row)
            preview["filesChanged"] = digest(preview["sources"]) != row.get("approvedFiles")
            preview["directSend"] = (
                row["state"] in ("done", "paused", "stopped", "failed") and not row["queue"] and not preview["filesChanged"]
                and not preview.get("roleCheck") and not preview.get("startupFiles") and fromWorker is None and preview["tools"] == row.get("tools", False)
                and not any(item["type"] == "experiment" for item in preview["history"][-1:])
            )
        return preview


_QUEUE_ACTIONS = ("edit_queued", "remove_queued", "move_earlier", "move_later", "steer_queued", "hold_queue", "resume_queue")


def _steer(row, text):
    if row["state"] != "running" or not row["canSteer"] or row["steers"]:
        raise Problem("Live steering is unavailable. Queue this for the next turn.", "not_ready")
    row["steers"].append(dict(id=uuid4().hex, text=text, at=now()))


def _change_queue(row, action, position, text):
    queue = row["queue"]
    if row["state"] in ("pausing", "stopping"):
        raise Problem("Wait for the worker to stop.", "not_ready")
    if action in ("hold_queue", "resume_queue"):
        if not queue:
            raise Problem("There are no queued messages.", "changed")
        if action == "hold_queue":
            # Stop automatic dispatch under the same lock used to start the next turn.
            # A disconnected editor cannot accidentally release a message.
            if row.get("queueHold"):
                raise Problem("The queue is already on hold.", "changed")
            row["queueHold"] = uuid4().hex
        else:
            if not row.get("queueHold") or row["state"] not in ("running", "waiting"):
                raise Problem("Review the next queued message before starting a new turn.", "changed")
            row.pop("queueHold")
        return
    if type(position) is not int or not 0 <= position < len(queue):
        raise Problem("Choose a queued message.")
    if action == "edit_queued":
        queue[position] = text
    elif action in ("move_earlier", "move_later"):
        target = position + (-1 if action == "move_earlier" else 1)
        if not 0 <= target < len(queue):
            raise Problem("Choose a position within this queue.")
        queue.insert(target, queue.pop(position))
    else:
        if action == "steer_queued":
            # One transaction. An unavailable provider leaves the queue intact.
            _steer(row, queue[position])
        queue.pop(position)


@call
def team_manager_control(project, id, action, stamp, text="", approved=False):
    with transaction(project, id) as session:
        team_manager.control(session, action, stamp, text, approved)
    return view(session)


@call
def team_control(project, id, worker, action, text="", approved=False, stamp=None, fromWorker=None, position=None, submissionId=None, tools=None,
                 includeStartup=False):
    with transaction(project, id) as session:
        row = member(session, worker)
        state = row["state"]
        if row.get("deferred"):
            raise Problem("This member is waiting for teammates.", "not_ready")
        if fromWorker is not None and action != "send":
            raise Problem("Teammate results can only accompany a new message.")
        if type(includeStartup) is not bool or includeStartup and action != "send":
            raise Problem("Startup files can only accompany a new message.")
        if action in ("steer", "queue", "send", "resume", "edit_queued", "steer_queued", "resume_queue", "send_next"):
            approved_only(approved)
            if action in ("steer", "queue", "send", "edit_queued"):
                text = traces.field(text, 4000, "a message", multiline=True)
        if submissionId is not None:
            if action not in ("steer", "queue", "send") or not isinstance(submissionId, str) or not re.fullmatch("[a-f0-9]{32}", submissionId):
                raise Problem("Choose a valid message ID.")
            if submissionId in row.get("recentSubmissions", ()):
                raise Problem("Yoomi already received this message. Check the conversation or queue.", "changed")
        if action in _QUEUE_ACTIONS or (submissionId is not None and action != "send") or (
                stamp is not None and action in ("steer", "queue", "discard_queue", "stop", "pause")):
            if require_stamp(stamp) != inbox_stamp(row):
                raise Problem("The turn or queue changed. Review the current messages and try again.", "changed")
        if submissionId is not None:
            # Save the local receipt in the same transaction as the message. It doesn't confirm provider delivery.
            row["recentSubmissions"] = [*row.get("recentSubmissions", ()), submissionId][-8:]
        if action in ("send", "resume", "send_next", "steer", "queue", "pause", "stop"):
            team_manager.intervene(session)
        if action == "clear_check_permissions":
            row.pop("allowedChecks", None)
        elif action in ("approve_tool", "allow_task_check", "decline_tool"):
            from .team_tools import decide

            allow = action != "decline_tool"
            if allow:
                approved_only(approved)
            decide(session, row, require_stamp(stamp), allow, remember=action == "allow_task_check")
        elif action in _QUEUE_ACTIONS:
            _change_queue(row, action, position, text)
        elif action in ("steer", "queue"):
            if state not in ("waiting", "running"):
                raise Problem("This turn ended. Review a follow-up instead.", "not_ready")
            if len(row["steers"]) + len(row["queue"]) >= 8:
                raise Problem("Wait for a message to finish before adding more.")
            if action == "steer":
                _steer(row, text)
            else:
                row["queue"].append(text)
        elif action == "discard_queue":
            row["queue"] = []
        elif action in ("stop", "pause"):
            if state not in ACTIVE or state == "stopping":
                raise Problem("This worker is no longer running.", "not_ready")
            if action == "stop":
                row.update(state="stopping", reason="Stopping", canSteer=False, queue=[])
            else:
                row.update(state="pausing", reason="Pausing", canSteer=False)
        elif action == "stop_terminal":
            if not row["terminal"] or not row["terminal"]["running"]:
                raise Problem("The command already finished.")
            row["terminalStop"] = True
        elif action in ("send", "resume", "send_next"):
            preview = _context(session, row, fromWorker, tools, text if includeStartup else None)
            if preview["stamp"] != require_stamp(stamp):
                raise Problem("The conversation or files changed. Review again.", "changed")
            if action == "resume":
                if state not in ("paused", "failed", "stopped"):
                    raise Problem("Choose a paused, failed or stopped worker to resume.")
                event(row, "system", "Resuming from saved messages and files.")
            else:
                if action == "send_next":
                    if not row["queue"]:
                        raise Problem("Choose a queued message without a handoff.")
                    text = row["queue"].pop(0)
                    row.pop("queueHold", None)
                row.update(lastRequest=text, handoff=preview.get("handoff"))
                if fromWorker is not None:
                    event(row, "system", "Included findings from " + ", ".join(part["role"] for part in preview["handoffParts"]))
                event(row, "user", text)
            if startup := preview.get("startupFiles"):
                row["startup"] = dict(paths=list(startup), stamp=digest(startup))
            else:
                row.pop("startup", None)
            row.update(approvedFiles=digest(preview["sources"]), tools=preview["tools"], inboxVersion=uuid4().hex)
            row.pop("reviewPass", None)
            _launch(session, row)
        else:
            raise Problem("Unknown team action.")
        if not row["queue"]:
            row.pop("queueHold", None)
        elif row.get("queueHold") and action in _QUEUE_ACTIONS and action != "hold_queue":
            # Let the edit outlive a completed turn, but never follow a different card.
            row["queueHold"] = uuid4().hex
        if action in _QUEUE_ACTIONS or action in ("queue", "steer", "discard_queue"):
            row["inboxVersion"] = uuid4().hex
    return view(session)


@call
def team_files(project, id, worker):
    with transaction(project, id, update=False) as session:
        return team_git.list_files(member(session, worker)["tree"])


def _file(row, path):
    text = team_git.read(row["tree"], [path])[path]
    return dict(text=text, stamp=digest([row["id"], path, text]))


@call
def team_file(project, id, worker, path):
    with transaction(project, id, update=False) as session:
        row = member(session, worker)
        if path in session.get("context", []):
            text = team_git.read_head(row["tree"], session["head"], [path])[path]
            return dict(text=text, stamp=digest([row["id"], path, text]))
        return _file(row, path)


@call
def save_team_file(project, id, worker, path, text, stamp, approved=False):
    approved_only(approved)
    with transaction(project, id) as session:
        row = member(session, worker)
        idle(row)
        if path in session.get("context", []):
            raise Problem("This reference is read only. Start a new plan to change the edit scope.")
        if _file(row, path)["stamp"] != require_stamp(stamp):
            raise Problem("This file changed. Reload it before saving.", "changed")
        team_git.edit(row["tree"], {path: text})
        changes(session, row)
        event(row, "system", "Saved " + path)
        return _file(row, path)


@call
def team_diff(project, id, worker):
    with transaction(project, id, update=False) as session:
        return team_git.diff(member(session, worker)["tree"], session["head"])


@call
def team_patch(project, id, worker, action, stamp, approved=False):
    approved_only(approved)
    with transaction(project, id) as session:
        row = member(session, worker)
        idle(row, applied=True)
        require_stamp(stamp)
        if action == "apply" and not row["applied"]:
            team_git.apply(session["root"], row["tree"], session["head"], stamp)
            row.update(applied=True, appliedStamp=stamp)
            event(row, "system", "Applied changes to the project.")
        elif action == "undo" and row["applied"] and row["appliedStamp"] == stamp:
            team_git.undo(session["root"], row["tree"], session["head"], stamp)
            row.update(applied=False)
            event(row, "system", "Undid these changes in the project.")
        else:
            raise Problem("The change no longer matches this action. Review it again.", "changed")
    return view(session)


@call
def team_terminal(project, id, worker, command, approved=False, compare=False, stamp=None):
    approved_only(approved)
    command = traces.field(command, 2000, "a local command", multiline=True)
    with transaction(project, id) as session:
        row = member(session, worker)
        idle(row)
        row["terminal"] = dict(running=True, code=None, output="", command=command)
        if compare:
            diff = team_git.diff(row["tree"], session["head"])
            if not diff["files"] or diff["stamp"] != require_stamp(stamp):
                raise Problem("Review the changes again before comparing.", "changed")
            row["terminal"]["stamp"] = stamp
        event(row, "command", command)
        _launch(session, row, terminal=True)
    return view(session)


@call
def archive_team(project, id, approved=False):
    approved_only(approved)
    base = folder(project, id)
    with locked(base.parent / (id + ".lock")):
        session = load(project, id)
        if session.get("manager", {}).get("job"):
            raise Problem("Stop the manager before deleting this team.", "not_ready")
        for row in session["workers"]:
            idle(row, applied=True)
        trees = []
        for row in session["workers"]:
            tree = Path(row["tree"])
            if tree.exists() or tree.is_symlink():
                trees.append(tree)
            trees.extend(scratch(row))
        if set(base.iterdir()) - {base / "session.json", *trees}:
            raise Problem(f"Check unexpected files in {base} before deleting this team.", "changed")
        team_git.remove_all(session["root"], trees)
        (base / "session.json").unlink()
        with suppress(OSError):
            base.rmdir()
    return True


@call
def team_activity(project, ids):
    """Resolve task handles locally, without copying chats, inputs or output to the global inbox."""
    from . import projects
    from .team_plan import project_path
    from .team_store import active_tool

    current = project_path(project)
    if (not isinstance(ids, list) or len(ids) > 128
            or any(not isinstance(key, str) or not re.fullmatch("[a-f0-9]{32}", key) for key in ids)):
        raise Problem("Choose saved teams to inspect.")
    unresolved, rows = set(ids), []
    for owner in dict.fromkeys([current, *projects.known()]):
        if not unresolved:
            break
        try:
            base = directory(owner)
        except Problem:
            continue
        if not base.is_dir():
            continue
        for key in list(unresolved):
            if not (base / key / "session.json").is_file():
                continue
            try:
                session = load(owner, key)
            except Problem:
                continue
            unresolved.remove(key)
            if m := session.get("manager"):
                rows.append(dict(project=owner, id=key, worker="manager", area=session["area"], pane="Conversation",
                                 role="Yoomi Manager", phase=m["reason"] if owner == current else m["phase"],
                                 approval=None, expiresAtMs=None))
            for row in session["workers"]:
                tool = active_tool(row)
                terminal = row["terminal"] or {}
                reviewing = row["state"] == "running" and tool and tool["state"] == "pending"
                phase = "Experiment" if terminal.get("loop") else "Terminal"
                pane = ("Optimize" if terminal.get("loop") else "Terminal") if terminal.get("running") else "Conversation"
                rows.append(dict(project=owner, id=key, worker=row["id"], area=session["area"], pane=pane,
                                 role=row["role"] if owner == current else "Team task",
                                 phase=phase if terminal.get("running") else "Command approval" if reviewing else
                                 row["reason"] if owner == current and row["state"] in ACTIVE else row["state"],
                                 approval=tool["id"] if reviewing else None,
                                 expiresAtMs=tool["expiresAtMs"] if reviewing else None))
    return rows
