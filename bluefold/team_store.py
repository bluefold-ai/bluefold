"""Project-scoped sessions. Detached workers share a short lock only while committing state."""

import re
from contextlib import contextmanager
from pathlib import Path

from . import team_git
from .engine import Problem, tasks
from .engine.files import digest, home, locked, now, read_json, write_json
from .team_plan import project_path

ACTIVE = ("waiting", "running", "pausing", "stopping")
_PRIVATE = {"binding", "job", "approvedFiles", "handoff", "appliedStamp", "scratch", "lastRequest", "steers",
            "terminalJob", "terminalStop", "diffStamp", "inboxVersion", "startup", "allowedChecks"}


def directory(project):
    return home() / "teams" / digest(project_path(project))


def folder(project, id):
    if not isinstance(id, str) or not re.fullmatch("[a-f0-9]{32}", id):
        raise Problem("Choose a saved team.", "not_found")
    return directory(project) / id


def event(row, kind, text, **fields):
    row["events"].append(dict(type=kind, text=text, at=now(), **fields))


def _activity(row):
    for entry in reversed(row["events"]):
        if entry["type"] == "activity":
            return None if entry.get("endedAt") else entry
        if entry["type"] == "user":
            break


def progress(row, text):
    """One bounded, local-only log per turn, including after steering."""
    activity = _activity(row)
    if activity is None:
        event(row, "activity", text, steps=[])
        activity = row["events"][-1]
    at = now()
    activity.update(text=text, updatedAt=at)
    steps = activity["steps"]
    if not steps or steps[-1]["text"] != text:
        if len(steps) == 32:
            # Retain the initial context step and most recent transitions.
            steps.pop(1)
            activity["omitted"] = activity.get("omitted", 0) + 1
        steps.append(dict(text=text, at=at))
    return activity


def finish_activity(row, state):
    if activity := _activity(row):
        activity.update(endedAt=now(), state=state)


def record_comparison(session, row, comparison):
    row["comparisons"] = [comparison, *row.get("comparisons", [])][:5]
    if remember(session, row, comparison):
        comparison["memorySaved"] = True


def remember(session, row, comparison):
    from . import team_memory

    try:
        return team_memory.record(session, row, comparison)
    except (Problem, OSError) as error:
        event(row, "error", f"Could not save to project memory. {error}")


def history(row):
    """Preview and prompt share the exact same conversation. Never forward shell output."""
    return [dict(type=e["type"], text=e["text"]) for e in row["events"] if e["type"] in ("user", "agent", "steer", "experiment")][-12:]


def member(session, worker):
    for row in session["workers"]:
        if row["id"] == worker:
            return row
    raise Problem("This worker is not part of the selected team.", "not_found")


def busy(row):
    return row["state"] in ACTIVE or bool(row["terminal"] and row["terminal"]["running"])


def idle(row, *, applied=False):
    if busy(row):
        raise Problem("Wait for this worker to finish or stop it first.", "not_ready")
    if row["applied"] and not applied:
        raise Problem("Undo the applied change before editing this worktree.", "not_ready")


def changes(session, row):
    try:
        preview = team_git.diff(row["tree"], session["head"])
        row.update(changed=preview["files"], diffStamp=preview["stamp"])
    except (Problem, OSError):
        row["changed"] = []
        row.pop("diffStamp", None)
        event(row, "system", "Cannot review these files automatically. Inspect the worktree before continuing.")


def active_tool(row):
    last = row["events"][-1] if row["events"] else None
    if last and last["type"] == "tool" and not last.get("endedAt"):
        return last


def settle(row, state, reason):
    finish_activity(row, state)
    if tool := active_tool(row):
        tool.update(state="failed" if state == "failed" else "stopped", endedAt=now(), result=reason)
    row.update(state=state, reason=reason, canSteer=False, stream="", job=None, handoff=None)
    for steer in row["steers"]:
        event(row, "system", "Delivery not confirmed. Check the reply before sending again.\n" + steer["text"], unconfirmed=True)
    row["steers"] = []
    event(row, "error" if state == "failed" else "system", reason)


def _lost(job):
    try:
        return not job or tasks.raw(job)["state"] in tasks.ENDED
    except Problem:
        return True


def scratch(row):
    base = Path(row["tree"]).parent
    for name in row.get("scratch", []):
        if not re.fullmatch(r"team-[a-f0-9]{32}-(baseline|candidate)", name):
            raise Problem("The comparison folder changed.", "changed")
        if (base / name).exists() or (base / name).is_symlink():
            yield base / name


def _recover(session):
    from . import team_manager, team_qualification

    changed = False
    job = session.get("manager", {}).get("job")
    if job and _lost(job):
        team_manager.block(session, "Manager interrupted. Member results are saved.", retry=True)
        changed = True
    for row in session["workers"]:
        if row["state"] in ACTIVE and not row.get("deferred") and _lost(row["job"]):
            team_qualification.interrupt(session, session["workers"].index(row))
            # Never silently repeat a possibly billed or previously completed request.
            settle(row, "failed", "The worker was interrupted. Inspect its files before resuming.")
            team_manager.member_failed(session, "A member was interrupted. Inspect the individual tasks.")
        elif row["terminal"] and row["terminal"]["running"] and _lost(row["terminalJob"]):
            row["terminal"]["running"] = False
            if row["terminal"].get("loop"):
                row["loop"].update(state="failed", reason="Experiment interrupted. Review the finished checks before starting again.")
            event(row, "error", "Terminal interrupted. Check the worktree before running again.")
        else:
            continue
        try:
            for tree in scratch(row):
                team_git.remove(session["root"], tree)
            row["scratch"] = []
        except Problem as error:
            event(row, "error", str(error))
        changes(session, row)
        changed = True
    return changed


def save(session):
    session["updatedAt"] = now()
    write_json(folder(session["project"], session["id"]) / "session.json", session)


def load(project, id):
    parent = folder(project, id)
    session = read_json(parent / "session.json")
    if not session or session["project"] != project_path(project) or session["id"] != id:
        raise Problem("This team is not in the open project.", "not_found")
    for row in session["workers"]:
        if (not re.fullmatch("[a-f0-9]{32}", row["id"]) or Path(row["tree"]) != parent / row["id"]
                or Path(row["tree"]).is_symlink()):
            raise Problem("The location of this worktree changed.", "changed")
    return session


@contextmanager
def transaction(project, id, *, update=True, recover=True):
    base = folder(project, id)
    with locked(base.parent / (id + ".lock")):
        session = load(project, id)
        recovered = recover and _recover(session)
        yield session
        if update or recovered:
            save(session)


def summary(session):
    rows = session["workers"]
    active = sum(busy(row) for row in rows)
    failed = sum(row["state"] == "failed" for row in rows)
    paused = sum(row["state"] == "paused" for row in rows)
    changed = sum(bool(row["changed"]) and not row["applied"] for row in rows)
    reviews = sum(1 for r in rows if (tool := active_tool(r)) and tool["state"] == "pending")
    manager = session.get("manager", {})
    if manager.get("job"):
        active = max(1, active)
    if reviews:
        text = f"{reviews} command{'s' if reviews != 1 else ''} awaiting review"
    elif manager and manager["phase"] not in ("complete", "stopped"):
        text = manager["reason"]
    elif active:
        text = f"{active} of {len(rows)} active"
    elif failed:
        text = f"{failed} failed · Review before resuming"
    elif paused:
        text = f"{paused} paused"
    elif changed:
        checks = [r["comparisons"][0] for r in rows if r["changed"] and not r["applied"] and r.get("comparisons")
                  and r.get("diffStamp") == r["comparisons"][0]["stamp"]]
        if any(c.get("evidence", {}).get("verdict") == "regression" for c in checks):
            text = "Regression detected · Review correctness"
        elif any(c.get("evidence", {}).get("verdict") == "inconclusive" for c in checks):
            text = "Inconclusive comparison · Review cases"
        elif any(c["candidate"]["code"] != 0 for c in checks):
            text = "Candidate check failed · Review output"
        elif len(checks) == changed:
            text = "Checks completed · Review changes"
        else:
            text = "Review changes and run checks"
    elif all(row["applied"] or not row["edit"] for row in rows) and any(row["applied"] for row in rows):
        text = "Changes applied · Verify in your project"
    elif any(row["state"] == "stopped" for row in rows):
        text = "Stopped"
    else:
        text = "Review findings"
    held = sum(len(row["queue"]) for row in rows if row.get("queueHold"))
    if held:
        text += f" · {held} queued on hold"
    return dict(id=session["id"], goal=session["goal"], area=session["area"], root=session["root"],
                count=len(rows), active=active, summary=text, updatedAt=session["updatedAt"])


def inbox_stamp(row):
    # A queued request can begin in the same job. Bind clicks to the inbox
    # the user saw, even if consecutive messages contain identical text.
    return digest([row["id"], row["job"], row.get("inboxVersion"), row["queue"]])


def view(session):
    rows = []
    for row in session["workers"]:
        fields = {k: v for k, v in row.items() if k not in _PRIVATE}
        fields["inboxStamp"] = inbox_stamp(row)
        if row.get("allowedChecks"):
            fields["allowedCheckCount"] = len(row["allowedChecks"])
        fields["patchStamp"] = row.get("diffStamp")
        if row["state"] == "running" and row["job"]:
            # Read the worker clock without making it a conversation update.
            task = read_json(tasks.place(row["job"]) / "status.json") or {}
            if task.get("workerAt"):
                fields["workerAt"] = task["workerAt"]
        if row["steers"]:
            first = row["steers"][0]
            fields.update(canSteer=False, delivery=dict(requestedAt=first.get("at"), sentAt=first.get("sentAt")))
        rows.append(dict(fields, pending=[s["text"] for s in row["steers"]]))
    from . import team_expertise, team_manager

    manager = {"manager": team_manager.public(session)} if session.get("manager") else {}
    if "expertise" in session:
        manager["expertise"] = team_expertise.public(session["expertise"])
    return dict(summary(session), **manager, workers=rows, files=session["files"], context=session.get("context", []), branch=session["branch"], head=session["head"],
                briefing=session.get("briefing", []), objective=session["objective"], checks=session["checks"], createdAt=session["createdAt"])
