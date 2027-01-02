"""Opt-in background investigations of one selected benchmark. Home chat remains single-turn."""

import re
import time
import uuid
from pathlib import Path

from . import agent_loop, agent_tools, agents, platforms, projects, team_runtime, traces
from .agent_preview import CREDENTIAL
from .agent_store import Store
from .engine import Problem, tasks
from .engine.api import call
from .engine.files import digest, home, now

_KIND = "investigation"
tasks.WORK[_KIND] = __name__
_STOPPED = "Investigation stopped. The provider may still bill a request already sent."
_INTERRUPTED = "Investigation interrupted. Saved checks are available. No request was repeated."
_CHANGED = "The approved benchmark or recipient changed. Review a new investigation."


def _id(value):
    if not isinstance(value, str) or not re.fullmatch("[0-9a-f]{32}", value):
        raise Problem("Choose a valid investigation.")
    return value


def _scope(run, project):
    if not isinstance(run, str) or not re.fullmatch("example|benchmark-[0-9a-f]{32}", run):
        raise Problem("Choose an inference benchmark.")
    if project is None and run == "example":
        return None
    if (not isinstance(project, str | Path) or str(project) not in projects.known()
            or not Path(project).is_absolute() or Path(project).is_symlink()):
        raise Problem("Open the project containing this benchmark.", "not_found")
    return str(project)


def _recipient(agent, model, effort, account, target):
    agents._preference(agent, model, effort)
    target = target or agents.wanted(agent, model, effort)
    if target.get("address") and not (model or target.get("model")):
        raise Problem("Choose a model for this investigation before reviewing the request.")
    profile = agents.active_profile(agent)
    if account is not None and (not profile or profile.id != account):
        raise Problem("The selected account changed. Check the recipient.", "account_changed")
    # Bind the configured endpoint or custom command, never the contents of a credential.
    config = [target.get(key) for key in ("name", "program", "commandStamp", "address", "style", "model", "key")]
    return digest([config, team_runtime.binding(profile) if profile else None])


def _preview(id, question, run, project, agent, model, effort, account, *, target=None):
    platforms.require_training()
    question = traces.field(question, 1200, "an investigation question", multiline=True)
    if CREDENTIAL.search(question):
        raise Problem("Remove possible credentials before investigating.")
    identity = _recipient(agent, model, effort, account, target)
    snapshot = agent_tools.snapshot(run, None if run == "example" else project)
    packet = dict(id=id, snapshot=snapshot, tools=agent_tools.tools(snapshot), limits=agent_loop.LIMITS.copy())
    stamp = digest(["investigation-v1", str(home()), project, run, question, agent, model, effort, account, identity, packet])
    return dict(packet, stamp=stamp)


@call
def preview_agent_run(question, run, agent, project=None, model=None, effort=None, account=None):
    """No provider call. Review the full set of metrics that could reach follow-up requests."""
    return _preview(uuid.uuid4().hex, question, run, _scope(run, project), agent, model, effort, account)


def _settled(store, row):
    if not row or row["state"] != "running":
        return row
    try:
        state = tasks.raw(store.job(row["id"]))["state"]
    except Problem as error:
        if error.code != "not_found":
            raise
        state = "failed"
    if state in tasks.ENDED:
        if state == "cancelled":
            return store.end(row["id"], "cancelled", _STOPPED)
        return store.end(row["id"], "interrupted", _INTERRUPTED)
    return row


@call
def start_agent_run(question, run, agent, id, stamp, project=None, model=None, effort=None, account=None, approved=False):
    if approved is not True:
        raise Problem("Review and approve this multi-request investigation.")
    project = _scope(run, project)
    packet = _preview(_id(id), question, run, project, agent, model, effort, account)
    if packet["stamp"] != stamp:
        raise Problem(_CHANGED, "changed")
    store = Store(project, run)
    row = dict(id=id, question=question.strip(), agent=agent, model=model, effort=effort, account=account,
               simulated=packet["snapshot"]["simulated"], limits=packet["limits"], startedAt=now(),
               requests=0, toolCalls=0, steps=[], corrections=[], result=None,
               state="running", reason="Starting investigation")
    with store.lock():
        latest = _settled(store, store.load())
        if latest and latest["state"] == "running" and latest["id"] != id:
            raise Problem("An investigation is already running. Open the latest investigation.", "not_ready")
        if previous := store.create(row, stamp):
            return previous
        try:
            tasks.begin(_KIND, about={}, args=dict(project=project, run=run, id=id, stamp=stamp),
                        id=store.job(id), total=row["limits"]["requests"], unit="model requests")
        except (OSError, Problem):
            store.end(id, "interrupted", _INTERRUPTED)
            raise
        return _settled(store, store.load(id))


@call
def agent_run_status(id, run, project=None):
    store = Store(_scope(run, project), run)
    with store.lock():
        return _settled(store, store.load(_id(id)))


@call
def latest_agent_run(run, project=None):
    store = Store(_scope(run, project), run)
    with store.lock():
        return _settled(store, store.load())


@call
def stop_agent_run(id, run, project=None):
    store = Store(_scope(run, project), run)
    with store.lock():
        row = _settled(store, store.load(_id(id)))
        if row["state"] != "running":
            return row
        row = store.end(id, "cancelled", _STOPPED)
    if row["state"] == "cancelled":
        tasks.cancel(store.job(id))
    return row


@call
def delete_agent_run(id, run, project=None):
    store = Store(_scope(run, project), run)
    with store.lock():
        _settled(store, store.load(_id(id)))
        store.delete(id)
    return dict(deleted=True)


def work(task, project, run, id, stamp):
    """Only the task ID and progress counts are visible to the global task list."""
    store = Store(project, run)
    row = store.load(id)
    if task.id != store.job(id) or row["state"] != "running" or row["requests"]:
        raise tasks.Cancelled
    deadline = time.monotonic() + row["limits"]["seconds"]
    agent, model, effort, account = (row[k] for k in ("agent", "model", "effort", "account"))

    def check():
        task.check()
        if time.monotonic() >= deadline:
            raise Problem("Investigation time limit reached.", "timeout")

    def approved_snapshot(target=None):
        check()
        try:
            packet = _preview(id, row["question"], run, _scope(run, project), agent, model, effort, account, target=target)
        except Problem as exc:
            raise Problem(_CHANGED, "changed") from exc
        check()
        if packet["stamp"] != stamp or row["limits"] != packet["limits"]:
            raise Problem(_CHANGED, "changed")
        return packet["snapshot"]

    def checkpoint(reason):
        check()
        row["reason"] = reason
        store.save(row)
        task.tell(done=row["requests"])

    def reserve(target):
        approved_snapshot(target)
        checkpoint(f"Request {row['requests']} of {row['limits']['requests']} · Reviewing evidence")

    def decide(prompt, schema):
        return agents.ask(agent, prompt, schema, model=model, effort=effort, role=agent_loop.ROLE,
                          keep_out=[home(), projects.place(), *projects.known()], check=check, before_send=reserve,
                          seconds=max(1, int(deadline - time.monotonic())), use="analysis")["answer"]

    try:
        snapshot = approved_snapshot()
        result = agent_loop.investigate(row, snapshot, agent_tools, decide=decide, checkpoint=checkpoint, check=check)
        approved_snapshot()
        row.update(state="done", reason="Investigation complete", result=result)
        store.save(row)
    except tasks.Cancelled:
        store.end(id, "cancelled", _STOPPED)
        raise
    except Exception as error:
        # Never publish a provider's raw stderr or local paths into the history or global task list.
        reason = "The model request failed. Check the selected agent before starting a new investigation."
        if isinstance(error, Problem) and error.code in ("changed", "account_changed"):
            reason = _CHANGED
        elif isinstance(error, Problem) and error.code == "timeout":
            reason = "Investigation time limit reached. No further requests were sent."
        elif isinstance(error, Problem) and error.code == "unverified":
            reason = str(error)
        elif isinstance(error, Problem) and error.code == "agent_reply":
            reason = "The agent returned an invalid or unavailable action. No further requests were made."
        store.end(id, "failed", reason)
        raise Problem("Investigation failed. Check the saved investigation.", "agent_failed") from None
