"""Opt-in background investigations of selected benchmarks and research passages. Home chat remains single-turn."""

import re
import time
import uuid
from pathlib import Path
from urllib.parse import urlsplit

from . import (
    agent_loop,
    agent_tools,
    agents,
    platforms,
    projects,
    research_investigation,
    team_runtime,
    traces,
)
from .agent_preview import CREDENTIAL
from .agent_store import Store
from .core.agent import Event
from .engine import Problem, tasks
from .engine.api import call
from .engine.files import digest, home, now

_KIND = "investigation"
tasks.WORK[_KIND] = __name__
_STOPPED = "Investigation stopped. The provider may still bill a request already sent."
_INTERRUPTED = "Investigation interrupted. Saved checks are available. No request was repeated."
_CHANGED = "The approved source or recipient changed. Review a new investigation."


def _id(value):
    if not isinstance(value, str) or not re.fullmatch("[0-9a-f]{32}", value):
        raise Problem("Choose a valid investigation.")
    return value


def _scope(run, project, *, research=False):
    if research and run == "research":
        if project is not None:
            raise Problem("Research investigations belong to the shared library.")
        return None
    if not isinstance(run, str) or not re.fullmatch("example|benchmark-[0-9a-f]{32}", run):
        raise Problem("Choose an inference benchmark.")
    if project is None and run == "example":
        return None
    if (not isinstance(project, str | Path) or str(project) not in projects.known()
            or not Path(project).is_absolute() or Path(project).is_symlink()):
        raise Problem("Open the project containing this benchmark.", "not_found")
    return str(project)


def _destination(target, model, profile):
    """Show the resolved destination without URL secrets, command arguments or file paths."""
    origin = None
    if address := target.get("address"):
        try:
            url = urlsplit(address)
            if url.scheme not in ("https", "http") or not url.hostname:
                raise ValueError
            host = f"[{url.hostname}]" if ":" in url.hostname else url.hostname
            origin = f"{url.scheme}://{host}" + (f":{url.port}" if url.port else "")
        except ValueError:
            raise Problem("Check the address of this model server.") from None
    return dict(name=target["name"], kind="server" if origin else "program", origin=origin,
                model=model or target.get("model"), profile=profile.name if profile else None)


def _recipient(agent, model, effort, account, target, *, research):
    agents._preference(agent, model, effort)
    target = target or agents.wanted(agent, model, effort)
    if research and target.get("own") and "program" in target and model:
        raise Problem("This custom command uses its own model. Choose the default model.")
    if target.get("address") and not (model or target.get("model")):
        raise Problem("Choose a model for this investigation before reviewing the request.")
    profile = agents.active_profile(agent)
    if account is not None and (not profile or profile.id != account):
        raise Problem("The selected account changed. Check the recipient.", "account_changed")
    # Bind the configured endpoint or custom command, never the contents of a credential.
    config = [target.get(key) for key in ("name", "program", "commandStamp", "address", "style", "model", "key")]
    identity = digest([config, team_runtime.binding(profile) if profile else None])
    return identity, _destination(target, model, profile) if research else None


def _preview(id, question, run, project, agent, model, effort, account, *, selection=None, target=None):
    platforms.require_training()
    question = traces.field(question, 500 if selection is not None else 1200, "an investigation question", multiline=True)
    if CREDENTIAL.search(question):
        raise Problem("Remove possible credentials before investigating.")
    identity, recipient = _recipient(agent, model, effort, account, target, research=selection is not None)
    packet = dict(id=id, limits=agent_loop.LIMITS.copy())
    review = ["investigation-v1", str(home()), project, run, question, agent, model, effort, account, identity]
    if selection is not None:
        packet.update(snapshot=research_investigation.snapshot(selection), tools=research_investigation.TOOLS,
                      recipient=recipient)
        review.append(selection)
    else:
        snapshot = agent_tools.snapshot(run, None if run == "example" else project)
        packet.update(snapshot=snapshot, tools=agent_tools.tools(snapshot))
    stamp = digest([*review, packet])
    return dict(packet, stamp=stamp)


@call
def preview_agent_run(question, run, agent, project=None, model=None, effort=None, account=None):
    """No provider call. Review the full set of metrics that could reach follow-up requests."""
    return _preview(uuid.uuid4().hex, question, run, _scope(run, project), agent, model, effort, account)


@call
def preview_research_run(topic, agent, refs=None, question_id=None, excerpt_ids=None, model=None, effort=None, account=None):
    """Review all eligible passages locally before authorizing multiple requests."""
    selection = dict(refs=refs, question_id=question_id, excerpt_ids=excerpt_ids)
    return _preview(uuid.uuid4().hex, topic, "research", None, agent, model, effort, account, selection=selection)


def _settled(store, row):
    if row and store.run == "research" and row["state"] == "done":
        return research_investigation.checked(row)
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
    return _start(question, run, agent, id, stamp, project, model, effort, account, approved)


@call
def start_research_run(topic, agent, id, stamp, refs=None, question_id=None, excerpt_ids=None, model=None, effort=None,
                       account=None, approved=False):
    selection = dict(refs=refs, question_id=question_id, excerpt_ids=excerpt_ids)
    return _start(topic, "research", agent, id, stamp, None, model, effort, account, approved, selection=selection)


def _start(question, run, agent, id, stamp, project, model, effort, account, approved, *, selection=None):
    if approved is not True:
        raise Problem("Review and approve this multi-request investigation.")
    project = _scope(run, project, research=selection is not None)
    packet = _preview(_id(id), question, run, project, agent, model, effort, account, selection=selection)
    if packet["stamp"] != stamp:
        raise Problem(_CHANGED, "changed")
    store = Store(project, run)
    row = dict(id=id, question=question.strip(), agent=agent, model=model, effort=effort, account=account,
               simulated=packet["snapshot"].get("simulated", False), limits=packet["limits"], startedAt=now(),
               requests=0, toolCalls=0, steps=[], corrections=[], events=[], result=None,
               state="running", reason="Starting investigation")
    with store.lock():
        latest = _settled(store, store.load())
        if latest and latest["state"] == "running" and latest["id"] != id:
            raise Problem("An investigation is already running. Open the latest investigation.", "not_ready")
        if previous := store.create(row, stamp):
            return _settled(store, previous)
        try:
            tasks.begin(_KIND, about={}, args=dict(project=project, run=run, id=id, stamp=stamp, selection=selection),
                        id=store.job(id), total=row["limits"]["requests"], unit="model requests")
        except (OSError, Problem):
            store.end(id, "interrupted", _INTERRUPTED)
            raise
        return _settled(store, store.load(id))


@call
def agent_run_status(id, run, project=None):
    store = Store(_scope(run, project, research=True), run)
    with store.lock():
        return _settled(store, store.load(_id(id)))


@call
def latest_agent_run(run, project=None):
    store = Store(_scope(run, project, research=True), run)
    with store.lock():
        return _settled(store, store.load())


@call
def list_research_runs():
    """Only one investigation per scope may be active, always the newest."""
    store = Store(None, "research")
    with store.lock():
        _settled(store, store.load())
        return store.summaries()


@call
def stop_agent_run(id, run, project=None):
    store = Store(_scope(run, project, research=True), run)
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
    store = Store(_scope(run, project, research=True), run)
    with store.lock():
        _settled(store, store.load(_id(id)))
        store.delete(id)
    return dict(deleted=True)


def work(task, project, run, id, stamp, selection=None):
    """Only the task ID and progress counts are visible to the global task list."""
    store = Store(project, run)
    row = store.load(id)
    if task.id != store.job(id) or row["state"] != "running" or row["requests"]:
        raise tasks.Cancelled
    research = selection is not None
    row.setdefault("events", [])
    deadline = time.monotonic() + row["limits"]["seconds"]
    agent, model, effort, account = (row[k] for k in ("agent", "model", "effort", "account"))

    def check():
        task.check()
        if time.monotonic() >= deadline:
            raise Problem("Investigation time limit reached.", "timeout")

    def approved_snapshot(target=None):
        check()
        try:
            scope = _scope(run, project, research=research)
            packet = _preview(id, row["question"], run, scope, agent, model, effort, account, selection=selection, target=target)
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
        return agents.ask(agent, prompt, schema, model=model, effort=effort,
                          role=research_investigation.ROLE if research else agent_loop.ROLE,
                          keep_out=[home(), projects.place(), *projects.known()], check=check, before_send=reserve,
                          seconds=max(1, int(deadline - time.monotonic())), use="research" if research else "analysis")["answer"]

    try:
        snapshot = approved_snapshot()
        callbacks = dict(decide=decide, authorize=approved_snapshot, checkpoint=checkpoint, check=check)
        if research:
            result = research_investigation.investigate(row, snapshot, **callbacks)
        else:
            result = agent_loop.investigate(row, snapshot, agent_tools, **callbacks)
        approved_snapshot()
        Event("done", row["requests"]).record(row["events"])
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
