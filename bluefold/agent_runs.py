"""Desktop and worker entry points for explicitly approved, read-only agent sessions."""

import re
import time
import uuid

from . import research_investigation
from .agent_manager import CHANGED, AgentManager, capabilities
from .agent_store import Store
from .core import control
from .core.agent import Event
from .engine import Problem, tasks
from .engine.api import call
from .engine.files import now

_KIND = "investigation"
tasks.WORK[_KIND] = __name__
_STOPPED = "Investigation stopped. The provider may still bill a request already sent."
_INTERRUPTED = "Investigation interrupted. Saved checks are available. No request was repeated."


def _id(value):
    if not isinstance(value, str) or not re.fullmatch("[0-9a-f]{32}", value):
        raise Problem("Choose a valid investigation.")
    return value


def _store(run, project):
    return Store(AgentManager.open(run, project).project, run)


@call
def agent_capabilities():
    """Local skill catalog. No discovery, account lookup or provider use."""
    return capabilities()


@call
def preview_agent_run(question, run, agent, project=None, model=None, effort=None, account=None):
    """Review the full set of measurements that could reach follow-up requests."""
    return AgentManager.open(run, project).preview(uuid.uuid4().hex, question, agent, model, effort, account)


@call
def preview_research_run(topic, agent, refs=None, question_id=None, excerpt_ids=None, model=None, effort=None, account=None):
    """Review all eligible passages locally before authorizing multiple requests."""
    selection = dict(refs=refs, question_id=question_id, excerpt_ids=excerpt_ids)
    return AgentManager.open("research", None).preview(uuid.uuid4().hex, topic, agent, model, effort, account, selection=selection)


def _settled(store, row):
    if row and store.run == "research" and row["state"] == "done":
        return research_investigation.checked(row)
    if not row or row["state"] != "running":
        return row
    attempt = row.get("attempt", 1)
    try:
        state = tasks.raw(store.job(row["id"], attempt))["state"]
    except Problem as error:
        if error.code != "not_found":
            raise
        state = "failed"
    if state in tasks.ENDED:
        if state == "cancelled":
            return store.end(row["id"], "cancelled", _STOPPED, attempt=attempt)
        return store.end(row["id"], "interrupted", _INTERRUPTED, attempt=attempt)
    return row


def _public(row):
    if row is not None:
        eligible = row["state"] == "interrupted" and control.Budget.remaining(row, time.time()).permits_resume(row)
        return dict(row, canResume=eligible)


@call
def start_agent_run(question, run, agent, id, stamp, project=None, model=None, effort=None, account=None, approved=False):
    return _start(question, run, agent, id, stamp, project, model, effort, account, approved)


@call
def start_research_run(topic, agent, id, stamp, refs=None, question_id=None, excerpt_ids=None, model=None, effort=None,
                       account=None, approved=False):
    selection = dict(refs=refs, question_id=question_id, excerpt_ids=excerpt_ids)
    return _start(topic, "research", agent, id, stamp, None, model, effort, account, approved, selection=selection)


def _launch(store, project, row, stamp):
    id, attempt = row["id"], row["attempt"]
    try:
        # Only opaque identifiers and counters reach the task folder. The worker reads the private checkpoint.
        tasks.begin(_KIND, about={}, args=dict(project=project, run=store.run, id=id, stamp=stamp, attempt=attempt),
                    id=store.job(id, attempt), total=row["limits"]["requests"], unit="model requests")
    except (OSError, Problem):
        store.end(id, "interrupted", _INTERRUPTED, attempt=attempt)
        raise
    return _public(_settled(store, store.load(id)))


def _available(store, id):
    latest = _settled(store, store.load())
    if latest and latest["state"] == "running" and latest["id"] != id:
        raise Problem("An investigation is already running. Open the latest investigation.", "not_ready")


def _start(question, run, agent, id, stamp, project, model, effort, account, approved, *, selection=None):
    if approved is not True:
        raise Problem("Review and approve this multi-request investigation.")
    manager = AgentManager.open(run, project)
    packet = manager.preview(_id(id), question, agent, model, effort, account, selection=selection)
    if not control.Permission(packet["stamp"]).accepts(stamp, approved):
        raise Problem(CHANGED, "changed")
    store = Store(manager.project, run)
    with store.lock():
        _available(store, id)
        row = dict(id=id, question=question.strip(), agent=agent, model=model, effort=effort, account=account,
                   simulated=packet["snapshot"].get("simulated", False), limits=packet["limits"], startedAt=now(),
                   specialist=manager.skill.name, attempt=1, expiresAt=time.time() + packet["limits"]["seconds"],
                   requests=0, toolCalls=0, steps=[], corrections=[], events=[], result=None,
                   state="running", reason="Starting investigation")
        if previous := store.create(row, stamp, selection):
            return _public(_settled(store, previous))
        return _launch(store, manager.project, row, stamp)


def _status(run, project, id=None):
    store = _store(run, project)
    with store.lock():
        return _settled(store, store.load(id))


@call
def agent_run_status(id, run, project=None):
    return _public(_status(run, project, _id(id)))


@call
def latest_agent_run(run, project=None):
    return _public(_status(run, project))


@call
def list_agent_sessions(run, project=None):
    manager = AgentManager.open(run, project)
    store = Store(manager.project, run)
    with store.lock():
        _settled(store, store.load())
        return store.summaries(manager.checked if run == "research" else None)


@call
def list_research_runs():
    return list_agent_sessions("research")


@call
def agent_session_events(id, run, project=None, after=0):
    row = _status(run, project, _id(id))
    try:
        return control.activity(row, after)
    except ValueError:
        raise Problem("Choose an existing event cursor.") from None


@call
def agent_memory(run, project=None):
    """Past observations for local review only. Never implicitly insert them into another prompt."""
    manager = AgentManager.open(run, project)
    store = Store(manager.project, run)
    with store.lock():
        _settled(store, store.load())
        return manager.history(store.archives())


def _continuation(store, project, id):
    row = _settled(store, store.load(id))
    if row["state"] != "interrupted" or "attempt" not in row:
        raise Problem("Only an interrupted session with a checkpoint can continue.", "not_ready")
    selection, original = store.continuation(row)
    manager = AgentManager.open(store.run, project)
    return row, original, manager.resume_preview(row, selection, original, time.time())


@call
def preview_agent_resume(id, run, project=None):
    store = _store(run, project)
    with store.lock():
        return _continuation(store, project, _id(id))[2]


@call
def resume_agent_run(id, run, stamp, project=None, approved=False):
    manager = AgentManager.open(run, project)
    store = Store(manager.project, run)
    with store.lock():
        _available(store, _id(id))
        row, original, review = _continuation(store, manager.project, id)
        if not control.Permission(review["stamp"]).accepts(stamp, approved):
            raise Problem("Review and approve the current checkpoint before continuing.", "changed")
        updated = store.restart(row)
        return _launch(store, manager.project, updated, original)


@call
def stop_agent_run(id, run, project=None):
    store = _store(run, project)
    with store.lock():
        row = _settled(store, store.load(_id(id)))
        if row["state"] != "running":
            return _public(row)
        attempt = row.get("attempt", 1)
        row = store.end(id, "cancelled", _STOPPED, attempt=attempt)
    if row["state"] == "cancelled":
        tasks.cancel(store.job(id, attempt))
    return _public(row)


@call
def delete_agent_run(id, run, project=None):
    store = _store(run, project)
    with store.lock():
        _settled(store, store.load(_id(id)))
        store.delete(id)
    return dict(deleted=True)


def work(task, project, run, id, stamp, attempt=1, selection=None):
    """Workers own a single attempt. Stale writes and stale terminal transitions fail closed."""
    store = Store(project, run)
    row = store.load(id)
    if task.id != store.job(id, attempt) or row["state"] != "running" or row.get("attempt") != attempt:
        raise tasks.Cancelled
    if row["events"] and row["events"][-1]["kind"] != "resumed":
        raise tasks.Cancelled
    deadline = time.monotonic() + row["limits"]["seconds"]

    def check():
        task.check()
        if time.monotonic() >= deadline or time.time() >= row["expiresAt"]:
            raise Problem("Investigation time limit reached.", "timeout")

    def recheck(target=None):
        check()
        manager = AgentManager.open(run, project)
        packet = manager.approved(row, selection, stamp, target)
        check()
        return packet

    def checkpoint(reason):
        check()
        row["reason"] = reason
        store.save(row)
        task.tell(done=row["requests"])

    def reserve(target):
        recheck(target)
        checkpoint(f"Request {row['requests']} of {row['limits']['requests']} · Reviewing evidence")

    def decide(prompt, schema):
        seconds = max(1, int(min(deadline - time.monotonic(), row["expiresAt"] - time.time())))
        return manager.ask(row, prompt, schema, seconds=seconds, check=check, reserve=reserve)

    try:
        selection, original = store.continuation(row)
        if original != stamp:
            raise Problem(CHANGED, "changed")
        packet = recheck()
        manager = AgentManager.open(run, project)
        result = manager.invoke(row, packet, decide=decide, authorize=recheck, checkpoint=checkpoint, check=check)
        recheck()
        Event("done", row["requests"]).record(row["events"])
        row.update(state="done", reason="Investigation complete", result=result)
        store.save(row)
    except tasks.Cancelled:
        store.end(id, "cancelled", _STOPPED, attempt=attempt)
        raise
    except Exception as error:
        # Never publish a provider's raw stderr or local paths into the history or global task list.
        reason = "The model request failed. Check the selected agent before starting a new investigation."
        if isinstance(error, Problem) and error.code in ("changed", "account_changed"):
            reason = CHANGED
        elif isinstance(error, Problem) and error.code == "timeout":
            reason = "Investigation time limit reached. No further requests were sent."
        elif isinstance(error, Problem) and error.code == "unverified":
            reason = str(error)
        elif isinstance(error, Problem) and error.code == "agent_reply":
            reason = "The agent returned an invalid or unavailable action. No further requests were made."
        store.end(id, "failed", reason, attempt=attempt)
        raise Problem("Investigation failed. Check the saved investigation.", "agent_failed") from None
