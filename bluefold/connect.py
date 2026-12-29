"""Explicit local session imports. Discovery never creates a Loopomi project."""

from . import projects, session_discovery, traces
from .engine import Problem


def discover(provider, project=None):
    result = session_discovery.discover(provider)
    saved = {}
    if project:
        with traces.store(project) as db:
            if db and db.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='session_imports'").fetchone():
                saved = dict(db.execute("SELECT snapshot, trace FROM session_imports WHERE provider=?", (provider,)))
    for item in result["sessions"]:
        item["traceId"] = saved.get(item["id"])
    return result


def _link(db, trace, baseline, observed):
    """Reuse the reviewed task definition, never the baseline's response or measurements."""
    if not isinstance(baseline, dict) or set(baseline) != {"id", "revision"} or not isinstance(baseline["id"], str):
        raise Problem("Choose a baseline case and its revision")
    source = traces.read(db, baseline["id"], baseline["revision"])
    if source["example"] or source["use"] != "regression" or source["id"] == trace["id"]:
        raise Problem("Choose another, non-example regression case as the baseline")
    if trace["version"] == source["version"]:
        raise Problem("Choose a candidate version different from the baseline")
    if any(trace[k] and trace[k] != source[k] for k in ("prompt", "expected")):
        raise Problem("The saved task input or expected answer differs from the baseline. Check the labels first.")
    observed = traces.field(observed, 16000, "the observed answer", optional=True, multiline=True)
    if trace["actual"] and observed and trace["actual"] != observed:
        raise Problem("Edit the existing observed answer in the trace first")
    actual = trace["actual"] or observed
    trace.update(name=source["name"], prompt=source["prompt"], expected=source["expected"],
                 actual=actual, outcome=traces.outcome(source["expected"], actual, capped=trace.get("capped")), use="regression")
    traces.check_label(db, trace, trace["prompt"], "regression")


def link_saved(project, id, revision, baseline, observed, version):
    with traces.store(project, writing=True) as db:
        trace = traces.read(db, id, revision)
        if (trace["example"] or trace.get("workflowId") or trace.get("answerOnly") or trace["use"] == "train"
                or trace["source"] not in ("codex", "claude", "otlp")):
            raise Problem("Choose an imported runtime trace outside the training set")
        if (trace.get("changeKind") or trace.get("review")
                or db.execute("SELECT 1 FROM iterations WHERE source=? OR candidate=?", (id, id)).fetchone()
                or db.execute("SELECT 1 FROM experiments WHERE source=?", (id,)).fetchone()):
            raise Problem("This trace already has a plan, review, decision or experiment. Link a separate run.")
        if trace["use"] == "regression" and any(
            t["id"] != id and t["name"] == trace["name"] for t in traces.records(db, "regression", summaries=True)
        ):
            raise Problem("This trace already shares a regression case with another version")
        if version is not None:
            trace["version"] = traces.field(version, 40, "a version")
        _link(db, trace, baseline, observed)
        traces.persist(db, trace)
        return dict(id=id, revision=trace["revision"])


def import_selected(provider, sessions, version, project, new_project, name, baseline=None, observed=""):
    if bool(project) == bool(new_project) or not isinstance(project or new_project, str):
        raise Problem("Choose an open project or give a new project name")
    version = traces.field(version, 40, "a version")
    loaded = session_discovery.load_sessions(provider, sessions)
    if baseline is not None and (new_project or len(loaded) != 1 or name is not None):
        raise Problem("Link one session in the current project and use the baseline case name")
    if baseline is None and observed != "":
        raise Problem("Choose a baseline before entering an observed answer")
    if name is not None and len(loaded) != 1:
        raise Problem("A custom case name needs a single session")
    if len({item["group"] for item, _ in loaded}) != 1:
        raise Problem("Select sessions from one source project at a time")
    # Validate the whole selection before creating a project. Case names never
    # come from a transcript, project path, provider ID or user message.
    prefix = "Codex" if provider == "codex" else "Claude Code"
    pending = [
        (item["id"], traces.make(parsed, name if name is not None else f"{prefix} · {item['id'][:8]}", version))
        for item, parsed in loaded
    ]
    if new_project:
        project = projects.make(new_project)["folder"]
    ids, added = [], 0
    with traces.store(project, writing=True) as db:
        # Preserve existing labels and decisions even on a concurrent second import.
        # Insert oldest first so the newest session appears first in Monitor.
        for snapshot, trace in reversed(pending):
            previous = db.execute("SELECT trace FROM session_imports WHERE provider=? AND snapshot=?", (provider, snapshot)).fetchone()
            if previous:
                if baseline is not None:
                    raise Problem("This session is already imported. Open the saved trace to link it.")
                ids.append(previous[0])
                continue
            if baseline is not None:
                _link(db, trace, baseline, observed)
            traces.persist(db, trace)
            db.execute("INSERT INTO session_imports VALUES(?,?,?)", (provider, snapshot, trace["id"]))
            ids.append(trace["id"])
            added += 1
    return dict(project=str(project), ids=ids[::-1], added=added)
