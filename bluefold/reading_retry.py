"""Test a retry limit from a passage against recorded failures, with explicit workflow approval."""

import json

from . import optimization, reading_retry_loop, traces
from .engine import Problem
from .engine.api import call
from .engine.files import digest
from .reading_experiments import same_passage
from .reading_reuse import checked_method
from .repeats import judge


@call
def reading_retry_options(project):
    """Only offer unplanned, failed originals with measured, ordered retries."""
    options = []
    with traces.store(project) as db:
        for row in traces.records(db, "regression", summaries=True):
            if (row.get("changeKind") or not row.get("toolErrors") or row["toolCalls"] < 2
                    or judge(row["outcome"], row.get("verdict")) != "fail"):
                continue
            source = traces.read(db, row["id"])
            try:
                finding, _ = optimization.resolve(source, "retry", "limit_retries")
            except Problem:
                continue
            options.append(dict(id=row["id"], revision=row["revision"], name=row["name"], version=row["version"],
                                example=row["example"], evidence=finding["detail"]))
    return options[::-1]


def _preview(project, db, id, revision, excerpt, value):
    source = traces.read(db, id, revision)
    if source.get("changeKind"):
        raise Problem("This case already has a plan. Review it or choose a different failure.", "changed")
    if source["use"] != "regression" or judge(source["outcome"], source.get("verdict")) != "fail":
        raise Problem("Choose a failed regression case with a recorded retry.")
    selection = checked_method(excerpt, "agent", value)
    version = source["version"]
    suite = traces.regression(db, version, summaries=True)
    protected = [name for name, row in suite.items() if judge(row["outcome"], row.get("verdict")) == "pass"]
    required = len(protected) + 1
    threshold = (10_000 * required // len(suite)) / 100
    patch = dict(schema=1, op="limit_retries", value=value)
    packet = optimization._preview(db, source, "retry", patch, "correctness", threshold)
    stamp = digest([str(traces.folder(project).resolve()), selection, packet["stamp"]])
    reading = dict(stamp=stamp, version=version, count=len(suite), passes=len(protected), protected=protected, excerpt=selection)
    target = (f"Fix this failure and keep every previous pass. Require at least {required} of {len(suite)} "
              "passes on the same inputs, references and checks.")
    return source, reading, dict(packet, stamp=stamp, passes=len(protected), target=target)


@call
def preview_reading_retry(project, id, revision, excerpt, value):
    with traces.store(project) as db:
        return _preview(project, db, id, revision, excerpt, value)[2]


@call
def save_reading_retry(project, id, revision, excerpt, value, stamp):
    """Recheck the immutable preview. Never run a workflow or send the passage."""
    with traces.store(project, writing=True) as db:
        source, reading, packet = _preview(project, db, id, revision, excerpt, value)
        if stamp != packet["stamp"]:
            raise Problem("The passage, retry limit or baseline changed. Review the experiment again.", "changed")
        source["changeReading"] = dict(reading, baseline=traces.reading_baseline(traces.records(db, "regression", source["version"])))
        return optimization.save_plan(db, source, packet, packet["target"])


def workflow_version(db, key, revision):
    row = db.execute("""SELECT json_extract(summary,'$.version') FROM traces
                        WHERE json_extract(summary,'$.trialSource')=?
                        AND json_extract(summary,'$.trialRevision')=?
                        AND json_extract(summary,'$.harnessApplied')=1
                        AND json_extract(summary,'$.workflowAttempt')=1 ORDER BY rowid DESC LIMIT 1""",
                     (key, revision)).fetchone()
    return row[0] if row else None


def _has_trial(db, key, revision):
    if reading_retry_loop._exists(db) and db.execute(
            "SELECT 1 FROM reading_retry_loops WHERE source=? AND revision=? AND report!='' LIMIT 1",
            (key, revision)).fetchone():
        return True
    return workflow_version(db, key, revision) is not None


def history(project, excerpt):
    """Include earlier reading plans and closed decisions from the same project snapshot."""
    rows = []
    with traces.store(project) as db:
        if db is None:
            return []
        plans = db.execute("""
            SELECT id, json_extract(summary,'$.name'), json_extract(summary,'$.version'),
                   json_extract(record,'$.changeReading.excerpt'), json_extract(record,'$.revision'),
                   json_extract(record,'$.changeHarness.patch.op')
            FROM traces WHERE json_extract(summary,'$.changeKind') IS NOT NULL
            ORDER BY json_extract(record,'$.changeUpdatedAt') DESC""")
        for key, name, version, raw, revision, op in plans:
            if raw and same_passage(json.loads(raw), excerpt):
                status = "Review results" if op == "limit_retries" and _has_trial(db, key, revision) else "Planned"
                rows.append(dict(title=f"Agent · {name}", detail=f"{version} · {status}", route=["cycle", "verify", key]))
                if len(rows) == 8:
                    return rows
        if db.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='iterations'").fetchone():
            decisions = db.execute("""
                SELECT id, json_extract(record,'$.source.name'), json_extract(record,'$.source.version'),
                       json_extract(record,'$.candidate.version'), json_extract(record,'$.decision'),
                       json_extract(record,'$.reading.excerpt') FROM iterations ORDER BY rowid DESC""")
            for key, name, before, after, decision, raw in decisions:
                if raw and same_passage(json.loads(raw), excerpt):
                    rows.append(dict(title=f"Agent · {name}", detail=f"{before} → {after} · {decision.capitalize()}",
                                     route=["cycle", "repeat", key]))
    return rows
