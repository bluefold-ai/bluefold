"""Turn a checked reading passage into a local, single-variable concurrency test."""

import json
import re

from . import benchmarks, traces
from .engine import Problem
from .engine.api import call
from .engine.files import digest, now
from .reading_experiments import same_passage
from .reading_reuse import checked_method

_CHANGED = "The baseline, workload, endpoint or method changed. Review a fresh draft in Research."
_MISSING = "This draft is no longer in the project. Choose a benchmark in Research."


def _original(record):
    return record["readingMethod"]["original"] if "readingMethod" in record else record["config"]["concurrency"]


def _levels(record):
    current = _original(record)
    limit = min(8, len(record["names"]))
    if record["state"] != "done" or limit < 2 or current > limit:
        raise Problem("Choose a finished benchmark with at least two cases and enough cases for each load.")
    return [n for n in range(1, limit + 1) if n != current]


def _config(record, concurrency):
    if type(concurrency) is not int or concurrency not in _levels(record):
        raise Problem("Choose a different concurrency within the workload size, up to 8.")
    saved = record["config"]
    # Keep measurement settings, without inheriting verification claims. The
    # draft binds the direction even though the settings store sorted levels.
    keep = {k: saved[k] for k in ("version", "timeout", "repeats", "warmup", "gpuReference") if k in saved}
    levels = sorted((_original(record), concurrency))
    return dict(**keep, before=saved["before"], after=saved["before"], concurrency=levels[0],
                optimization=dict(saved.get("optimization", {}), levels=levels))


def _method(record, concurrency, excerpt):
    method = dict(baseline=record["id"], original=_original(record),
                  concurrency=concurrency, excerpt=excerpt)
    key = "reading-" + digest([method, record["source"], record["config"], record["before"]])
    return dict(id=key, **method)


def _prepare(project, record, concurrency, excerpt):
    method = _method(record, concurrency, excerpt)
    preview, config, rows = benchmarks.packet(project, _config(record, concurrency), reading_draft=method["id"])
    if digest(rows) != record["source"] or any(preview[k] != record["before"] for k in ("before", "after")):
        raise Problem(_CHANGED, "changed")
    return method, config, preview


@call
def reading_inference_options(project):
    """Only offer workloads that can still be replayed at two loads. No model requests."""
    project = benchmarks._project(project)
    options = []
    with traces.store(project) as db:
        if benchmarks._exists(db):
            for key, raw in db.execute("SELECT id,record FROM inference_benchmarks ORDER BY rowid DESC"):
                record = benchmarks._record(key, raw)
                try:
                    levels = _levels(record)
                    _prepare(project, record, levels[0], None)
                except Problem:
                    continue
                config = record["config"]
                options.append(dict(id=key, model=record["before"]["model"], endpoint=record["before"]["name"],
                                    version=config["version"], createdAt=record["createdAt"], cases=len(record["names"]),
                                    original=_original(record), levels=levels))
    return options


def _proposal(project, db, baseline, concurrency, excerpt):
    record = benchmarks.get(db, baseline)
    return _prepare(project, record, concurrency, checked_method(excerpt, "inference", concurrency))


@call
def preview_reading_inference(project, baseline, concurrency, excerpt):
    project = benchmarks._project(project)
    with traces.store(project) as db:
        method, config, preview = _proposal(project, db, baseline, concurrency, excerpt)
    return dict(stamp=digest([project, method["id"]]), requests=preview["requests"],
                maxOutputTokens=preview["maxOutputTokens"], outputLimit=config["before"]["maxTokens"],
                temperature=config["before"]["temperature"], timeout=config["timeout"],
                repeats=config["repeats"], warmup=config["warmup"], optimization=config["optimization"])


@call
def save_reading_inference(project, baseline, concurrency, excerpt, stamp, approved=False):
    if approved is not True:
        raise Problem("Review the change before saving a benchmark draft.")
    project = benchmarks._project(project)
    with traces.store(project, writing=True) as db:
        method, _, _ = _proposal(project, db, baseline, concurrency, excerpt)
        key = method["id"]
        if stamp != digest([project, key]):
            raise Problem(_CHANGED, "changed")
        db.execute("""CREATE TABLE IF NOT EXISTS reading_inference (
            id TEXT PRIMARY KEY, method TEXT NOT NULL, created TEXT NOT NULL, result TEXT)""")
        db.execute("INSERT OR IGNORE INTO reading_inference VALUES(?,?,?,NULL)", (key, json.dumps(method), now()))
        _, result = _load(db, key)
    return dict(id=key, result=result)


def _exists(db):
    return db is not None and db.execute(
        "SELECT 1 FROM sqlite_master WHERE type='table' AND name='reading_inference'"
    ).fetchone()


def _load(db, key):
    if not isinstance(key, str) or not re.fullmatch("reading-[0-9a-f]{64}", key) or not _exists(db):
        raise Problem(_MISSING, "not_found")
    row = db.execute("""SELECT d.method,b.id FROM reading_inference d
                        LEFT JOIN inference_benchmarks b ON b.id=d.result WHERE d.id=?""", (key,)).fetchone()
    if not row:
        raise Problem(_MISSING, "not_found")
    return json.loads(row[0]), row[1]


@call
def review_reading_inference(project, id):
    """Open the standard prompt and destination review. Library eviction does not orphan a saved draft."""
    project = benchmarks._project(project)
    with traces.store(project) as db:
        saved, result = _load(db, id)
        if result:
            return dict(result=result)
        try:
            record = benchmarks.get(db, saved["baseline"])
        except Problem:
            raise Problem("This baseline was removed. Choose another benchmark from the passage in Research.", "changed") from None
        method, config, preview = _prepare(project, record, saved["concurrency"], saved["excerpt"])
        if method["id"] != id:
            raise Problem(_CHANGED, "changed")
    return dict(readingMethod=method, config=config, preview=preview)


def bind(db, key, run):
    """Recheck and link in the same write transaction as the approved benchmark."""
    method, result = _load(db, key)
    if result:
        return result
    record = benchmarks.get(db, method["baseline"])
    if (method.get("id") != key or _method(record, method["concurrency"], method["excerpt"]) != method
            or record["source"] != run["source"]
            or record["before"] != run["before"] or run["before"] != run["after"]
            or benchmarks._settings(_config(record, method["concurrency"])) != run["config"]
            or benchmarks._current(db, record) is None):
        raise Problem(_CHANGED, "changed")
    run["readingMethod"] = method
    db.execute("UPDATE reading_inference SET result=? WHERE id=?", (run["id"], key))


def check_loads(project, run):
    """The paired worker must use exactly the approved direction and loads."""
    method = run["readingMethod"]
    with traces.store(project) as db:
        saved, result = _load(db, method["id"])
        levels = sorted([method["original"], method["concurrency"]])
        if saved != method or result != run["id"] or levels != run["config"]["optimization"]["levels"]:
            raise Problem(_CHANGED, "changed")


def history(project, excerpt):
    rows = []
    with traces.store(project) as db:
        if _exists(db):
            for key, raw, result, baseline in db.execute("""SELECT d.id,d.method,b.id,base.id FROM reading_inference d
                 LEFT JOIN inference_benchmarks b ON b.id=d.result
                 LEFT JOIN inference_benchmarks base ON base.id=json_extract(d.method,'$.baseline') ORDER BY d.rowid DESC"""):
                method = json.loads(raw)
                if same_passage(method["excerpt"], excerpt):
                    if not result and not baseline:
                        continue
                    rows.append(dict(title=f"Inference · Concurrency {method['original']} → {method['concurrency']}",
                                     detail="View benchmark" if result else "Review requests", route=["benchmark", result or key]))
    return rows


def entries(db):
    """Only unstarted drafts. A linked result takes its place in the project list."""
    if _exists(db):
        for key, raw, created in db.execute("SELECT id,method,created FROM reading_inference WHERE result IS NULL"):
            method = json.loads(raw)
            try:
                record = benchmarks.get(db, method["baseline"])
            except Problem:
                continue
            stale = not benchmarks._current(db, record)
            yield dict(id=key, workspace="inference", kind="benchmark", ref=dict(benchmarkId=key),
                       status="stale" if stale else "planned",
                       title=f"{record['before']['model']} · Concurrency {method['original']} → {method['concurrency']}",
                       subtitle=f"{record['config']['version'] or 'Refund example'} · Research draft",
                       detail="Cases changed · Choose a new baseline" if stale else "Review requests before running",
                       updatedAt=created)
