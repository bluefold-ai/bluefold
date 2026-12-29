"""Re-test one explicitly shared, verified setting against a project's own baseline."""

import json

from . import traces
from .engine import Problem
from .engine.api import call
from .engine.evidence import ENOUGH
from .engine.files import digest, home, locked, read_json, read_lines, write_json
from .engine.project import Project
from .reading_experiments import checked_passage

_LIMITS = {"agent": (0, 3), "inference": (1, 8), "training": (1, 10_000_000)}


def _valid(lane, value):
    return (isinstance(lane, str) and lane in _LIMITS and type(value) is int
            and _LIMITS[lane][0] <= value <= _LIMITS[lane][1])


def _available():
    try:
        rows = read_json(home() / "reading-methods.json", [])
    except ValueError:
        raise Problem("Could not read the shared settings on this device.", "not_ready") from None
    if not isinstance(rows, list):
        raise Problem("Could not read the shared settings on this device.", "not_ready")
    # A preset contains exactly one approved operation and a bounded integer.
    # No source project identifiers, labels, evidence or text cross this boundary.
    return [row for row in rows if isinstance(row, dict) and set(row) == {"lane", "value"}
            and _valid(row["lane"], row["value"])]


def checked_method(excerpt, lane, value):
    """Recheck membership at both preview and save. Never treat a shared setting as a paper."""
    if isinstance(excerpt, dict) and "reuse" in excerpt:
        method = dict(lane=lane, value=value)
        if (_valid(lane, value) and excerpt == {"reuse": method}
                and type(excerpt["reuse"]["value"]) is int and method in _available()):
            return dict(reuse=method)
        raise Problem("This setting is no longer available. Choose a shared method again.", "changed")
    return checked_passage(excerpt)


def _item(project, lane, key, value, detail, route, evidence):
    stamp = digest([str(project), lane, key, value, evidence])
    return dict(lane=lane, id=key, value=value, detail=detail, route=route, stamp=stamp)


def _agent(project, entry, records):
    from .agent_run import mark_reviewed

    suite = entry.get("suite", {})
    patch = entry.get("harness", {}).get("patch", {})
    value = patch.get("value")
    if (not entry.get("reading") or entry["decision"] != "keep" or not _valid("agent", value)
            or patch != dict(schema=1, op="limit_retries", value=value)
            or entry["source"]["example"] or entry["candidate"]["example"]
            or entry["source"]["outcome"] != "fail" or entry["candidate"]["outcome"] != "pass"
            or suite.get("goal", {}).get("status") != "met" or suite.get("cases", 0) < 2
            or suite["excluded"] or suite["unknown"] or suite["regressed"] or not suite["fixed"]):
        return
    # mark_reviewed checks the complete post-decision suite, including every
    # workflow attempt. Changes to even one protected case invalidate the result.
    rows = [dict(r) for r in records]
    mark_reviewed(rows, [entry])
    source = next((r for r in rows if r["id"] == entry["source"]["id"]), None)
    candidate = next((r for r in rows if r["id"] == entry["candidate"]["id"]), None)
    if (not source or not candidate or source.get("reviewedWith") != candidate["id"]
            or not candidate.get("workflowId") or not candidate.get("harnessApplied")
            or candidate.get("trialSource") != source["id"] or candidate.get("trialRevision") != entry["source"]["revision"]):
        return
    detail = f"{suite['fixed']} fixed · No regressions across {suite['cases']} cases"
    return _item(project, "agent", entry["id"], value, detail, ["cycle", "repeat", entry["id"]], entry)


def _inference(project, db, method, key):
    from . import benchmark_metrics, benchmarks, reading_inference

    record = benchmarks.get(db, key)
    config = record["config"]
    repeats, value = config["repeats"], method["concurrency"]
    if (record["state"] != "done" or record["done"] != record["total"] or repeats < 2
            or not _valid("inference", value) or method != record.get("readingMethod")
            or not config["version"] or record["before"] != record["after"] or config["before"] != config["after"]):
        return
    original = benchmarks.get(db, method["baseline"])
    cases = benchmarks._current(db, record)
    if (original["state"] != "done" or original["source"] != record["source"] or original["before"] != record["before"] or not cases
            or any(row.get("sample") for row in cases) or len(cases) < ENOUGH
            or len({row["prompt"] for row in cases}) != len(cases)
            or method != reading_inference._method(original, value, method["excerpt"])
            or config != benchmarks._settings(reading_inference._config(original, value))
            or method["original"] != reading_inference._original(original) or method["original"] == value):
        return
    # Rebuild the approved pair from the individual grades, ignoring optional
    # exploratory loads. No endpoint, answer or task leaves this project.
    rows = []
    for item, attempt, side, raw in db.execute(
            "SELECT item, attempt, side, answer FROM benchmark_answers WHERE benchmark=? AND attempt<?", (key, repeats)):
        answer = json.loads(raw)
        if (not 0 <= item < len(cases) or answer.get("error") or answer.get("capped")
                or answer["status"] != ("passed" if answer["response"].strip() == cases[item]["expected"] else "failed")):
            return
        rows.append(dict(case=item, attempt=attempt, side=side, status=answer["status"], elapsedMs=answer["elapsedMs"]))
    summary = record["summary"]
    fresh = benchmark_metrics.summarize(rows, len(cases), repeats, summary["before"]["activeSeconds"],
                                        summary["after"]["activeSeconds"])
    for side in ("before", "after"):
        if any(fresh[side][k] != summary[side][k] for k in ("passed", "failed", "p95Ms", "requestsPerSecond")):
            return
    before, after = fresh["before"], fresh["after"]
    if (fresh["status"] != "review" or fresh["paired"] != len(cases) * repeats or fresh["regressed"]
            or fresh["unstable"] or not before["passed"] or not before["requestsPerSecond"]
            or not after["requestsPerSecond"] or after["requestsPerSecond"] <= before["requestsPerSecond"]
            or after["p95Ms"] > before["p95Ms"]):
        return
    detail = f"Higher throughput · No regressions across {fresh['paired']} pairs"
    return _item(project, "inference", key, value, detail, ["benchmark", key], [method, fresh])


def _training(project, p, row, method, runs, reviews):
    from . import begin, training_comparison

    before, value = method["before"], method["after"]
    baseline, key = method["baseline"], row["run"]
    if not _valid("training", value) or baseline not in runs:
        return
    if any(run.get("endedBy") != "done" or run["state"] != "finished" or run["step"] != steps
           for run, steps in ((row, value), (runs[baseline], before))):
        return
    report = training_comparison.training_comparison(project, key, baseline)
    scores = report["practice"]
    # Auto-training enforces a decreasing wall-clock ceiling. Both schedules
    # must complete every step for their training settings to be comparable.
    changes = [row for row in report["changes"] if row["key"] != "timeLimitMinutes"]
    if (not report["comparable"] or scores["regressed"] or not scores["fixed"]
            or len(changes) != 1 or changes[0]["key"] != "maxSteps"
            or changes[0]["before"] != before or changes[0]["after"] != value
            or reviews.get(report["stamp"], "advance") != "advance"):
        return
    sample = {r["prompt"] for r in read_lines(begin.SAMPLES / "practice.jsonl")}
    if any(isinstance(r.question, str) and r.question in sample for r in p.part(key, "practice")):
        return
    detail = f"{scores['fixed']} fixed · No regressions across {scores['total']} practice cases"
    return _item(project, "training", key, value, detail, ["training-compare", key, baseline], report["stamp"])


def _verified(project, lane=None, key=None):
    from . import reading_inference, reading_training, training_reviews

    p = Project(project)
    with traces.store(project) as db:
        if db is None:
            return
        if lane in (None, "agent") and db.execute(
                "SELECT 1 FROM sqlite_master WHERE type='table' AND name='iterations'").fetchone():
            records = None
            for id, raw in db.execute("SELECT id,record FROM iterations WHERE json_type(record,'$.reading')='object' ORDER BY rowid DESC"):
                if key is None or key == id:
                    if records is None:
                        records = list(traces.records(db, "regression", summaries=True))
                    if item := _agent(p.root.resolve(), json.loads(raw), records):
                        yield item
        if lane in (None, "inference") and reading_inference._exists(db):
            for id, raw in db.execute("SELECT result,method FROM reading_inference WHERE result IS NOT NULL ORDER BY rowid DESC"):
                if key is None or key == id:
                    try:
                        if item := _inference(p.root.resolve(), db, json.loads(raw), id):
                            yield item
                    except (Problem, KeyError, TypeError, ValueError):
                        continue  # Removed baseline or missing measurement.
        if lane in (None, "training") and reading_training._exists(db):
            runs = {r["run"]: r for r in p.runs()}
            methods = dict(db.execute("SELECT tag,method FROM reading_training"))
            reviews = {}
            if training_reviews._exists(db):
                reviews = dict(db.execute("SELECT stamp,json_extract(record,'$.decision') FROM training_reviews"))
            for id, row in reversed(runs.items()):
                if (key is None or key == id) and row.get("tag") in methods:
                    try:
                        if item := _training(p.root.resolve(), p, row, json.loads(methods[row["tag"]]), runs, reviews):
                            yield item
                    except (Problem, KeyError, TypeError, ValueError):
                        continue  # The underlying job or evidence may have been removed.


@call
def reading_methods(project):
    """Only the current project supplies evidence, details and links."""
    available = _available()
    verified = [dict(item, shared=dict(lane=item["lane"], value=item["value"]) in available)
                for item in _verified(project)]
    return dict(verified=verified, available=available)


@call
def share_reading_method(project, lane, id, stamp, approved=False):
    if approved is not True:
        raise Problem("Confirm this setting before sharing it with your other projects.")
    current = next(_verified(project, lane, id), None)
    if not current or current["stamp"] != stamp or current["id"] != id or current["lane"] != lane:
        raise Problem("The result changed or no longer qualifies. Refresh your methods.", "changed")
    method = dict(lane=lane, value=current["value"])
    with locked(home() / ".reading-methods.lock"):
        available = _available()
        if method not in available:
            write_json(home() / "reading-methods.json", [method, *available])
    return method


@call
def remove_reading_method(lane, value, approved=False):
    if approved is not True or not _valid(lane, value):
        raise Problem("Confirm which setting to remove from your shared methods.")
    method = dict(lane=lane, value=value)
    with locked(home() / ".reading-methods.lock"):
        write_json(home() / "reading-methods.json", [row for row in _available() if row != method])
    return {"removed": True}
