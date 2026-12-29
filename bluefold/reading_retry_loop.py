"""Explore only approved retry limits. Keep exploratory evidence separate from the saved plan."""

import json
import time
import uuid
from pathlib import Path

from . import optimization, traces, verification, workflows
from .engine import Problem, tasks
from .engine.api import call
from .engine.files import digest, now
from .repeats import judge

tasks.WORK["reading_retry"] = __name__
_CHANGED = "The experiment changed or this approval was already used. Review the retry experiment again."


def _packet(db, project, id, revision, workflow, version, budget):
    preview, runner, cases = workflows._packet(db, id, revision, workflow, version)
    source = traces.read(db, id, revision)
    patch = preview.get("patch", {})
    if (not source.get("changeReading") or patch.get("op") != "limit_retries"
            or source.get("changeMetric") != "correctness" or source.get("changeThreshold") is None
            or preview["instruction"] != optimization._instruction(patch)):
        raise Problem("Choose a retry experiment from Research with a pass rate goal.")
    if not isinstance(budget, dict) or set(budget) != {"limits", "rounds", "seconds"}:
        raise Problem("Specify retry limits, rounds and a time budget.")
    limits, rounds, seconds = budget["limits"], budget["rounds"], budget["seconds"]
    if (not isinstance(limits, list) or not 2 <= len(limits) <= 4
            or any(type(n) is not int or not 0 <= n <= 3 for n in limits)
            or len(set(limits)) != len(limits) or patch["value"] not in limits):
        raise Problem("Include the saved limit and one or more different limits from 0 to 3.")
    if type(rounds) is not int or not 2 <= rounds <= len(limits) or type(seconds) is not int or not 1 <= seconds <= 3600:
        raise Problem("Choose at least two rounds, no more than the selected limits, and 1 to 3,600 seconds.")
    if any(judge(t["outcome"], t.get("verdict")) == "unknown" for t in cases.values()):
        raise Problem("Verify every baseline case before trying multiple limits.")
    variants = []
    for n in [patch["value"], *sorted(set(limits) - {patch["value"]})]:
        candidate = runner.review_patch(dict(patch, value=n))
        variants.append(dict(patch=candidate, instruction=optimization._instruction(candidate)))
    report = dict(preview, variants=variants, maxCalls=len(cases) * rounds, rounds=rounds, seconds=seconds,
                  threshold=source["changeThreshold"])
    stamp = digest(["reading-retry-loop-v1", str(traces.folder(project).resolve()), report])
    return dict(report, stamp=stamp), runner, cases


def _approval(db, id, revision, packet):
    # Each approval consumes the prior review, even if the worker dies before saving a report.
    last = None
    if _exists(db):
        last = db.execute("""SELECT stamp FROM reading_retry_loops WHERE source=? AND revision=?
                             ORDER BY rowid DESC LIMIT 1""", (id, revision)).fetchone()
    return digest([packet["stamp"], last[0] if last else None])


@call
def preview_reading_retry_loop(project, id, revision, workflow, version, budget):
    with traces.store(project) as db:
        packet, _, _ = _packet(db, project, id, revision, workflow, version, budget)
        return dict(packet, stamp=_approval(db, id, revision, packet))


@call
def run_reading_retry_loop(project, id, revision, workflow, version, budget, stamp, approved=False):
    if approved is not True:
        raise Problem("Review and approve all retry limits, inputs and the full workflow budget.")
    packet = preview_reading_retry_loop(project, id, revision, workflow, version, budget)
    if stamp != packet["stamp"]:
        raise Problem(_CHANGED, "changed")
    # Share the workflow's task key so one version cannot be launched twice concurrently.
    project = str(Path(project).expanduser().absolute())
    args = dict(project=project, id=id, revision=revision, workflow=workflow,
                version=packet["version"], budget=budget, stamp=stamp)
    key = digest([project, packet["version"]])
    return tasks.begin("reading_retry", {"source": id}, args, id="workflow-" + key[:24],
                       total=packet["maxCalls"], unit="calls")


def _exists(db):
    return db and db.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='reading_retry_loops'").fetchone()


@call
def reading_retry_results(project, id, revision):
    with traces.store(project) as db:
        source = traces.read(db, id, revision)
        if not _exists(db):
            return []
        rows = [json.loads(raw) for raw, in db.execute(
            """SELECT report FROM reading_retry_loops WHERE source=? AND revision=? AND report!=''
               ORDER BY rowid DESC LIMIT 8""", (id, revision))]
        for row in rows:
            if "version" in row:
                suite = traces.regression(db, row["version"], summaries=True)
                # Deleted, replaced, or incomplete suites no longer support a comparison link.
                if (len(suite) != row["cases"] or any(t.get("workflowId") != row["id"] for t in suite.values())
                        or next(iter(suite.values()))["workflowBaseline"] != traces.suite_stamp(
                            traces.regression(db, source["version"], summaries=True))):
                    del row["version"]
                    row["stale"] = True
        return rows


class _TimeLimit(Exception):
    pass


def work(task, project, id, revision, workflow, version, budget, stamp):
    # BEGIN IMMEDIATE serializes review and claim. Commit before any external call, and leave
    # the empty report as a spent approval on failure or cancellation, never as evidence.
    with traces.store(project, writing=True) as db:
        task.check()
        packet, _, cases = _packet(db, project, id, revision, workflow, version, budget)
        if _approval(db, id, revision, packet) != stamp:
            raise Problem(_CHANGED, "changed")
        db.execute("""CREATE TABLE IF NOT EXISTS reading_retry_loops (
            stamp TEXT PRIMARY KEY, source TEXT NOT NULL, revision INTEGER NOT NULL, report TEXT NOT NULL)""")
        db.execute("INSERT INTO reading_retry_loops VALUES (?,?,?,'')", (stamp, id, revision))

    def verified(db):
        task.check()
        current, runner, _ = _packet(db, project, id, revision, workflow, version, budget)
        if (current["stamp"] != packet["stamp"] or not _exists(db) or not db.execute(
                "SELECT 1 FROM reading_retry_loops WHERE stamp=? AND report=''", (stamp,)).fetchone()):
            raise Problem(_CHANGED, "changed")
        return runner

    deadline = time.monotonic() + packet["seconds"]

    def check():
        task.check()
        if time.monotonic() >= deadline:
            raise _TimeLimit

    rounds, primary = [], []
    # A later round may not lose any previously observed pass, even one gained in exploration.
    protected = {t["id"] for t in cases.values() if judge(t["outcome"], t.get("verdict")) == "pass"}
    evidence = {t["id"]: [t] for t in cases.values()}
    variants = {item["patch"]["value"]: item for item in packet["variants"]}
    limit = packet["patch"]["value"]
    calls, stop = 0, ""
    for number in range(1, packet["rounds"] + 1):
        variant = variants.pop(limit)
        row = dict(limit=limit, checked=0, passed=0, met=False)
        rounds.append(row)
        passed = set()
        for old in cases.values():
            task.tell(f"Round {number} · Retry limit {limit}", done=calls, at_once=True)
            with traces.store(project) as db:
                runner = verified(db)
            try:
                check()
                calls += 1
                answer = runner.run(old["prompt"], **variant, check=check)
                check()
            except _TimeLimit:
                stop = "Time budget reached."
                break
            candidate = traces.stored_evidence(answer)
            outcome = judge(traces.outcome(old["expected"], answer["response"]), candidate.get("verdict"))
            prior = evidence[old["id"]]
            if outcome == "unknown" or (any(t.get("verdict") is not None or t.get("check") or t.get("state")
                                            for t in [*prior, candidate]) and verification.group_issue([*prior, candidate])):
                stop = "A grade or check is incomplete or no longer comparable."
                break
            prior.append(candidate)
            if number == 1:
                primary.append(answer)
            row["checked"] += 1
            if outcome == "pass":
                row["passed"] += 1
                passed.add(old["id"])
            elif old["id"] in protected:
                stop = "A previously passing case regressed."
                break
        if stop:
            break
        row["met"] = id in passed and 100 * len(passed) / len(cases) >= packet["threshold"]
        protected.update(passed)
        # Once the goal is met, try a smaller limit. Otherwise allow one more retry step.
        candidates = [n for n in variants if n < limit] if row["met"] else [n for n in variants if n > limit]
        if not candidates:
            stop = "No lower approved limit remains." if row["met"] else "No higher approved limit remains."
            break
        limit = max(candidates) if row["met"] else min(candidates)
    report = dict(id=uuid.uuid4().hex, rounds=rounds, calls=calls, cases=len(cases), maxCalls=packet["maxCalls"], seconds=packet["seconds"],
                  stop=stop or "Round limit reached.", createdAt=now())
    with traces.store(project, writing=True) as db:
        verified(db)
        # Only the complete original patch is valid evidence for this specific plan.
        if len(primary) == len(cases):
            metadata = dict(workflowId=report["id"], workflowCases=len(cases), workflowAttempt=1, workflowAttempts=1,
                            workflowBaseline=traces.suite_stamp(cases), trialSource=id, trialRevision=revision, harnessApplied=True)
            for old, answer in zip(cases.values(), primary, strict=True):
                workflows._save(db, old, answer, version, metadata)
            report["version"] = version
        db.execute("UPDATE reading_retry_loops SET report=? WHERE stamp=?", (json.dumps(report), stamp))
        task.check()
    task.tell(done=calls, at_once=True)
    return report
