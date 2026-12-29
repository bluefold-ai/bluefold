"""Project-local runtime evidence, explicit labels and reproducible comparisons.

Keep the original event text out of the store. A successful process or a tool error alone
does not decide whether the agent did the right thing. Only labelled answers are scored.
"""

import contextlib
import json
import re
import sqlite3
import uuid
from pathlib import Path

from . import harness
from .engine import Problem, data
from .engine.files import digest, lines, now, write
from .engine.project import Project

CHANGE_KINDS = ("prompt", "tools", "context", "memory", "workflow", "routing", "data", "finetune", "rl", "model", "other")
CHANGE_METRICS = ("correctness", "cost", "tokens", "latency", "reliability")
_CHANGE_DETAILS = ("changeUpdatedAt", "changeStartRevision", "changeNote", "changeMetric", "changeTarget", "changePaper", "changeThreshold", "changeHarness", "changeReportId", "changeReading")


def field(value, size, label, *, multiline=False, optional=False):
    if not isinstance(value, str) or not optional and not value.strip() or len(value) > size:
        raise Problem(f"Give {label} with {'at most' if optional else '1 to'} {size:,} characters")
    if not all(c.isprintable() or multiline and c in "\t\n\r" for c in value):
        raise Problem(f"Remove control characters from {label}")
    return value.strip()


def folder(project):
    if not project:
        raise Problem("Open a project first")
    path = Path(project).expanduser().absolute() / "eval"
    if path.is_symlink() or (path / "traces.sqlite3").is_symlink():
        raise Problem("Use a project with its own Eval folder and database")
    return path


@contextlib.contextmanager
def store(project, *, writing=False):
    path = folder(project)
    file = path / "traces.sqlite3"
    if not writing and not file.is_file():
        yield None
        return
    path.mkdir(parents=True, exist_ok=True, mode=0o700)
    try:
        with contextlib.closing(sqlite3.connect(file, timeout=5)) as db, db:
            db.execute("PRAGMA trusted_schema=OFF")
            db.execute("PRAGMA secure_delete=ON")
            if writing:
                file.chmod(0o600)
                # Keep an empty, readable schema even if the first batch is rejected.
                db.execute("CREATE TABLE IF NOT EXISTS traces (id TEXT PRIMARY KEY, summary TEXT, record TEXT)")
                db.execute("""CREATE TABLE IF NOT EXISTS session_imports (
                    provider TEXT, snapshot TEXT, trace TEXT UNIQUE, PRIMARY KEY (provider, snapshot))""")
                db.execute("CREATE TABLE IF NOT EXISTS exported (question TEXT PRIMARY KEY)")
                db.execute("""CREATE TABLE IF NOT EXISTS iterations (
                    id TEXT PRIMARY KEY, source TEXT NOT NULL, candidate TEXT NOT NULL, record TEXT NOT NULL)""")
                db.execute("CREATE TABLE IF NOT EXISTS experiments (id TEXT PRIMARY KEY, source TEXT NOT NULL, record TEXT NOT NULL)")
                db.execute("""CREATE TABLE IF NOT EXISTS reproductions (
                    id TEXT PRIMARY KEY, source TEXT NOT NULL, summary TEXT NOT NULL, record TEXT NOT NULL)""")
                db.execute("BEGIN IMMEDIATE")
            else:
                db.execute("BEGIN")  # compare both versions in one read snapshot
            yield db
    except (sqlite3.Error, json.JSONDecodeError) as e:
        raise Problem("Cannot read or update the Eval database. Check the project folder and try again.", "not_ready") from e


def summary(t):
    return {k: v for k, v in t.items() if k not in ("events", "notes", "workflow", "harness", "harnessDiagnostics", "prompt", "expected", "actual", "review", *_CHANGE_DETAILS)}


def public_evidence(t):
    """Keep check and state equality tokens inside local comparisons."""
    result = t.copy()
    # Plan indexing metadata is private to the project experiment list.
    result.pop("changeStartRevision", None)
    result.pop("changeUpdatedAt", None)
    if reading := result.get("changeReading"):
        result["changeReading"] = {k: v for k, v in reading.items() if k != "baseline"}
    if check := result.pop("check", None):
        result["checkKind"] = check["kind"]
    if state := result.pop("state", None):
        result["stateSource"] = state["source"]
    return result


def persist(db, t):
    t["revision"] += 1
    db.execute("INSERT INTO traces VALUES(?,?,?) ON CONFLICT(id) DO UPDATE SET summary=excluded.summary, record=excluded.record",
               (t["id"], json.dumps(summary(t)), json.dumps(t)))
    return t


def make(parsed, name, version, example=False):
    events = parsed["events"]
    tools = [e for e in events if e["kind"] == "tool"]
    return dict(**parsed, id=uuid.uuid4().hex, name=field(name, 80, "a case name"), version=field(version, 40, "a version"),
                createdAt=now(), revision=0, steps=len(events), toolCalls=len(tools), toolErrors=sum(e["status"] == "error" for e in tools),
                example=example, prompt="", expected="", actual="", outcome="unknown", use="none", review=None)


def save(project, parsed, name, version):
    t = make(parsed, name, version)
    with store(project, writing=True) as db:
        return _with_findings(persist(db, t))


def listing(project):
    with store(project) as db:
        return [] if db is None else [public_evidence(json.loads(s)) for s, in db.execute("SELECT summary FROM traces ORDER BY rowid DESC")]


def read(db, id, revision=...):
    row = db.execute("SELECT record FROM traces WHERE id=?", (id,)).fetchone() if db else None
    if row is None:
        raise Problem("This trace is no longer in the project", "not_found")
    t = json.loads(row[0])
    if revision is not ... and (type(revision) is not int or t["revision"] != revision):
        raise Problem("This trace changed. Open it again to see the latest review.", "not_ready")
    return t


def _with_findings(trace):
    # Compute on read so existing records get the same checks without changing their revision.
    from .local_checks import findings
    if trace.get("generationMs") is not None:
        trace = {**trace, "notes": [*trace["notes"], f"Model generation only · {trace['generationMs']} ms. This excludes other request work."]}
    result = public_evidence(trace)
    result["findings"] = findings(trace)
    result.pop("harness", None)
    if not trace.get("answerOnly"):
        result["harnessDiagnostics"] = harness.diagnose(trace)
    return result


def get(project, id):
    with store(project) as db:
        return _with_findings(read(db, id))


def remove(project, id, revision):
    with store(project, writing=True) as db:
        read(db, id, revision)
        db.execute("DELETE FROM iterations WHERE source=? OR candidate=?", (id, id))
        db.execute("DELETE FROM session_imports WHERE trace=?", (id,))
        db.execute("DELETE FROM experiments WHERE source=?", (id,))
        if db.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='research_trials'").fetchone():
            db.execute("DELETE FROM research_trials WHERE source=?", (id,))
        if db.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='research_cases'").fetchone():
            db.execute("DELETE FROM research_cases WHERE source=?", (id,))
        if db.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='reading_retry_loops'").fetchone():
            db.execute("DELETE FROM reading_retry_loops WHERE source=?", (id,))
        db.execute("DELETE FROM reproductions WHERE source=?", (id,))
        db.execute("DELETE FROM traces WHERE id=?", (id,))
    return {"removed": True}


def outcome(expected, actual, *, capped=False):
    if expected and capped:
        # A prefix may match the reference even though generation did not finish.
        return "fail"
    if not expected or not actual:
        return "unknown"
    return "pass" if expected == actual else "fail"


def question(prompt):
    return data.parse(dict(prompt=prompt)).key


def records(db, use=None, version=None, *, labelled=False, summaries=False):
    if not db:
        return
    query = "SELECT summary FROM traces" if summaries else "SELECT record FROM traces"
    conditions, values = [], []
    for k, v in (("use", use), ("version", version)):
        if v is not None:
            conditions.append(f"json_extract(summary,'$.{k}')=?")
            values.append(v)
    if labelled:
        conditions.append("json_extract(summary,'$.use') != 'none'")
    if conditions:
        query += " WHERE " + " AND ".join(conditions)
    for row, in db.execute(query + " ORDER BY rowid", values):
        yield json.loads(row)


def check_label(db, t, prompt, use):
    if use != "none":
        key = question(prompt)
        if use == "regression" and db.execute("SELECT 1 FROM exported WHERE question=?", (key,)).fetchone():
            raise Problem("This input has already been sent to Train. Use a different question for regression.")
        for old in records(db, labelled=True):
            if old["id"] == t["id"] or old["use"] == "none":
                continue
            same = old["name"] == t["name"]
            if use != old["use"] and (same or question(old["prompt"]) == key):
                raise Problem("A case or input cannot be in both training and regression. Check the existing labels.")
            if same and use == "regression" and t["version"] == old["version"]:
                raise Problem("This case has a regression check for this version already")
            if use == "train" and question(old["prompt"]) == key:
                raise Problem("This input is already in the training set")


def label(project, id, revision, prompt, expected, actual, use):
    if use not in ("none", "train", "regression"):
        raise Problem("Choose investigation, regression or training")
    prompt, expected, actual = [field(value, 16000, key, optional=True, multiline=True)
                                for value, key in ((prompt, "the input"), (expected, "the expected answer"), (actual, "the observed answer"))]
    if use != "none" and (not prompt or not expected):
        raise Problem("Enter a task input and an expected answer first")
    with store(project, writing=True) as db:
        t = read(db, id, revision)
        if t.get("workflowId"):
            raise Problem("Workflow results are read-only. Edit the original case and run it again.")
        if t.get("changeHarness") and (use, prompt, expected, actual) != (t["use"], t["prompt"], t["expected"], t["actual"]):
            raise Problem("Remove the harness optimization before changing its case or labels.")
        check_label(db, t, prompt, use)
        if t.get("answerOnly"):
            changed_run = (prompt, actual) != (t["prompt"], t["actual"])
            if "verdict" in t and (changed_run or expected != t["expected"]):
                t["verdict"] = "unknown"
                if "check" in t:
                    del t["check"]
                    t.pop("state", None)
                    t["checkMissing"] = True
                t["notes"] = ["The labels changed. The original external check no longer applies. No runtime events were recorded."]
            if changed_run:
                t.update(durationMs=None, inputTokens=None, outputTokens=None)
                t.pop("costUsd", None)
                t.pop("generationMs", None)
                t["notes"] = ["The input or response changed. Original measurements and checks no longer apply. No runtime events were recorded."]
                if t.get("promptTrial"):
                    t["trialEdited"] = True
                    t["notes"].append("This answer was edited after a text-only prompt trial. No original agent tools were replayed.")
        t.update(prompt=prompt, expected=expected, actual=actual, use=use, outcome=outcome(expected, actual, capped=t.get("capped")), review=None)
        return _with_findings(persist(db, t))


def plan_metadata(trace):
    # An edit keeps the same plan. Clearing it ends that identity, so a
    # subsequent experiment on this case never inherits the previous archive.
    start = trace.get("changeStartRevision", trace["revision"]) if trace.get("changeKind") else trace["revision"] + 1
    return dict(changeUpdatedAt=now(), changeStartRevision=start)


def clear_change(trace):
    for key in ("changeKind", *_CHANGE_DETAILS):
        trace.pop(key, None)


def _citation(paper_id, previous):
    from . import papers

    if paper_id == "":
        return None
    paper_id = field(paper_id, 40, "a saved paper ID")
    # Snapshot only the citation. A later library edit or removal cannot rewrite the plan.
    if previous and previous["id"] == paper_id:
        return previous
    with papers._store() as db:
        if db is not None:
            row = db.execute("SELECT metadata FROM papers WHERE id=?", (paper_id,)).fetchone()
            if row:
                return dict(id=paper_id, title=json.loads(row[0])["title"])
    raise Problem("Choose a paper saved in your local library", "not_found")


def research_experiments(project, report_id):
    if not isinstance(report_id, str) or not re.fullmatch("[a-f0-9]{32}", report_id):
        raise Problem("Select a research report")
    with store(project) as db:
        plans, decisions = [], []
        if db is None:
            return dict(plans=plans, decisions=decisions)
        # Keep the private link out of ordinary summaries, comparisons and exports.
        rows = db.execute("""SELECT summary, json_extract(record,'$.changeMetric'), json_extract(record,'$.changeThreshold')
                             FROM traces WHERE json_extract(summary,'$.changeKind') IS NOT NULL
                               AND json_extract(record,'$.changeReportId')=? ORDER BY rowid DESC""", (report_id,))
        for raw, metric, threshold in rows:
            plan = dict(public_evidence(json.loads(raw)), changeMetric=metric or "correctness")
            if threshold is not None:
                plan["changeThreshold"] = threshold
            plans.append(plan)
        # Saving a decision clears the plan. Use the same read transaction for both
        # so a concurrent save can neither hide a result nor show it twice.
        if db.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='iterations'").fetchone():
            rows = db.execute("""SELECT record FROM iterations WHERE json_extract(record,'$.reportId')=?
                                 ORDER BY rowid DESC""", (report_id,))
            for raw, in rows:
                entry = json.loads(raw)
                linked = []
                for ref in entry.get("suite", {}).get("regressions", []):
                    row = db.execute("SELECT summary FROM traces WHERE id=?", (ref["id"],)).fetchone()
                    if row and (trace := json.loads(row[0]))["revision"] == ref["revision"]:
                        linked.append(public_evidence(trace))
                decisions.append(dict(entry, linkedRegressions=linked))
        return dict(plans=plans, decisions=decisions)


def change_fields(kind, note, target, metric, threshold, *, require_target=False):
    """Validate the editable fields shared by case and reader plans."""
    if kind not in CHANGE_KINDS:
        raise Problem("Choose what to change")
    if metric not in CHANGE_METRICS:
        raise Problem("Choose what to measure")
    if threshold is not None:
        if metric == "reliability":
            raise Problem("Use repeated trials to measure reliability")
        if type(threshold) not in (int, float) or not 0 <= threshold <= 100:
            raise Problem("Give the suite goal as a percentage from 0 to 100")
    note = field(note, 2000, "a proposed change", multiline=True)
    target = field(target, 500, "a target", multiline=True, optional=not require_target)
    fields = dict(changeKind=kind, changeNote=note, changeMetric=metric, changeTarget=target)
    if threshold is not None:
        fields["changeThreshold"] = threshold
    return fields


def plan_change(project, id, revision, kind, note, target="", paper_id="", metric="correctness", threshold=None, report_id=None, diagnosis_stamp=None):
    """Keep the plan with the original trace, separate from labels and agent input."""
    clear = kind == "" and note == ""
    if clear:
        if target != "" or paper_id != "" or metric != "correctness" or threshold is not None or report_id not in (None, ""):
            raise Problem("Clear the target, paper, metric, suite goal and report link when removing a plan")
    else:
        fields = change_fields(kind, note, target, metric, threshold)
    with store(project, writing=True) as db:
        t = read(db, id, revision)
        if diagnosis_stamp is not None:
            from .automatic_diagnosis import report_for

            report = report_for(db, t)
            if clear or not report["proposal"] or diagnosis_stamp != report["stamp"]:
                raise Problem("Diagnosis evidence changed. Reopen Diagnose and review the current findings before saving.", "not_ready")
        metadata = plan_metadata(t)
        previous = t.get("changePaper")
        previous_report = t.get("changeReportId")
        reading = t.get("changeReading")
        if not clear and t.get("changeHarness"):
            raise Problem("Edit the harness optimization or remove it before planning another change.")
        clear_change(t)
        if not clear:
            paper = _citation(paper_id, previous)
            t.update(**metadata, **fields, changePaper=paper)
            if reading:
                t["changeReading"] = reading
            # A removed report cannot be linked again, but its original plan stays editable.
            if report_id is None:
                report_id = previous_report
            elif report_id != "" and report_id != previous_report:
                from . import studies

                studies.research_report(report_id)
            if report_id:
                t["changeReportId"] = report_id
        return _with_findings(persist(db, t))


def review(project, id, revision, agent, model, preview, effort=None):
    from . import trace_review

    with store(project) as db:
        trace = read(db, id, revision)
    if preview != trace_review.preview(trace):
        raise Problem("Preview the current review request before sending it")
    answer = trace_review.review(trace, agent, model, effort, project=project)
    with store(project, writing=True) as db:
        t = read(db, id, revision)
        t["review"] = dict(**answer, agent=agent, model=model, at=now())
        return _with_findings(persist(db, t))


def regression(db, version, *, summaries=False):
    version = field(version, 40, "a version")
    return {t["name"]: t for t in records(db, "regression", version, summaries=summaries)}


def public_pairs(rows):
    """Remove equality tokens only after all comparisons have been computed."""
    for row in rows:
        for side in ("before", "after"):
            if row[side]:
                row[side] = public_evidence(row[side])
    return rows


def compare(project, before, after):
    """Raw answer comparison. Use agent_scorecard to judge external checks."""
    with store(project) as db:
        return public_pairs(comparison(db, before, after)[0])


def reading_baseline(records):
    """Pin the tasks and measured results, allowing changes to plans and reviews."""
    keys = ("id", "name", "prompt", "expected", "actual", "outcome", "verdict", "check", "state",
            "durationMs", "inputTokens", "outputTokens", "costUsd")
    return digest([digest([t.get(k) for k in keys]) for t in records])


def comparison(db, before, after, plan_id=None):
    """Read both versions and the optional private plan in the caller's transaction."""
    before, after = field(before, 40, "a baseline"), field(after, 40, "a candidate")
    if before == after:
        raise Problem("Choose two different versions")
    a, b = regression(db, before), regression(db, after)
    plan = None
    if plan_id is not None:
        plan = next((t for t in a.values() if t["id"] == plan_id and t.get("changeKind")), None)
        if not plan:
            raise Problem("The plan changed. Reopen the baseline case to review it.", "not_ready")
    rows = []
    for name in sorted(a.keys() | b.keys()):
        x, y = a.get(name), b.get(name)
        if not x or not y:
            change = "missing"
        elif any(x[key] != y[key] for key in ("prompt", "expected", "example")):
            change = "changed"
        elif "unknown" in (x["outcome"], y["outcome"]):
            change = "unknown"
        elif x["outcome"] == y["outcome"]:
            change = "same"
        else:
            change = "fixed" if y["outcome"] == "pass" else "regressed"
        row = dict(name=name, before=x and summary(x), after=y and summary(y), change=change)
        if plan and x is plan and change not in ("missing", "changed"):
            if observed := harness.compare(x, y):
                row["harnessComparison"] = observed
        rows.append(row)
    if plan:
        # An untouched candidate row alone cannot establish the integrity of a paired run.
        from .experiment_results import require_candidate

        trial = next((t for t in b.values() if t.get("experimentId")), None)
        if trial:
            try:
                require_candidate(db, trial)
            except Problem:
                for row in rows:
                    if row["after"]:
                        row["after"]["experimentStale"] = True
    if plan and any(t.get("workflowId") for t in b.values()):
        from .workflows import require_current

        try:
            require_current(db, plan, next(iter(b.values())))
        except Problem:
            for row in rows:
                if row["after"]:
                    row["after"]["experimentStale"] = True
    if plan and (baseline := plan.get("changeReading", {}).get("baseline")) and baseline != reading_baseline(a.values()):
        plan = dict(plan, readingBaselineChanged=True)
    return rows, plan


def suite_stamp(cases):
    return digest([(name, t["id"], t["revision"]) for name, t in cases.items()])


def suite(project, version):
    with store(project) as db:
        cases = regression(db, version)
    if not cases:
        raise Problem("Add a labelled trace to regression first")
    return dict(inputs=[dict(id=name, prompt=t["prompt"]) for name, t in cases.items()],
                stamp=suite_stamp(cases))


def check_reference(row, old):
    """If a results file repeats the input or answer key, bind it to the selected case."""
    if "simulated" in row and row["simulated"] is not old["example"]:
        raise Problem("The supplied simulated flag differs from the baseline. Keep sample results separate.")
    for key in ("prompt", "expected"):
        if key in row and field(row[key], 16000, key, multiline=True) != old[key]:
            raise Problem(f"The supplied {key} differs from the baseline. Check the case IDs and version.")


def answer_capped(row):
    """Normalize the two supported JSONL spellings without guessing from the response text."""
    flag = None
    for key in ("capped", "truncated"):
        if key in row:
            if type(row[key]) is not bool:
                raise Problem(f"Give {key} as true or false, or omit it")
            if flag is not None and flag != row[key]:
                raise Problem("Use matching values for capped and truncated")
            flag = row[key]
    return flag


def _identity(value, label, size=256):
    token = field(value, size, label)
    if token != value:
        raise Problem(f"Remove surrounding spaces from {label}")
    return token


def _external_check(row, evidence):
    """Validate adapter metadata. Labels are optional and never used for matching."""
    check = row.get("check")
    if not isinstance(check, dict) or check.keys() - {"id", "fingerprint", "kind", "name"}:
        raise Problem("Give check as an object with id, fingerprint and optional kind and name")
    if "verdict" not in evidence:
        raise Problem("Include a verdict with the external check")
    if "name" in check:
        _identity(check["name"], "check.name", 100)
    kind = check.get("kind", "other")
    if kind not in ("state", "reply", "other"):
        raise Problem("Give check.kind as state, reply or other")
    evidence["check"] = dict(id=_identity(check.get("id"), "check.id"), kind=kind,
                             fingerprint=_identity(check.get("fingerprint"), "check.fingerprint"))
    if "state" in row:
        state = row["state"]
        if not isinstance(state, dict) or state.keys() - {"source", "fingerprint", "runId"}:
            raise Problem("Give state as an object with source, fingerprint and optional runId")
        if state.get("source") not in ("live", "replay", "simulation"):
            raise Problem("Give state.source as live, replay or simulation")
        evidence["state"] = dict(source=state["source"], fingerprint=_identity(state.get("fingerprint"), "state.fingerprint"))
        if "runId" in state:
            evidence["state"]["runId"] = _identity(state["runId"], "state.runId")


def _answer_evidence(row):
    """Keep only explicit completion flags, measurements and external checks."""
    evidence = {}
    capped = answer_capped(row)
    if capped is not None:
        evidence["capped"] = capped
    for key in ("durationMs", "generationMs", "inputTokens", "outputTokens", "costUsd"):
        value = row.get(key)
        if value is None:
            continue
        integer = key in ("inputTokens", "outputTokens")
        if type(value) not in (int, float) or not 0 <= value < 2**53 or (integer and type(value) is not int):
            kind = "whole number" if integer else "number"
            raise Problem(f"Give {key} as a nonnegative {kind} below 2^53 or omit it")
        evidence[key] = value
    verdict = row.get("verdict")
    if verdict is not None:
        if type(verdict) is not str or verdict not in ("pass", "fail", "unknown"):
            raise Problem("Give verdict as pass, fail or unknown, or omit it")
        evidence["verdict"] = verdict
    if "check" in row or "state" in row:
        _external_check(row, evidence)
    return evidence


def stored_evidence(row):
    """Digest identifiers once at the storage boundary, including for workflow results."""
    evidence = _answer_evidence(row)
    for section, fields in (("check", ("id", "fingerprint")), ("state", ("fingerprint", "runId"))):
        values = evidence.get(section, {})
        for key in fields:
            if key in values:
                values[key] = digest([section, key, values[key]])
    return evidence


def save_answer(db, old, version, row, *, simulation=False, trial_source=None, experiment=None):
    """Persist one answer in the caller's transaction. Trial metadata is assigned locally."""
    actual = field(row.get("response"), 16000, "the observed answer", multiline=True, optional=True)
    evidence = stored_evidence(row)
    note = "Any measurements or external check shown came with the answer." if evidence else "Answer only."
    if old.get("verdict") is not None and "verdict" not in evidence:
        evidence.update(verdict="unknown", checkMissing=True)
        note = "The baseline had an external check. This answer is missing its verdict."
    if simulation:
        note = "Prompt trial. Text-only simulation using a proposed instruction. No original agent tools were replayed."
        evidence["promptTrial"] = True
        if trial_source:
            evidence.update(trialSource=trial_source[0], trialRevision=trial_source[1])
    if experiment:
        evidence.update(experimentId=experiment[0], experimentArm=experiment[1])
        note = f"Paired prompt experiment ({experiment[1]}). Text-only simulation. No original agent tools were replayed."
    event = dict(kind="message", status="unknown", label="Recorded answer", startMs=None, durationMs=None, parent=None)
    t = make(dict(source="bluefold", status="unknown", inputTokens=None, outputTokens=None, durationMs=None,
                  events=[event], notes=[note + " No runtime events were recorded."]), old["name"], version, old["example"])
    t.update(use="regression", prompt=old["prompt"], expected=old["expected"], actual=actual,
             outcome=outcome(old["expected"], actual, capped=evidence.get("capped")),
             answerOnly=True, **evidence)
    return persist(db, t)


def score(project, baseline, version, stamp, answers, *, simulation=False, trial_source=None):
    """Score only supplied outputs. Never execute recorded actions."""
    version = field(version, 40, "a new version")
    if not isinstance(answers, list) or not 1 <= len(answers) <= 5000:
        raise Problem("Give 1 to 5,000 answers with case IDs")
    with store(project, writing=True) as db:
        cases = regression(db, baseline)
        if stamp != suite_stamp(cases):
            raise Problem("The baseline changed. Load the cases again before scoring.")
        if regression(db, version):
            raise Problem("This version already has results. Choose a new version.")
        seen = set()
        for row in answers:
            name = row.get("id") if isinstance(row, dict) else None
            if not isinstance(name, str) or name not in cases or name in seen:
                raise Problem("Each answer needs a unique case ID from this baseline")
            seen.add(name)
            old = cases[name]
            check_reference(row, old)
            save_answer(db, old, version, row, simulation=simulation, trial_source=trial_source)
    return dict(version=version, scored=len(seen), missing=len(cases) - len(seen))


def training(project, method, ids):
    if method not in ("sft", "dpo") or not isinstance(ids, list) or not ids or len(ids) > data.LIMIT:
        raise Problem("Choose training examples and SFT or DPO")
    rows = []
    with store(project, writing=True) as db:
        for item in ids:
            if not isinstance(item, dict) or not isinstance(item.get("revision"), int):
                raise Problem("Select examples again")
            t = read(db, item.get("id"), item["revision"])
            if t["use"] != "train":
                raise Problem("Only reviewed training examples can go to Train")
            if method == "dpo" and outcome(t["expected"], t["actual"]) != "fail":
                raise Problem("DPO needs a different, rejected answer for every input")
            pair = dict(chosen=t["expected"], rejected=t["actual"]) if method == "dpo" else dict(response=t["expected"])
            rows.append(dict(id=t["id"], prompt=t["prompt"], **pair))
        if len({r["id"] for r in rows}) != len(rows):
            raise Problem("Choose each example once")
        name = f"eval-{method}-{digest(rows)[:16]}.jsonl"
        path = folder(project) / name
        keys = [question(r["prompt"]) for r in rows]
        if Project(project).kept_back().intersection(keys):
            raise Problem("This selection overlaps the project’s reserved test questions. Choose other training inputs.", "test_questions")
        db.executemany("INSERT OR IGNORE INTO exported VALUES(?)", [(key,) for key in keys])
        write(path, lines(rows))
        path.chmod(0o600)
    return dict(name=name, path=str(path), rows=len(rows), method=method)


def examples(project):
    """A synthetic two-release investigation. Never mix this with real observations."""
    from .harness_capture import Capture

    with store(project, writing=True) as db:
        if db.execute("SELECT 1 FROM traces LIMIT 1").fetchone() or db.execute("SELECT 1 FROM exported LIMIT 1").fetchone():
            raise Problem("Use an empty project for the example")
        for version in ("1.7", "1.8"):
            for i in range(11, 19):
                unavailable = i in (13, 18)
                retry = i == 16 or unavailable
                expected = "unknown" if unavailable else "pending" if i in (14, 17) else "settled"
                actual = ({"1.7": {14: "settled", 18: "settled"}, "1.8": {12: "unknown"}}[version]).get(i, expected)
                events = []

                def step(kind, label, ms, duration, status="ok", parent=0, events=events):
                    events.append(dict(kind=kind, label=label, startMs=ms, durationMs=duration, status=status, parent=parent))

                step("agent", "Refund assistant", 0, 2750 if retry else 1700, parent=None)
                step("model", "Choose a tool", 32, 370)
                step("tool", "Refund lookup · HTTP 503" if retry else "Refund lookup · " + expected, 450, 600, "error" if retry else "ok")
                if retry:
                    step("tool", "Retry · HTTP 503" if unavailable else "Retry · settled", 1200, 715, "error" if unavailable else "ok")
                step("model", "Read the receipt", 2000 if retry else 1110, 400)
                step("message", "Reply · " + actual, 2480 if retry else 1560, 100)
                parsed = dict(source="bluefold", status="ok", inputTokens=550 + 8*i, outputTokens=48 + i,
                              durationMs=events[0]["durationMs"], events=events, notes=["Synthetic example. The expected status comes from the receipt or the fallback rule."])
                capture = Capture()
                capture.tool(2, "lookup", {"refund": i})
                capture.complete(2)
                if retry:
                    capture.tool(3, "lookup", {"refund": i})
                capture.finish(parsed)
                t = make(parsed, f"RF-{i:03}", version, True)
                t.update(use="regression", prompt=f"Classify refund RF-{i:03}. Lookup result: {'unavailable' if unavailable else expected}. Reply settled, pending or unknown.",
                         expected=expected, actual=actual, outcome=outcome(expected, actual))
                persist(db, t)
    return {"count": 16}
