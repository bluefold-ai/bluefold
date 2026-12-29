"""Turn a reading selection into a single, unstarted step-budget trial."""

import json

from . import computers, traces, training_trial
from .engine import Problem
from .engine.api import call
from .engine.files import digest
from .engine.project import Project
from .reading_experiments import same_passage
from .reading_reuse import checked_method


def _baselines(p):
    remote = computers.sent(p)
    for row in reversed(p.runs()):
        run = row["run"]
        if row["state"] != "finished" or run in remote or not (p.folder(run) / "job.json").is_file():
            continue
        source = training_trial.options(p.root, row)
        if source:
            yield row, source


@call
def reading_training_options(project):
    """Only propose jobs Bluefold made locally, newest first."""
    return [dict(run=row["run"], model=row["model"], steps=source["values"]["maxSteps"])
            for row, source in _baselines(Project(project))]


def _preview(p, run, steps, excerpt):
    selected = checked_method(excerpt, "training", steps)
    baseline = next((item for item in _baselines(p) if item[0]["run"] == run), None)
    if not baseline:
        raise Problem("Choose a finished local training run made in this project.", "not_ready")
    row, source = baseline
    if type(steps) is not int or not 1 <= steps <= 10_000_000:
        raise Problem("Enter a whole number of steps from 1 to 10,000,000.")
    trial = training_trial.offer(p.root, row, [dict(change=dict(maxSteps=steps))])
    if not trial:
        raise Problem("Choose a step count different from the baseline.")
    stamp = digest(["reading-training", source["stamp"], steps, selected])
    plan = dict(stamp=stamp, before=trial["before"], after=steps, model=row["model"], method=row["method"],
                seed=row["settings"]["seed"], batch=row["settings"]["batch"], learningRate=row["settings"]["learningRate"],
                train=row["rows"]["train"], practice=row["rows"]["practice"])
    return plan, source["stamp"], selected


@call
def preview_reading_training(project, run, steps, excerpt):
    """Review the one change without opening training examples or held-out answers."""
    return _preview(Project(project), run, steps, excerpt)[0]


@call
def draft_reading_training(project, run, steps, excerpt, stamp, approved=False):
    if approved is not True:
        raise Problem("Review the step change before saving a training draft.")
    p = Project(project)
    plan, source, selected = _preview(p, run, steps, excerpt)
    if plan["stamp"] != stamp:
        raise Problem("The passage, baseline or step count changed. Review the draft again.", "changed")
    # Link the checked selection by the opaque trial tag. Only the tag is
    # recorded in run listings and jobs. A retry repairs an interrupted save.
    method = dict(baseline=run, excerpt=selected, before=plan["before"], after=steps)
    with traces.store(project, writing=True) as db:
        db.execute("CREATE TABLE IF NOT EXISTS reading_training (tag TEXT PRIMARY KEY, method TEXT NOT NULL)")
        db.execute("INSERT OR IGNORE INTO reading_training VALUES(?,?)", (f"trial/{run}/{stamp}", json.dumps(method)))
        return training_trial.draft(project, run, source, True, dict(maxSteps=steps), reading_stamp=stamp)


def _exists(db):
    return db is not None and db.execute(
        "SELECT 1 FROM sqlite_master WHERE type='table' AND name='reading_training'"
    ).fetchone()


@call
def reading_training_source(project, run):
    """The archived passage remains available when the library entry changes."""
    tag = Project(project).made(run).get("tag")
    if tag:
        with traces.store(project) as db:
            if _exists(db):
                row = db.execute("SELECT method FROM reading_training WHERE tag=?", (tag,)).fetchone()
                if row:
                    return json.loads(row[0])


def history(project, excerpt):
    items = []
    with traces.store(project) as db:
        if not _exists(db):
            return []
        trials = {row["tag"]: row for row in Project(project).runs() if row.get("tag")}
        for tag, raw in db.execute("SELECT tag,method FROM reading_training ORDER BY rowid DESC"):
            link = json.loads(raw)
            if tag not in trials or not same_passage(link["excerpt"], excerpt):
                continue
            run, state = trials[tag]["run"], trials[tag]["state"]
            route = ["training-compare", run, link["baseline"]] if state == "finished" else ["runs", run]
            status = "Draft" if state == "ready" else state.capitalize()
            items.append(dict(title=f"Post-training · {run}", detail=f"Steps {link['before']} → {link['after']} · {status}",
                              route=route))
    return items


def loop_selection(p, baseline, draft, values):
    """Lock the first local trial and the interval for any follow-ups to the reviewed reading draft."""
    from . import training_optimization
    from .engine import job

    method = reading_training_source(p.root, draft)
    rows = {r["run"]: r for r in p.runs()}
    base, trial = rows.get(baseline), rows.get(draft)
    if (not method or not base or not trial or method["baseline"] != baseline or trial["state"] != "ready" or computers.where(p, draft)
            or method["before"] != base["settings"]["maxSteps"] or method["after"] != trial["settings"]["maxSteps"]
            or training_optimization._axis(base, trial) != "maxSteps"):
        raise Problem("Choose a ready, local step draft from this baseline.", "changed")
    before, after = method["before"], method["after"]
    low, high = sorted((before, after))
    if (values[0] != after or any(type(v) is not int or not low < v < high for v in values[1:])
            or values != sorted(set(values), reverse=after > before)):
        raise Problem("Start with the draft and use distinct steps toward the baseline.")
    job.verify(p.folder(draft), p.made(draft)["jobSha"])
    return dict(draft=draft, stamp=digest([method, p.made(draft)["jobSha"]]))


def link_follow_up(p, selection, run, steps):
    """Only an opaque draft reference travels through the automatic planner."""
    source = selection["draft"]
    method = reading_training_source(p.root, source)
    if not method or selection["stamp"] != digest([method, p.made(source)["jobSha"]]):
        raise Problem("The source training draft changed. Review the loop again.", "changed")
    with traces.store(p.root, writing=True) as db:
        db.execute("INSERT OR IGNORE INTO reading_training VALUES(?,?)",
                   (p.made(run)["tag"], json.dumps(dict(method, after=steps))))
