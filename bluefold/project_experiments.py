"""Project experiments are views over the original evidence. Only organization flags are mutable."""

from . import (
    agent_experiments,
    benchmarks,
    computers,
    inference_experiments,
    project_reports,
    reading_training,
    traces,
    training_reviews,
)
from .engine import Problem, tasks
from .engine.api import call
from .engine.files import digest, read_json
from .engine.project import Project

_TRAINING_STATES = {
    "ready": ("planned", "Ready to run"),
    "waiting": ("running", "Waiting"),
    "running": ("running", "Training"),
    "finished": ("review", "Finished"),
    "stalled": ("attention", "Stalled"),
    "stopped": ("attention", "Stopped"),
    "failed": ("attention", "Failed"),
    "unknown": ("attention", "Unknown state"),
}


def _training(project, db):
    """Read the project log and local status files. Do not resume a remote worker."""
    remote = computers.sent(project)
    linked = {tag for tag, in db.execute("SELECT tag FROM reading_training")} if reading_training._exists(db) else set()
    for row in project.runs():
        name = row["run"]
        state = row["state"]
        if name in remote and state == "ready":
            task = read_json(tasks.place(computers.id_of(project, name)) / "status.json") or {}
            if "train" in task.get("about", {}).get("steps", []):
                state = {"waiting": "waiting", "running": "running", "failed": "failed",
                         "cancelled": "stopped"}.get(task.get("state"), state)
        status, label = _TRAINING_STATES.get(state, _TRAINING_STATES["unknown"])
        if not project.folder(name).is_dir():
            status, label = "stale", "Run folder missing"
        method = {"sft": "SFT", "dpo": "DPO"}.get(row.get("method"), "Training" if row.get("tool") else "Imported log")
        detail = {"planned": "Review the configuration before starting this run.",
                  "running": "Open the run to follow progress.",
                  "attention": "Inspect the run log before retrying.",
                  "stale": "Only recorded history is available.",
                  "review": "Inspect validation results before choosing a model."}[status]
        practice = (row.get("answers") or {}).get("practice")
        if status == "review" and practice and all(type(practice.get(k)) is int for k in ("matches", "rows")):
            detail = f"Practice · {practice['matches']} of {practice['rows']} matched. Check held-out tasks before adoption."
        suffix = " · Research linked" if row.get("tag") in linked else ""
        yield dict(id=f"run:{name}", workspace="training", kind="run", title=name,
                   subtitle=f"{method} · {label}{suffix}", status=status, detail=detail, ref=dict(run=name),
                   updatedAt=row.get("endedAt") or row.get("changedAt") or row.get("startedAt") or row["createdAt"])


def _entries(db, project):
    flags = {}
    if db is not None and db.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='experiment_flags'").fetchone():
        flags = {key: (bool(pin), bool(archive), revision) for key, pin, archive, revision in
                 db.execute("SELECT id, pinned, archived, revision FROM experiment_flags")}
    records = [*project_reports.entries(db, project.root), *agent_experiments.entries(db), *_training(project, db), *training_reviews.entries(db), *inference_experiments.entries(db),
               *benchmarks.entries(db, str(project.root.resolve()))]
    for item in records:
        pinned, archived, revision = flags.get(item["id"], (False, False, 0))
        item.update(pinned=pinned, archived=archived)
        # The same run name in another project cannot authorize a write here.
        item["stamp"] = digest([str(project.root), revision, item])
    records.sort(key=lambda row: (row["updatedAt"], row["id"]), reverse=True)
    records.sort(key=lambda row: (row["archived"], not row["pinned"]))
    return records


@call
def project_experiments(project):
    """Read three workspaces in one project without creating a database."""
    with traces.store(project) as db:
        return _entries(db, Project(project))


@call
def organize_experiment(project, id, stamp, action):
    """Update just this row's visibility after checking its current evidence and flags."""
    if action not in ("pin", "unpin", "archive", "restore"):
        raise Problem("Choose pin, unpin, archive or restore.")
    traces.field(id, 256, "an experiment ID")
    traces.field(stamp, 64, "the current experiment stamp")
    with traces.store(project, writing=True) as db:
        item = next((r for r in _entries(db, Project(project)) if r["id"] == id), None)
        if not item or stamp != item["stamp"]:
            raise Problem("This experiment changed. Refresh the list and try again.", "not_ready")
        if item["archived"] != (action == "restore"):
            raise Problem("Refresh the list and choose an available action.")
        db.execute("""CREATE TABLE IF NOT EXISTS experiment_flags (
            id TEXT PRIMARY KEY, pinned INTEGER NOT NULL, archived INTEGER NOT NULL, revision INTEGER NOT NULL)""")
        db.execute("""INSERT INTO experiment_flags VALUES(?,?,?,1)
            ON CONFLICT(id) DO UPDATE SET pinned=excluded.pinned, archived=excluded.archived, revision=revision+1""",
                   (id, action == "pin", action == "archive"))
    return {"updated": True}
