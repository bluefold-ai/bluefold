"""Project-local snapshots of goal experiments and version comparisons, separate from transfer history."""

import datetime
import hashlib
import json
import re
import uuid
from pathlib import Path

from . import __version__, code_files, projects, traces
from .engine import Problem, tasks
from .engine.api import call
from .engine.files import digest, read_json

_MODES = {"replay": "Prediction replay", "routing": "Request routing", "training": "Model training"}
_DECISIONS = {
    "review": ("review", "Ready for review"), "blocked": ("attention", "Change blocked"),
    "keep_baseline": ("decided", "Keep the baseline"), "needs_validation": ("attention", "Needs validation"),
}
_VALIDATION = {"unverified": "Source unverified", "reused": "Previously seen inputs", "not_run": "Validation skipped"}


def check_project(project):
    if not isinstance(project, (str, Path)) or str(project) not in projects.known() or not Path(project).is_dir():
        raise Problem("Open the project to access its experiment reports.")


def check_save(project, save, example):
    if type(save) is not bool or save and example:
        raise Problem("Use your own data and a boolean switch to save a project report.")
    if save:
        check_project(project)


def _exists(db):
    return db is not None and db.execute(
        "SELECT 1 FROM sqlite_master WHERE type='table' AND name='goal_reports'").fetchone()


def _key(row):
    value = row["input"]
    if isinstance(value, str):
        value = " ".join(value.split()).casefold()
    return digest(value)


def _evidence(db, report, splits):
    # Only index splits that the runner actually opened. Never inspect skipped held-out rows.
    used = {name: rows for name, rows in splits.items() if rows and name != "validation"}
    seen = {_key(row) for rows in used.values() for row in rows}
    checked = [_key(row) for row in splits["validation"]] if report.get("validation") is not None else []
    # BEGIN IMMEDIATE in traces.store serializes this check with the write, even across workers.
    db.execute("CREATE TABLE IF NOT EXISTS goal_inputs (fingerprint TEXT PRIMARY KEY)")
    for key in set(checked) - seen:
        if db.execute("SELECT 1 FROM goal_inputs WHERE fingerprint=?", (key,)).fetchone():
            seen.add(key)
    reused = sum(key in seen for key in checked)
    db.executemany("INSERT OR IGNORE INTO goal_inputs VALUES (?)", ((key,) for key in seen.union(checked)))
    return dict(validation="reused" if reused else "unverified" if checked else "not_run",
                reused=reused, checked=len(checked), development=len(used["development"]))


def imported_study(report):
    # A successful check on imported cases is useful for review. We cannot
    # establish independent acceptance or compute cost per accepted change.
    if study := report.get("study"):
        study["efficiency"].update(validatedImprovements=0, secondsPerImprovement=None,
                                   cpuSecondsPerImprovement=None, costPerImprovement=None)


def _require_validation(report):
    if report["decision"] == "review":
        report["decision"] = "needs_validation"
        if "policy" in report:
            report["policy"] = None
        if "training" in report:
            report["training"]["hasModel"] = False


def _summary(report, record):
    mode = record["mode"]
    status, decision = _DECISIONS[report["decision"]]
    if mode == "routing":
        stats = report["validation"] or report["development"]
        detail = f"Rerank limit {record['budget']}% · {stats['calls']} calls · Cost {stats['cost']:g}"
        budget = f"{record['budget']}% rerank limit"
        workspace = "inference"
    else:
        stats = report["validation"] or next((row for row in report["history"] if row["name"] == report["selected"]), None)
        trials = report.get("study", {}).get("trials", report["history"])
        budget = f"{record['budget']} trial" + ("s" if record["budget"] != 1 else "")
        detail = f"{len(trials)} of {record['budget']} trials used"
        workspace = "training" if mode == "training" else report.get("study", {}).get("area", "agent")
        if workspace == "systems":
            workspace = "inference"
    if stats:
        stage = "Validation" if report["validation"] else "Development"
        detail += f" · {stage} · {len(stats['fixed'])} fixed · {len(stats['regressed'])} regressed"
    return dict(id=record["id"], workspace=workspace, kind="goal", title=f"{_MODES[mode]} · {budget}",
                subtitle=f"{decision} · {_VALIDATION[record['validation']]}", status=status, detail=detail,
                ref=dict(reportId=record["id"]), updatedAt=record["createdAt"])


def _checksum(body):
    return hashlib.sha256(body.encode()).hexdigest()


def save_snapshot(db, summary, report):
    """Use the existing report table for both workflows, with separate IDs and kinds."""
    db.execute("""CREATE TABLE IF NOT EXISTS goal_reports (
        id TEXT PRIMARY KEY, summary TEXT NOT NULL, checksum TEXT NOT NULL, report TEXT)""")
    body = json.dumps(report, allow_nan=False, ensure_ascii=False)
    db.execute("INSERT INTO goal_reports VALUES (?,?,?,?)",
               (summary["id"], json.dumps(summary), _checksum(body), body))


def snapshot(db, key, kind):
    row = _exists(db) and db.execute("SELECT summary, checksum, report FROM goal_reports WHERE id=?", (key,)).fetchone()
    if not row or json.loads(row[0])["kind"] != kind:
        return None
    _, checksum, body = row
    if not isinstance(body, str) or _checksum(body) != checksum:
        raise Problem("This report changed or is missing. Only the historical summary is available.", "changed")
    return json.loads(body)


def record(project, mode, report, *, splits, budget, source_digest, task_id=None, model_digest=None, trainer_digest=None):
    """Only runner output can create a record. Do not persist the input file or model."""
    try:
        with traces.store(project, writing=True) as db:
            evidence = _evidence(db, report, splits)
            if evidence["reused"]:
                _require_validation(report)
            item = dict(id="goal:" + uuid.uuid4().hex, mode=mode, createdAt=datetime.datetime.now(datetime.UTC).isoformat(),
                        sourceDigest=source_digest,
                        budget=budget, version=__version__, **evidence)
            if task_id:
                item["taskId"] = task_id
                if model_digest and report["training"]["hasModel"]:
                    item["modelDigest"] = model_digest
                if trainer_digest:
                    item["trainerDigest"] = trainer_digest
            save_snapshot(db, _summary(report, item), dict(report, record=item))
        return item
    except (Problem, OSError):
        # A completed run can still be exported. Do not silently retry or approve a model.
        _require_validation(report)
        report["saveWarning"] = "Could not save or check prior inputs. Export the report and check the project folder."
        return None


def entries(db, project):
    if _exists(db):
        for summary, checksum, body in db.execute("SELECT summary, checksum, report FROM goal_reports"):
            row = json.loads(summary)
            if not isinstance(body, str) or _checksum(body) != checksum:
                row.update(status="stale", detail="The report changed or is missing. Historical result only. " + row["detail"])
                row["ref"] = {}
            elif row["workspace"] == "training":
                report = json.loads(body)
                check_artifacts(project, report)
                if report.get("stale"):
                    row.update(status="stale", detail=report["stale"] + " " + row["detail"])
            yield row


def _training_current(project, report, model):
    """Check linked artifacts without executing the trainer or resuming a worker."""
    record = report["record"]
    try:
        if "trainerDigest" in record:
            path = report["training"]["trainer"]
            source = code_files._read(Path(project), [path])[0][path]
            if digest(source) != record["trainerDigest"]:
                return False
        if "modelDigest" in record:
            if model is ...:
                if not re.fullmatch(r"goal_training-[0-9a-f]{10}", record["taskId"]):
                    return False
                folder = tasks.place(record["taskId"])
                path = folder / "model.json"
                if folder.is_symlink() or path.is_symlink() or not path.is_file():
                    return False
                model = read_json(path)
            if digest(model) != record["modelDigest"]:
                return False
    except (Problem, OSError, ValueError, RecursionError):
        return False
    return True


@call
def project_report(project, id, data=None):
    """Reopen a saved report without executing any methods or importing a trainer."""
    check_project(project)
    traces.field(id, 256, "a report ID")
    with traces.store(project) as db:
        report = snapshot(db, id, "goal")
        if report is None:
            raise Problem("This report is unavailable in the selected project.", "not_found")
    if data is not None:
        from .goal_experiments import _load

        report["sourceMatches"] = digest(_load(data)) == report["record"]["sourceDigest"]
        if not report["sourceMatches"]:
            report["stale"] = "This JSON differs from the recorded input. The decision applies only to the original data."
    check_artifacts(project, report)
    return report


def check_artifacts(project, report, *, model=...):
    """Keep historical judgments visible while withholding exports tied to stale evidence."""
    if "training" in report and "record" in report and not _training_current(project, report, model):
        report["stale"] = "The trainer or model changed or is unavailable. This is a historical result."
    if report.get("stale"):
        if "training" in report:
            report["training"]["hasModel"] = False
        if "policy" in report:
            report["policy"] = None
