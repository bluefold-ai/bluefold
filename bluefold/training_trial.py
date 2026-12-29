"""Offer one controlled change to a finished local job. Drafting never starts it."""

from pathlib import Path

from . import computers, platforms
from .engine import Problem, data, job, models, tools
from .engine.files import digest, sha
from .engine.project import Project

_FIELDS = ("run", "jobId", "model", "revision", "method", "device", "tool", "toolVersion", "set", "testSet",
           "settings", "state", "endedBy", "step")
_CHANGED = "The source run or recommendation changed. Review the training workflow again."


def _eligible(row):
    tool = tools.TOOLS.get(row.get("tool"), {})
    return (not platforms.WINDOWS and row.get("origin") == "made here"
            and row.get("state") in ("finished", "failed", "stopped")
            and not row.get("computer") and not row.get("exported")
            and tool.get("label") == tools.RUNS and tool["version"] == row.get("toolVersion")
            and row.get("method") in tool["methods"] and bool(row.get("settings")))


def options(project, row):
    """Bind the editable fields to this revision. Creating a job also rechecks the saved inputs."""
    if not _eligible(row):
        return None
    values = {key: row["settings"].get(key) for key in ("maxSteps", "learningRate", "batch")}
    if any(type(v) not in (int, float) for v in values.values()):
        return None
    return dict(values=values, stamp=digest([str(Path(project).resolve()), {k: row.get(k) for k in _FIELDS}, "manual"]))


def offer(project, row, findings):
    """Only the setting and review stamp cross the UI boundary. No row contents."""
    if not _eligible(row):
        return None
    settings = row["settings"]
    for finding in findings:
        change = finding.get("change")
        if not isinstance(change, dict) or len(change) != 1:
            continue
        key, value = next(iter(change.items()))
        if key not in ("learningRate", "batch", "maxSteps") or type(value) not in (float, int) or value <= 0:
            continue
        try:
            after = job.checked({**settings, **change})[key]
        except (Problem, OverflowError):
            continue
        before = settings.get(key)
        if before is None or before == after:
            continue
        stamp = digest([str(Path(project).resolve()), {k: row.get(k) for k in _FIELDS}, finding])
        return dict(setting=key, before=before, after=after, stamp=stamp)
    return None


def _verify_source(p, row):
    """Check both the rendered job and the canonical split used to make another run."""
    run = row["run"]
    folder = p.folder(run)
    spec = job.verify(folder, p.made(run)["jobSha"])
    if sha(tools.lock(row["tool"])) != spec["files"]["requirements.lock"]:
        raise Problem("This run used different training dependencies. Keep its original environment.", "changed")
    parts = {part: data.stored(p.part(run, part)) for part in ("train", "practice")}
    if digest(parts)[:12] != row["set"]:
        raise Problem("Training or practice rows changed. Check the original data.", "changed")
    if p.has_test(run) and digest(data.stored(p.test(run)))[:12] != row.get("testSet"):
        raise Problem("The held-out rows changed. Check the original data.", "changed")
    # DPO uses the model template directly. Never substitute a different one.
    if row["method"] == "dpo":
        source = models.here(row["model"], row["revision"])[2]
        template = models.shown(source, spec.get("thinking") == "on")[0]
        if template != (folder / "chat_template.jinja").read_text(encoding="utf-8"):
            raise Problem("The model template no longer matches this run.", "changed")


def draft(project, run, stamp, approved=False, change=None, candidate=None, *, reading_stamp=None):
    """Recheck a recommendation or one user-selected setting before creating a local job."""
    from . import api, improve

    if approved is not True:
        raise Problem("Review the proposed change before creating a draft.")
    platforms.require_training()
    p = Project(project)
    p.made(run)
    row = next(r for r in p.runs() if r["run"] == run)
    if computers.where(p, run) or not _eligible(row):
        raise Problem("Choose a completed local training run made in this project.", "not_supported")
    if candidate is not None:
        # A follow-up is always based on the original run. Its stamp binds both
        # runs, the practice evidence and the proposed value, never a UI override.
        trial = api.training_comparison(project, candidate, run).get("followUp")
        if change is not None or not trial or trial["stamp"] != stamp:
            raise Problem(_CHANGED, "not_ready")
    elif change is None:
        trial = api.training_workflow(project, run).get("trial")
        if not trial or trial["stamp"] != stamp:
            raise Problem(_CHANGED, "not_ready")
    else:
        source = options(project, row)
        if not source or stamp != source["stamp"]:
            raise Problem(_CHANGED, "not_ready")
        trial = offer(project, row, [{"change": change}])
        if not trial:
            raise Problem("Change exactly one value. Use positive steps, learning rate or batch size.")
        # A research draft must never relabel an unrelated manual trial that
        # happened to use the same settings. Only the opaque stamp reaches the job.
        stamp = reading_stamp or digest([stamp, trial["setting"], trial["after"]])
    _verify_source(p, row)
    key = trial["setting"]
    # Keep the original step budget even if batch size changes. The explicit
    # maxSteps takes precedence over epochs in all native trainer adapters.
    settings = job.checked({**row["settings"], key: trial["after"]})
    note = f"From {run} · {key} changed from {trial['before']} to {trial['after']}."
    result = improve.again(p, run, settings, note, f"trial/{run}/{stamp}")
    return dict(run=result["run"], created=result["created"])
