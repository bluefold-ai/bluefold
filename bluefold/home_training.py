"""Read one training snapshot for Ask Yoomi. No raw rows, log text or run identifiers."""

import math
from collections import defaultdict
from pathlib import Path

from . import computers, projects, training_trial, training_workflow
from .engine import Problem, tasks
from .engine.files import read_json, read_lines
from .engine.project import Project
from .training_comparison import training_comparison_example

_MAX_BYTES = 16 * 1024 * 1024


def _check(path):
    if path.is_symlink() or (path.exists() and not path.is_file()):
        raise Problem("Choose the original training files without symbolic links.")
    if path.is_file() and path.stat().st_size > _MAX_BYTES:
        raise Problem("This training snapshot is too large for Home. Open the run to inspect it.")


def _saved(project, run):
    if not isinstance(project, (str, Path)) or not Path(project).is_absolute() or str(project) not in projects.known():
        raise Problem("Open the project containing this run first.", "not_found")
    if not isinstance(run, str):
        raise Problem("Choose a saved training run.")
    p = Project(project)
    folder = p.folder(run)
    if any(path.is_symlink() for path in (p.root, folder.parent, folder)) or not folder.is_dir():
        raise Problem("Choose an existing training run without symbolic links.", "not_found")

    # Avoid Project.runs(): it opens *other* runs' status files and may read legacy data splits.
    _check(p.history)
    events = [e for e in p.events() if e.get("run") == run]
    made = next((e for e in events if e["event"] == "created"), None)
    if not made:
        raise Problem("Choose a run recorded in this project.", "not_found")
    _check(folder / "status.json")
    status = read_json(folder / "status.json") or next(
        (e for e in reversed(events) if e["event"] in ("state", "ended")), {}
    )
    remote = any(e["event"] == "sent" for e in events)
    if status.get("state", "ready") == "ready" and remote:
        # Only the local mirror. Querying a remote task could resume a dropped connection.
        folder = tasks.place(computers.id_of(p, run))
        if folder.parent.is_symlink() or folder.is_symlink():
            raise Problem("Choose the original training mirror without symbolic links.")

    metrics = folder / "metrics.jsonl"
    _check(metrics)
    points = defaultdict(list)
    if metrics.is_file():
        for entry in read_lines(metrics):
            for key, value in entry.items():
                if key != "step":
                    points[key].append((entry.get("step"), value))
            missing = entry.get("notANumber", [])
            if not isinstance(missing, list) or not all(isinstance(key, str) for key in missing):
                raise Problem("Check the non-finite readings in this training run.")
            for key in missing:
                points[key].append((entry.get("step"), math.nan))
    recipe = dict(method={"sft": "SFT", "dpo": "DPO"}.get(made.get("method")),
                  tuning="LoRA" if made.get("origin") == "made here" else None,
                  settings=training_workflow._numbers(made.get("settings"), training_workflow._NUMBERS))
    answers = {e["part"]: e for e in events if e["event"] == "answered" and e.get("part") in ("practice", "practice-before")}
    row = dict(made, answers=answers, state=status.get("state"), endedBy=status.get("endedBy"),
               computer=remote, exported=computers.exports(made.get("tool")), settings=recipe["settings"])
    report = training_workflow._report(recipe, points, row)
    report["trialOptions"] = training_trial.options(project, row)
    return report


def training_report(run_id: str, project=None) -> dict:
    """Use the same allowlisted measurements as a training review, with no agent or trainer."""
    if run_id == "example" and project is None:
        facts = training_workflow.agent_facts(training_workflow.training_log(example=True)["workflow"])
        comparisons = []
        for steps in (60, 90):
            scores = training_comparison_example(steps=steps)["practice"]
            comparisons.append(dict(steps=steps, baselineSteps=120,
                                    **{k: scores[k] for k in ("total", "before", "after", "fixed", "regressed")}))
        return dict(simulated=True, **facts, comparisons=comparisons)

    try:
        report = _saved(project, run_id)
        facts = training_workflow.agent_facts(report)
        if trial := report["trialOptions"]:
            facts["trialSettings"] = trial["values"]
    except (OSError, ValueError, TypeError, KeyError, AttributeError, OverflowError, RecursionError):
        raise Problem("Could not read this training snapshot. Check the run and try again.") from None
    if not any(facts.get(k) for k in ("metrics", "signals", "practice", "hardware")):
        raise Problem("No training measurements yet. Choose a run with metrics or practice scores.", "not_ready")
    return dict(simulated=False, **facts)
