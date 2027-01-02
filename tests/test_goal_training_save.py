"""Project reports from completed desktop training jobs, independent of transfer history."""

import json
import time

import pytest

from bluefold import api, projects
from bluefold.engine import Problem, tasks
from bluefold.engine.files import digest, home

from .test_goal_training import complete, custom, setup, trainer


def _start(args, *, approved=False):
    preview = api.preview_goal_training(**args)
    return api.start_goal_training(**args, stamp=preview["stamp"], approved=approved, save=True)


def _saved(args):
    task = api.task(_start(args, approved=bool(args.get("trainer")))["id"], wait=15)
    assert task["state"] == "done", task
    return task, api.goal_training_result(task["id"], args["project"])


def _stale(project, record):
    [entry] = [row for row in api.project_experiments(project) if row["ref"].get("reportId") == record["id"]]
    assert entry["status"] == "stale"
    report = api.project_report(project, entry["ref"]["reportId"])
    assert report["stale"] and not report["training"]["hasModel"]
    assert api.goal_training_result(record["taskId"], project) == report
    return report


def test_saving_requires_real_cases_a_known_project_and_a_boolean(place):
    project = projects.remember(place / "work")["folder"]
    args = dict(setup(example=False), project=project)
    with pytest.raises(Problem, match="project"):
        _start(setup(example=False))
    with pytest.raises(Problem, match="own data"):
        _start(dict(setup(), project=project))
    stamp = api.preview_goal_training(**args)["stamp"]
    for value in (1, "true", None):
        with pytest.raises(Problem):
            api.start_goal_training(**args, stamp=stamp, save=value)
    projects.forget(project)
    with pytest.raises(Problem, match="project"):
        api.start_goal_training(**args, stamp=stamp, save=True)
    assert not api.tasks("goal_training")
    assert not (place / "work" / "eval").exists()


def test_training_report_reopens_with_model_and_prevents_repeat_export(place):
    project = projects.remember(place / "work")["folder"]
    args = dict(setup(example=False), project=project, staged=True)
    _, local = complete(args)
    assert "record" not in local and not api.project_experiments(project)
    task, first = _saved(args)
    record = first["record"]
    assert record["taskId"] == task["id"] and record["validation"] == "unverified"
    assert record["sourceDigest"] == digest(json.loads(args["data"]))
    assert first["training"]["hasModel"] and first["decision"] == "review"
    [entry] = api.project_experiments(project)
    assert entry["workspace"] == "training" and entry["kind"] == "goal"
    assert entry["ref"]["reportId"] == record["id"]
    assert api.project_report(project, record["id"]) == first
    assert digest(api.goal_training_model(record["taskId"], project)) == record["modelDigest"]
    assert not (home() / "goal-training-history.json").exists()
    assert not (tasks.place(task["id"]) / "request.json").exists()
    for row in json.loads(args["data"])["training"]:
        assert row["input"] not in json.dumps(first)

    task, repeat = _saved(args)
    assert repeat["record"]["validation"] == "reused"
    assert repeat["decision"] == task["result"]["decision"] == "needs_validation"
    assert not repeat["training"]["hasModel"] and not task["result"]["hasModel"]
    assert not (tasks.place(task["id"]) / "model.json").exists()
    with pytest.raises(Problem):
        api.goal_training_model(task["id"], project)
    assert api.project_report(project, repeat["record"]["id"]) == repeat
    assert api.project_report(project, record["id"]) == first
    for report in (local, first, repeat):
        efficiency = report["study"]["efficiency"]
        assert efficiency["validatedImprovements"] == 0
        assert efficiency["secondsPerImprovement"] is None
        assert efficiency["cpuSecondsPerImprovement"] is None
        assert efficiency["costPerImprovement"] is None
        assert efficiency["predictions"] == local["study"]["efficiency"]["predictions"]
    (tasks.place(record["taskId"]) / "model.json").write_text("{}")
    with pytest.raises(Problem, match="changed"):
        api.goal_training_model(record["taskId"], project)
    _stale(project, record)


def test_blocked_project_storage_keeps_task_report_and_withholds_model(place):
    project = projects.remember(place / "work")["folder"]
    (place / "work" / "eval").write_text("existing file")
    task, report = _saved(dict(setup(example=False), project=project))
    assert "record" not in report and report["saveWarning"]
    assert report["decision"] == "needs_validation" and report["validation"]["accepted"]
    assert not task["result"]["hasModel"]
    assert not (tasks.place(task["id"]) / "model.json").exists()
    assert (place / "work" / "eval").read_text() == "existing file"


@custom
def test_unapproved_and_cancelled_exports_do_not_save_custom_training(place):
    marker = place / "exporting"
    source = api.goal_training_example()["starter"].split("def export_model(")[0] + f"""
def export_model(model):
    import time
    open({str(marker)!r}, "w").close()
    time.sleep(120)
"""
    args = trainer(place, source, example=False)
    project = args["project"]
    with pytest.raises(Problem, match="approve"):
        _start(args)
    assert not api.goal_training_runs(project)
    task = _start(args, approved=True)
    deadline = time.monotonic() + 10
    while not marker.exists() and time.monotonic() < deadline:
        time.sleep(0.05)
    assert api.cancel(task["id"])["state"] == "cancelled"
    assert marker.exists() and not api.project_experiments(project)
    assert not (tasks.place(task["id"]) / "model.json").exists()


@custom
def test_recent_and_project_training_recheck_artifacts_before_export(place):
    args = trainer(place, example=False)
    project = args["project"]
    task, report = _saved(args)
    assert report["record"]["validation"] == "unverified"
    assert api.project_report(project, report["record"]["id"]) == report
    assert report["training"]["trainer"] == "trainer.py"
    assert api.goal_training_model(task["id"], project)["weights"]
    path = place / "work" / "trainer.py"
    source = path.read_text(encoding="utf-8")
    assert digest(source) == report["record"]["trainerDigest"]
    marker = place / "should-not-import"
    path.write_text(f'open({str(marker)!r}, "w").close()\n' + source, encoding="utf-8")
    _stale(project, report["record"])
    with pytest.raises(Problem, match="changed"):
        api.goal_training_model(task["id"], project)
    assert not marker.exists()
    path.write_text(source, encoding="utf-8")
    assert api.project_report(project, report["record"]["id"]) == report
    assert api.goal_training_result(task["id"], project) == report
    assert api.goal_training_model(task["id"], project)["weights"]
    (tasks.place(task["id"]) / "model.json").unlink()
    reopened = _stale(project, report["record"])
    assert reopened["validation"] == report["validation"]
    with pytest.raises(Problem, match="unavailable"):
        api.goal_training_model(task["id"], project)
