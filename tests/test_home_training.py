"""Ask Yoomi reads just the selected local snapshot. No model or GPU required."""

import json

import pytest

from bluefold import api, computers, home_training, projects, training_workflow
from bluefold.engine import Problem, tasks
from bluefold.engine.files import write_json
from bluefold.engine.project import Project
from bluefold.home_training import training_report

from .conftest import write

RUN = "run-0001"
SECRET = "private-name"


def test_sft_example_uses_practice_totals():
    report = training_report("example")
    assert report["simulated"] and report["method"] == "SFT"
    validation = next(m for m in report["metrics"] if m["key"] == "evalLoss")
    assert (validation["bestStep"], validation["best"], validation["last"]) == (60, 1.07, 1.26)
    assert report["comparisons"] == [
        dict(steps=60, baselineSteps=120, total=40, before=30, after=34, fixed=5, regressed=1),
        dict(steps=90, baselineSteps=120, total=40, before=30, after=33, fixed=3, regressed=0),
    ]
    assert "RF-" not in json.dumps(report)


def test_saved_run_uses_review_facts_without_sharing_text(place, new):
    new("--system", SECRET)
    projects.remember(place)
    project = Project(place)
    with project.lock():
        project.add("answered", RUN, part="practice", rows=30, matches=18, note=SECRET)
        project.add("answered", RUN, part="test", rows=934, matches=913)
    path = project.folder(RUN) / "metrics.jsonl"
    write(path, [dict(step=s, loss=1 / s, evalLoss=v, **{SECRET: 841}) for s, v in [(1, 2), (3, 1), (5, 1.2), (10, 1.4)]])
    expected = training_workflow.agent_facts(training_workflow.training_workflow(str(place), RUN))
    before = {p: p.stat().st_mtime_ns for p in place.rglob("*")}
    report = training_report(RUN, str(place))
    assert report == dict(simulated=False, **expected)
    assert report["signals"] == ["validation_rise"]
    assert report["practice"] == {"practice": {"rows": 30, "matches": 18}}
    encoded = json.dumps(report, allow_nan=False)
    for private in (str(place), RUN, SECRET, "test", "913", "934", "841"):
        assert private not in encoded
    assert {p: p.stat().st_mtime_ns for p in place.rglob("*")} == before
    write(path, [dict(step=3, notANumber=["loss"])])
    assert "not_a_number" in training_report(RUN, str(place))["signals"]


def test_remote_run_only_reads_local_mirror(place, new, monkeypatch):
    new()
    projects.remember(place)
    project = Project(place)
    with project.lock():
        project.add("sent", RUN, to=SECRET)
    folder = tasks.place(computers.id_of(project, RUN))
    write_json(folder / "live.json", dict(state="running", step=6, reason=SECRET))
    write(folder / "metrics.jsonl", [dict(step=6, loss=0.89, gpu_utilization_pct=72)])
    monkeypatch.setattr(computers, "going", lambda *_: pytest.fail("No SSH"))
    monkeypatch.setattr(Project, "runs", lambda *_: pytest.fail("Do not open other runs"))
    report = training_report(RUN, str(place))
    assert report["metrics"][0]["last"] == 0.89
    assert report["hardware"]["gpuUtilizationPct"] == {"step": 6, "value": 72, "unit": "%"}
    assert SECRET not in json.dumps(report)


def test_only_recorded_runs_of_known_projects(place, new):
    new()
    with pytest.raises(Problem, match="Open the project"):
        training_report(RUN, str(place))
    projects.remember(place)
    for run in ("example", str(place), "../run-0001", [], "run-9999"):
        with pytest.raises(Problem):
            training_report(run, str(place))
    with pytest.raises(Problem, match="No training measurements"):
        training_report(RUN, str(place))
    (place / "runs" / "run-9999").mkdir()
    with pytest.raises(Problem, match="recorded"):
        training_report("run-9999", str(place))


def test_oversized_or_malformed_metrics_fail_locally(place, new, monkeypatch):
    new()
    projects.remember(place)
    path = Project(place).folder(RUN) / "metrics.jsonl"
    path.write_text(SECRET + "\n")
    with pytest.raises(Problem, match="Could not read"):
        training_report(RUN, str(place))
    monkeypatch.setattr(home_training, "_MAX_BYTES", Project(place).history.stat().st_size)
    path.write_text(" " * (home_training._MAX_BYTES + 1))
    with pytest.raises(Problem, match="too large"):
        training_report(RUN, str(place))


def test_reject_linked_snapshot(place, new):
    new()
    projects.remember(place)
    path = Project(place).folder(RUN) / "metrics.jsonl"
    try:
        path.symlink_to(place / "train.jsonl")
    except OSError:
        pytest.skip("Creating symbolic links is unavailable")
    with pytest.raises(Problem, match="symbolic"):
        training_report(RUN, str(place))


def test_only_eligible_local_trials_offer_editable_settings(place, new):
    new()
    projects.remember(place)
    project = Project(place)
    with project.lock():
        project.add("ended", RUN, state="failed", endedBy="out_of_memory", step=4)
    expected = training_workflow.training_workflow(str(place), RUN)["trialOptions"]
    report = training_report(RUN, str(place))
    assert report["trialSettings"] == expected["values"]
    assert set(report["trialSettings"]) == {"maxSteps", "batch", "learningRate"}
    assert expected["stamp"] not in json.dumps(report)
    assert report["signals"] == ["out_of_memory"]
    with project.lock():
        project.add("sent", RUN, to=SECRET)
    assert "trialSettings" not in training_report(RUN, str(place))


def test_imported_run_only_reads_its_saved_copy(place):
    projects.remember(place)
    source = place / f"{SECRET}.jsonl"
    write(source, [dict(step=1, loss=0.91), dict(step=2, loss=0.86)])
    api.keep_log(str(place), str(source), name=SECRET)
    source.unlink()
    report = training_report(RUN, str(place))
    assert report["method"] is None and report["tuning"] is None
    assert report["metrics"][0]["last"] == 0.86
    assert "trialSettings" not in report and SECRET not in json.dumps(report)
