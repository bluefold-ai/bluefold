"""Research can draft a real local trial. Never launch it or score held-out questions."""

import json
import subprocess
from collections import OrderedDict

import pytest

from bluefold import agents, api, papers, training_trial
from bluefold.api import draft_reading_training as save
from bluefold.api import preview_reading_training as preview
from bluefold.engine import Problem, job, tasks
from bluefold.engine.project import Project

from .test_reading_experiments import clip
from .test_training_comparison import ONE, TWO, finish


@pytest.fixture
def source(new, place, monkeypatch):
    new("--system", "private instruction")
    p = Project(place)
    finish(p, ONE)

    def fail(*args, **kwargs):
        pytest.fail("This trial must stay local, unstarted and practice-only")

    monkeypatch.setattr(papers, "_recent", OrderedDict())
    monkeypatch.setattr(subprocess, "Popen", fail)
    monkeypatch.setattr(tasks, "begin", fail)
    monkeypatch.setattr(agents, "ask", fail)
    monkeypatch.setattr(Project, "use_test", fail)
    return p


def test_review_save_then_compare_without_leaking_the_source(source):
    excerpt = clip("PUBLIC_METHOD uses five training steps.")
    assert api.reading_training_options(".") == [dict(run=ONE, model=source.made(ONE)["model"], steps=10)]
    before = source.history.read_bytes()
    plan = preview(".", ONE, 5, excerpt)
    assert (plan["before"], plan["after"], plan["train"], plan["practice"]) == (10, 5, 40, 30)
    assert "private" not in json.dumps(plan)
    assert source.history.read_bytes() == before
    assert not (source.root / "eval").exists()
    args = dict(project=".", run=ONE, steps=5, excerpt=excerpt, stamp=plan["stamp"])
    with pytest.raises(Problem, match="Review"):
        save(**args)
    assert save(**args, approved=True) == dict(run=TWO, created=True)
    assert save(**args, approved=True) == dict(run=TWO, created=False)
    old, new = source.runs()
    assert new["state"] == "ready"
    assert new["settings"] == old["settings"] | {"maxSteps": 5}
    for key in ("set", "testSet", "model", "revision", "method", "device", "tool", "toolVersion", "rows"):
        assert new[key] == old[key]
    folder = source.folder(TWO)
    spec = job.verify(folder, source.made(TWO)["jobSha"])
    assert spec["seed"] == plan["seed"] and spec["limits"]["maxSteps"] == 5
    assert not (folder / "status.json").exists() and not (folder / "questions/test.jsonl").exists()
    assert all(b"PUBLIC_METHOD" not in file.read_bytes() for file in folder.rglob("*") if file.is_file())
    assert "PUBLIC_METHOD" not in source.history.read_text()
    assert api.reading_training_source(".", ONE) is None
    items = api.project_experiments(".")
    assert [row["title"] for row in items if "Research linked" in row["subtitle"]] == [TWO]
    link = api.reading_training_source(".", TWO)
    assert link == dict(baseline=ONE, excerpt=dict(excerpt, context=""), before=10, after=5)
    entry, = api.reading_method_history(".", excerpt)
    assert entry["module"] == "training" and entry["route"] == ["runs", TWO]
    assert entry["detail"] == "Steps 10 → 5 · Draft"
    assert api.reading_method_history(".", dict(excerpt, offset=1)) == []
    assert api.reading_method_history(source.root / "other", excerpt) == []

    finish(source, TWO, matches=(0, 1, 2), step=5)
    comparison = api.training_comparison(".", TWO, ONE)
    assert comparison["comparable"] and comparison["practice"]["fixed"] == 1
    assert [row["key"] for row in comparison["changes"]] == ["maxSteps"]
    assert "PUBLIC_METHOD" not in json.dumps([comparison, api.runs("."), api.project_experiments(".")])
    assert api.training_workflow(".", TWO)["comparison"]
    assert api.reading_method_history(".", excerpt)[0]["route"] == ["training-compare", TWO, ONE]
    papers._recent.clear()
    assert api.reading_training_source(".", TWO) == link
    assert not source.used()


def test_does_not_relabel_a_manual_trial(source):
    stamp = training_trial.options(".", source.runs()[0])["stamp"]
    training_trial.draft(".", ONE, stamp, True, {"maxSteps": 5})
    excerpt = clip()
    plan = preview(".", ONE, 5, excerpt)
    trial = save(".", ONE, 5, excerpt, plan["stamp"], True)
    assert trial["run"] != TWO and trial["created"]
    assert api.reading_training_source(".", TWO) is None
    assert api.reading_training_source(".", trial["run"])["excerpt"] == dict(excerpt, context="")


def test_only_completed_local_jobs_with_saved_inputs(source):
    excerpt = clip()
    preview(".", ONE, 5, excerpt)
    job_file = source.folder(ONE) / "job.json"
    job_file.rename(job_file.with_suffix(".old"))
    assert api.reading_training_options(".") == []
    job_file.with_suffix(".old").rename(job_file)
    status = source.folder(ONE) / "status.json"
    original = status.read_bytes()
    for state in ("ready", "running", "failed", "stopped"):
        status.write_text(json.dumps({"state": state}))
        assert api.reading_training_options(".") == []
    status.write_bytes(original)
    with source.lock():
        source.add("sent", ONE, to="server")
    assert api.reading_training_options(".") == []
    with pytest.raises(Problem, match="local"):
        preview(".", ONE, 5, excerpt)


def test_rechecks_source_input_and_preview(source):
    excerpt = clip()
    stamp = preview(".", ONE, 5, excerpt)["stamp"]
    for steps in (10, 0, -2, 1.5, "4", True, 10_000_001):
        with pytest.raises(Problem):
            preview(".", ONE, steps, excerpt)
    with pytest.raises(Problem, match="changed"):
        save(".", ONE, 6, excerpt, stamp, True)
    with pytest.raises(Problem, match="changed"):
        save(".", ONE, 5, dict(excerpt, offset=1), stamp, True)
    with pytest.raises(Problem, match="changed"):
        save(".", ONE, 5, dict(excerpt, quote="fabricated"), stamp, True)
    path = source.folder(ONE) / "config.yaml"
    path.write_text(path.read_text() + "\n")
    with pytest.raises(Problem, match="changed"):
        save(".", ONE, 5, excerpt, stamp, True)
    assert len(source.runs()) == 1 and api.reading_method_history(".", excerpt) == []
