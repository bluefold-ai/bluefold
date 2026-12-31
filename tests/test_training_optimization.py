"""Exercise local experiment memory against real job manifests and practice records."""

import json

import pytest

from bluefold import api, improve
from bluefold.engine import Problem, answers, tasks
from bluefold.engine.project import Project

from .test_training_comparison import ONE, TWO, finish
from .test_training_followup import trial  # noqa: F401


def test_mixed_results_narrow_the_search_and_stop_on_clean_gains(trial):  # noqa: F811
    finish(trial, TWO, matches=(0, 2, 3, 4), step=4)
    history = api.training_optimization(".", ONE)
    assert history["action"] == "probe" and history["focus"] == TWO
    assert history["attempts"][0]["delta"] == 2 and history["attempts"][0]["regressed"] == 1
    assert "private" not in json.dumps(history)
    assert history["trial"]["after"] == 7
    assert improve.fixed(trial, ONE)["settings"] == {"maxSteps": 7}
    stamp = history["trial"]["stamp"]
    with pytest.raises(Problem, match="Review"):
        api.draft_training_optimization(".", ONE, stamp)
    third = api.draft_training_optimization(".", ONE, stamp, True)["run"]
    assert api.run(".", third)["state"] == "ready"
    assert api.training_optimization(".", ONE)["action"] == "wait"
    with pytest.raises(Problem, match="history changed"):
        api.draft_training_optimization(".", ONE, stamp, True)
    finish(trial, third, matches=(0, 3, 4), step=7)
    fresh = api.training_optimization(".", ONE)
    assert len(fresh["attempts"]) == 2 and fresh["trial"]["after"] == 8
    fourth = api.draft_training_optimization(".", ONE, fresh["trial"]["stamp"], True)["run"]
    finish(trial, fourth, matches=(0, 1, 4), step=8)
    history = api.training_optimization(".", ONE)
    assert history["action"] == "verify" and history["focus"] == fourth and not history["trial"]
    assert [a["status"] for a in history["attempts"] if a["run"] == fourth] == ["candidate"]  # one fix can be luck
    assert improve.fixed(trial, ONE)["stop"]
    assert not trial.used()


def test_no_draft_on_tampered_data_and_no_feedback_from_held_out(trial, monkeypatch):  # noqa: F811
    finish(trial, TWO, matches=(0, 2, 3), step=4)
    monkeypatch.setattr(Project, "test", lambda *args: pytest.fail("no test access"))
    before = api.training_optimization(".", ONE)
    path = answers.file_of(trial, TWO, "practice")
    path.write_bytes(path.read_bytes() + b" ")
    after = api.training_optimization(".", ONE)
    assert after["attempts"][0]["status"] == "incomplete" and not after["trial"]
    with pytest.raises(Problem, match="changed"):
        api.draft_training_optimization(".", ONE, before["trial"]["stamp"], True)
    assert len(trial.runs()) == 2


def test_isolate_other_hosts_and_seeds_and_remember_failures(place, new, monkeypatch):
    new()
    p = Project(place)
    finish(p, ONE)
    monkeypatch.setattr(tasks, "begin", lambda *args: pytest.fail("no training"))
    assert api.training_optimization(".", ONE)["attempts"] == []
    for settings in ({"seed": 123, "batch": 2}, {"learningRate": .0003}, {"batch": 8}):
        row = api.run(".", ONE)
        run = improve.again(p, ONE, row["settings"] | settings, "", None)["run"]
        with p.lock():
            if "learningRate" in settings:
                p.add("sent", run, to="lab")
            p.add("ended", run, state="failed", endedBy="out_of_memory", reason="PRIVATE")
    report = api.training_optimization(".", ONE)
    assert len(report["attempts"]) == 1
    entry, = report["attempts"]
    assert entry["reason"] == "Out of memory" and entry["after"] == 8
    assert report["trial"] is None and "PRIVATE" not in json.dumps(report)


def test_sweep_uses_prior_hardware_results_and_invalidates_changed_readings(trial):  # noqa: F811
    from .conftest import write

    finish(trial, TWO, matches=(0, 2, 3), step=4)
    for run, rate in ((ONE, 20), (TWO, 26)):
        write(trial.folder(run) / "metrics.jsonl", [dict(step=i, tokens_per_second=rate) for i in (1, 2, 3)])
    plan = api.training_sweep(".", ONE, goal="speed")
    history = json.loads(plan["message"].split("\n\n", 1)[1])["attempts"]
    reading, = history[0]["readings"]
    assert reading["before"] == 20 and reading["after"] == 26
    write(trial.folder(TWO) / "metrics.jsonl", [dict(step=i, tokens_per_second=21) for i in (1, 2, 3)])
    with pytest.raises(Problem, match="changed"):
        api.draft_training_sweep(".", ONE, plan["stamp"], [1], goal="speed", approved=True)
