"""Review a ready local reading draft and follow its original passage through bounded trials."""

import json

import pytest

from bluefold import api, improve, training_loop
from bluefold.engine import Problem, tools

from .test_improve import done
from .test_reading_experiments import clip
from .test_training_comparison import ONE, TWO
from .test_training_loop import original as original
from .test_training_loop_transport import setup_linux_box


@pytest.fixture
def request_args(original):
    excerpt = clip("PRIVATE recipe.")
    preview = api.preview_reading_training(".", ONE, 5, excerpt)
    assert api.draft_reading_training(".", ONE, 5, excerpt, preview["stamp"], True)["run"] == TWO
    return dict(project=".", run=ONE, reading_draft=TWO, setting="maxSteps", values=[5, 8], runs=2, minutes=5)


def test_no_start_without_explicit_approval_no_other_settings_or_controls(original, request_args):
    plan = api.training_loop_preview(**request_args)
    assert [row["after"] for row in plan["candidates"]] == [5, 8]
    assert "PRIVATE" not in json.dumps(plan)
    with pytest.raises(Problem):
        api.start_training_loop(**request_args, stamp=plan["stamp"])
    for change in (dict(agent="codex"), dict(on="box"), dict(setting="batch"), dict(goal="speed"),
                   dict(runs=1), dict(values=[6, 8]), dict(values=[5, 20]), dict(values=[5, 5])):
        with pytest.raises(Problem):
            api.training_loop_preview(**dict(request_args, **change))
    with pytest.raises(Problem):
        api.start_training_loop(**dict(request_args, minutes=50), stamp=plan["stamp"], approved=True)
    assert original.runs()[-1]["state"] == "ready" and not api.improvements(".")


def test_intermediate_steps_must_be_visible_in_approval(original, request_args):
    excerpt = clip("Compare training steps.")
    plan = api.preview_reading_training(".", ONE, 8, excerpt)
    api.draft_reading_training(".", ONE, 8, excerpt, plan["stamp"], True)
    with pytest.raises(Problem, match="step limit is no longer available"):
        api.training_loop_preview(**request_args)
    one = api.training_loop_preview(**dict(request_args, values=[5], runs=1))
    assert [item["after"] for item in one["candidates"]] == [5]


def test_cancelled_before_first_job_requires_a_fresh_approval(original, request_args):
    stamp = api.training_loop_preview(**request_args)["stamp"]
    (original.root / "improve" / "improve-12345678").mkdir(parents=True)
    with pytest.raises(Problem):
        api.start_training_loop(**request_args, stamp=stamp, approved=True)
    assert api.training_loop_preview(**request_args)["stamp"] != stamp


def test_prepared_draft_started_manually_is_never_adopted(original, request_args, monkeypatch):
    config = dict(reading=api.training_loop_preview(**request_args)["reading"], deadline=0, target=None)
    worker = training_loop._Loop(None, original, dict(loop=config, id="improve-00000001", on=None))
    monkeypatch.setattr(worker, "check", lambda: None)
    monkeypatch.setattr(worker, "save", lambda _: None)
    monkeypatch.setattr(api, "run", lambda *_: dict(state="running"))
    monkeypatch.setattr(improve, "wait_for_run", lambda *_: pytest.fail("Must not manage a manual job"))
    with pytest.raises(Problem, match="started separately"):
        worker.train(TWO, "Trial")


def test_two_budgeted_trials_reuse_first_job_and_keep_source(original, request_args, tmp_path):
    (tmp_path / "bin").mkdir()
    binary = tools.folder("trl") / "bin/python"
    fake = tmp_path / "fake-python"
    fake.write_text(binary.read_text())
    setup_linux_box(tmp_path)
    # First job stays level with the baseline. Second fixes its final three cases.
    binary.write_text(fake.read_text().replace("i != 0 or spec['limits']['maxSteps'] != 10",
                                               "i < 27 or spec['limits']['maxSteps'] != 5"))
    plan = api.training_loop_preview(**request_args)
    task = done(api.start_training_loop(**request_args, stamp=plan["stamp"], approved=True))
    assert task["state"] == "done", task
    assert task["result"]["runs"] == [TWO, "run-0003"]
    assert task["result"]["best"] is None and "run-0003 is the strongest candidate. 3 more" in task["result"]["outcome"]
    method = api.reading_training_source(".", TWO)
    assert api.reading_training_source(".", "run-0003") == dict(method, after=8)
    for run in (TWO, "run-0003"):
        assert 0 < original.time_limit(run) <= 5
    assert not original.used()
    approved, = api.reading_methods(".")["verified"]
    assert approved["lane"] == "training" and approved["value"] == 8
    assert "PRIVATE recipe" not in json.dumps(api.improvements("."))
    assert [row["route"] for row in api.reading_method_history(".", method["excerpt"])] == [
        ["training-compare", "run-0003", ONE], ["training-compare", TWO, ONE]]
