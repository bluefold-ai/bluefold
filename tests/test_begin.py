"""The first run in one step, project folders, and the commands that Yoomi adds to the engine's."""

import json
from pathlib import Path

import pytest

from bluefold import api, begin, projects, server
from bluefold.cli import main
from bluefold.engine import Problem

from .conftest import REVISION, propose, write
from .test_improve import done


@pytest.fixture
def files(place):
    return {part: str(place / f"{part}.jsonl") for part in ("train", "practice", "test")}


@pytest.fixture
def mine(capsys):
    """Yoomi's whole command, with JSON."""

    def call(*args):
        capsys.readouterr()
        code = main([*map(str, args), "--json"])
        said = json.loads(capsys.readouterr().out.strip().splitlines()[-1])
        assert not code, said
        return said

    return call


def wait(run):
    while (row := api.run(".", run))["state"] not in ("finished", "failed", "stopped"):
        pass
    return row


def test_one_step_from_files_to_a_running_run(files, place, monkeypatch):
    monkeypatch.setenv("HF_HUB_CACHE", str(place))  # the stand-in's model is there
    task = done(api.begin(".", files=files, tool="trl", model="some/model", revision=REVISION, settings=dict(maxSteps=5), note="First"))
    assert task["state"] == "done", task
    row = wait(task["result"]["run"])
    assert (row["state"], row["userNote"], row["settings"]["maxSteps"], row["rows"]) == ("finished", "First", 5, dict(train=40, practice=30, test=30))
    task = done(api.begin(".", files=files, tool="trl", model="some/model", revision=REVISION, go=False))
    assert api.run(".", task["result"]["run"])["state"] == "ready"


def test_it_downloads_what_is_missing(files, shop, place):
    server_ = shop(name="a/model")
    task = done(api.begin(".", files=files, tool="trl", model="a/model", settings=dict(maxSteps=3)))
    assert task["state"] == "done", task
    assert [m["name"] for m in api.models()] == ["a/model"] and wait(task["result"]["run"])["model"] == "a/model" and server_.url


def test_wrong_input_is_said_at_once(files, place):
    write(place / "bad.jsonl", [{"question": "no answer"}])
    for more, text in ((dict(files={**files, "train": str(place / "bad.jsonl")}), "bad.jsonl"), (dict(settings=dict(batch=0)), "batch must be"), (dict(tool="verl"), "does not make jobs"), (dict(method="ppo"), "choose from"), (dict(on="nobody"), "nobody")):
        with pytest.raises(Problem, match=text):
            api.begin(".", **{**dict(files=files, tool="trl", model="some/model", revision=REVISION), **more})
    assert api.tasks() == []


def test_the_sample_is_complete():
    found = api.sample()
    checked = api.check_files(found["files"]["train"], found["files"]["practice"], found["files"]["test"], "sft")
    assert checked["rows"] == dict(train=220, practice=40, test=40) and set(found) == {"files", "system", "settings", "model", "revision"}
    assert begin.sample() == found


def test_projects(place, monkeypatch, new):
    monkeypatch.setenv("HOME", str(place / "me"))
    (place / "me").mkdir()
    made = api.make_project("Support mail")
    assert made == dict(name="Support mail", folder=str(place / "me/Yoomi/Support mail")) and Path(made["folder"]).is_dir()
    with pytest.raises(Problem, match="already exists"):
        api.make_project("Support mail")
    (Path(made["folder"]) / "x").write_text("x")
    for name in ("Support mail", "../up", "", "a/b", "."):
        with pytest.raises(Problem):
            api.make_project(name)
    assert api.open_project()["folder"] == made["folder"]  # the last one
    new()  # now this folder holds a run, so it is a project of its own
    assert api.open_project()["folder"] == str(Path.cwd()) and api.projects()[0]["name"] == Path.cwd().name
    api.forget_project(made["folder"])
    assert [p["folder"] for p in api.projects()] == [str(Path.cwd())] and Path(made["folder"]).is_dir()
    with pytest.raises(Problem, match="folder of its own"):
        projects.remember(place / "me")
    with pytest.raises(Problem, match="61 characters"):
        api.make_project("a" * 62)
    assert api.make_project("a" * 61)["name"] == "a" * 61


def test_commands(mine, planner, new, place, capsys):
    new()
    planner.plan(propose("Fewer steps.", maxSteps=4))
    assert mine("improve", "run-0001", "--agent", "planner", "--runs", 1)["runs"] == ["run-0002"]
    session = mine("improvements")[0]
    assert session["best"] in ("run-0001", "run-0002") and "The numbers:" in mine("improvements", session["id"], "--round", 1)["sent"]
    assert mine("verdict", session["best"])["started"] is False and mine("verdict", session["best"], "--yes")["verdict"] == "better"
    assert {a["id"] for a in mine("agents")} >= {"fixed", "claude", "ollama", "planner"}
    assert mine("sample", place / "sample")["folder"] and len((place / "sample/train.jsonl").read_text().splitlines()) == 220
    assert main(["agents", "test"]) == 1 and "Which agent" in capsys.readouterr().err
    # The same in words.
    assert not main(["verdict", session["best"]])
    out = capsys.readouterr().out
    assert out.startswith("Better. The trained model got 30 more questions right and 0 more wrong, of 30.")
    assert not main(["agents"]) and not main(["improvements"]) and not main(["computers"])
    out = capsys.readouterr().out
    assert "Fixed plan" in out and session["id"] in out and "No computers yet" in out


def test_every_call_of_the_window_exists():
    assert server.CALLS and all(callable(getattr(api, name)) for name in server.CALLS)
    assert json.dumps(sorted(server.CALLS))


@pytest.mark.parametrize(("here", "picked"), [(None, "small"), ("large", "large")])
def test_the_sample_takes_the_tool_the_window_would_take(monkeypatch, capsys, here, picked):
    """One that is installed already, otherwise the one that needs less space."""
    rows = [dict(id=n, installed=n == here, needs=s, runs=dict(sft=dict(canRun=n != "other"))) for n, s in (("other", 1), ("large", 9), ("small", 5))]
    monkeypatch.setattr(api, "tools", lambda: rows)
    monkeypatch.setattr(api, "begin", lambda project, tool, **rest: dict(state="done", result=dict(run="run-0001"), total=None))
    assert not main(["sample", "--start"])
    assert f"run-0001 has started with {picked}" in capsys.readouterr().out


def test_audited_run_rechecks_data_before_queue_and_after_setup(files, place, monkeypatch):
    stamp = api.training_data_audit(**files)["stamp"]
    assert stamp
    args = dict(project=".", files=files, tool="trl", model="some/model", revision=REVISION, go=False, audit_stamp=stamp)
    monkeypatch.setenv("HF_HUB_CACHE", str(place))
    first = done(api.begin(**args))
    assert first["state"] == "done"
    with Path(files["train"]).open("a") as f:
        f.write('{"prompt":"extra","response":"new"}\n')
    with pytest.raises(Problem, match="data changed"):
        api.begin(**args)
    with pytest.raises(Problem, match="data changed"):
        begin.work(type("Task", (), {"tell": lambda *a: None})(), **args, method="sft", system="", settings={}, note="", on=None)
    assert len(api.runs(".")) == 1
