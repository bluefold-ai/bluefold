"""A stand-in for `ssh`: the other computer is a folder here, with an `uv` and an `nvidia-smi` of its own. No network."""

import json
import os
import shutil
import signal
import stat
import sys
import time

import pytest

from bluefold import api, computers, there
from bluefold.engine import Problem, tasks, tools

from .conftest import propose
from .engine.conftest import PYTHON, REVISION, SFT, TRL
from .test_improve import done

SSH = """#!{python}
import os, pathlib, sys
box = pathlib.Path({box!r})
i = sys.argv.index("--")
host, command = sys.argv[i + 1 :]
assert "BatchMode=yes" in sys.argv[:i]
mood = (box / "mood").read_text() if (box / "mood").exists() else ""
words = dict(away="ssh: connect to host box port 22: Operation timed out", denied="me@box: Permission denied (publickey).", new="Host key verification failed.")
if mood in words:
    print(words[mood], file=sys.stderr); sys.exit(255)
with (box / "commands.txt").open("a") as f: f.write(command + "\\n")
os.chdir(box / "home")
os.execve("/bin/bash", ["bash", "-c", "echo Welcome to the box; " * (mood == "chatty" and "tar" not in command and "pack" not in command) + command],
          dict(HOME=str(box / "home"), PATH=str(box / "bin") + ":/usr/bin:/bin"))
"""
UV = """#!{python}
import pathlib, shutil, sys
box, argv = pathlib.Path({box!r}), sys.argv[1:]
if argv[0] == "venv":
    env = pathlib.Path(argv[-1]); shutil.rmtree(env, ignore_errors="--clear" in argv); (env / "bin").mkdir(parents=True)
    for name in ("python", "trl"):
        (env / "bin" / name).write_text((box / f"fake-{{name}}").read_text()); (env / "bin" / name).chmod(0o755)
else:
    assert argv[:3] == ["pip", "install", "--require-hashes"] and pathlib.Path(argv[-1]).is_file()
    if (box / "full").exists(): print("error: No space left on device (os error 28)"); sys.exit(2)
"""
CARDS = """#!/bin/sh
echo "0, NVIDIA L4, 23034, 20000, 560.35"
echo "1, NVIDIA L4, 23034, 12, 560.35"
"""


@pytest.fixture
def box(place, tmp_path_factory, monkeypatch):
    box = tmp_path_factory.mktemp("box")
    for name in ("home", "bin", "here"):
        (box / name).mkdir()

    def program(path, text):
        path.write_text(text)
        path.chmod(path.stat().st_mode | stat.S_IXUSR)

    program(box / "here/ssh", SSH.format(python=sys.executable, box=str(box)))
    program(box / "bin/uv", UV.format(python=sys.executable, box=str(box)))
    program(box / "bin/nvidia-smi", CARDS)
    # The real Trackio keeps its numbers as bytes. See tests/files/trackio.sql.
    row = 'json.dumps({**m, "train/global_step": step})'
    assert SFT.count(row) == 1
    (box / "sft.py").write_text(SFT.replace(row, row + ".encode()"))
    real = f"#!{sys.executable}\nimport os, sys\nif len(sys.argv) > 1 and sys.argv[1].endswith('there.py'): os.execv(sys.executable, [sys.executable, *sys.argv[1:]])\n"
    (box / "fake-python").write_text(real + PYTHON.format(python=sys.executable))
    note = f"#!{sys.executable}\nimport json, os\nopen({str(box / 'env.json')!r}, 'w').write(json.dumps(dict(os.environ)))\n"
    (box / "fake-trl").write_text(note + TRL.format(python=sys.executable, script=box / "sft.py"))
    monkeypatch.setenv("PATH", str(box / "here") + os.pathsep + os.environ["PATH"])
    monkeypatch.setenv("BLUEFOLD_LOOK", "0.2")
    shutil.rmtree(tools.folder("trl"))  # nothing may run on this computer
    return box


def made(place, **options):
    settings = {"maxSteps": 10, **options.pop("settings", {})}
    return api.create_run(".", "train.jsonl", "practice.jsonl", "test.jsonl", model_dir=place / "models--some--model/snapshots" / REVISION, on="box", settings=settings, **options)["run"]


def until(run, look, seconds=30):
    end = time.monotonic() + seconds
    while time.monotonic() < end:
        if look(row := api.run(".", run)):
            return row
        time.sleep(0.05)
    raise AssertionError(row)


def ended(row):
    return row["state"] in ("finished", "failed", "stopped", "unknown")


def test_what_is_there(box):
    found = api.add_computer("box", "me@box")
    assert [(c["index"], c["name"], c["memory"], c["used"]) for c in found["cards"]] == [("0", "NVIDIA L4", 23034, 20000), ("1", "NVIDIA L4", 23034, 12)]
    assert found["trouble"] is None and found["free"] > 0 and found["uv"].endswith("/bin/uv") and api.computers()[0]["name"] == "box"
    (box / "bin/uv").unlink()
    assert "uv is missing" in api.look_at_computer("box")["trouble"] and api.computers()[0]["link"].startswith("https://docs.astral.sh")
    assert api.forget_computer("box") == {"name": "box", "removed": True} and api.computers() == []


def test_a_run_from_start_to_verdict(box, place):
    api.add_computer("box", "me@box")
    run = made(place, settings={"maxSteps": 60})
    assert json.loads((place / "runs/run-0001/job.json").read_text())["device"] == "cuda"
    row = api.start(".", run, on="box")
    assert row["computer"] == "box" and row["state"] in ("waiting", "running")
    with pytest.raises(Problem, match="already going on"):
        api.start(".", run)
    with pytest.raises(Problem, match="already going on"):
        api.start(".", run, on="box")
    with pytest.raises(Problem, match="cannot be changed any more"):
        api.set_time_limit(".", run, 5)
    row = until(run, lambda r: r["step"] >= 3)
    assert row["state"] == "running" and row["totalSteps"] == 60 and api.runs(".")[0]["state"] == "running"
    seen = api.metrics(".", run)
    assert seen["rows"][0] == {"step": 0, "evalLoss": 2.0, "seconds": seen["rows"][0]["seconds"]} and api.metrics(".", run, seen["next"])["next"] >= seen["next"]
    # Nothing that belongs to the test questions has left this computer.
    there_now = next((box / "home/.bluefold/jobs").iterdir())
    assert not (there_now / "job/questions/test.jsonl").exists() and "test question" not in "".join(f.read_text() for f in there_now.rglob("*.jsonl"))
    row = until(run, ended)
    assert (row["state"], row["reason"], row["computer"], row["step"]) == ("finished", "All 60 steps done", "box", 60), row
    assert (row["practiceLoss"], row["answers"]["practice"]["matches"], row["answers"]["practice-before"]["matches"]) == ("down", 30, 0)
    assert len([r for r in api.metrics(".", run)["rows"] if "loss" in r]) == 60 and api.metrics(".", run)["rows"][: len(seen["rows"])] == seen["rows"]
    env = json.loads((box / "env.json").read_text())
    assert (env["CUDA_VISIBLE_DEVICES"], env["HF_HUB_OFFLINE"]) == ("1", "0")  # the card with more free memory

    found = done(api.verdict(".", run))
    assert found["state"] == "done" and (found["result"]["verdict"], found["result"]["better"]) == ("better", 30), found
    assert (there_now / "job/questions/test.jsonl").exists()

    # The tool is there now, so the second run does not install it again.
    second = made(place)
    api.start(".", second, on="box")
    assert until(second, ended)["state"] == "finished"
    assert sum("venv" in line for line in (box / "commands.txt").read_text().splitlines()) == 1


def test_an_older_card_there(box, place):
    """The job looks at the card where it runs, and what it found comes back with the results."""
    python = box / "fake-python"
    python.write_text(python.read_text().replace('if part == "--check": sys.exit()', 'if part == "--check": pathlib.Path("out/check.json").write_text(json.dumps({"sameText": True, "dtype": "float16"})); sys.exit()'))
    api.add_computer("box", "me@box")
    run = made(place)
    api.start(".", run, on="box")
    row = until(run, ended)
    assert (row["state"], row["reason"]) == ("finished", "All 10 steps done"), row
    assert row["note"] == "This NVIDIA card is older than bfloat16, so Loopomi trained in float16."


def test_stop(box, place):
    api.add_computer("box", "me@box")
    run = made(place, settings={"maxSteps": 4000})
    api.start(".", run, on="box")
    until(run, lambda r: r["step"] >= 2)
    row = api.stop(".", run)
    assert (row["state"], row["endedBy"], row["reason"]) == ("stopped", "you", "Stopped by you") and row["step"] >= 2
    second = made(place, settings={"maxSteps": 4000})
    api.start(".", second, on="box")
    until(second, lambda r: r["step"] >= 2)
    api.cancel(tasks.listing("away")[0]["id"])  # the same, from the list of tasks
    assert api.run(".", second)["endedBy"] == "you"


def test_time_limit_and_a_failed_run(box, place):
    api.add_computer("box", "me@box")
    slow, bad = made(place, settings={"maxSteps": 4000, "timeLimitMinutes": 0.03}), made(place, settings={"learningRate": 7})
    api.start(".", slow, on="box")
    api.start(".", bad, on="box")  # it waits for the first
    assert until(slow, ended)["reason"] == "The time limit of 0.03 minutes was reached"
    row = until(bad, ended)
    assert (row["state"], row["reason"]) == ("failed", "RuntimeError: out of memory (made up)"), row


def test_a_job_that_ends_while_somebody_looks(tmp_path, monkeypatch):
    """Its process is gone, and what it wrote last must still be seen. Otherwise the run looks as if it had disappeared."""
    (tmp_path / "job/out").mkdir(parents=True)
    there.save(tmp_path, step=0, steps=["train"], ended=False, stopped=None, codes=[], pid=1, pidStarted="a while ago")

    def ends_now(state):
        there.save(tmp_path, ended=True, stopped="time_limit 1", codes=[-15])
        return False

    monkeypatch.setattr(there, "alive", ends_now)
    found = there.look(tmp_path)
    assert (found["alive"], found["ended"], found["stopped"]) == (False, True, "time_limit 1")


def test_the_connection_breaks(box, place):
    api.add_computer("box", "me@box")
    run = made(place, settings={"maxSteps": 150})
    api.start(".", run, on="box")
    until(run, lambda r: r["step"] >= 2)
    (box / "mood").write_text("away")
    row = until(run, lambda r: "No connection to box" in r["reason"])
    assert row["state"] == "running" and row["step"] >= 2
    (box / "mood").write_text("chatty")  # and a login script that talks
    assert until(run, ended)["state"] == "finished"


def test_bluefold_itself_is_killed(box, place):
    api.add_computer("box", "me@box")
    run = made(place, settings={"maxSteps": 150})
    api.start(".", run, on="box")
    until(run, lambda r: r["step"] >= 2)
    id = tasks.listing("away")[0]["id"]
    os.killpg(tasks.raw(id)["worker"], signal.SIGKILL)
    row = until(run, ended)  # looking is enough to pick it up
    assert row["state"] == "finished" and row["step"] == 150


def test_what_goes_wrong_before_the_start(box, place, new):
    for bad in ("-oProxyCommand=evil", "a b", "", "me@box;ls"):
        with pytest.raises(Problem, match="address must be like"):
            api.add_computer("x", bad)
    with pytest.raises(Problem, match="short name"):
        api.add_computer("../x", "box")
    for mood, code, text in (("denied", "needs_permission", "did not let you in"), ("new", "needs_permission", "has not met me@box yet"), ("away", "no_internet", "could not be reached")):
        (box / "mood").write_text(mood)
        with pytest.raises(Problem, match=text) as e:
            api.add_computer("box", "me@box")
        assert e.value.code == code
    (box / "mood").unlink()
    api.add_computer("box", "me@box")
    run = made(place)
    (box / "full").touch()
    api.start(".", run, on="box")
    row = until(run, lambda r: r["state"] == "ready")
    assert "Not started on box: The disk became full while installing TRL" in row["reason"]
    (box / "full").unlink()
    api.start(".", run, on="box")
    assert until(run, ended)["state"] == "finished"
    with pytest.raises(Problem, match="already started"):
        api.start(".", run, on="box")
    (box / "bin/nvidia-smi").unlink()
    api.look_at_computer("box")
    api.create_run(".", "train.jsonl", "practice.jsonl", model_dir=place / "models--some--model/snapshots" / REVISION, device="cuda")
    with pytest.raises(Problem, match="no NVIDIA card"):
        api.start(".", "run-0002", on="box")
    with pytest.raises(Problem, match="No computer called"):
        api.start(".", "run-0002", on="elsewhere")


def test_an_agent_plans_runs_there(box, place, planner):
    api.add_computer("box", "me@box")
    run = made(place)
    planner.plan(propose(maxSteps=20))
    task = done(api.improve(".", run, "planner", runs=1, on="box"))
    assert task["state"] == "done" and task["result"]["best"] == "run-0002", task
    assert {r["computer"] for r in api.runs(".")} == {"box"}


def test_an_improvement_ends_when_a_run_cannot_start_there(box, place, planner):
    api.add_computer("box", "me@box")
    run = made(place)
    (box / "full").touch()
    task = done(api.improve(".", run, "planner", runs=1, on="box"))
    assert task["state"] == "failed" and task["reason"].startswith("Not started on box: The disk became full while installing TRL"), task
    (box / "full").unlink()
    planner.plan(propose(maxSteps=20))
    task = done(api.carry_on(".", task["id"]))
    assert task["state"] == "done" and task["result"]["best"] == "run-0002", task


def test_the_base_model_stays_there(box, place, shop):
    api.add_computer("box", "me@box")
    server = shop()
    made_ = api.create_run(".", "train.jsonl", "practice.jsonl", model=server.name, on="box", settings={"maxSteps": 5})
    job = json.loads((place / "runs" / made_["run"] / "job.json").read_text())
    assert job["base"]["model"] == server.name and (place / "runs" / made_["run"] / "chat_template.jinja").read_text() == "{{ messages }}"
    assert not any("safetensors" in x for x in map(str, server.log)) and computers.known("box")
    # TRL's DPO reads the chat template from the model's own folder. The others get it from the job.
    for part in ("train", "practice"):
        (place / f"{part}.jsonl").write_text("".join(json.dumps(dict(prompt=f"{part} question {i}", chosen="yes", rejected="no")) + "\n" for i in range(30)))
    with pytest.raises(Problem, match="has to be on this computer as well"):
        api.create_run(".", "train.jsonl", "practice.jsonl", model=server.name, on="box", method="dpo")
    assert api.create_run(".", "train.jsonl", "practice.jsonl", model=server.name, on="box", method="dpo", tool="llamafactory", settings={"maxSteps": 5})["created"]


def test_both_sides_agree_on_the_size_of_an_answer():
    assert f"LIMIT {computers.ROWS}" in there.__loader__.get_source("bluefold.there")
