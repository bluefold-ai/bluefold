"""The desktop client should also work without a POSIX training environment or a GPU."""

import errno
import subprocess
import sys
from pathlib import Path

import pytest

from bluefold import api, endpoint, platforms, programs, server
from bluefold.engine import Problem, files, hold, tasks
from bluefold.engine.project import Project
from bluefold.engine.run import refresh


def test_client_workflow_without_training(place, monkeypatch):
    profile = place / "User folder π"
    profile.mkdir()
    for variable in ("HOME", "USERPROFILE"):
        monkeypatch.setenv(variable, str(profile))
    monkeypatch.setenv("BLUEFOLD_HOME", str(profile / ".bluefold"))
    with server.Window(0) as window:
        assert window.address.startswith("http://127.0.0.1:")
    assert api.client_preferences() == {}
    assert api.set_client_preferences({"theme": "dark", "fontSize": 15}) == {"theme": "dark", "fontSize": 15}
    assert api.set_client_preferences({"theme": None}) == api.client_preferences() == {"fontSize": 15}
    project = api.make_project("Example π 1")["folder"]
    assert api.open_project()["folder"] == project
    assert api.projects()[0]["name"] == "Example π 1"
    sample = api.sample()["files"]
    assert api.check_files(**sample)["rows"] == {"train": 220, "practice": 40, "test": 40}
    split = api.split(project, sample["train"])
    assert api.check_files(**split["files"])["rows"] == split["rows"]

    old, new = (profile / name for name in ("before π.csv", "after π.csv"))
    for path, correct in ((old, "false"), (new, "true")):
        path.write_text(f"question,correct\nQuestion α,{correct}\nQuestion β,true\n", encoding="utf-8-sig")
    assert api.compare(str(old), str(new), project=project)["better"] == 1
    assert api.comparisons(project)[0]["questions"] == 2

    log = profile / "log π.csv"
    log.write_text("step,loss\n1,2.5\n2,1.25\n", encoding="utf-8-sig")
    assert api.read_log(str(log))["kind"] == "Table"
    run = api.keep_log(project, str(log))["run"]
    assert api.runs(project)[0]["run"] == run
    assert api.run(project, run)["step"] == 2
    assert [row["loss"] for row in api.metrics(project, run)["rows"]] == [2.5, 1.25]
    assert files.disk_size(project) > 0
    assert files.awake() <= files.awake()
    assert tasks.os_problem(FileNotFoundError(errno.ENOENT, "missing")).code == "file_error"
    api.forget_project(project)
    assert api.projects() == [] and Path(project).is_dir()


def test_windows_training_gates(place, monkeypatch):
    monkeypatch.setattr(platforms, "WINDOWS", True)
    with pytest.raises(Problem, match="Windows"):
        api.make_project("CON.txt")
    tools = {t["id"]: t for t in api.tools()}
    assert not any(t["installable"] for t in tools.values())
    assert "WSL2" in tools["trl"]["runs"]["sft"]["why"]
    for call, args in (
        (api.install, ("trl",)), (api.install, ("axolotl",)), (api.add_model, ("folder",)),
        (api.download, ("org/model",)), (api.ask, (["hello"],)), (api.count_tokens, (["hello"],)),
        (api.create_run, (".", "train", "practice")), (api.start, (".", "run-0001")),
        (api.answer, (".", "run-0001")), (endpoint.complete, ({},)),
    ):
        with pytest.raises(Problem, match="WSL2") as caught:
            call(*args)
        assert caught.value.code == "not_supported"
    assert api.tasks() == []


def test_windows_does_not_end_a_run_when_opening_a_linux_project(place, monkeypatch):
    monkeypatch.setattr(platforms, "WINDOWS", True)
    project = Project(place)
    running = {"state": "running", "group": 1234, "step": 10}
    status = project.folder("run-0001") / "status.json"
    files.write_json(status, running)
    assert refresh(project, "run-0001") == running
    assert files.read_json(status) == running
    assert not project.history.exists()


def test_file_locks_held_across_processes(place):
    lock = place / "Folder π/.lock"
    assert not files.is_locked(lock)
    with files.locked(lock) as held:
        assert held and files.is_locked(lock)
        with files.locked(lock, wait=0) as blocked:
            assert blocked is None
        subprocess.run(
            [sys.executable, "-c", "from bluefold.engine.files import is_locked; from pathlib import Path; import sys; assert is_locked(Path(sys.argv[1]))", str(lock)],
            cwd=Path(__file__).resolve().parents[1], timeout=20, check=True,
        )
    assert not files.is_locked(lock)
    with files.locked(lock, wait=0) as again:
        assert again
    with hold.computer("test", lambda: True) as owner:
        assert owner and hold.holder()["what"] == "test"
    assert hold.holder() is None


def test_external_programs():
    command = [sys.executable, "-c", "import sys; sys.stdout.buffer.write(sys.stdin.buffer.read())"]
    data = "Output ✓".encode()
    assert programs.run(command, given=data) == (0, data, b"")
    assert programs.run([sys.executable, "-c", "import time; time.sleep(60)"], seconds=0.2)[0] is None


def test_desktop_recovers_from_stale_marker_and_unrelated_history(place, monkeypatch):
    for key in ("HOME", "USERPROFILE"):
        monkeypatch.setenv(key, str(place))
    (place / "history.jsonl").write_text("unrelated")
    assert api.open_project() is None
    for text in ("{", "[]", '{"key": null}', '{"port": 5000, "key": null}', '{"port": "bad", "key": "short"}'):
        (files.home() / "window.json").write_text(text)
        assert server.running() is None
