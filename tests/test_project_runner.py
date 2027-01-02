"""A managed project outlives its requesting UI and never needs an agent."""

import json
import os
import signal
import socket
import sys
import time
from pathlib import Path

import pytest

from bluefold import api, project_commands, project_runner
from bluefold.engine import Problem, tasks

pytestmark = pytest.mark.skipif(os.name != "posix", reason="Use WSL on Windows.")


@pytest.fixture
def app(place, monkeypatch):
    root = place / "local app"
    root.mkdir()
    monkeypatch.setenv("PRIVATE_TEST_SETTING", "DO_NOT_FORWARD")
    request = dict(project=str(place), root=str(root))
    yield request
    run = api.project_run_status(**request)
    if run and run["active"]:
        api.stop_project_run(run["id"])
        tasks.wait_for(run["id"], 8)


def review(app, command=None, index=0):
    plan = api.project_run_preview(**app, command=command)
    option = plan["options"][index]
    return dict(app, **{key: option[key] for key in ("stamp", "command", "directory")})


def wait(id, condition):
    for _ in range(120):
        row = api.project_run_status(id=id)
        if condition(row):
            return row
        time.sleep(.1)
    pytest.fail(str(row))


def test_node_scripts_prefer_combined_and_warn_without_execution(app):
    root = Path(app["root"])
    scripts = {"dev": "node server.js", "start": "node server.js", "dev-all": "touch marker", "predev-all": "echo prepare"}
    (root / "package.json").write_text(json.dumps(dict(scripts=scripts, dependencies={"dev": "1"})))
    (root / "frontend").mkdir()
    (root / "frontend/package.json").write_text(json.dumps(dict(scripts={"start": "react-scripts start"}, packageManager="pnpm@9")))
    (root / "backend").mkdir()
    (root / "backend/server.js").write_text("taskScheduler.start()")
    (root / ".env").write_text("DO_NOT_FORWARD=private")
    preview = api.project_run_preview(**app)
    first = preview["options"][0]
    assert preview["scheduler"] and first["missing"]
    assert all("permission" not in option for option in preview["options"])
    assert first["command"] == "npm run dev-all" and first["script"] == "echo prepare\ntouch marker"
    assert preview["options"][-2]["directory"] == "frontend" and preview["options"][-2]["command"] == "pnpm run start"
    assert preview["options"][-1]["setup"] and preview["options"][-1]["command"] == "npm install"
    assert "DO_NOT_FORWARD" not in str(preview)
    request = review(app)
    with pytest.raises(Problem, match="approve"):
        api.start_project_run(**request)
    for changed in (dict(command="npm run start"), dict(directory="../"), dict(stamp=None)):
        with pytest.raises(Problem):
            api.start_project_run(**(request | changed), approved=True)
    (root / "frontend/package.json").write_text("{}")
    with pytest.raises(Problem, match="changed"):
        api.start_project_run(**request, approved=True)
    assert not (root / "marker").exists()
    assert api.project_run_status(**app) is None


def test_real_child_listener_reconnect_stop_and_restart(app):
    root = Path(app["root"])
    (root / "start.sh").write_text(f'"{sys.executable}" -u service.py\n')
    (root / "service.py").write_text("""
import os, socket, time
assert 'PRIVATE_TEST_SETTING' not in os.environ
assert os.path.exists("untracked-local-file")
server = socket.socket()
server.bind(("127.0.0.1", 0))
server.listen()
print("http://localhost:1234 is a decoy")
print("password=DO_NOT_FORWARD")
print("Listening", server.getsockname()[1])
time.sleep(60)
""")
    (root / "untracked-local-file").touch()
    request = review(app)
    permission = api.project_run_preview(**app)["options"][0]["permission"]
    job = api.start_project_run(**request, approved=True)["id"]
    run = wait(job, lambda r: (r["state"] == "listening" and "Listening " in r["output"]) or not r["active"])
    port = int(run["output"].split()[-1])
    assert run["active"] and run["ports"] == [port]
    assert "DO_NOT_FORWARD" not in run["output"] and "[redacted]" in run["output"]
    assert api.project_run_status(**app)["id"] == job
    assert "decoy" not in str(api.task(job))
    assert api.project_run_status(project=str(root), root=str(root)) is None
    with pytest.raises(Problem, match="already running"):
        api.start_project_run(**request, approved=True)
    with socket.create_connection(("127.0.0.1", port), timeout=1):
        pass
    api.stop_project_run(job)
    stopped = wait(job, lambda row: not row["active"])
    assert stopped["state"] == "stopped" and not stopped["ports"]
    with pytest.raises(OSError):
        socket.create_connection(("127.0.0.1", port), timeout=1)
    with pytest.raises(Problem, match="changed"):
        api.start_project_run(**request, approved=True)
    assert api.project_run_preview(**app)["options"][0]["permission"] == permission
    (root / "start.sh").write_text((root / "start.sh").read_text() + "# changed")
    assert api.project_run_preview(**app)["options"][0]["permission"] != permission
    replacement = api.start_project_run(**review(app), approved=True)["id"]
    assert replacement != job
    api.stop_project_run(job)
    assert api.project_run_status(id=replacement)["active"]


def test_custom_runs_without_shell_and_captures_exit_and_errors(app):
    root = Path(app["root"])
    assert api.project_run_preview(**app)["options"] == []
    assert "permission" not in api.project_run_preview(**app, command="echo hello")["options"][0]
    request = review(app, "echo hello ; touch surprise")
    result = api.start_project_run(**request, approved=True)
    done = wait(result["id"], lambda row: not row["active"])
    assert done["state"] == "done" and done["exitCode"] == 0
    assert done["output"] == "hello ; touch surprise" and not (root / "surprise").exists()
    (root / "app.py").write_text("import sys\nprint('x'*40000)\nprint('EADDRINUSE', file=sys.stderr)\nsys.exit(3)")
    failed = api.start_project_run(**review(app), approved=True)
    result = wait(failed["id"], lambda row: not row["active"])
    assert result["exitCode"] == 3 and result["state"] == "failed"
    assert len(result["output"]) <= 32768 and "EADDRINUSE" in result["output"] and "port is in use" in result["problem"]
    assert not result["ports"]


def test_detached_worker_loss_stops_project(app):
    root = Path(app["root"])
    (root / "main.py").write_text("""
import socket, time
s = socket.socket()
s.bind(("127.0.0.1", 0))
s.listen()
print("Listening")
time.sleep(60)
""")
    job = api.start_project_run(**review(app), approved=True)["id"]
    run = wait(job, lambda row: row["ports"] or not row["active"])
    port, = run["ports"]
    os.kill(tasks.raw(job)["worker"], signal.SIGKILL)
    assert wait(job, lambda row: not row["active"])["state"] == "failed"
    for _ in range(40):
        try:
            socket.create_connection(("127.0.0.1", port), timeout=.1).close()
        except OSError:
            break
        time.sleep(.1)
    with pytest.raises(OSError):
        socket.create_connection(("127.0.0.1", port), timeout=.1)


def test_rejects_invalid_approvals_and_unreadable_launchers(app):
    root = Path(app["root"])
    (root.parent / "other").write_text('{"scripts":{"dev":"echo private"}}')
    (root / "package.json").symlink_to(root.parent / "other")
    (root / "start.sh").symlink_to("/bin/sh")
    assert not api.project_run_preview(**app)["options"]
    for command in ("", "echo '", "echo\nrun", "echo password=PRIVATE", ["echo"]):
        with pytest.raises(Problem):
            review(app, command)
    with pytest.raises(Problem):
        api.stop_project_run("team-123")
    with pytest.raises(Problem):
        project_commands.resolve({"options": [], "root": str(root)}, "echo", "../../")
    assert "PRIVATE" not in project_runner._clean("\x1b[31mAPI_KEY=PRIVATE\nBearer PRIVATE\nhttp://key:PRIVATE@localhost")
