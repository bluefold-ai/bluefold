"""Only test-owned, explicitly reviewed Python trainers run in these tests."""

import os
import subprocess
import sys
import time
from pathlib import Path

import pytest

from bluefold import platforms, projects, trainer_bridge
from bluefold.engine import Problem, tasks

POSIX = pytest.mark.skipif(os.name == "nt", reason="Run project Python in WSL 2")
SCRIPT = "src/fit.py"
SIMPLE = 'def train(training, config): return lambda x: {"response": x}\n'


@pytest.fixture
def source(place):
    project = place.resolve() / ".yoomi" / "My project"
    projects.remember(project)
    path = project / SCRIPT
    path.parent.mkdir()
    path.write_text(SIMPLE)
    return path


def _session(source, *, stamp=None, check=None, timeout=10):
    project = source.parents[1]
    if stamp is None:
        stamp = trainer_bridge.preview(project, SCRIPT)["stamp"]
    return trainer_bridge.Trainer(project, SCRIPT, stamp, check=check, timeout=timeout)


def test_windows_project_trainer_requires_wsl(source, monkeypatch):
    monkeypatch.setattr(platforms, "WINDOWS", True)
    with pytest.raises(Problem, match="WSL"):
        trainer_bridge.preview(source.parents[1], SCRIPT)


@POSIX
def test_review_does_not_execute_and_binds_source_project_path_and_interpreter(source, monkeypatch):
    project = source.parents[1]
    marker = source.with_name("ran")
    source.write_text(f'open({str(marker)!r}, "w").close()\n' + SIMPLE)
    monkeypatch.setattr(subprocess, "Popen", lambda *_a, **_kw: pytest.fail("Unexpected process"))
    review = trainer_bridge.preview(project, SCRIPT)
    assert not marker.exists() and review["source"] == source.read_text()
    assert review["path"] == SCRIPT and review["interpreter"] == sys.executable
    assert not review["canPropose"] and not review["canExport"]
    copy = source.with_name("other.py")
    copy.write_text(review["source"])
    assert trainer_bridge.preview(project, "src/other.py")["stamp"] != review["stamp"]
    other = Path(projects.remember(project.parent / "copy")["folder"])
    (other / SCRIPT).parent.mkdir()
    (other / SCRIPT).write_text(review["source"])
    assert trainer_bridge.preview(other, SCRIPT)["stamp"] != review["stamp"]
    source.write_text(SIMPLE)
    with pytest.raises(Problem, match="changed"), _session(source, stamp=review["stamp"]):
        pytest.fail()
    source.write_text(review["source"])
    python = project / ".venv" / "bin" / "python"
    python.parent.mkdir(parents=True)
    python.symlink_to(sys.executable)
    assert trainer_bridge.preview(project, SCRIPT)["interpreter"] == str(python)
    with pytest.raises(Problem, match="changed"), _session(source, stamp=review["stamp"]):
        pytest.fail()
    assert not marker.exists()


@POSIX
def test_registered_project_and_only_regular_relative_source(source):
    project = source.parents[1]
    for path in (str(source), "../" + SCRIPT, "src/../" + SCRIPT, ".venv/wrong.py", "src/secrets.py",
                 "src/fit.txt", "src\\fit.py", None, [], "src//fit.py"):
        with pytest.raises(Problem):
            trainer_bridge.preview(project, path)
    (project / "link").symlink_to(source.parent)
    (project / "fit.py").symlink_to(source)
    for path in ("link/fit.py", "fit.py"):
        with pytest.raises(Problem):
            trainer_bridge.preview(project, path)
    link = project.parent.parent / "redirect"
    link.symlink_to(project.parent)
    projects.remember(link / project.name)
    with pytest.raises(Problem):
        trainer_bridge.preview(link / project.name, SCRIPT)
    source.with_name("duplicate.py").hardlink_to(source)
    with pytest.raises(Problem):
        trainer_bridge.preview(project, SCRIPT)
    projects.forget(project)
    with pytest.raises(Problem, match="Open the project"):
        trainer_bridge.preview(project, SCRIPT)


@POSIX
@pytest.mark.parametrize("script", [
    "def train(", "def train(training): pass", "async def train(a,b): pass",
    SIMPLE + "def propose(*, required): pass", SIMPLE + "def export_model(a,b): pass",
])
def test_static_hook_validation(source, script):
    source.write_text(script)
    with pytest.raises(Problem):
        trainer_bridge.preview(source.parents[1], SCRIPT)


@POSIX
def test_trains_independent_models_and_runs_the_reviewed_snapshot(source, monkeypatch, capsys):
    monkeypatch.setenv("TRAINER_TEST_SECRET", "PRIVATE")
    source.with_name("helper.py").write_text("weight = 2\n")
    source.write_text("""import os, sys
from pathlib import Path
from .helper import weight
import helper
assert helper.weight == weight
assert not {'BLUEFOLD_HOME', 'TRAINER_TEST_SECRET'} & os.environ.keys()
assert Path.cwd().samefile(Path.home())
assert len(sys.argv) == 1 and not sys.stdin.read()
print('PRIVATE')
os.write(2, b'PRIVATE')

def train(training, config):
    bias = sum(row["expected"] for row in training) + config["offset"]
    training.clear()
    def predict(x):
        predict.calls += 1
        return {"response": weight * x + bias, "calls": predict.calls}
    predict.calls = 0
    predict.bias = bias
    return predict

def propose(feedback):
    if feedback["remaining"]:
        return {"name":"adjust", "reason":"dev miss", "config":{"offset":len(feedback["failed"])}}

def export_model(predictor):
    return {"bias": predictor.bias, "calls": predictor.calls}
""")
    review = trainer_bridge.preview(source.parents[1], SCRIPT)
    assert review["canPropose"] and review["canExport"]
    popen = subprocess.Popen

    def replace_after_review(*args, **kwargs):
        source.write_text('raise RuntimeError("Reopened the trainer")')
        return popen(*args, **kwargs)

    monkeypatch.setattr(subprocess, "Popen", replace_after_review)
    training = [{"expected": 4}]
    with _session(source, stamp=review["stamp"]) as trainer:
        baseline = trainer.train(training, {"offset": 0})
        candidate = trainer.propose({"remaining": 1, "failed": ["a"]})
        assert candidate == {"name": "adjust", "reason": "dev miss", "config": {"offset": 1}}
        fitted = trainer.train(training, candidate["config"])
        assert baseline(1) == {"response": 6, "calls": 1}
        assert fitted(1) == {"response": 7, "calls": 1}
        assert fitted(2) == {"response": 9, "calls": 2}
        assert trainer.export_model(fitted) == {"bias": 5, "calls": 2}
        trainer.release(fitted)
        with pytest.raises(Problem, match="live predictor"):
            fitted(3)
        assert baseline(2)["calls"] == 2
        assert trainer.propose({"remaining": 0}) is None
        assert training == [{"expected": 4}]
    with pytest.raises(Problem, match="ended"):
        baseline(5)
    assert not (source.parent / "__pycache__").exists()
    assert "PRIVATE" not in str(capsys.readouterr())


@POSIX
def test_optional_callbacks_and_reused_bound_method(source):
    source.write_text("""class Model:
    def answer(self, x):
        return {"response": x}
model = Model()
def train(rows, config):
    return model.answer
""")
    with _session(source) as trainer:
        a = trainer.train([], {})
        assert trainer.propose({}) is None
        assert trainer.export_model(a) is None
        assert a("🧪") == {"response": "🧪"}
        with pytest.raises(Problem, match="separate predictor"):
            trainer.train([], {})


@POSIX
@pytest.mark.parametrize("body", [
    'raise RuntimeError("PRIVATE")',
    'return lambda x: {"response": float("nan")}',
    'return lambda x: {"response": "PRIVATE" * 20000}',
    'return lambda x: object()',
    'return lambda x: {"unknown": 1}',
    'return lambda x: 2',
    '__import__("os")._exit(9)',
])
def test_runner_failure_sanitized_and_bounded(source, body):
    source.write_text("def train(a, b): " + body)
    with pytest.raises(Problem) as failed, _session(source) as trainer:
        trainer.train([], {})("PRIVATE")
    assert "PRIVATE" not in str(failed.value.as_dict())


@POSIX
def test_timeout_applies_while_training_is_blocked(source):
    source.write_text("import time\ndef train(a, b): time.sleep(10)")
    start = time.monotonic()
    with pytest.raises(Problem, match="time limit"), _session(source, timeout=0.5) as trainer:
        trainer.train([], {})
    assert time.monotonic() - start < 5


@POSIX
def test_cancellation_terminates_trainer_and_its_helper(source):
    import fcntl

    lock = source.with_name("helper.lock")
    marker = source.with_name("ready")
    helper = f"""import fcntl, time
f = open({str(lock)!r}, "w")
fcntl.flock(f, fcntl.LOCK_EX)
open({str(marker)!r}, "w").close()
time.sleep(15)
"""
    source.write_text(f'''import subprocess, sys
def train(training, config):
    subprocess.run([sys.executable, "-c", {helper!r}])
''')

    def check():
        if marker.exists():
            raise tasks.Cancelled

    with pytest.raises(tasks.Cancelled), _session(source, check=check) as trainer:
        trainer.train([], {})
    with lock.open() as f:
        until = time.monotonic() + 3
        while True:
            try:
                fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
                break
            except BlockingIOError:
                if time.monotonic() >= until:
                    pytest.fail("The helper survived cancellation")
                time.sleep(0.05)
