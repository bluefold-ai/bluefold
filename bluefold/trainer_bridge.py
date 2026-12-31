"""Review a trusted project trainer and call it in a dedicated local process.

Only the entry source is pinned. Its imports and Python installation are trusted
too. Process separation keeps model objects out of the service, not a sandbox.
"""

import ast
import math
import os
import signal
import socket
import subprocess
import sys
import tempfile
import time
from contextlib import ExitStack
from pathlib import Path

from . import code_files, platforms, projects, trainer_worker
from .engine import Problem
from .engine.files import digest


def _interpreter(root):
    # Retain the venv path even if its executable points to a base installation.
    python = Path(sys.executable)
    for name in (".venv", "venv"):
        candidate = root / name / "bin" / "python"
        if candidate.is_file():
            python = candidate
            break
    executable = python.resolve(strict=True)
    stat = executable.stat()
    if not executable.is_file() or not os.access(executable, os.X_OK):
        raise Problem("Check the Python interpreter in this project.")
    return str(python), (str(executable), stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns)


def _hooks(source):
    try:
        tree = ast.parse(source.removeprefix("\ufeff"))
    except (SyntaxError, ValueError, RecursionError, OverflowError):
        raise Problem("Check the syntax in the selected Python trainer.") from None
    hooks = {node.name: node for node in tree.body if isinstance(node, (ast.AsyncFunctionDef, ast.FunctionDef))}
    for name, args in (("train", "training, config"), ("propose", "feedback"), ("export_model", "predictor")):
        fn = hooks.get(name)
        if fn is None and name != "train":
            continue
        if isinstance(fn, ast.FunctionDef):
            signature = fn.args
            count = len(signature.posonlyargs) + len(signature.args)
            given = 2 if name == "train" else 1
            if (count - len(signature.defaults) <= given and (given <= count or signature.vararg)
                    and None not in signature.kw_defaults):
                continue
        raise Problem(f"Define a top-level synchronous {name}({args}) function in the trainer.")
    return hooks


def preview(project, path):
    """Inspect only the selected source. Never invoke the project's interpreter."""
    platforms.require_training()
    if not isinstance(project, (str, Path)) or str(project) not in projects.known():
        raise Problem("Open the project containing your trainer first.")
    if not isinstance(path, str) or not path.endswith(".py"):
        raise Problem("Choose a relative .py path inside the open project.")
    root = Path(project)
    try:
        if (not root.is_absolute() or str(root.resolve(strict=True)) != str(project)
                or root == root.parent or root.samefile(Path.home())):
            raise Problem("Use the original project folder without links.")
        # Registered project roots may have hidden ancestors. _read still pins
        # every folder from / and rejects links, sensitive names and non-files.
        source = code_files._read(root, [path])[0][path]
        python, identity = _interpreter(root)
    except (OSError, ValueError, RuntimeError):
        raise Problem("Check the trainer path and Python interpreter in your project.") from None
    hooks = _hooks(source)
    stamp = digest(["trainer-v1", str(root), path, source, python, identity])
    return dict(path=path, interpreter=python, source=source, stamp=stamp,
                canPropose="propose" in hooks, canExport="export_model" in hooks)


class _Predictor:
    def __init__(self, trainer, handle):
        self.trainer, self.handle = trainer, handle

    def __call__(self, value):
        return self.trainer._call("predict", self.trainer._handle(self), value)


def _stop(child):
    # The leader is unreaped until cleanup, so its group ID cannot be recycled.
    try:
        os.killpg(child.pid, signal.SIGKILL)
    except (ProcessLookupError, PermissionError):
        # macOS can report EPERM for a group whose only member is a zombie.
        if child.poll() is None:
            child.kill()


class Trainer:
    """One reviewed session retains live model handles across both splits."""

    def __init__(self, project, path, stamp, *, check, timeout):
        if type(timeout) not in (int, float) or not 0 < timeout < math.inf:
            raise Problem("Set a finite positive time limit in seconds.")
        self.project, self.path, self.stamp = project, path, stamp
        self.check, self.timeout = check, timeout
        self._socket = self._stack = None

    def __enter__(self):
        if self._stack is not None:
            raise Problem("Start a separate training session for each experiment.")
        self._deadline = time.monotonic() + self.timeout
        self._check()
        review = preview(self.project, self.path)
        if self.stamp != review["stamp"]:
            raise Problem("The trainer or interpreter changed. Review your trainer again.", "not_ready")
        try:
            with ExitStack() as stack:
                folder = stack.enter_context(tempfile.TemporaryDirectory(prefix="yoomi-trainer-"))
                env = {"HOME": folder, "TMPDIR": folder, "LANG": "C.UTF-8", "PATH": os.defpath}
                channel, peer = socket.socketpair()
                self._socket = stack.enter_context(channel)
                with peer:
                    command = [review["interpreter"], "-I", "-B", str(Path(trainer_worker.__file__).resolve()), str(peer.fileno())]
                    child = stack.enter_context(subprocess.Popen(
                        command, pass_fds=(peer.fileno(),), start_new_session=True,
                        stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                        cwd=folder, env=env,
                    ))
                stack.callback(_stop, child)
                self._call("load", str(self.project), self.path, review["source"])
                self._stack = stack.pop_all()
                return self
        except OSError:
            raise Problem("Cannot launch the trainer. Check the reviewed Python environment.", "tool_failed") from None

    def __exit__(self, *exc):
        self._socket = None
        self._stack.close()

    def _check(self):
        if self.check is not None:
            self.check()
        remaining = self._deadline - time.monotonic()
        if remaining <= 0:
            raise Problem("The trainer exceeded the experiment time limit.", "too_long")
        return min(remaining, 0.1)

    def _call(self, action, *args):
        sock = self._socket
        if sock is None or sock.fileno() < 0:
            raise Problem("This training session has ended.")
        try:
            pending = memoryview(trainer_worker.encode([action, *args], trainer_worker.REQUEST_LIMIT))
        except (RecursionError, ValueError, TypeError):
            raise Problem("The trainer needs finite JSON inputs within the request limit.") from None
        data = bytearray()
        while not data.endswith(b"\n"):
            sock.settimeout(self._check())
            try:
                if pending:
                    n = sock.send(pending)
                    if not n:
                        raise BrokenPipeError
                    pending = pending[n:]
                else:
                    chunk = sock.recv(64 * 1024)
                    if not chunk:
                        raise BrokenPipeError
                    data.extend(chunk)
                    if len(data) > trainer_worker.limit(action):
                        raise Problem(f"The {action} reply exceeds the trainer output limit.")
            except TimeoutError:
                continue
            except OSError:
                raise Problem(f"The Python trainer stopped during {action}. Check it locally.", "tool_failed") from None
        self._check()
        reply = trainer_worker.decode(data)
        if not isinstance(reply, dict) or "result" not in reply:
            if reply == {"error": "reused"}:
                raise Problem("Train a separate predictor for each candidate.")
            if reply == {"error": "reply"}:
                raise Problem(f"Check the JSON result type and size from {action}.")
            raise Problem(f"Python trainer failed during {action}. Test this function locally.", "tool_failed")
        return reply["result"]

    def _handle(self, predictor):
        if not isinstance(predictor, _Predictor) or predictor.trainer is not self or predictor.handle is None:
            raise Problem("Choose a live predictor from this experiment.")
        return predictor.handle

    def train(self, training, config):
        return _Predictor(self, self._call("train", training, config))

    def propose(self, feedback):
        return self._call("propose", feedback)

    def export_model(self, predictor):
        return self._call("export_model", self._handle(predictor))

    def release(self, predictor):
        self._call("release", self._handle(predictor))
        predictor.handle = None
