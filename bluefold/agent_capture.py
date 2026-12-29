"""A short-lived, loopback-only capture with one explicit approval per launch.

The receiver has its own port and a fresh write-only credential. It exposes no
Yoomi RPCs. A Python run uses a fresh process, never imports project code here.
"""

import atexit
import contextlib
import os
import secrets
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import time
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

from . import projects, traces
from .agent_discovery import inspect_agent_project
from .agent_ingest import LIMIT, Exports, Probe, binary_supported
from .agent_probe import definitions
from .engine import Problem, tools
from .engine.api import call
from .engine.files import digest

_PACKAGES = {
    "langchain": ("openinference.instrumentation.langchain, opentelemetry.sdk.trace",
                  ["openinference-instrumentation-langchain>=0.1.90,<0.2", "opentelemetry-sdk>=1.31,<2"]),
    "otel": ("opentelemetry.sdk.trace", ["opentelemetry-sdk>=1.31,<2"]),
    "openai-agents": ("", []),
    "custom": ("", []),
}
_guard = threading.Lock()
_current = None


def _interpreter(root):
    for folder in (".venv", "venv"):
        candidate = root / folder / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
        if candidate.is_file():
            return str(candidate)
    return shutil.which("python3") or shutil.which("python") or sys.executable


@call
def capture_preview(path, entry, adapter, stamp, prepare=True, local_names=False):
    """Compute a launch plan without invoking even the target interpreter."""
    found = inspect_agent_project(path)
    if stamp != found["stamp"] or entry not in found["entries"]:
        raise Problem("Project files changed. Detect the project again before running.")
    if not isinstance(adapter, str) or adapter not in _PACKAGES or type(prepare) is not bool or type(local_names) is not bool:
        raise Problem("Choose a supported adapter and setup option.")
    root = Path(found["root"])
    interpreter = _interpreter(root)
    executable = Path(interpreter).resolve(strict=True)
    info = executable.stat()
    plan = dict(root=str(root), entry=entry, adapter=adapter, interpreter=interpreter,
                prepare=prepare, local_names=local_names, packages=_PACKAGES[adapter][1] if prepare else [])
    approval = digest([stamp, plan, str(executable), info.st_size, info.st_mtime_ns])
    return dict(**plan, approval=approval)


class _Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def do_POST(self):
        run = self.server.capture
        host = f"127.0.0.1:{self.server.server_port}"
        if (self.headers.get("Host") != host or self.headers.get("Origin") or self.path != run.route or
                not secrets.compare_digest(self.headers.get("Authorization", "").encode(), b"Bearer " + run.key.encode())):
            return self.send_error(403)
        binary = self.headers.get_content_type() == "application/x-protobuf"
        if (self.headers.get_content_type() != "application/json" and not (binary and run.binary)
                or self.headers.get("Content-Encoding", "identity") != "identity"):
            return self.send_error(415)
        try:
            size = int(self.headers.get("Content-Length", "-1"))
            if not 0 <= size <= (LIMIT if run.external else 96 * 1024):
                raise ValueError
            data = self.rfile.read(size)
            if len(data) != size:
                raise ValueError
            with run.lock:
                if run.stop.is_set():
                    return self.send_error(410)
                if run.external:
                    run.buffer.receive(data, binary)
                else:
                    run.buffer.receive(data)
                run.last = time.monotonic()
                run.revision += 1
        except (Problem, ValueError, TypeError, KeyError, AttributeError, RecursionError, OverflowError):
            with run.lock:
                run.rejections += 1
                if not run.external:
                    run.buffer.rejected = True
            return self.send_error(400)
        self.send_response(200)
        self.send_header("Content-Type", "application/x-protobuf" if binary else "application/json")
        self.send_header("Content-Length", "0" if binary else "2")
        self.end_headers()
        if not binary:
            self.wfile.write(b"{}")


class _Loopback(HTTPServer):
    def get_request(self):
        connection, address = super().get_request()
        connection.settimeout(2)
        return connection, address

    def handle_error(self, request, client_address):
        # A disconnected exporter must not put request contents into a log.
        pass


def _terminate(child):
    if os.name == "nt":
        child.kill()
    else:
        with contextlib.suppress(ProcessLookupError):
            os.killpg(child.pid, signal.SIGKILL)
    child.wait()


class _Capture:
    def __init__(self, plan, project, version):
        self.id = secrets.token_hex(12)
        self.key = secrets.token_urlsafe(32)
        self.plan, self.project, self.version = plan, project, version
        self.external = plan is None
        self.binary = self.external and binary_supported()
        self.route = "/v1/traces" if self.external else "/steps"
        self.buffer = Exports() if self.external else Probe()
        self.lock = threading.RLock()
        self.stop = threading.Event()
        self.last = time.monotonic()
        self.phase = "waiting" if self.external else "preparing"
        self.problem = None
        self.revision = self.rejections = 0
        self.saved = []
        self.latest = None
        self.lines = {}
        self.server = _Loopback(("127.0.0.1", 0), _Handler)
        self.server.capture = self
        self.url = f"http://127.0.0.1:{self.server.server_port}{self.route}"
        self.worker = threading.Thread(target=self.collect, daemon=True)

    def state(self):
        with self.lock:
            snapshot = self.latest
            total = len(self.saved)
            if self.buffer:
                if self.external:
                    total = len(self.buffer.snapshots)
                    if total:
                        snapshot = next(reversed(self.buffer.snapshots.values()))
                else:
                    snapshot = self.buffer.snapshot()
            packet = dict(id=self.id, project=self.project, version=self.version, external=self.external,
                          phase=self.phase, problem=self.problem, saved=list(self.saved), traceCount=total,
                          rejected=self.rejections, revision=self.revision, snapshot=snapshot)
            if not self.external:
                packet["lines"] = dict(self.buffer.lines if self.buffer else self.lines)
            if self.external and self.phase == "waiting":
                if total:
                    latest = next(reversed(self.buffer.snapshots))
                    packet["preview"] = list(self.buffer.groups).index(latest)
                packet.update(url=self.url, key=self.key, binary=self.binary)
            return packet

    def execute(self, command, cwd, env, limit):
        if self.stop.is_set():
            self.problem = "Capture stopped."
            return None
        with subprocess.Popen(command, cwd=cwd, env=env, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                              stderr=subprocess.DEVNULL, start_new_session=os.name != "nt") as child:
            end = time.monotonic() + limit
            while child.poll() is None:
                if self.stop.wait(0.1) or time.monotonic() > end:
                    _terminate(child)
                    self.problem = "Capture stopped." if self.stop.is_set() else "Time limit reached. Capture stopped."
                    return None
            # A script can exit while workers in its test process group are still alive.
            if os.name != "nt":
                _terminate(child)
            return child.returncode

    def launch(self):
        plan = self.plan
        python, root = plan["interpreter"], Path(plan["root"])
        env = {k: v for k, v in os.environ.items() if not k.startswith(("BLUEFOLD_", "YOOMI_", "POMI_", "LOOPOMI_", "PYTHON"))}
        with tempfile.TemporaryDirectory(prefix="bluefold-capture-") as place:
            missing, packages = _PACKAGES[plan["adapter"]]
            if missing and plan["prepare"]:
                # Only fixed module names and wheel packages from the adapter table.
                exists = self.execute([python, "-I", "-B", "-c", f"import {missing}"], place, env, 20)
                if exists is None:
                    return
                if exists != 0:
                    target = str(Path(place) / "instrumentation")
                    args = [tools.uv(), "--no-config", "--no-python-downloads", "pip", "install",
                            "--only-binary", ":all:", "--python", python, "--target", target, *packages]
                    result = self.execute(args, place, env, 120)
                    if result is None:
                        return
                    if result:
                        self.problem = "Could not prepare tracing packages. Check connectivity or install them in the project environment."
                        return
                    env["BLUEFOLD_INSTRUMENT_PATH"] = target
            if self.stop.is_set():
                return
            # Preparing the adapter may have taken minutes. Recheck the selected
            # project and interpreter immediately before executing user code.
            try:
                current = capture_preview(plan["path"], plan["entry"], plan["adapter"], plan["stamp"], plan["prepare"], plan["local_names"])
            except Problem:
                current = {}
            if current.get("approval") != plan["approval"]:
                self.problem = "The project changed during setup. Detect it again before running."
                return
            self.phase = "running"
            if plan["local_names"]:
                env["BLUEFOLD_SOURCE_LINES"] = "1"
            env.update(BLUEFOLD_CAPTURE_URL=self.url, BLUEFOLD_CAPTURE_TOKEN=self.key)
            probe = Path(__file__).with_name("agent_probe.py")
            rc = self.execute([python, "-I", "-B", str(probe), plan["adapter"], str(root / plan["entry"])], root, env, 300)
            if rc:
                if rc in (69, 75):
                    self.buffer.rejected = True
                self.problem = {
                    75: "Capture reached 2,000 steps. This trace is incomplete. Try a shorter run.",
                    78: "Adapter unavailable. Check the project environment and installed framework.",
                    69: "The local capture endpoint did not accept the instrumentation.",
                }.get(rc, f"Python exited with status {rc}. Check the script in its own environment.")

    def finish(self):
        if self.external:
            snapshots = list(self.buffer.snapshots.values())
            self.buffer.clear()
            if self.rejections:
                for item in snapshots:
                    item["notes"].append("Some payloads were rejected during this capture. Measurements may be incomplete.")
        else:
            self.lines = self.buffer.lines
            result = self.buffer.snapshot(final=True)
            snapshots = [result] if result else []
        self.buffer = self.plan = None
        self.key = ""
        if not snapshots:
            self.problem = self.problem or "No steps received. Check the selected entry point and tracing settings."
            return
        self.latest = snapshots[-1]
        if not self.project:
            self.project = projects.make("Agent " + self.id[:8])["folder"]
        elif self.project not in {p["folder"] for p in projects.listing()}:
            raise Problem("Destination project is no longer available.")
        with traces.store(self.project, writing=True) as db:
            ids = []
            for i, parsed in enumerate(snapshots, 1):
                label = "OTLP" if self.external else "Python"
                name = f"{label} · {self.id[:6]}" + (f" · {i}" if len(snapshots) > 1 else "")
                item = traces.make(parsed, name, self.version)
                traces.persist(db, item)
                ids.append(item["id"])
        self.saved = ids

    def collect(self):
        server = self.server
        listener = threading.Thread(target=server.serve_forever, args=(0.1,), daemon=True)
        listener.start()
        try:
            if self.external:
                started = time.monotonic()
                while not self.stop.wait(0.25):
                    now = time.monotonic()
                    if now - self.last > 600 or now - started > 3600:
                        break
            else:
                self.launch()
        except (OSError, Problem, subprocess.SubprocessError):
            self.problem = "Could not run the project. Check the interpreter and folder permissions."
        finally:
            server.shutdown()
            server.server_close()
            server.capture = None
            with self.lock:
                try:
                    self.finish()
                except (OSError, Problem, ValueError):
                    self.problem = "Could not save the captured steps. Check the destination project."
                self.phase = "finished"


def _start(plan, project, version):
    global _current
    version = traces.field(version, 40, "a version")
    if project is not None and project not in {p["folder"] for p in projects.listing()}:
        raise Problem("Choose an open Yoomi project.")
    with _guard:
        if _current and _current.phase != "finished":
            raise Problem("Stop the current capture before starting another.", "busy")
        _current = _Capture(plan, project, version)
        _current.worker.start()
        return _current.state()


@call
def run_agent_capture(path, entry, adapter, stamp, approval, approved=False, prepare=True, project=None, version="Local", local_names=False):
    if approved is not True:
        raise Problem("Review the interpreter, entry point and adapter before running.")
    plan = capture_preview(path, entry, adapter, stamp, prepare, local_names)
    if plan["approval"] != approval:
        raise Problem("The launch settings changed. Review them again.")
    # The launch response alone may contain local symbols. Polls expose only line
    # numbers, and neither the mapping nor the names enter a saved trace.
    symbols = definitions(Path(plan["root"]) / entry) if local_names else {}
    result = _start(dict(plan, path=path, stamp=stamp), project, version)
    if symbols:
        result["symbols"] = {str(line): name for name, line in symbols.items()}
    return result


@call
def receive_agent_traces(approved=False, project=None, version="Local"):
    if approved is not True:
        raise Problem("Confirm the receiver and destination before connecting.")
    return _start(None, project, version)


@call
def agent_capture():
    with _guard:
        if not _current:
            return None
        if _current.phase == "finished" and _current.saved and not Path(_current.project).is_dir():
            return None
        return _current.state()


@call
def stop_agent_capture(id):
    with _guard:
        if not _current or _current.id != id:
            raise Problem("The capture changed. Refresh the connection.")
        run = _current
        run.stop.set()
    run.worker.join(4)
    return run.state()


@atexit.register
def _close():
    if _current and _current.worker.is_alive():
        _current.stop.set()
        _current.worker.join(4)
