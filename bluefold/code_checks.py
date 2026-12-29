"""Compare selected draft snapshots without writing a project or running its code on the host."""

import contextlib
import json
import os
import re
import secrets
import selectors
import subprocess
import sys
import tempfile
import time
from pathlib import Path

from .engine import Problem

# Python 3.11.14 slim. Do not resolve a mutable tag, pull an image, use a remote
# Docker context, pass host credentials or mount the selected folder.
_IMAGE = "python@sha256:c8271b1f627d0068857dce5b53e14a9558603b527e46f1f901722f935b786a39"
_SOCKET = "/var/run/docker.sock"
_DOCKER_PATHS = ("/usr/bin/docker", "/usr/local/bin/docker", "/opt/homebrew/bin/docker",
                 "/Applications/Docker.app/Contents/Resources/bin/docker")
_ENV = {"PATH": os.defpath}
_UNAVAILABLE = "Paired tests require local Docker and the pinned Python 3.11.14 slim image. Loopomi never downloads it."
_FAILED = "Could not run the same unittest cases. Select self-contained Python tests and all their local imports."
_TIMEOUT = "A test run exceeded the time or resource limit. Try a smaller set of cases."

# Isolate parsing too. A pathological AST or deeply nested document should not
# exhaust the desktop service's stack. Never import or evaluate selected files.
_PARSE = """
import json, resource, sys
resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
resource.setrlimit(resource.RLIMIT_CPU, (3, 3))
if sys.platform == "linux":
    resource.setrlimit(resource.RLIMIT_AS, (256 << 20, 256 << 20))

def invalid(value):
    raise ValueError

def check(path, text):
    text = text.removeprefix(chr(0xfeff))
    try:
        if path.lower().endswith(".json"):
            json.loads(text, parse_constant=invalid)
        else:
            compile(text, "<draft>", "exec", dont_inherit=True)
    except (SyntaxError, ValueError, RecursionError) as exc:
        return dict(ok=False, line=getattr(exc, "lineno", None))
    return dict(ok=True, line=None)

print(json.dumps([[check(path, old), check(path, new)] for path, old, new in json.load(sys.stdin)]))
"""


def _docker():
    # A missing or inaccessible engine must not prevent offline syntax checks.
    with contextlib.suppress(OSError):
        if Path(_SOCKET).is_socket():
            return next((p for p in _DOCKER_PATHS if os.access(p, os.X_OK)), None)


def _suite(before, after):
    tests = []
    for path, text in before.items():
        if not path.endswith(".py"):
            continue
        name = Path(path).name
        changed = text != after[path]
        test = name == "test.py" or name.startswith("test_") or name.endswith("_test.py")
        if changed and (test or {"test", "tests"}.intersection(Path(path).parts[:-1])):
            return [], "Paired tests need unchanged test files. Refine the draft to edit only the implementation."
        if test:
            if not all(part.isidentifier() for part in path[:-3].split("/")):
                return [], "Choose test files with importable Python module names."
            tests.append(path)
    if not any(p.endswith(".py") and text != after[p] for p, text in before.items()):
        return [], "Paired tests need a change to a Python implementation."
    if not tests:
        return [], "To compare behavior, include a test_*.py or *_test.py unittest file when selecting source files."
    return tests, None


def syntax(before, after):
    pairs = [(p, s, after[p]) for p, s in before.items() if p.lower().endswith((".py", ".pyi", ".json"))]
    checks = {}
    if pairs:
        try:
            with tempfile.TemporaryDirectory() as folder:
                result = subprocess.run([sys.executable, "-I", "-S", "-B", "-Wignore", "-c", _PARSE],
                                        cwd=folder, env=_ENV, timeout=5, input=json.dumps(pairs).encode(),
                                        stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, check=True)
            checks = {p: pair for (p, _, _), pair in zip(pairs, json.loads(result.stdout), strict=True)}
        except (OSError, ValueError, subprocess.SubprocessError):
            raise Problem("Could not complete the syntax check. Try smaller files.", "not_ready") from None
    files = []
    for path in before:
        old, new = checks.get(path, (None, None))
        files.append(dict(path=path, changed=before[path] != after[path], before=old, after=new))
    tests, issue = _suite(before, after)
    if not issue and not _docker():
        issue = _UNAVAILABLE
    return dict(files=files, tests=tests, testIssue=issue, image=_IMAGE)


# This fixed harness runs ONLY in the container. Discard project output and
# tracebacks. Results are reported by the tested code, never approval to apply.
_RUN = """
import importlib, json, os, pathlib, sys, unittest
report = os.dup(1)
sink = open(os.devnull, "w")
os.dup2(sink.fileno(), 1)
os.dup2(sink.fileno(), 2)
files, tests = json.load(sys.stdin)
for path, text in files.items():
    dest = pathlib.Path(path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(text, encoding="utf-8")
sys.path.insert(0, os.getcwd())
suite = unittest.TestSuite()
for path in tests:
    module = importlib.import_module(path[:-3].replace("/", "."))
    suite.addTests(unittest.defaultTestLoader.loadTestsFromModule(module))
cases = {}
class Result(unittest.TestResult):
    def startTest(self, test):
        super().startTest(test)
        if test.id() in cases or len(cases) >= 200:
            raise ValueError()
        cases[test.id()] = "failed"
    def addSuccess(self, test):
        cases[test.id()] = "passed"
    def addSkip(self, test, reason):
        cases[test.id()] = "skipped"
    def addExpectedFailure(self, test, err):
        cases[test.id()] = "skipped"

result = suite.run(Result())
if result.testsRun != len(cases) or any(test.id() not in cases for test, _ in result.errors):
    raise ValueError()
with os.fdopen(report, "w") as output:
    json.dump(cases, output)
"""


def _exchange(process, payload, stop):
    """Bound both I/O directions even if the code floods stdout or never reads stdin."""
    out = bytearray()
    # Docker startup and cleanup can be slower than the eight-second in-container limit.
    deadline = time.monotonic() + 25
    with selectors.DefaultSelector() as io:
        io.register(process.stdin, selectors.EVENT_WRITE)
        io.register(process.stdout, selectors.EVENT_READ)
        os.set_blocking(process.stdin.fileno(), False)
        while io.get_map() or process.poll() is None:
            if stop.is_set():
                raise Problem("Paired tests stopped.", "cancelled")
            if time.monotonic() >= deadline:
                raise Problem(_TIMEOUT, "not_ready")
            for key, _ in io.select(.1):
                if key.fileobj is process.stdout:
                    data = os.read(key.fd, 8192)
                    if not data:
                        io.unregister(process.stdout)
                    out.extend(data)
                    if len(out) > 64 * 1024:
                        raise Problem(_FAILED, "not_ready")
                else:
                    try:
                        payload = payload[os.write(key.fd, payload[:4096]):]
                    except BrokenPipeError:
                        payload = b""
                    except BlockingIOError:
                        continue
                    if not payload:
                        io.unregister(process.stdin)
                        process.stdin.close()
    return out


def _run(files, tests, stop):
    docker = _docker()
    if not docker:
        raise Problem(_UNAVAILABLE, "not_ready")
    selected = {p: text for p, text in files.items() if p.endswith(".py")}
    payload = json.dumps([selected, tests]).encode()
    name = "bluefold-check-" + secrets.token_hex(16)
    with tempfile.TemporaryDirectory() as folder:
        cli = [docker, "--host", "unix://" + _SOCKET, "--config", folder]
        cmd = [*cli, "run", "--rm", "--name", name, "--pull=never", "-i", "--read-only", "--network=none",
               "--user=65534:65534", "--cap-drop=ALL", "--security-opt=no-new-privileges", "--log-driver=none",
               "--cpus=1", "--memory=192m", "--memory-swap=192m", "--pids-limit=24", "--shm-size=8m",
               "--ulimit=nofile=128:128", "--ulimit=core=0:0", "--tmpfs=/tmp:rw,noexec,nosuid,nodev,size=4m,mode=1777",
               "--workdir=/tmp", "--entrypoint=/usr/bin/timeout", _IMAGE, "-s", "KILL", "8", "/usr/local/bin/python",
               "-I", "-S", "-B", "-c", _RUN]
        with subprocess.Popen(cmd, cwd=folder, env=_ENV, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                              stderr=subprocess.DEVNULL) as process:
            try:
                raw = _exchange(process, payload, stop)
            finally:
                if process.poll() is None:
                    process.kill()
                    with contextlib.suppress(OSError, subprocess.TimeoutExpired):
                        subprocess.run([*cli, "rm", "-f", name], cwd=folder, env=_ENV, timeout=3, stdin=subprocess.DEVNULL,
                                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        if process.returncode == 125:
            raise Problem(_UNAVAILABLE, "not_ready")
        if process.returncode in (124, 137):
            raise Problem(_TIMEOUT, "not_ready")
        try:
            cases = json.loads(raw)
            if (process.returncode or not isinstance(cases, dict) or not 1 <= len(cases) <= 200
                    or any(not re.fullmatch(r"[.\w]{1,200}", k) or v not in ("passed", "failed", "skipped")
                           for k, v in cases.items())):
                raise ValueError
        except (ValueError, RecursionError):
            raise Problem(_FAILED, "not_ready") from None
    return cases


def paired(before, after, stop):
    tests, issue = _suite(before, after)
    if issue:
        raise Problem(issue)
    results = []
    for snapshot in (before, after):
        if stop.is_set():
            raise Problem("Paired tests stopped.", "cancelled")
        results.append(_run(snapshot, tests, stop))
    old, new = results
    if old.keys() != new.keys():
        raise Problem("The two runs reported different cases. Review the selected test files.", "changed")
    cases = [dict(name=key, before=old[key], after=new[key]) for key in sorted(old)]
    return dict(before=sum(v == "passed" for v in old.values()), after=sum(v == "passed" for v in new.values()),
                fixed=sum(old[k] == "failed" and new[k] == "passed" for k in old),
                regressed=sum(old[k] == "passed" and new[k] != "passed" for k in old), cases=cases)
