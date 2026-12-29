"""Run a trusted, explicitly configured workflow once. This is not a sandbox."""

import contextlib
import json
import os
import re
import selectors
import signal
import stat
import subprocess
import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path

from . import platforms, traces
from .engine import Problem
from .engine.files import digest, home

TIMEOUT = 60
MAX_BYTES = 128 * 1024
_FIELDS = {"response", "inputTokens", "outputTokens", "costUsd", "toolCalls", "toolErrors", "verdict", "check", "state", "steps"}
_STEP_LABELS = {
    "agent": ("Agent run",),
    "tool": ("Tool call", "Read", "Write", "Lookup", "Retry", "Check state"),
    "model": ("Model call", "Model request"),
    "retrieval": ("Retrieval",),
    "message": ("Message", "Agent reply"),
    "other": ("Step",),
}


def _unique(items):
    obj = dict(items)
    if len(obj) != len(items):
        raise ValueError
    return obj


def _parse(raw):
    obj = json.loads(raw.decode("utf-8"), object_pairs_hook=_unique)
    if not isinstance(obj, dict):
        raise ValueError
    return obj


def _load():
    path = home() / "workflows.json"
    try:
        if path.is_symlink():
            raise ValueError
        flags = getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0)
        with open(path, "rb", opener=lambda path, mode: os.open(path, mode | flags)) as stream:
            if not stat.S_ISREG(os.fstat(stream.fileno()).st_mode):
                raise ValueError
            raw = stream.read(MAX_BYTES + 1)
        if len(raw) > MAX_BYTES:
            raise ValueError
        runners = {}
        for key, entry in _parse(raw).items():
            if (not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9._-]{0,63}", key) or not isinstance(entry, dict)
                    or set(entry) - {"harness"} != {"name", "command"} or type(entry.get("harness", False)) is not bool):
                raise ValueError
            name, command = entry["name"], entry["command"]
            if not isinstance(name, str) or not name.strip() or not name.isprintable() or len(name) > 100:
                raise ValueError
            if (not isinstance(command, list) or not command or
                    not all(isinstance(arg, str) and "\0" not in arg for arg in command) or
                    not Path(command[0]).is_absolute()):
                raise ValueError
            for arg in command:
                arg.encode("utf-8")
            runners[key] = Runner(key, name, tuple(command), entry.get("harness", False))
        return runners
    except FileNotFoundError:
        return {}
    except (OSError, ValueError, RecursionError):
        raise Problem("Check workflows.json. Each workflow needs an ID, a name and a command list starting with an absolute executable path. The optional harness flag must be a boolean.") from None


def workflows():
    """Listing a workflow never starts a program or exposes its command."""
    return [dict(id=r.id, name=r.name, harness=True) if r.harness else dict(id=r.id, name=r.name) for r in _load().values()]


def configured(id):
    runner = _load().get(id) if isinstance(id, str) else None
    if runner is None:
        raise Problem("Select a workflow from your workflows.json file.", "not_found")
    return runner


def _execute(command, payload, folder, check):
    # The executable is trusted. Limit what it receives by default, including
    # inherited credentials, and never put a task in the process argument list.
    env = {"PATH": os.defpath, "HOME": folder, "TMPDIR": folder, "LANG": "C.UTF-8", "PYTHONUTF8": "1"}
    with tempfile.TemporaryFile() as given, selectors.DefaultSelector() as selector:
        given.write(payload)
        given.seek(0)
        start = time.monotonic()
        with subprocess.Popen(command, stdin=given, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                              cwd=folder, env=env, start_new_session=True, shell=False) as child:
            try:
                selector.register(child.stdout, selectors.EVENT_READ)
                output = bytearray()
                eof = False
                while True:
                    if check is not None:
                        check()
                    remaining = TIMEOUT - (time.monotonic() - start)
                    if remaining <= 0:
                        raise Problem("The workflow timed out. Check it before running another case.", "too_long")
                    wait = min(remaining, 0.2) if check is not None else remaining
                    if eof:
                        # A program can close stdout and continue running.
                        try:
                            if child.wait(timeout=wait) != 0:
                                raise Problem("The workflow exited unsuccessfully. Check it locally.", "agent_failed")
                            return output, (time.monotonic() - start) * 1000
                        except subprocess.TimeoutExpired:
                            continue
                    if selector.select(wait):
                        block = os.read(child.stdout.fileno(), 16384)
                        eof = not block
                        output.extend(block)
                        if len(output) > MAX_BYTES:
                            raise Problem("Workflow output exceeds 128 KiB.", "agent_reply")
            finally:
                # A helper may still hold stdout even if the parent has exited.
                if child.returncode is None:
                    with contextlib.suppress(ProcessLookupError):
                        os.killpg(child.pid, signal.SIGKILL)


def _steps(rows):
    """Keep only fixed operation names or numbered aliases, never arguments or tool names."""
    if not isinstance(rows, list) or not 1 <= len(rows) <= 200:
        raise ValueError
    events = []
    for index, row in enumerate(rows):
        if not isinstance(row, dict) or row.keys() - {"kind", "label", "status", "parent"}:
            raise ValueError
        kind, label = row.get("kind"), row.get("label")
        status, parent = row.get("status"), row.get("parent")
        if not isinstance(kind, str) or kind not in _STEP_LABELS or not isinstance(label, str):
            raise ValueError
        if status not in ("ok", "error", "unknown") or parent is not None and (type(parent) is not int or not 0 <= parent < index):
            raise ValueError
        event = dict(kind=kind, label=label, status=status, parent=parent, startMs=None, durationMs=None)
        if label not in _STEP_LABELS[kind]:
            alias = re.fullmatch(kind.title() + r" ([1-9][0-9]{0,2})", label)
            if not alias or int(alias[1]) > 200:
                raise ValueError
            # Alias numbers have meaning only within one execution.
            event.update(alias=label, label=_STEP_LABELS[kind][0])
        events.append(event)
    return events


def _validated(output, elapsed, *, patch=None, include_coverage=False):
    try:
        result = _parse(output)
        applied = result.pop("appliedPatch", None) if patch is not None else None
        if result.keys() - _FIELDS or any(value is None for value in result.values()):
            raise ValueError
        response = traces.field(result.get("response"), 16000, "a response", multiline=True)
        steps = _steps(result["steps"]) if "steps" in result else None
        if steps:
            tools = [step for step in steps if step["kind"] == "tool"]
            totals = dict(toolCalls=len(tools), toolErrors=sum(step["status"] == "error" for step in tools))
            for key, value in totals.items():
                if result.setdefault(key, value) != value:
                    raise ValueError
        calls, errors = result.get("toolCalls", 0), result.get("toolErrors", 0)
        if type(calls) is not int or type(errors) is not int or not 0 <= errors <= calls < 2**53:
            raise ValueError
        answer = dict(response=response, durationMs=elapsed, toolCalls=calls, toolErrors=errors, **traces._answer_evidence(result))
        if steps:
            answer["steps"] = steps
    except (ValueError, Problem, RecursionError):
        raise Problem("The workflow must return one JSON object with a nonempty response, valid measurements and consistent optional steps.", "agent_reply") from None
    # Each approved patch is a flat, validated object. Python alone equates true, 1 and 1.0.
    if patch is not None and (applied != patch or any(type(applied[k]) is not type(v) for k, v in patch.items())):
        raise Problem("The workflow must return the exact approved patch as appliedPatch for every case. No results were saved.", "agent_reply")
    if patch is not None or include_coverage:
        # A supplied sequence also reports zero counts. Legacy replies may omit totals.
        answer.update(toolCallsReported="toolCalls" in result, toolErrorsReported="toolErrors" in result)
    return answer


@dataclass(frozen=True, slots=True)
class Runner:
    id: str
    name: str
    _command: tuple[str, ...] = field(repr=False)
    harness: bool = False

    @property
    def stamp(self):
        return digest([self.id, self.name, self._command, self.harness])

    def review_patch(self, patch):
        from .optimization import validate_patch

        if not self.harness:
            raise Problem("Choose a workflow with harness support enabled in workflows.json.", "not_ready")
        return validate_patch(patch)

    def run(self, task, instruction, *, check=None, patch=None, include_coverage=False):
        """Execute a fresh process for one case. No reference or previous answer is supplied."""
        if platforms.WINDOWS:
            raise Problem("Open Loopomi in WSL 2 to run a local workflow.", "not_supported")
        if check is not None:
            check()
        if configured(self.id) != self:
            raise Problem("Your workflow changed. Preview it again before running.", "not_ready")
        request = dict(task=traces.field(task, 16000, "a task", multiline=True),
                       instruction=traces.field(instruction, 2000, "an instruction", optional=True, multiline=True))
        if patch is not None:
            patch = self.review_patch(patch)
            request["patch"] = patch
        payload = json.dumps(request, ensure_ascii=False).encode("utf-8") + b"\n"
        try:
            with tempfile.TemporaryDirectory(prefix="bluefold-workflow-") as folder:
                output, elapsed = _execute(self._command, payload, folder, check)
        except (OSError, ValueError):
            raise Problem("Cannot start or complete this workflow. Check its command and permissions.", "agent_failed") from None
        return _validated(output, elapsed, patch=patch, include_coverage=include_coverage)
