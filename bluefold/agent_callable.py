"""Run one approved, trusted Python entry on one task. This is not a sandbox."""

import ast
import json
import os
import tempfile
from pathlib import Path

from . import agent_capture, code_files, platforms, traces, workflow_runner
from .engine import Problem
from .engine.files import digest

_PRIORITY = ("run_agent", "agent", "answer", "respond", "ask", "chat", "invoke", "run", "predict", "main")
_MEASUREMENTS = {"inputTokens", "outputTokens", "costUsd", "toolCalls", "toolErrors"}


def _text_hint(hint):
    # Walk unions iteratively. Never resolve annotations against user modules.
    pending = [hint]
    while pending:
        node = pending.pop()
        if node is None or getattr(node, "id", None) in ("str", "Any", "object"):
            return True
        if isinstance(node, ast.Attribute) and node.attr in ("str", "Any", "object"):
            return True
        if isinstance(node, ast.Constant) and node.value in ("str", "Any", "object"):
            return True
        if isinstance(node, ast.BinOp) and isinstance(node.op, ast.BitOr):
            pending.extend((node.left, node.right))
        if isinstance(node, ast.Subscript):
            wrapper = getattr(node.value, "id", None) or getattr(node.value, "attr", None)
            args = node.slice.elts if isinstance(node.slice, ast.Tuple) else [node.slice]
            if wrapper == "Union":
                pending.extend(args)
            elif wrapper in ("Optional", "Annotated"):
                pending.extend(args[:1])
    return False


def functions(source: str) -> list[str]:
    """Find top-level functions callable with one text argument, without importing anything."""
    try:
        tree = ast.parse(source.removeprefix("\ufeff"))
    except (SyntaxError, ValueError, RecursionError, OverflowError):
        return []
    names = {}
    for node in tree.body:
        if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) or node.name.startswith("_"):
            continue
        names.pop(node.name, None)  # A later definition overrides an earlier one.
        args = node.args
        positional = [*args.posonlyargs, *args.args]
        if not positional or len(positional) - len(args.defaults) > 1 or None in args.kw_defaults:
            continue
        if not _text_hint(positional[0].annotation):
            continue
        if any(isinstance(part, (ast.Yield, ast.YieldFrom)) for part in ast.walk(node)):
            continue
        names[node.name] = _PRIORITY.index(node.name) if node.name in _PRIORITY else len(_PRIORITY)
    return sorted(names, key=names.get)


def interpreter(root: str) -> str:
    """Preserve a project venv's symlink so Python loads the right packages."""
    return os.path.abspath(agent_capture._interpreter(Path(root)))


def interpreter_stamp(root: str) -> str:
    python = interpreter(root)
    try:
        executable = Path(python).resolve(strict=True)
        info = executable.stat()
        return digest([python, str(executable), info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns])
    except (OSError, RuntimeError, ValueError):
        raise Problem("Cannot verify the project interpreter. Check your Python environment.") from None


# Keep the task off the command line. Redirect even native stdout to the
# discarded stderr before loading the project, reserving one pipe for its reply.
_ADAPTER = """
import asyncio, inspect, json, os, runpy, sys

pipe = os.dup(1)
os.dup2(2, 1)
root, entry, fn, task = json.load(sys.stdin.buffer)
path = os.path.join(root, entry)
# -B disables writes but existing bytecode could mask a same-size source edit.
sys.pycache_prefix = os.getcwd()
sys.path[:0] = [os.path.dirname(path), root]
name = entry.split("/")[:-1] + ["__bluefold_agent__"]
module = runpy.run_path(path, run_name=".".join(name))
reply = module[fn](task)
if inspect.isawaitable(reply):
    async def wait():
        return await reply
    reply = asyncio.run(wait())
if isinstance(reply, str):
    reply = {"response": reply}
with os.fdopen(pipe, 'wb') as stream:
    stream.write(json.dumps(reply, ensure_ascii=False).encode("utf-8"))
"""


def run(root: str, entry: str, function: str, task: str, *, check=None) -> dict:
    """Invoke a selected function on disk. Only Loopomi judges the returned answer."""
    platforms.require_training()
    if check is not None:
        check()
    source = code_files.snapshot(root, [entry])[entry]
    if not entry.endswith(".py") or function not in functions(source):
        raise Problem("Choose a public Python function that accepts one text input.")
    task = traces.field(task, 16000, "a task", multiline=True)
    payload = json.dumps([str(root), entry, function, task], ensure_ascii=False).encode()
    command = [interpreter(root), "-I", "-B", "-c", _ADAPTER]
    try:
        with tempfile.TemporaryDirectory(prefix="bluefold-agent-") as folder:
            output, elapsed = workflow_runner._execute(command, payload, folder, check)
    except (OSError, ValueError):
        raise Problem("Cannot run this agent. Check the Python interpreter and permissions.", "agent_failed") from None
    try:
        result = workflow_runner._parse(output)
        if result.keys() - _MEASUREMENTS - {"response"}:
            raise ValueError
        validated = workflow_runner._validated(output, elapsed)
    except (Problem, ValueError, RecursionError):
        raise Problem("Return nonempty text or an object with response and optional token, cost or tool counts.", "agent_reply") from None
    return {name: validated[name] for name in (*result, "durationMs")}
