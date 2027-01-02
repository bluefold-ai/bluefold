"""Inspect a local source folder without importing or executing project code."""

import json
import os
import re
import shlex
from pathlib import Path

from . import code_files
from .agent_preview import CREDENTIAL
from .engine import Problem
from .engine.files import digest, home

_SCRIPTS = ("dev-all", "dev:all", "start:all", "dev", "start:dev", "start", "serve", "preview", "client")
_MANAGERS = {"pnpm-lock.yaml": "pnpm", "yarn.lock": "yarn", "bun.lock": "bun", "bun.lockb": "bun", "package-lock.json": "npm"}
_FOLDERS = ("", "frontend", "backend", "web", "server", "client")
_PYTHON = ("manage.py", "app.py", "main.py", "server.py", "run.py")
_MARKERS = ("start.sh", "run.sh", *_PYTHON, "Cargo.toml", "go.mod")
_SCHEDULER = re.compile(r"\b(?:taskScheduler\.start|cron\.schedule|startScheduler|startCronJobs)\s*\(", re.I)


def _manager(folder, manifest):
    manager = str(manifest.get("packageManager", "")).partition("@")[0]
    if manager in _MANAGERS.values():
        return manager
    return next((m for lock, m in _MANAGERS.items() if (folder / lock).is_file()), "npm")


def _scripts(root, sub, read):
    content = read(sub / "package.json")
    if not content:
        return
    try:
        package = json.loads(content.lstrip("\ufeff"))
    except (ValueError, RecursionError):
        return
    if not isinstance(package, dict) or not isinstance(package.get("scripts"), dict):
        return
    manager = _manager(root / sub, package)
    scripts = package["scripts"]
    missing = bool(package.get("dependencies") or package.get("devDependencies")) and not (root / sub / "node_modules").is_dir()
    for key in _SCRIPTS:
        if not isinstance(scripts.get(key), str) or not scripts[key].strip():
            continue
        steps = [scripts.get(stage) for stage in ("pre" + key, key, "post" + key)]
        detail = "\n".join(step for step in steps if isinstance(step, str) and step)
        if CREDENTIAL.search(detail) or code_files.unsafe_text(detail) or len(detail) > 2000:
            continue
        yield dict(command=f"{manager} run {key}", directory=str(sub), script=detail, missing=missing)
    if missing:
        command = "npm ci" if manager == "npm" and (root / sub / "package-lock.json").is_file() else f"{manager} install"
        yield dict(command=command, directory=str(sub), script="", setup=True, missing=False)


def _entries(root, read):
    for name in _FOLDERS:
        yield from _scripts(root, Path(name), read)
    python = ".venv/bin/python" if os.access(root / ".venv/bin/python", os.X_OK) else "python3"
    for name in _MARKERS:
        if read(Path(name)) is None:
            continue
        if name in _PYTHON:
            command = f"{python} {name}" + (" runserver" if name == "manage.py" else "")
        elif name.endswith(".sh"):
            command = "bash " + name
        else:
            command = "cargo run" if name == "Cargo.toml" else "go run ."
        yield dict(command=command, directory=".", script=name, missing=False)


def inspect(root):
    folder = code_files._root(root, selecting=True)
    if folder.is_relative_to(home().resolve()) or home().resolve().is_relative_to(folder):
        raise Problem("Select the original source folder, separate from Yoomi data.")
    info = folder.stat()
    sources = {}

    def read(path):
        name = str(path)
        if not (folder / path).is_file():
            return None
        try:
            text = code_files.snapshot(str(folder), [name])[name]
        except Problem:
            return None
        sources[name] = text
        return text

    options = sorted(_entries(folder, read), key=lambda item: item.get("setup", False))
    for name in ("server.js", "backend/server.js", "server/index.js"):
        read(Path(name))
    scheduler = any(_SCHEDULER.search(text) for text in sources.values())
    return dict(root=str(folder), options=options, scheduler=scheduler,
                fingerprint=digest([str(folder), info.st_dev, info.st_ino, sources, options]))


def resolve(plan, command, directory):
    if any(entry["command"] == command and entry["directory"] == directory for entry in plan["options"]):
        return shlex.split(command), str(Path(plan["root"]) / directory)
    # Manually entered commands always run from the displayed root. No shell
    # interpretation and no agent-proposed arguments in the custom field.
    if (directory != "." or not isinstance(command, str) or len(command) > 1000 or not command.isprintable()
            or CREDENTIAL.search(command)):
        raise Problem("Enter one command without credentials or control characters.")
    try:
        argv = shlex.split(command)
    except ValueError:
        raise Problem("Check the quotes in the command.") from None
    if not argv or not argv[0]:
        raise Problem("Enter a command to run.")
    return argv, plan["root"]
