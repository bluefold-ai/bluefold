"""Project folders: where the user's data, the runs and their history are. Yoomi remembers the ones it has opened."""

import ntpath
import re
from pathlib import Path, PureWindowsPath

from . import platforms
from .engine import Problem
from .engine.files import home, locked, now, read_json, write_json


def place():
    """New projects go into a folder of their own, where people find them."""
    return Path.home() / "Yoomi"


def known():
    return read_json(home() / "projects.json", {}) or {}


def is_one(folder):
    return (Path(folder) / "history.jsonl").is_file()


def remember(folder):
    folder = Path(folder).expanduser().absolute()
    if folder == Path.home() or folder == folder.parent:
        raise Problem("A project needs a folder of its own")
    folder.mkdir(parents=True, exist_ok=True)
    with locked(home() / ".projects.lock"):
        write_json(home() / "projects.json", {**{k: v for k, v in known().items() if Path(k) != folder}, str(folder): now()})  # the last one at the end
    return dict(name=folder.name, folder=str(folder))


def make(name):
    name = (name or "").strip()
    if len(name) > 61:
        raise Problem("Use 61 characters or fewer for the project name.")
    if not re.fullmatch(r"\w[\w .-]*", name) or name.endswith("."):
        raise Problem("A project name may hold letters, digits, spaces, dots and dashes")
    if platforms.WINDOWS and (ntpath.isreserved(name) if hasattr(ntpath, "isreserved") else PureWindowsPath(name).is_reserved()):
        raise Problem("Windows reserves this name. Choose another project name")
    folder = place() / name
    try:
        folder.mkdir(parents=True)
    except FileExistsError:
        raise Problem(f"{folder} already exists. Choose another name or open the existing folder.", "not_ready") from None
    return remember(folder)


def forget(folder):
    """Only the list forgets it. The folder stays."""
    with locked(home() / ".projects.lock"):
        write_json(home() / "projects.json", {k: v for k, v in known().items() if Path(k) != Path(folder)})
    return dict(folder=str(folder), removed=True)


def listing():
    """The last opened first. A folder that is gone is left out."""
    return [dict(name=Path(f).name, folder=f, openedAt=at) for f, at in reversed(known().items()) if Path(f).is_dir()]


def current(folder=None):
    """The folder that was asked for, or this one if it holds runs, or the last one that was open. None at the very first time."""
    if folder:
        return remember(folder)
    cwd = Path.cwd()
    if cwd not in (Path.home(), cwd.parent) and is_one(cwd):
        return remember(cwd)
    return next(iter(listing()), None)
