"""Small file helpers shared by every module."""

import contextlib
import csv
import datetime
import hashlib
import json
import os
import subprocess
import sys
import time
import uuid
from pathlib import Path

from ..platforms import WINDOWS, lock_file

csv.field_size_limit(4 * 2**20)  # match training_sources._RECORD; avoid sys.maxsize on Windows


def home():
    """Where installed tools, models and tasks are kept."""
    # The desktop and detached workers pin BLUEFOLD_HOME for profile isolation.
    override = (os.environ.get("BLUEFOLD_HOME") or os.environ.get("YOOMI_HOME")
                or os.environ.get("POMI_HOME") or os.environ.get("LOOPOMI_HOME"))
    return Path(override or Path.home() / ".bluefold").absolute()


def awake():
    """Seconds this computer has been awake since it started. Time asleep does not count, and every process sees the same clock."""
    # macOS: CLOCK_MONOTONIC goes on during sleep, CLOCK_UPTIME_RAW does not (man clock_gettime). Linux: the other way round.
    if WINDOWS:
        return time.monotonic()
    return time.clock_gettime(time.CLOCK_UPTIME_RAW if sys.platform == "darwin" else time.CLOCK_MONOTONIC)


@contextlib.contextmanager
def locked(path, wait=None):
    """Hold a lock that disappears with its process. With `wait` seconds, yields None if someone else keeps it."""
    path.parent.mkdir(parents=True, exist_ok=True)
    end = None if wait is None else time.monotonic() + wait
    with path.open("a") as f:
        while True:
            try:
                lock_file(f, blocking=end is None)
                break
            except BlockingIOError:
                if time.monotonic() >= end:
                    yield None
                    return
                time.sleep(0.05)
        yield f


def is_locked(path):
    with contextlib.suppress(FileNotFoundError), path.open() as f:
        try:
            lock_file(f, blocking=False, shared=True)
        except BlockingIOError:
            return True
    return False


def processes(group):
    """[(pid, started, command)] of a process group. The start time tells a reused number apart."""
    if WINDOWS:  # Native Windows never starts a POSIX training group.
        return []
    text = subprocess.run(["ps", "-axo", "pid=,pgid=,lstart=,command="], capture_output=True, text=True, env={"PATH": os.environ.get("PATH", "") + ":/bin:/usr/bin", "LC_ALL": "C"}).stdout
    result = []
    for line in text.splitlines():
        part = line.split(None, 7)
        if len(part) == 8 and int(part[1]) == group and "<defunct>" not in part[7]:
            result.append((int(part[0]), " ".join(part[2:7]), part[7]))
    return result


def disk_size(folder):
    """Bytes a folder takes on the disk. A file with two names counts once."""
    seen, total = set(), 0
    for base, _, names in os.walk(folder):
        for name in names:
            with contextlib.suppress(OSError):
                s = os.lstat(os.path.join(base, name))
                if (s.st_dev, s.st_ino) not in seen:
                    seen.add((s.st_dev, s.st_ino))
                    total += s.st_blocks * 512 if hasattr(s, "st_blocks") else s.st_size
    return total


def human(size):
    return f"{size / 1e9:.1f} GB" if size >= 1e9 else f"{max(1, round(size / 1e6))} MB"


def now():
    return datetime.datetime.now(datetime.UTC).isoformat(timespec="seconds")


def digest(value):
    """The same hash save_answers.py uses for an input, so its files can be compared."""
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while part := f.read(1 << 20):
            h.update(part)
    return h.hexdigest()


def write(path, text):
    """Replace a file in one step, so a reader never sees half of it."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    part = path.with_name(f".{path.name}.{uuid.uuid4().hex[:8]}")
    try:
        part.write_text(text, encoding="utf-8", newline="\n")
        os.replace(part, path)
    except BaseException:
        part.unlink(missing_ok=True)
        raise


def write_json(path, value):
    write(path, json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n")


def lines(rows):
    return "".join(json.dumps(r, ensure_ascii=False, allow_nan=False) + "\n" for r in rows)


def read_json(path, default=None):
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except FileNotFoundError:
        return default


def read_lines(path):
    """JSON Lines. A last line that was cut off while being written is skipped."""
    text = Path(path).read_text(encoding="utf-8-sig")
    rows = text.split("\n")
    result = []
    for n, line in enumerate(rows, 1):
        if not line.strip():
            continue
        try:
            result.append(json.loads(line))
        except json.JSONDecodeError as e:
            if n == len(rows):
                break
            raise ValueError(f"{e.msg}: line {n} column {e.colno}") from None
    return result
