"""Read a bounded project snapshot with the saved computer's isolated Python 3.

This file is sent as source on stdin. Keep it standalone and standard-library only.
The local archive reader also uses these path and file selection rules.
"""

import io
import os
import re
import stat
import sys
import zipfile
from collections import deque

CONFIGS = {
    "config", "training_args", "training_config", "trainer_config", "adapter_config",
    "args", "recipe", "train_config", "train_args", "generation_config", "model_config", "serve",
    "server", "inference", "vllm", "sglang", "deepspeed", "ds_config",
}
LOG = re.compile(r"(?:trainer_log\.jsonl|logging\.jsonl|trainer_state\.json|train(?:er|ing)?[-\w]*\.log|metrics\.(?:csv|jsonl)|events\.out\.tfevents\..+)", re.I)
DATA = re.compile(r"(?:train|eval|valid|validation|test|dataset|data|preference|rollout)s?(?:[-_]\w+)?\.(?:csv|jsonl|parquet)", re.I)
_DEPTH = 8
_ENTRIES = 4096


def allowed(name, rules):
    return (
        name and len(name) <= 255 and name.isprintable() and not name.startswith(".")
        and not name.endswith((" ", ".")) and not any(c in name for c in "\\:/")
        and name.casefold() not in rules["skip"]
        and not re.search(rules["sensitive"], name.casefold())
        and not re.fullmatch(r"con|prn|aux|nul|com[0-9¹²³]|lpt[0-9¹²³]", name.split(".")[0].strip(), re.I)
    )


def selection(name, rules):
    """Never transmit or materialize the contents of logs or datasets."""
    name = name.casefold()
    if LOG.fullmatch(name) or DATA.fullmatch(name):
        return "metadata"
    if name.startswith("test_") or name.endswith(("_test.py", ".min.js", ".min.css")):
        return None
    if (name.endswith(tuple(rules["suffixes"])) or name in {"requirements.txt", "package.json", "dockerfile", "makefile"}
            or name.startswith("dockerfile.") or name.endswith(".json") and name[:-5] in CONFIGS):
        return "source"
    return None


def _folder(parts):
    flags = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW
    fd = os.open("/", flags)
    try:
        for part in parts:
            child = os.open(part, flags, dir_fd=fd)
            os.close(fd)
            fd = child
        return fd
    except BaseException:
        os.close(fd)
        raise


def _identity(info):
    return info.st_dev, info.st_ino, info.st_mode, info.st_nlink, info.st_size, info.st_mtime_ns, info.st_ctime_ns


def _read(folder, name, info):
    handle = os.open(name, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=folder)
    with os.fdopen(handle, "rb") as stream:
        if _identity(os.fstat(handle)) != _identity(info):
            raise OSError
        content = stream.read(info.st_size + 1)
        if len(content) != info.st_size or _identity(os.fstat(handle)) != _identity(info):
            raise OSError
        return content


def _collect(archive, root, rules):
    remaining = rules["total"]
    count = scanned = 0
    partial = False
    pending = deque([()])
    while pending:
        parts = pending.popleft()
        try:
            folder = _folder(root + parts)
        except OSError:
            if not parts:
                raise
            partial = True
            continue
        try:
            names = []
            with os.scandir(folder) as entries:
                for entry in entries:
                    scanned += 1
                    if scanned > _ENTRIES:
                        partial = True
                        break
                    if allowed(entry.name, rules):
                        names.append(entry.name)
            for name in sorted(names, key=lambda n: (n != "src", n)):
                child = parts + (name,)
                try:
                    info = os.stat(name, dir_fd=folder, follow_symlinks=False)
                    if stat.S_ISDIR(info.st_mode):
                        if len(parts) < _DEPTH:
                            pending.append(child)
                        else:
                            partial = True
                        continue
                    kind = selection(name, rules)
                    if (not kind or not stat.S_ISREG(info.st_mode) or info.st_nlink != 1
                            or info.st_mode & (stat.S_ISUID | stat.S_ISGID)):
                        continue
                    if count >= rules["files"]:
                        return True
                    content = b""
                    if kind == "source":
                        if info.st_size > min(rules["size"], remaining):
                            partial = True
                            continue
                        content = _read(folder, name, info)
                        if b"\x00" in content:
                            partial = True
                            continue
                        content.decode("utf-8")
                    archive.writestr(zipfile.ZipInfo("source/" + "/".join(child)), content)
                    remaining -= len(content)
                    count += 1
                except (OSError, UnicodeError):
                    partial = True
            if scanned > _ENTRIES:
                return True
        finally:
            os.close(folder)
    return partial


def send(encoded, rules):
    import signal

    signal.alarm(40)
    path = os.path.expanduser(bytes.fromhex(encoded).decode("utf-8"))
    parts = tuple(path[1:].split("/"))
    if (not path.startswith("/") or path == os.path.expanduser("~")
            or any(p in ("", ".", "..") for p in parts)):
        sys.exit(1)
    output = io.BytesIO()
    with zipfile.ZipFile(output, "w") as archive:
        partial = _collect(archive, parts, rules)
    data = output.getvalue()
    sys.stdout.buffer.write(bytes([partial]) + len(data).to_bytes(8, "big"))
    sys.stdout.buffer.write(data)
