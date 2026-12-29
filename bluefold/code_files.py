"""List source names locally, read only selected text, and replace reviewed files."""

import os
import re
import secrets
import stat
from collections import deque
from contextlib import suppress
from pathlib import Path

from .agent_discovery import _IGNORE, _LANGUAGE, _selection
from .engine import Problem
from .session_discovery import _directory, _linked, _snapshot

_MAX_BYTES = 128 * 1024
_MAX_FILES = 8
_MAX_ENTRIES = 4096
_MAX_LISTED = 512
_DEPTH = 8
_SUFFIXES = {
    *_LANGUAGE, ".cts", ".pyi", ".rs", ".go", ".java", ".kt", ".scala", ".swift", ".rb", ".php",
    ".c", ".h", ".cpp", ".hpp", ".cc", ".cu", ".cuh", ".cs", ".sh", ".bash", ".sql", ".html", ".css", ".scss",
    ".vue", ".svelte", ".md", ".mdx", ".yaml", ".yml", ".toml", ".json", ".txt",
}
_SENSITIVE = re.compile(
    r"(?:^|[^a-z0-9])(?:env|private|secrets?|credentials?|creds|passwords?|passwd|(?:api[-_]?|private[-_]?)?keys?|"
    r"(?:access[-_]?|refresh[-_]?)?tokens?|auth|oauth2?|service[-_]?account(?:[-_]?key)?|id_rsa|id_ed25519)(?:$|[^a-z0-9])"
)
_UNSAFE_TEXT = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f-\x9f\u202a-\u202e\u2066-\u2069\ud800-\udfff]")
_CHANGED = "A selected file changed. Review the files again before applying edits."
_LIMIT = "Choose up to 8 source files totaling at most 128 KiB."
_INVALID = "Choose existing text files inside the selected source folder."


def unsafe_text(text):
    """Reject binary controls, malformed Unicode and hidden direction changes in reviews."""
    return bool(_UNSAFE_TEXT.search(text))


def _allowed(name):
    lower = name.casefold()
    return (bool(name) and name.isprintable() and not name.startswith(".") and not name.endswith((" ", "."))
            and not any(c in name for c in "\\:/") and lower not in _IGNORE and not _SENSITIVE.search(lower))


def _root(path, *, selecting=False):
    root, single = _selection(path)
    try:
        home = root.samefile(Path.home())
    except (OSError, RuntimeError):
        raise Problem("Cannot verify the selected source folder.") from None
    if (single or root == root.parent or home or any(p.startswith(".") for p in root.parts)
            or not _allowed(root.name) or not selecting and str(path) != str(root)):
        raise Problem("Choose a local project folder of its own.")
    return root


def _parent(root, parts):
    # Start at the filesystem root so an ancestor replaced after selection cannot redirect a write.
    return _directory(root.anchor, (*root.parts[1:], *parts))


def _regular(info):
    return (stat.S_ISREG(info.st_mode) and not _linked(info) and info.st_nlink == 1
            and not info.st_mode & (stat.S_ISUID | stat.S_ISGID))


def catalog(path):
    """Bounded breadth-first metadata scan. File contents are never opened here."""
    root = _root(path, selecting=True)
    pending = deque([()])
    files = []
    truncated = False
    seen = 0
    while pending:
        parts = pending.popleft()
        children = []
        try:
            with _parent(root, parts) as folder, os.scandir(folder) as entries:
                for entry in entries:
                    seen += 1
                    if seen > _MAX_ENTRIES:
                        return dict(root=str(root), files=sorted(files), truncated=True)
                    if not _allowed(entry.name):
                        continue
                    try:
                        info = Path(entry.path).lstat() if os.name == "nt" else entry.stat(follow_symlinks=False)
                    except OSError:
                        truncated = True
                        continue
                    if _linked(info):
                        continue
                    if stat.S_ISDIR(info.st_mode):
                        if len(parts) < _DEPTH:
                            children.append((*parts, entry.name))
                        else:
                            truncated = True
                    elif _regular(info) and Path(entry.name).suffix.lower() in _SUFFIXES:
                        if info.st_size > _MAX_BYTES:
                            truncated = True
                        elif len(files) == _MAX_LISTED:
                            return dict(root=str(root), files=sorted(files), truncated=True)
                        else:
                            files.append("/".join((*parts, entry.name)))
        except OSError:
            if not parts:
                raise Problem("Cannot read the selected source folder.") from None
            truncated = True
        pending.extend(sorted(children, key=lambda item: (item[-1] != "src", item)))
    return dict(root=str(root), files=sorted(files), truncated=truncated)


def _parts(name):
    if not isinstance(name, str):
        raise Problem(_INVALID)
    parts = name.split("/")
    if len(parts) > _DEPTH + 1 or not all(map(_allowed, parts)) or Path(parts[-1]).suffix.lower() not in _SUFFIXES:
        raise Problem(_INVALID)
    return parts


def _stat(folder, name):
    if isinstance(folder, int):
        return os.stat(name, dir_fd=folder, follow_symlinks=False)
    return (folder / name).lstat()


def _read(root, files):
    if not isinstance(files, list) or not 1 <= len(files) <= _MAX_FILES:
        raise Problem(_LIMIT)
    paths = [_parts(name) for name in files]
    texts, metadata, seen = {}, {}, set()
    total = 0
    for name, parts in zip(files, paths, strict=True):
        with _parent(root, parts[:-1]) as folder:
            info = _stat(folder, parts[-1])
        key = info.st_dev, info.st_ino
        if not _regular(info) or key in seen:
            raise Problem(_INVALID)
        seen.add(key)
        total += info.st_size
        if total > _MAX_BYTES:
            raise Problem(_LIMIT)
        text = ""
        if info.st_size:
            # The session reader pins directories and verifies the file before and after reading.
            with _snapshot(root.anchor, (*root.parts[1:], *parts), info) as source:
                data = source.read(info.st_size)
            if len(data) != info.st_size:
                raise OSError
            text = data.decode("utf-8")
            if unsafe_text(text):
                raise Problem(_INVALID)
        texts[name] = text
        metadata[name] = info
    # Earlier files may have changed while the remaining selections were read.
    _verify(root, metadata)
    return texts, metadata


def snapshot(root: str, files: list[str]) -> dict[str, str]:
    """Read selected UTF-8 files verbatim, including BOM and newline style."""
    try:
        return _read(_root(root), files)[0]
    except (OSError, ValueError):
        raise Problem(_INVALID) from None


def _identity(info):
    return info.st_dev, info.st_ino, info.st_nlink, info.st_mode, info.st_size, info.st_mtime_ns, info.st_ctime_ns


def _check(folder, name, expected):
    if _identity(_stat(folder, name)) != _identity(expected):
        raise Problem(_CHANGED, "not_ready")


def _verify(root, metadata):
    for name, info in metadata.items():
        *parts, base = _parts(name)
        with _parent(root, parts) as folder:
            _check(folder, base, info)


def _replace(root, relative, expected, text):
    *parts, name = _parts(relative)
    with _parent(root, parts) as folder:
        _check(folder, name, expected)
        temporary = ".bluefold-" + secrets.token_hex(16)
        fd = os.open(temporary, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600, dir_fd=folder)
        try:
            with os.fdopen(fd, "wb") as stream:
                stream.write(text.encode("utf-8"))
                stream.flush()
                os.fchmod(fd, stat.S_IMODE(expected.st_mode))
                os.fsync(fd)
                prepared = os.fstat(fd)
            with _parent(root, parts) as current:
                if not os.path.samestat(os.fstat(folder), os.fstat(current)):
                    raise Problem(_CHANGED, "not_ready")
            _check(folder, temporary, prepared)
            _check(folder, name, expected)
            os.replace(temporary, name, src_dir_fd=folder, dst_dir_fd=folder)
        except BaseException:
            with suppress(FileNotFoundError):
                os.unlink(temporary, dir_fd=folder)
            raise
        result = _stat(folder, name)
        # Renaming may update ctime alone.
        if _identity(prepared)[:-1] != _identity(result)[:-1]:
            raise Problem(_CHANGED, "not_ready")
        return result


def apply(root: str, before: dict[str, str], after: dict[str, str]) -> None:
    """Require all reviewed context to match, even files omitted from the edits."""
    if os.name != "posix":
        raise Problem("Open Loopomi in WSL 2 to apply code edits.", "not_supported")
    if (not isinstance(before, dict) or not isinstance(after, dict) or not after.keys() <= before.keys()
            or not 1 <= len(before) <= _MAX_FILES):
        raise Problem(_INVALID)
    changed = {}
    try:
        root = _root(root)
        current, metadata = _read(root, list(before))
        if current != before:
            raise Problem(_CHANGED, "not_ready")
        total = 0
        for name, original in before.items():
            text = after.get(name, original)
            if not isinstance(text, str) or unsafe_text(text):
                raise Problem(_INVALID)
            total += len(text.encode("utf-8"))
            if total > _MAX_BYTES:
                raise Problem(_LIMIT)
        for name, text in after.items():
            if text != before[name]:
                changed[name] = _replace(root, name, metadata[name], text)
        _verify(root, metadata | changed)
    except (Problem, OSError, ValueError) as error:
        # Never overwrite an independent edit made while rolling back a partial batch.
        incomplete = False
        for name, written in reversed(changed.items()):
            try:
                _replace(root, name, written, before[name])
            except (Problem, OSError, ValueError):
                incomplete = True
        if incomplete:
            raise Problem("Some edits could not be rolled back. Inspect the source files before continuing.", "not_ready") from None
        if isinstance(error, Problem):
            raise
        raise Problem("Cannot apply the edits. Review the source files and their permissions.", "not_ready") from None
