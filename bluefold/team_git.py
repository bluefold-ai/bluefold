"""Detached team workspaces. Only reviewed text crosses back to a checkout, never an index or commit."""

import functools
import json
import os
import shutil
import stat
import subprocess
import tempfile
from contextlib import suppress
from pathlib import Path

from . import code_files as source
from .code_edits import _diff
from .engine import Problem
from .engine.files import digest, home, locked, write

_GIT = "Choose a local Git repository root with at least one commit."
_TREE = "This team worktree is missing or no longer belongs to this project."
_STALE = "The checkout changed. Start from the latest commit and review the changes again."
_CONFLICT = "An affected file changed. Review your local changes before applying or undoing this patch."
_FORMAT = "Only additions and edits to supported UTF-8 source files can be reviewed. Resolve other changes in the worktree."
_MODES = {b"100644", b"100755"}
_LIMIT = 32 * 1024 * 1024


def _checked(fn):
    @functools.wraps(fn)
    def wrapped(*args, **kwargs):
        if os.name != "posix":
            raise Problem("Open Yoomi in WSL 2 to use team worktrees.", "not_supported")
        try:
            return fn(*args, **kwargs)
        except UnicodeDecodeError:
            raise Problem(_FORMAT) from None
        except (OSError, ValueError, RuntimeError, subprocess.SubprocessError):
            raise Problem("Cannot access this Git worktree. Check the folder and its permissions.", "not_ready") from None
    return wrapped


def _canonical(path):
    if not isinstance(path, str | Path) or not str(path).isprintable():
        raise Problem(_TREE)
    root = Path(path)
    if not root.is_absolute() or root == root.parent or root != root.resolve() or root == Path.home():
        raise Problem(_TREE)
    return root


class _Repo:
    def __init__(self, path):
        self.root = _canonical(path)
        executable = shutil.which("git")
        if not executable:
            raise Problem("Install Git and restart Yoomi.", "not_found")
        self.git = os.path.abspath(executable)
        dot = self.root / ".git"
        if dot.is_symlink() or not (dot.is_file() or dot.is_dir()):
            raise Problem(_GIT)
        self.options = ["-c", "core.hooksPath=/dev/null", "-c", "core.fsmonitor=false", "-c", "submodule.recurse=false",
                        "-c", "maintenance.auto=false", "-c", "protocol.allow=never", "-c", "core.autocrlf=false"]
        if self.run("rev-parse", "--show-toplevel").rstrip(b"\n") != os.fsencode(self.root):
            raise Problem(_GIT)
        # Local clean and smudge drivers can run arbitrary programs even on status or checkout.
        keys = self.run("config", "-z", "--name-only", "--get-regexp", r"^filter\..*\.(clean|smudge|process|required)$", missing=True)
        for raw in keys.split(b"\0")[:-1]:
            key = raw.decode()
            if not key.isprintable() or "=" in key:
                raise Problem("Remove unsupported Git filters before creating a team.")
            self.options.extend(["-c", key + ("=false" if key.endswith(".required") else "=")])

    def run(self, *args, missing=False, data=None):
        # Do not inherit another repository's Git environment, credentials or external helpers.
        env = dict(PATH=os.defpath, LC_ALL="C", GIT_CONFIG_NOSYSTEM="1", GIT_CONFIG_GLOBAL=os.devnull,
                   GIT_TERMINAL_PROMPT="0", GIT_OPTIONAL_LOCKS="0", GIT_NO_REPLACE_OBJECTS="1", GIT_ALLOW_PROTOCOL="")
        with tempfile.TemporaryFile() as output:
            result = subprocess.run([self.git, "--no-pager", *self.options, *args], cwd=self.root, env=env,
                                    input=data, stdin=None if data is not None else subprocess.DEVNULL, stdout=output, stderr=subprocess.DEVNULL, timeout=60)
            if result.returncode and not (missing and result.returncode == 1):
                raise Problem("Git could not " + ("update the worktree. Check the folder and available disk space."
                                                  if "worktree" in args else "read this checkout. Check the repository and its commits."))
            if output.tell() > _LIMIT:
                raise Problem("The Git inventory is too large. Choose a smaller repository.")
            output.seek(0)
            return output.read()

    def head(self, expected=None):
        commit = self.run("rev-parse", "--verify", "--quiet", "HEAD^{commit}", missing=True).strip().decode()
        if not commit:
            raise Problem(_GIT)
        if expected != commit and expected is not None:
            raise Problem(_STALE, "changed")
        return commit

    def entries(self, head, paths=()):
        data = self.run("--literal-pathspecs", "ls-tree", "-z", "-l", "-r", head, "--", *paths)
        for line in data.split(b"\0")[:-1]:
            meta, name = line.split(b"\t", 1)
            mode, _, oid, size = meta.split()
            if mode in _MODES:
                yield os.fsdecode(name), (oid.decode(), int(size), mode == b"100755")

    def status(self, *paths):
        data = self.run("--literal-pathspecs", "status", "--porcelain=v1", "-z", "--no-renames", "--untracked-files=all",
                        "--ignore-submodules=all", "--", *paths)
        return {os.fsdecode(row[3:]): row[:2] for row in data.split(b"\0")[:-1]}

    def marker(self, owner=None):
        # Bind this checkout to its unique Git administrative directory and exact linked worktree path.
        admin = _canonical(os.fsdecode(self.run("rev-parse", "--absolute-git-dir").rstrip(b"\n")))
        if admin.parent.name != "worktrees" or not (self.root / ".git").is_file():
            raise Problem(_TREE)
        if owner:
            common = owner.run("rev-parse", "--path-format=absolute", "--git-common-dir").rstrip(b"\n")
            if (os.fsencode(admin.parent.parent) != common
                    or self.run("rev-parse", "--path-format=absolute", "--git-common-dir").rstrip(b"\n") != common):
                raise Problem(_TREE)
        backlink = admin / "gitdir"
        if (backlink.is_symlink() or not backlink.is_file() or backlink.stat().st_size > 16384
                or backlink.read_bytes().rstrip(b"\n") != os.fsencode(self.root / ".git")):
            raise Problem(_TREE)
        return admin / "bluefold-team"


def _tree(path, head=None, owner=None):
    repo = _Repo(path)
    marker = repo.marker(owner)
    if marker.is_symlink() or not marker.is_file() or marker.stat().st_size > 16384:
        raise Problem(_TREE)
    identity = json.loads(marker.read_bytes())
    if (not isinstance(identity, list) or len(identity) != 3 or identity[1] != str(repo.root)
            or owner and identity[0] != str(owner.root)):
        raise Problem(_TREE)
    if repo.head(head) != identity[2] or repo.run("symbolic-ref", "-q", "HEAD", missing=True):
        raise Problem(_STALE, "changed")
    repo.pinned = identity[2]
    repo.receipt = marker.with_name("bluefold-applied")
    return repo


def _eligible(name):
    try:
        source._parts(name)
        return True
    except Problem:
        return False


@_checked
def inspect(root):
    repo = _Repo(source._root(root, selecting=True))
    storage = (home() / "teams").resolve()
    if storage.is_relative_to(repo.root) or repo.root.is_relative_to(storage):
        raise Problem("Choose a Git checkout outside the team storage folder.")
    head = repo.head()
    branch = repo.run("symbolic-ref", "--short", "-q", "HEAD", missing=True).decode().strip()
    names, truncated = [], False
    for name, (_, size, _) in repo.entries(head):
        if _eligible(name):
            if size > source._MAX_BYTES:
                truncated = True
            elif len(names) == source._MAX_LISTED:
                truncated = True
                break
            else:
                names.append(name)
    return dict(root=str(repo.root), head=head, branch=branch, files=names, dirty=bool(repo.status()), truncated=truncated)


@_checked
def create(root, head, tree):
    repo = _Repo(root)
    if repo.head() != head:
        raise Problem(_STALE, "changed")
    tree = _canonical(tree)
    if tree.is_relative_to(repo.root) or os.path.lexists(tree):
        raise Problem("Choose an unused worktree folder outside the source checkout.")
    tree.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    # A repository can enable extra filters only for specific worktree paths.
    # Resolve that checkout's config and neutralize the drivers before populating it.
    repo.run("worktree", "add", "--detach", "--no-checkout", str(tree), head)
    try:
        check = _Repo(tree)
        check.head(head)
        check.run("read-tree", "-m", "-u", head)
        with check.marker(repo).open("xb") as f:
            f.write(json.dumps([str(repo.root), str(tree), head], ensure_ascii=False).encode())
    except (OSError, ValueError, RuntimeError, Problem, subprocess.SubprocessError):
        repo.run("worktree", "remove", "--force", str(tree))
        raise


@_checked
def _remove_tree(repo, tree, *, preflight):
    linked = _tree(tree, owner=repo)
    admin = linked.receipt.parent
    if linked.root.is_relative_to(repo.root) or repo.root.is_relative_to(linked.root):
        raise Problem(_TREE)
    if (any(item.name == "locked" or item.name.endswith(".lock") for item in admin.iterdir())
            or os.path.lexists(admin.with_name(admin.name + ".lock"))):
        raise Problem("Git has locked this worktree. Finish any Git operations or unlock it before archiving.", "not_ready")
    if not preflight:
        repo.run("worktree", "remove", "--force", str(linked.root))
    return linked.root


@_checked
def remove_all(root, trees):
    """Validate the whole batch before removing any checkout. Recheck each one just before removal."""
    if isinstance(trees, str | Path):
        raise Problem(_TREE)
    trees = list(trees)
    if not trees:
        return
    repo = _Repo(root)
    checked = []
    for preflight in ([True, False] if len(trees) > 1 else [False]):
        for tree in trees:
            try:
                path = _remove_tree(repo, tree, preflight=preflight)
                if preflight:
                    if any(path.is_relative_to(other) or other.is_relative_to(path) for other in checked):
                        raise Problem("The requested worktree paths overlap.", "changed")
                    checked.append(path)
            except Problem as error:
                detail = str(error)
                if detail == _STALE:
                    detail = "Its HEAD changed. Save any commits and restore the original detached HEAD before archiving."
                raise Problem(f"Cannot remove {tree}. {detail}", error.code) from None


def remove(root, tree):
    remove_all(root, [tree])


@_checked
def list_files(tree):
    repo = _tree(tree)
    files = []
    for raw in repo.run("ls-files", "-z", "--cached", "--others", "--exclude-standard").split(b"\0")[:-1]:
        name = os.fsdecode(raw)
        if _eligible(name):
            *parents, leaf = source._parts(name)
            try:
                with source._parent(repo.root, parents) as folder:
                    info = source._stat(folder, leaf)
                    if source._regular(info) and info.st_size <= source._MAX_BYTES:
                        files.append(name)
                        if len(files) == source._MAX_LISTED:
                            break
            except OSError:
                continue
    return sorted(files)


def _paths(paths):
    if not isinstance(paths, list) or len(paths) > source._MAX_FILES:
        raise Problem(source._LIMIT)
    for path in paths:
        source._parts(path)
    if len(set(paths)) != len(paths):
        raise Problem(source._INVALID)


def _base(repo, head, paths, allow_new=False):
    entries = dict(repo.entries(head, paths))
    if sum(entry[1] for entry in entries.values()) > source._MAX_BYTES:
        raise Problem(source._LIMIT)
    texts = {}
    for path in paths:
        if path not in entries:
            if not allow_new:
                raise Problem(source._INVALID)
            texts[path] = None
            continue
        oid, size, _ = entries[path]
        raw = repo.run("cat-file", "blob", oid)
        text = raw.decode()
        if len(raw) != size or source.unsafe_text(text):
            raise Problem(_FORMAT)
        texts[path] = text
    return texts, entries


@_checked
def index_sources(root, head, names, *, required=False):
    """Read a bounded batch of regular Git blobs without running checkout filters."""
    repo = _Repo(root)
    repo.head(head)
    entries = dict(repo.entries(head))
    selected = {}
    remaining = (384 if required else 2048) * 1024
    for name in names:
        if _eligible(name) and name in entries:
            oid, size, _ = entries[name]
            if size <= min(remaining, source._MAX_BYTES):
                selected[name] = (oid, size)
                remaining -= size
    data = repo.run("cat-file", "--batch", data=b"".join(oid.encode() + b"\n" for oid, _ in selected.values()))
    texts = {}
    start = 0
    for name, (oid, size) in selected.items():
        header = f"{oid} blob {size}\n".encode()
        if not data.startswith(header, start):
            raise Problem(_STALE, "changed")
        start += len(header)
        raw = data[start:start + size]
        start += size + 1
        try:
            text = raw.decode()
        except UnicodeDecodeError:
            continue
        if len(raw) == size and not source.unsafe_text(text):
            texts[name] = text
    if required and len(texts) != len(names):
        raise Problem("Choose up to 384 KiB of readable UTF-8 reference files.")
    return texts


@_checked
def read_head(root, head, paths):
    _paths(paths)
    repo = _Repo(root)
    if repo.head() != head:
        raise Problem(_STALE, "changed")
    return _base(repo, head, paths)[0] if paths else {}


@_checked
def read(tree, paths):
    _paths(paths)
    return source._read(_tree(tree).root, paths)[0] if paths else {}


def _current(root, names):
    present = []
    for name in names:
        *parents, leaf = source._parts(name)
        try:
            with source._parent(root, parents) as folder:
                source._stat(folder, leaf)
            present.append(name)
        except FileNotFoundError:
            continue
    texts, info = source._read(root, present) if present else ({}, {})
    return {name: texts.get(name) for name in names}, info


def _write(root, path, expected, text):
    if expected is not None and text is not None:
        return source._replace(root, path, expected, text)
    *parents, name = source._parts(path)
    if text is None:
        with source._parent(root, parents) as folder:
            source._check(folder, name, expected)
            os.unlink(name, dir_fd=folder)
        return None
    for n, part in enumerate(parents):
        with source._parent(root, parents[:n]) as folder, suppress(FileExistsError):
            os.mkdir(part, 0o755, dir_fd=folder)
    with source._parent(root, parents) as folder:
        fd = os.open(name, os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW | os.O_WRONLY, 0o644, dir_fd=folder)
        with os.fdopen(fd, "wb") as stream:
            try:
                stream.write(text.encode())
                stream.flush()
                os.fsync(fd)
                return os.fstat(fd)
            except OSError:
                source._check(folder, name, os.fstat(fd))
                os.unlink(name, dir_fd=folder)
                raise


def _batch(repo, before, after, metadata):
    written = {}
    try:
        for name, text in after.items():
            if text != before[name]:
                written[name] = _write(repo.root, name, metadata.get(name), text)
        source._verify(repo.root, {k: v for k, v in written.items() if v is not None})
        return written
    except (OSError, Problem, ValueError) as error:
        failed = False
        for name, expected in reversed(written.items()):
            try:
                _write(repo.root, name, expected, before[name])
            except (OSError, Problem, ValueError):
                failed = True
        if failed:
            raise Problem("Some changes could not be rolled back. Check the affected files.", "not_ready") from None
        raise Problem(_CONFLICT, "changed") from error


def _pending(repo):
    # Running tests may create untracked caches. Never include generated directories
    # in a patch, but also never silently drop *tracked* changes there.
    status = {path: state for path, state in repo.status().items()
              if state != b"??" or not source._IGNORE.intersection(path.split("/")[:-1])}
    if any(s not in (b" M", b"??") or not _eligible(name) for name, s in status.items()):
        raise Problem(_FORMAT)
    _paths(list(status))
    return status


@_checked
def edit(tree, changes):
    if not isinstance(changes, dict) or not changes:
        raise Problem(_FORMAT)
    _paths(list(changes))
    if not all(isinstance(t, str) and not source.unsafe_text(t) for t in changes.values()):
        raise Problem(_FORMAT)
    repo = _tree(tree)
    # Bound the complete patch across successive editor saves and worker turns.
    names = sorted(set(_pending(repo)) | changes.keys())
    _paths(names)
    if repo.run("check-ignore", "--", *changes, missing=True):
        raise Problem("Choose a file outside ignored folders.")
    before, metadata = _current(repo.root, names)
    if (sum(len((t or "").encode()) for t in (before | changes).values()) > source._MAX_BYTES
            or sum(size for _, (_, size, _) in repo.entries(repo.pinned, names)) > source._MAX_BYTES):
        raise Problem(source._LIMIT)
    _batch(repo, before, changes, metadata)


def _patch(repo, head, expected=None):
    status = _pending(repo)
    if not status:
        return {}, {}, dict(diff="", files=[], stamp=digest([str(repo.root), head]))
    names = sorted(status)
    old, entries = _base(repo, head, names, allow_new=True)
    new, metadata = source._read(repo.root, names)
    if expected is not None and any(expected.get(path) != text for path, text in new.items()):
        raise Problem("The change includes edits outside this assignment.", "changed")
    lines = []
    for name in names:
        added = status[name] == b"??"
        if (added != (name not in entries) or old[name] == new[name]
                or bool(metadata[name].st_mode & stat.S_IXUSR) != (not added and entries[name][2])):
            raise Problem(_FORMAT)
        lines.extend(["--- " + ("/dev/null" if added else "a/" + name), "+++ b/" + name])
        lines.extend(_diff(name, old[name] or "", new[name])["diff"])
    preview = dict(diff="\n".join(lines), files=names, stamp=digest([str(repo.root), head, old, new]))
    return old, new, preview


@_checked
def diff(tree, head, *, expected=None):
    if not isinstance(head, str):
        raise Problem(_STALE, "changed")
    return _patch(_tree(tree, head), head, expected)[2]


def _receipt(stamp, metadata):
    # Matching bytes alone could belong to a local edit or to another team.
    return digest([stamp, {name: source._identity(info) for name, info in metadata.items()}])


def _transfer(repo, tree, head, stamp, reverse):
    if repo.head() != head:
        raise Problem(_STALE, "changed")
    linked = _tree(tree, head, repo)
    old, new, review = _patch(linked, head)
    if not new or stamp != review["stamp"]:
        raise Problem("The patch changed. Review the current diff before continuing.", "changed")
    before, after = (new, old) if reverse else (old, new)
    state = repo.status(*new)
    current, metadata = _current(repo.root, new)
    if current != before or any(mode not in (b" M", b"??") for mode in state.values()) or (state and not reverse):
        raise Problem(_CONFLICT, "changed")
    if not reverse and repo.run("check-ignore", "--", *new, missing=True):
        raise Problem("A new file is ignored in your checkout. Review the ignore rules before applying.", "changed")
    receipt = linked.receipt
    if reverse and (receipt.is_symlink() or not receipt.is_file() or receipt.stat().st_size != 64
                    or receipt.read_text() != _receipt(stamp, metadata)):
        raise Problem(_CONFLICT, "changed")
    repo.head(head)
    written = _batch(repo, before, after, metadata)
    if not reverse:
        try:
            write(receipt, _receipt(stamp, written))
        except OSError:
            _batch(repo, after, before, written)
            raise


@_checked
def apply(root, tree, head, stamp):
    with locked(home() / "team-locks" / digest(str(_canonical(root)))):
        _transfer(_Repo(root), tree, head, stamp, False)


@_checked
def undo(root, tree, head, stamp):
    with locked(home() / "team-locks" / digest(str(_canonical(root)))):
        _transfer(_Repo(root), tree, head, stamp, True)
