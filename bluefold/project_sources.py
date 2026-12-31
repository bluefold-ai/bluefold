"""Read an approved public repository or remote folder into a temporary analysis tree."""

import hashlib
import http.client
import io
import re
import stat
import tempfile
import time
import zipfile
import zlib
from contextlib import contextmanager
from pathlib import Path

from . import code_files, computers, platforms
from . import project_sources_ssh as reader
from .engine import Problem

_LIMIT = 32 * 1024 * 1024
_RULES = {
    "files": 256, "size": 256 * 1024, "total": 8 * 1024 * 1024,
    "sensitive": code_files._SENSITIVE.pattern,
    "skip": sorted(code_files._IGNORE | {
        "package-lock.json", "yarn.lock", "pnpm-lock.yaml", "tests", "test", "__tests__", "fixtures",
        "checkpoints", "wandb", "artifacts",
    }),
    "suffixes": sorted((code_files._SUFFIXES - {".json", ".txt", ".md", ".mdx", ".html", ".css", ".scss"}) | {".zsh"}),
}
_BAD_ARCHIVE = "Could not read the project snapshot. Check the source and try again."


def normalize_repo(repo: str) -> str:
    """Only a GitHub owner and repository can become components of the download URL."""
    if isinstance(repo, str):
        name = repo.removeprefix("https://github.com/").removesuffix("/").removesuffix(".git")
        if (".." not in name and not name.endswith(".git")
                and re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9-]{0,38}/[A-Za-z0-9_-][A-Za-z0-9_.-]{0,99}", name)):
            return name
    raise Problem("Enter a public repository such as owner/repo or https://github.com/owner/repo.")


def _download(repo, ref="HEAD"):
    """Use a public archive. No git, credentials, redirects or submodule fetches."""
    deadline = time.monotonic() + 45
    conn = http.client.HTTPSConnection("codeload.github.com", timeout=12)
    try:
        conn.request("GET", f"/{repo}/zip/{ref}", headers={"User-Agent": "Yoomi"})
        response = conn.getresponse()
        if response.status != 200:
            raise Problem("Check that the GitHub repository is public and has a default branch.", "not_found")
        size = response.getheader("Content-Length")
        if size and not 0 < int(size) <= _LIMIT:
            raise Problem("The GitHub archive must be at most 32 MiB. Import a local folder instead.")
        result = bytearray()
        while part := response.read1(min(_LIMIT + 1 - len(result), 128 * 1024)):
            if time.monotonic() > deadline:
                raise TimeoutError
            result.extend(part)
            if len(result) > _LIMIT:
                raise Problem("The GitHub archive must be at most 32 MiB. Import a local folder instead.")
        if not result or size and int(size) != len(result):
            raise Problem("GitHub returned an incomplete archive.", "tool_failed")
        return result
    except (http.client.HTTPException, OSError, ValueError):
        raise Problem("Could not download from GitHub. Check your connection and try again.", "no_internet") from None
    finally:
        conn.close()


def _extract(root, archive):
    """Materialize ordinary files only. Never restore archive permissions or links."""
    folder = None
    remaining = _RULES["total"]
    partial = False
    count = 0
    for entry in sorted(archive.infolist(), key=lambda e: (e.filename.count("/"), e.filename)):
        name = entry.orig_filename
        parts = name.removesuffix("/").split("/")
        if (len(name) > 2048 or "\\" in name or "\x00" in name
                or any(part in ("", ".", "..") or ":" in part for part in parts)
                or folder is not None and parts[0] != folder):
            raise Problem(_BAD_ARCHIVE)
        folder = parts.pop(0)
        if entry.is_dir():
            continue
        if not parts:
            raise Problem(_BAD_ARCHIVE)
        if not all(reader.allowed(part, _RULES) for part in parts):
            continue
        kind = reader.selection(parts[-1], _RULES)
        mode = entry.external_attr >> 16
        if not kind or stat.S_IFMT(mode) not in (0, stat.S_IFREG) or mode & (stat.S_ISUID | stat.S_ISGID):
            continue
        if count >= _RULES["files"]:
            return True
        if len(parts) > reader._DEPTH + 1:
            partial = True
            continue
        content = b""
        if kind == "source":
            if (entry.file_size > min(remaining, _RULES["size"]) or entry.flag_bits & 1
                    or entry.compress_type not in (zipfile.ZIP_STORED, zipfile.ZIP_DEFLATED)):
                partial = True
                continue
            with archive.open(entry) as stream:
                content = stream.read(entry.file_size + 1)
            try:
                content.decode("utf-8")
            except UnicodeError:
                partial = True
                continue
            if b"\x00" in content or len(content) != entry.file_size:
                partial = True
                continue
        dest = root.joinpath(*parts)
        dest.parent.mkdir(parents=True, exist_ok=True)
        with dest.open("xb") as output:
            output.write(content)
        count += 1
        remaining -= len(content)
    if not count:
        raise Problem("No supported source or configuration files found. Choose a smaller project folder.", "not_found")
    return partial


def _unpack(root, data, *, github):
    # Bound central directory work before ZipFile allocates one object per entry.
    if len(data) > _LIMIT or data.count(b"PK\x01\x02") > 16384:
        raise Problem("The project archive is too large. Import a smaller local folder.")
    try:
        with zipfile.ZipFile(io.BytesIO(data)) as archive:
            revision = (archive.comment.decode("ascii") if github and re.fullmatch(b"[a-f0-9]{40}", archive.comment)
                        else hashlib.sha256(data).hexdigest())
            return revision, _extract(root, archive)
    except (OSError, ValueError, EOFError, zipfile.BadZipFile, NotImplementedError, zlib.error):
        raise Problem(_BAD_ARCHIVE, "tool_failed") from None


@contextmanager
def github_source(repo: str, *, commit=None):
    """Yield the temporary root, commit (or archive fingerprint), and partial flag."""
    repo = normalize_repo(repo)
    if commit is not None and not re.fullmatch(r"[a-f0-9]{40}", commit):
        raise Problem("Choose a valid GitHub revision.")
    data = _download(repo, commit) if commit else _download(repo)
    with tempfile.TemporaryDirectory(prefix="yoomi-github-") as folder:
        root = Path(folder).resolve()
        revision, partial = _unpack(root, data, github=True)
        yield root, revision, partial


def _remote(host, path):
    # Only the constant interpreter command reaches the remote shell. A hex path
    # travels over stdin to the isolated helper, never interpolated as shell text.
    script = Path(reader.__file__).read_bytes() + f'\nsend("{path.encode().hex()}", {_RULES!r})\n'.encode()
    limit = _RULES["total"] + 2 * 1024 * 1024
    try:
        with tempfile.TemporaryFile() as output:
            computers.ssh(host, "python3 -I -S -", given=script, seconds=50, out=output)
            output.seek(0)
            reply = output.read(limit + 10)
    except Problem as error:
        raise Problem("Check SSH access, Python 3 and the project folder. Choose a path without links.", error.code) from None
    if (not 9 < len(reply) <= limit + 9 or reply[0] not in (0, 1)
            or int.from_bytes(reply[1:9], "big") != len(reply) - 9):
        raise Problem("The SSH transfer was incomplete or contained extra output.", "tool_failed")
    return reply[9:], bool(reply[0])


@contextmanager
def ssh_source(computer: str, path: str, *, host=None):
    """Yield a temporary snapshot from a saved SSH computer after caller approval."""
    platforms.require_training()
    if not isinstance(computer, str) or not re.fullmatch(r"[A-Za-z0-9][\w.-]{0,40}", computer):
        raise Problem("Select a saved SSH computer.")
    address = computers.known(computer).get("host")
    if not isinstance(address, str) or not computers.HOST.fullmatch(address) or host is not None and host != address:
        raise Problem("The SSH address changed. Select the computer again.", "needs_permission")
    if isinstance(path, str):
        path = path.removesuffix("/")
    if (not isinstance(path, str) or len(path) > 2048 or not path.startswith(("/", "~/"))
            or not path.isprintable() or "\\" in path or any(not p or p.startswith(".") for p in path.split("/", 1)[1].split("/"))
            or not code_files._allowed(path.rsplit("/", 1)[-1])):
        raise Problem("Use an absolute remote project path or ~/folder without links or hidden folders.")
    data, skipped = _remote(address, path)
    with tempfile.TemporaryDirectory(prefix="yoomi-ssh-") as folder:
        root = Path(folder).resolve()
        revision, partial = _unpack(root, data, github=False)
        yield root, revision, partial or skipped
