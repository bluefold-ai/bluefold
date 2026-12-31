"""Read-only imports use offline HTTP and SSH stand-ins and ephemeral workspaces."""

import io
import os
import stat
import subprocess
import sys
import zipfile

import pytest

from bluefold import project_sources as sources
from bluefold.engine import Problem

_SHA = "8" * 40


@pytest.fixture(autouse=True)
def isolate(monkeypatch):
    monkeypatch.setattr(sources.computers, "every", lambda: {"lab": {"host": "me@trusted"}})
    monkeypatch.setattr(sources.computers, "ssh", lambda *a, **kw: pytest.fail("unexpected SSH"))
    monkeypatch.setattr(sources.http.client, "HTTPSConnection", lambda *a, **kw: pytest.fail("unexpected HTTPS"))


class Response(io.BytesIO):
    def __init__(self, body, status=200, size=None):
        super().__init__(body)
        self.status, self.size = status, size

    def getheader(self, key):
        return self.size if key == "Content-Length" else None


@pytest.fixture
def github(monkeypatch):
    queue = []

    class Connection:
        def __init__(self, host, timeout):
            assert host == "codeload.github.com" and 0 < timeout <= 15

        def request(self, method, path, headers):
            assert (method, path) == ("GET", "/owner/project/zip/HEAD")
            assert set(headers) == {"User-Agent"}

        def getresponse(self):
            return queue.pop(0)

        def close(self):
            pass

    monkeypatch.setenv("GITHUB_TOKEN", "must-not-be-used")
    monkeypatch.setattr(sources.http.client, "HTTPSConnection", Connection)
    return queue


def archive(files, commit=_SHA):
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as repo:
        repo.comment = commit.encode()
        repo.writestr("repo-HEAD/", b"")
        for name, content in files.items():
            repo.writestr(name, content)
    return buffer.getvalue()


def paths(folder):
    return {entry.relative_to(folder).as_posix(): entry.read_bytes() for entry in folder.rglob("*") if entry.is_file()}


@pytest.mark.parametrize("repo", [
    "owner/project", "owner/project.git", "https://github.com/owner/project/",
    "https://github.com/owner/project.git",
])
def test_public_github_snapshot(repo, github):
    symlink = zipfile.ZipInfo("repo-HEAD/pointer.py")
    symlink.external_attr = stat.S_IFLNK << 16
    elevated = zipfile.ZipInfo("repo-HEAD/script.py")
    elevated.external_attr = (stat.S_IFREG | stat.S_ISUID) << 16
    body = archive({
        "repo-HEAD/main.py": b"raise SystemExit('never run')", "repo-HEAD/src/module.ts": b"export default 1",
        "repo-HEAD/.env": b"not for export", "repo-HEAD/.git/info.py": b"private",
        "repo-HEAD/credentials.yml": b"private", "repo-HEAD/token.json": b"private",
        "repo-HEAD/secrets/loader.py": b"private", "repo-HEAD/node_modules/lib.js": b"private",
        "repo-HEAD/adapter_config.json": b"{}", "repo-HEAD/Dockerfile.prod": b"FROM local",
        "repo-HEAD/metrics.csv": b"private records", "repo-HEAD/doc/photos.jpg": b"image",
        symlink: b"unrelated.py", elevated: b"private",
    })
    github.append(Response(body, size=str(len(body))))
    with sources.github_source(repo) as (folder, revision, partial):
        assert revision == _SHA and not partial
        assert paths(folder) == {
            "main.py": b"raise SystemExit('never run')", "src/module.ts": b"export default 1",
            "adapter_config.json": b"{}", "Dockerfile.prod": b"FROM local", "metrics.csv": b"",
        }
    assert not folder.exists()


@pytest.mark.parametrize("invalid", [
    "o/r.git.git", "http://github.com/owner/project", "https://github.com@example.org/o/r", "owner/repo/branch/main",
    "https://github.com.evil/x/y", "owner/../x", ".git", "o/r?access_token=secret", "x/y#123",
    "a/b\\c", "foo/bar%2fbaz", "x/..", "x/..hidden", "user:token@github.com/owner/project",
    "git@github.com:owner/project", "file:///tmp/folder", None, ["org/repo"], "a/b\n",
])
def test_reject_untrusted_urls_before_connecting(invalid):
    with pytest.raises(Problem, match="public repository"), sources.github_source(invalid):
        pytest.fail("must not yield a snapshot")


@pytest.mark.parametrize("path", [
    "../outside.py", "repo-HEAD/../outside.py", "repo-HEAD/./x.py", "/tmp/file.py", "repo-HEAD//x.py",
    "repo-HEAD/group\\path.py", "repo-HEAD/D:bad.py", "repo-HEAD/calculator.py:evil.py", "second/file.py",
])
def test_bad_member_rejects_archive_without_writing_outside(github, path):
    github.append(Response(archive({"repo-HEAD/main.py": b"ok", path: b"bad"})))
    with pytest.raises(Problem, match="snapshot"), sources.github_source("owner/project"):
        pytest.fail("unsafe archive")


def test_transfer_checks_and_failures(github, monkeypatch):
    for response in [Response(b"redirect", 302), Response(b"private", 404), Response(b"not an archive"),
                     Response(archive({"repo-HEAD/.env": b"secret"})), Response(b"short", size="300")]:
        github.append(response)
        with pytest.raises(Problem), sources.github_source("owner/project"):
            pytest.fail("unsafe response")
    monkeypatch.setattr(sources, "_LIMIT", 16)
    for size in ("32", None):
        github.append(Response(b"x" * 32, size=size))
        with pytest.raises(Problem, match="32 MiB"), sources.github_source("owner/project"):
            pytest.fail("too large")


def test_github_limits_and_cleanup_on_scan_error(github, monkeypatch):
    for k, v in (("total", 6), ("size", 4), ("files", 2)):
        monkeypatch.setitem(sources._RULES, k, v)
    github.append(Response(archive({
        "repo-HEAD/big.py": b"too long", "repo-HEAD/c.py": b"test", "repo-HEAD/d.py": b"test",
        "repo-HEAD/z.py": b"ok", "repo-HEAD/p/a.py": b"xx",
    }, commit="not a SHA")))
    with pytest.raises(RuntimeError, match="scan failed"), sources.github_source("owner/project") as snapshot:
        folder, revision, partial = snapshot
        assert paths(folder) == {"c.py": b"test", "z.py": b"ok"}
        assert partial and len(revision) == 64
        raise RuntimeError("scan failed")
    assert not folder.exists()


@pytest.fixture
def remote(tmp_path, monkeypatch):
    if sys.platform == "win32":
        pytest.skip("SSH requires POSIX or WSL")
    home = tmp_path.resolve()
    folder = home / "test project '$(touch unexpected)'"
    folder.mkdir()

    def run(host, command, given, seconds, out):
        assert host == "me@trusted" and command == "python3 -I -S -" and seconds <= 60
        assert os.fsencode(folder) not in given and b"$(touch" not in given
        result = subprocess.run([sys.executable, "-I", "-S", "-"], input=given, capture_output=True,
                                cwd=home, env={**os.environ, "HOME": str(home)}, timeout=10)
        if result.returncode:
            raise Problem("hidden remote details", "tool_failed", detail=result.stderr.decode())
        assert b"do not send" not in result.stdout
        out.write(result.stdout)

    monkeypatch.setattr(sources.computers, "ssh", run)
    return folder


def test_ssh_collects_only_approved_sources_without_running_files(remote):
    (remote / "src").mkdir()
    (remote / "src" / "agent.py").write_text("raise SystemExit('never run')")
    (remote / "requirements.txt").write_text("langgraph")
    (remote / "config.yaml").write_text("stage: sft")
    for name in ("train.jsonl", "metrics.csv", "trainer_state.json", "events.out.tfevents.log"):
        (remote / name).write_text("do not send")
    for name in ("keys.py", "private.yaml", ".env", "session.json", "dataset.txt", "model.bin"):
        (remote / name).write_text("do not send")
    (remote / "tests").mkdir()
    for name in ("tests/fake.py", "test_fake.py", "data_test.py", "private.min.js", "results.csv", "raw.jsonl"):
        (remote / name).write_text("do not send")
    outside = remote.parent / "elsewhere.py"
    outside.write_text("do not send")
    (remote / "link.py").symlink_to(outside)
    (remote / "hard.py").hardlink_to(outside)
    (remote / "folder").symlink_to(remote.parent, target_is_directory=True)
    os.mkfifo(remote / "pipe.py")
    revisions = set()
    for path in ("~/" + remote.name, str(remote) + "/"):
        with sources.ssh_source("lab", path, host="me@trusted") as (folder, revision, partial):
            revisions.add(revision)
            assert len(revision) == 64 and not partial
            assert paths(folder) == {
                "src/agent.py": b"raise SystemExit('never run')", "requirements.txt": b"langgraph",
                "config.yaml": b"stage: sft", "train.jsonl": b"", "metrics.csv": b"", "trainer_state.json": b"",
                "events.out.tfevents.log": b"",
            }
        assert not folder.exists() and not (remote.parent / "unexpected").exists()
    assert len(revisions) == 1


def test_ssh_rejects_links_and_hides_remote_errors(remote):
    alias = remote.parent / "alias"
    alias.symlink_to(remote, target_is_directory=True)
    for path in (alias, alias / "src", remote / "missing"):
        with pytest.raises(Problem, match="SSH") as failure, sources.ssh_source("lab", str(path)):
            pytest.fail("unsafe path")
        assert failure.value.detail is None and "hidden" not in str(failure.value)


@pytest.mark.skipif(sys.platform == "win32", reason="SSH requires POSIX or WSL")
def test_ssh_rejects_invalid_paths_and_changed_address_before_connecting():
    for path in (None, [], "relative", "//network", "~user/foo", "/", "~/", "~/.ssh", "~/oops/../x", "/data\nfoo", "~/a//x"):
        with pytest.raises(Problem), sources.ssh_source("lab", path):
            pytest.fail("untrusted input")
    with pytest.raises(Problem, match="changed"), sources.ssh_source("lab", "/data", host="other"):
        pytest.fail("changed address")
    with pytest.raises(Problem), sources.ssh_source("missing", "/data"):
        pytest.fail("unknown computer")


def test_ssh_reports_truncation_and_rejects_login_banner(remote, monkeypatch):
    (remote / "a.py").write_text("abc")
    (remote / "b.py").write_text("def")
    monkeypatch.setitem(sources._RULES, "files", 1)
    with sources.ssh_source("lab", str(remote)) as (root, _, partial):
        assert partial and paths(root) == {"a.py": b"abc"}
    monkeypatch.setattr(sources.computers, "ssh", lambda *a, **k: k["out"].write(b"banner\n"))
    with pytest.raises(Problem, match="SSH transfer"), sources.ssh_source("lab", str(remote)):
        pytest.fail("unexpected output")
