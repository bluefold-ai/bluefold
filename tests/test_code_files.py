"""Local source selection and edit tests. All files live in the test sandbox."""

import os
import stat
from pathlib import Path

import pytest

from bluefold import code_files as code
from bluefold.engine import Problem

posix = pytest.mark.skipif(os.name != "posix", reason="Atomic source edits require POSIX directory handles")


@pytest.fixture
def root(tmp_path):
    folder = tmp_path.resolve() / "source"
    folder.mkdir()
    return folder


def test_catalog_only_reads_metadata(root, monkeypatch):
    names = ["agent.py", "web/main.tsx", "web/main.js", "src/lib.rs", "README.md", "docs/setup.yaml", "a b_π.yml",
             "kernels/attention.cu", "kernels/block.CUH", "train.py", "triton/decode.py", "launch.sh", "recipe.toml"]
    for name in names:
        path = root / name
        path.parent.mkdir(exist_ok=True)
        path.write_text('raise Exception("never run")')
    (root / "invalid.py").write_bytes(b"\xff\0")
    (root / "binary.png").touch()

    def forbid(*args, **kwargs):
        pytest.fail("Catalog read source content")

    monkeypatch.setattr(code, "_snapshot", forbid)
    monkeypatch.setattr(Path, "open", forbid)
    monkeypatch.setattr("builtins.open", forbid)
    assert code.catalog(str(root)) == dict(root=str(root), files=sorted([*names, "invalid.py"]), truncated=False)


def test_restricted_names_filtered_again_on_read(root):
    names = [
        ".hidden.py", ".git/hooks/pre.py", ".env.local.json", "DIST/foo.js", "vendor/sub/lib.go",
        "secrets/dev.yaml", "private_key.json", "client-secret.yaml", "credentials.json",
        "serviceAccountKey.json", "my.password.txt", "token.ts", "env.local.txt", "node_modules/mod.js",
        "docs/key.md", "data.exe", "keys/id_rsa.py", "env/test.py", "secrets/private.cuh", ".hidden.cu", "kernel.cubin",
    ]
    for name in names:
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.touch()
        with pytest.raises(Problem):
            code.snapshot(str(root), [name])
    assert code.catalog(root)["files"] == []


def test_invalid_root_and_noncanonical_names(root, monkeypatch):
    (root / "file.py").touch()
    monkeypatch.setattr(Path, "home", classmethod(lambda cls: root.parent))
    for path in (None, 0, [], "", ".", "source", root.parent, root.anchor, root / "file.py", root / "..", "//server/share"):
        with pytest.raises(Problem):
            code.catalog(path)
    for files in (
        None, "file.py", (), [], {}, [None], [4], [["file.py"]], ["file.py", "file.py"], ["../file.py"], [str(root / "file.py")],
        ["./file.py"], ["file.py/"], ["/file.py"], ["x/../file.py"], ["x//file.py"], ["x\\file.py"],
        ["C:/file.py"], ["file.py:other.py"], ["file.py\0"], ["a\n.py"], ["missing.py"],
    ):
        with pytest.raises(Problem):
            code.snapshot(str(root), files)


@posix
def test_reject_links_and_special_files_and_canonicalize_parent(root):
    outside = root.parent / "private"
    outside.mkdir()
    (outside / "app.py").write_text("outside")
    (root / "linked.py").symlink_to(outside / "app.py")
    (root / "sub").symlink_to(outside, target_is_directory=True)
    (root / "hard.py").hardlink_to(outside / "app.py")
    os.mkfifo(root / "fifo.py")
    alias = root.parent / "alias"
    alias.symlink_to(root.parent, target_is_directory=True)
    assert code.catalog(alias / root.name) == dict(root=str(root), files=[], truncated=False)
    with pytest.raises(Problem):
        code.catalog(root / "sub")
    (root / "main.py").touch()
    with pytest.raises(Problem):
        code.snapshot(str(alias / root.name), ["main.py"])
    for name in ("linked.py", "sub/app.py", "hard.py", "fifo.py"):
        with pytest.raises(Problem):
            code.snapshot(str(root), [name])
        with pytest.raises(Problem):
            code.apply(str(root), {name: "outside"}, {name: "unsafe"})
    assert (outside / "app.py").read_text() == "outside"


def test_limits_and_truncation(root, monkeypatch):
    names = [f"{i}.py" for i in range(9)]
    for name in names:
        (root / name).touch()
    (root / "0.py").write_bytes("✓".encode() * 43690 + b"\r\n")
    assert code.snapshot(str(root), names[:8])["0.py"].endswith("\r\n")
    with pytest.raises(Problem, match="128 KiB"):
        code.snapshot(str(root), names)
    (root / "1.py").write_bytes(b"x")
    with pytest.raises(Problem, match="128 KiB"):
        code.snapshot(str(root), names[:2])
    (root / "1.py").write_bytes(b"x" * (128 * 1024 + 1))
    listing = code.catalog(root)
    assert listing["truncated"] and "1.py" not in listing["files"]
    with pytest.raises(Problem, match="128 KiB"):
        code.snapshot(str(root), ["1.py"])
    monkeypatch.setattr(code, "_MAX_LISTED", 2)
    listing = code.catalog(root)
    assert listing["truncated"] and len(listing["files"]) == 2


@pytest.mark.parametrize("raw", [b"abc\x00def", b"\x01abc", b"\xff"])
def test_binary_and_invalid_utf8_rejected(root, raw):
    (root / "app.py").write_bytes(raw)
    with pytest.raises(Problem):
        code.snapshot(str(root), ["app.py"])


@posix
def test_replace_subset_preserves_modes_and_exact_newlines(root):
    (root / "src").mkdir()
    path = root / "src/run.py"
    path.write_bytes(b"\xef\xbb\xbfstart\r\nline\rend\n")
    path.chmod(0o751)
    untouched = root / "other.md"
    untouched.touch()
    initial = untouched.stat()
    before = code.snapshot(str(root), ["src/run.py", "other.md"])
    assert before == {"src/run.py": "\ufeffstart\r\nline\rend\n", "other.md": ""}
    after = {"src/run.py": before["src/run.py"].replace("line", "π✓")}
    assert code.apply(str(root), before, after) is None
    assert path.read_bytes() == after["src/run.py"].encode()
    assert stat.S_IMODE(path.stat().st_mode) == 0o751
    assert untouched.stat().st_ino == initial.st_ino
    assert list(path.parent.iterdir()) == [path]
    code.apply(str(root), {"other.md": ""}, {"other.md": "notes"})
    assert untouched.read_bytes() == b"notes"


@posix
def test_stale_context_prevents_any_writes(root):
    for name in ("a.py", "b.py"):
        (root / name).write_bytes(b"old\n")
    before = code.snapshot(str(root), ["a.py", "b.py"])
    (root / "b.py").write_bytes(b"old\r\n")
    first = (root / "a.py").stat()
    with pytest.raises(Problem, match="changed"):
        code.apply(str(root), before, {"a.py": "new"})
    assert (root / "a.py").stat().st_ino == first.st_ino
    assert (root / "a.py").read_bytes() == b"old\n"
    assert (root / "b.py").read_bytes() == b"old\r\n"


@posix
def test_malformed_batches_do_not_write(root):
    (root / "a.py").write_bytes(b"old")
    (root / "b.py").write_bytes(b"keep")
    before = {"a.py": "old", "b.py": "keep"}
    for value in (None, False, ["no"], {}, {1: "old"}, {"a.py": 5}, {"../a.py": "old"}):
        with pytest.raises(Problem):
            code.apply(str(root), value, {})
    for value in (None, False, [], {"new.py": "new"}, {"../b.py": "new"}, {"a.py": "new", "b.py": 5},
                  {"a.py": "\ud800"}, {"a.py": "bad\0"}, {"a.py": "x" * (128 * 1024)}):
        with pytest.raises(Problem):
            code.apply(str(root), before, value)
    assert code.snapshot(str(root), list(before)) == before
    assert {p.name for p in root.iterdir()} == set(before)


@posix
def test_failure_on_second_replace_rolls_back_only_our_changes(root, monkeypatch):
    before = {"a.py": "A", "b.py": "B"}
    for name, text in before.items():
        (root / name).write_text(text)
    original = os.replace

    def fail_second(src, dst, **kwargs):
        if dst == "b.py":
            assert (root / "a.py").read_text() == "changed"
            raise OSError("disk failed")
        original(src, dst, **kwargs)

    monkeypatch.setattr(os, "replace", fail_second)
    with pytest.raises(Problem):
        code.apply(str(root), before, {"a.py": "changed", "b.py": "changed"})
    assert code.snapshot(str(root), list(before)) == before
    assert {p.name for p in root.iterdir()} == set(before)


@posix
def test_do_not_revert_concurrent_editor(root, monkeypatch):
    for name in ("a.py", "b.py"):
        (root / name).write_text("before")
    original = os.replace

    def concurrent(src, dst, **kwargs):
        if dst == "b.py":
            (root / "a.py").write_text("independent edit")
            raise OSError
        original(src, dst, **kwargs)

    monkeypatch.setattr(os, "replace", concurrent)
    with pytest.raises(Problem, match="rolled back"):
        code.apply(str(root), {"a.py": "before", "b.py": "before"}, {"a.py": "A", "b.py": "B"})
    assert (root / "a.py").read_text() == "independent edit"
    assert (root / "b.py").read_text() == "before"


@posix
def test_parent_replaced_by_link_during_write(root, monkeypatch):
    src = root / "src"
    src.mkdir()
    outside = root.parent / "outside"
    outside.mkdir()
    for path in (src, outside):
        (path / "file.py").write_text("old")
    sync = os.fsync

    def swap(fd):
        sync(fd)
        src.rename(root / "moved")
        src.symlink_to(outside, target_is_directory=True)

    monkeypatch.setattr(os, "fsync", swap)
    with pytest.raises(Problem):
        code.apply(str(root), {"src/file.py": "old"}, {"src/file.py": "new"})
    for path in (root / "moved", outside):
        assert [p.read_text() for p in path.iterdir()] == ["old"]


@posix
def test_context_changes_while_reading_prevent_first_write(root, monkeypatch):
    before = {"context.md": "old context", "agent.py": "old source"}
    for name, text in before.items():
        (root / name).write_text(text)
    original = code._snapshot

    def concurrent(anchor, parts, info):
        if parts[-1] == "agent.py":
            (root / "context.md").write_text("new context")
        return original(anchor, parts, info)

    monkeypatch.setattr(code, "_snapshot", concurrent)
    monkeypatch.setattr(os, "replace", lambda *a, **kw: pytest.fail("Stale context should prevent any writes"))
    with pytest.raises(Problem, match="changed"):
        code.apply(str(root), before, {"agent.py": "new source"})
    assert (root / "context.md").read_text() == "new context"
    assert (root / "agent.py").read_text() == "old source"


@posix
def test_replaced_file_during_write_and_temp_cleanup(root, monkeypatch):
    original = root / "main.py"
    original.write_text("original")
    sync = os.fsync

    def concurrent(fd):
        sync(fd)
        original.write_text("new version from editor")

    monkeypatch.setattr(os, "fsync", concurrent)
    with pytest.raises(Problem, match="changed"):
        code.apply(str(root), {"main.py": "original"}, {"main.py": "agent edit"})
    assert original.read_text() == "new version from editor"
    assert list(root.iterdir()) == [original]
