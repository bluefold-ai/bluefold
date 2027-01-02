"""Exercise real, disposable local Git worktrees without involving providers."""

import os
import shutil
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest

from bluefold import team_git as team
from bluefold.engine import Problem

pytestmark = pytest.mark.skipif(os.name != "posix" or not shutil.which("git"), reason="needs POSIX Git")


def git(path, *args):
    return subprocess.check_output([
        "git", "-c", "core.hooksPath=/dev/null", "-c", "commit.gpgSign=false",
        "-c", "user.email=test@example.org", "-c", "user.name=Test", *args,
    ], cwd=path, env={"GIT_CONFIG_GLOBAL": os.devnull, "GIT_CONFIG_NOSYSTEM": "1", "PATH": os.environ["PATH"]}).decode().strip()


@pytest.fixture
def repo(place):
    root = place / "repo"
    root.mkdir()
    git(root, "init", "-q")
    (root / "main.py").write_text("before\n")
    (root / "other.txt").write_text("unrelated\n")
    (root / ".gitignore").write_text("ignored/\n")
    (root / ".gitattributes").write_text("*.py filter=demo\n")
    (root / "credentials.json").write_text("secret\n")
    (root / "link.py").symlink_to("main.py")
    git(root, "add", ".")
    git(root, "commit", "-qm", "initial")
    return root, git(root, "rev-parse", "HEAD"), place / "home/teams/a/tree"


def test_parallel_worktrees_keep_user_index_and_edits(repo):
    root, head, first = repo
    other = first.parents[1] / "b/tree"
    (root / "other.txt").write_text("staged\n")
    git(root, "add", "other.txt")
    (root / "other.txt").write_text("unstaged\n")
    before = git(root, "status", "--porcelain")
    info = team.inspect(root)
    assert info["head"] == head and info["dirty"] and info["files"] == ["main.py", "other.txt"]
    assert team.read_head(root, head, ["other.txt"]) == {"other.txt": "unrelated\n"}
    with ThreadPoolExecutor(max_workers=2) as pool:
        list(pool.map(lambda tree: team.create(root, head, tree), [first, other]))
    assert git(first, "rev-parse", "--abbrev-ref", "HEAD") == "HEAD"
    assert not team.diff(other, head)["files"]
    edits = {"main.py": "Hello ✓\n", "src/new file.py": "changed"}
    team.edit(first, edits)
    assert team.read(first, list(edits)) == edits
    assert team.list_files(first) == ["main.py", "other.txt", "src/new file.py"]
    assert team.read(other, ["main.py"]) == {"main.py": "before\n"}
    patch = team.diff(first, head)
    assert patch["files"] == list(edits) and "+Hello ✓" in patch["diff"] and "--- /dev/null" in patch["diff"]
    team.edit(other, {"main.py": "another"})
    second = team.diff(other, head)
    team.apply(root, first, head, patch["stamp"])
    assert {name: (root / name).read_text() for name in edits} == edits
    assert git(root, "show", ":main.py") == "before"
    with pytest.raises(Problem):
        team.apply(root, other, head, second["stamp"])
    team.undo(root, first, head, patch["stamp"])
    assert not (root / "src/new file.py").exists() and git(root, "status", "--porcelain") == before
    assert (root / "other.txt").read_text() == "unstaged\n" and git(root, "show", ":other.txt") == "staged"
    team.remove(root, first)
    assert not first.exists() and (other / "main.py").read_text() == "another"


def test_stale_patch_checkout_and_modified_undo(repo):
    root, head, tree = repo
    team.create(root, head, tree)
    team.edit(tree, {"main.py": "changed"})
    stale = team.diff(tree, head)["stamp"]
    team.edit(tree, {"new.py": "new"})
    stamp = team.diff(tree, head)["stamp"]
    with pytest.raises(Problem):
        team.apply(root, tree, head, stale)
    (root / ".gitignore").write_text("new.py\n")
    with pytest.raises(Problem, match="ignored"):
        team.apply(root, tree, head, stamp)
    (root / ".gitignore").write_text("ignored/\n")
    (root / "new.py").write_text("new")
    with pytest.raises(Problem):
        team.apply(root, tree, head, stamp)
    assert (root / "main.py").read_text() == "before\n"
    (root / "main.py").write_text("changed")
    with pytest.raises(Problem):
        team.undo(root, tree, head, stamp)  # Identical contents do not prove Yoomi applied this.
    (root / "main.py").write_text("before\n")
    (root / "new.py").unlink()
    team.apply(root, tree, head, stamp)
    (root / "new.py").write_text("local changes")
    with pytest.raises(Problem):
        team.undo(root, tree, head, stamp)
    assert (root / "main.py").read_text() == "changed"
    git(root, "commit", "--allow-empty", "-qm", "advance")
    for action in (lambda: team.read_head(root, head, ["main.py"]), lambda: team.apply(root, tree, head, stamp),
                   lambda: team.create(root, head, tree.parent / "next")):
        with pytest.raises(Problem, match="latest commit"):
            action()


def test_rejects_unsafe_edits_symlinks_and_unsupported_diffs(repo):
    root, head, tree = repo
    team.create(root, head, tree)
    for name in ["../escape.py", ".git/config.py", ".env.py", "credentials.json", "link.py", "ignored/file.py", str(root / "main.py")]:
        with pytest.raises(Problem):
            team.edit(tree, {name: "x"})
    with pytest.raises(Problem):
        team.read_head(root, head, ["link.py"])
    with pytest.raises(Problem):
        team.read(tree, ["link.py"])
    with pytest.raises(Problem):
        team.edit(tree, {"main.py": "\x00"})
    (tree / "sub").symlink_to(root)
    with pytest.raises(Problem):
        team.edit(tree, {"main.py": "change", "sub/other.txt": "damaged"})
    assert (tree / "main.py").read_text() == "before\n"
    (tree / "sub").unlink()
    team.edit(tree, {"sub/other.txt": "change"})
    stamp = team.diff(tree, head)["stamp"]
    (root / "sub").symlink_to(root)
    with pytest.raises(Problem):
        team.apply(root, tree, head, stamp)
    assert (root / "other.txt").read_text() == "unrelated\n"
    os.link(root / "other.txt", tree / "copy.txt")
    with pytest.raises(Problem):
        team.edit(tree, {"copy.txt": "damaged"})
    (tree / "copy.txt").unlink()
    (tree / "main.py").write_bytes(b"\xff\x00")
    with pytest.raises(Problem):
        team.diff(tree, head)
    (tree / "main.py").unlink()
    with pytest.raises(Problem):
        team.diff(tree, head)


def test_rejects_foreign_tree_changed_head_and_index(repo):
    root, head, tree = repo
    other = root.parent / "other"
    git(root, "worktree", "add", "--detach", str(other), head)
    with pytest.raises(Problem):
        team.remove(root, other)
    team.create(root, head, tree)
    with pytest.raises(Problem):
        team.remove(other, tree)
    team.edit(tree, {"main.py": "edited"})
    git(tree, "add", "main.py")
    with pytest.raises(Problem):
        team.diff(tree, head)
    git(tree, "commit", "-qm", "manual")
    with pytest.raises(Problem):
        team.diff(tree, head)
    with pytest.raises(Problem):
        team.edit(tree, {"main.py": "x"})
    assert (other / "main.py").exists() and (tree / "main.py").read_text() == "edited"


def test_batch_cleanup_preflights_locks_before_removing_any_worktree(repo):
    root, head, first = repo
    last = first.parents[1] / "b/tree"
    for tree in (first, last):
        team.create(root, head, tree)
    (first / "main.py").write_text("keep until every tree is ready")
    git(root, "worktree", "lock", str(last))
    with pytest.raises(Problem, match="locked") as error:
        team.remove_all(root, [first, last])
    assert str(last) in str(error.value)
    git(root, "worktree", "unlock", str(last))
    admin = Path(git(last, "rev-parse", "--absolute-git-dir"))
    for name in ("HEAD.lock", "index.lock"):
        (admin / name).touch()
        with pytest.raises(Problem, match="locked"):
            team.remove_all(root, [first, last])
        (admin / name).unlink()
    assert (first / "main.py").read_text() == "keep until every tree is ready"
    team.remove_all(root, [first, last])
    assert not first.exists() and not last.exists()
    assert git(root, "worktree", "list", "--porcelain").count("worktree ") == 1


def test_batch_cleanup_refuses_untrusted_or_moved_checkout_with_path(repo):
    root, head, first = repo
    last = first.parents[1] / "b/tree"
    other = root.parent / "other"
    git(root, "worktree", "add", "--detach", str(other), head)
    team.create(root, head, first)
    for unexpected in (other, last, first):
        with pytest.raises(Problem) as error:
            team.remove_all(root, [first, unexpected])
        assert str(unexpected) in str(error.value) and first.exists()
    team.create(root, head, last)
    git(last, "commit", "--allow-empty", "-qm", "manual checkpoint")
    with pytest.raises(Problem, match="HEAD changed") as error:
        team.remove_all(root, [first, last])
    assert str(last) in str(error.value) and first.exists() and other.exists() and last.exists()


def test_no_git_helpers_or_inherited_checkout(repo, monkeypatch):
    root, head, tree = repo
    script = root.parent / "post-checkout"
    signal = root.parent / "unexpected"
    script.write_text(f'#!/bin/sh\ntouch "{signal}"\ncat\n')
    script.chmod(0o755)
    # This filter exists *only* when Git runs inside a linked checkout.
    drivers = root.parent / "drivers"
    drivers.write_text(f'[filter "demo"]\n\tsmudge = "{script}"\n\trequired = true\n')
    git(root, "config", f"includeIf.gitdir:{root}/.git/worktrees/**.path", str(drivers))
    for key in ["filter.demo.clean", "diff.external", "core.fsmonitor"]:
        git(root, "config", key, str(script))
    git(root, "config", "core.hooksPath", str(script.parent))
    monkeypatch.setenv("GIT_DIR", str(root.parent / "bogus"))
    monkeypatch.setenv("GIT_WORK_TREE", str(root.parent))
    assert team.inspect(root)["head"] == head
    team.create(root, head, tree)
    team.edit(tree, {"main.py": "hello"})
    team.apply(root, tree, head, team.diff(tree, head)["stamp"])
    team.remove(root, tree)
    assert not signal.exists()


def test_source_can_be_a_linked_checkout_but_must_have_a_commit(repo):
    root, head, tree = repo
    empty = root.parent / "empty"
    empty.mkdir()
    git(empty, "init", "-q")
    with pytest.raises(Problem, match="at least one commit"):
        team.inspect(empty)
    linked = root.parent / "linked"
    git(root, "worktree", "add", "--detach", str(linked), head)
    assert team.inspect(linked)["branch"] == ""
    team.create(linked, head, tree)
    team.edit(tree, {"main.py": "linked"})
    stamp = team.diff(tree, head)["stamp"]
    with pytest.raises(Problem):
        team.apply(root, tree, head, stamp)
    team.apply(linked, tree, head, stamp)
    assert (root / "main.py").read_text() == "before\n" and (linked / "main.py").read_text() == "linked"
    team.undo(linked, tree, head, stamp)
    team.remove(linked, tree)


def test_checkout_and_team_storage_cannot_contain_each_other(repo, monkeypatch):
    root, head, tree = repo
    monkeypatch.setenv("BLUEFOLD_HOME", str(root / "storage"))
    with pytest.raises(Problem, match="storage"):
        team.inspect(root)
    with pytest.raises(Problem):
        team.create(root, head, root / "nested")
    assert not (root / "nested").exists()
    monkeypatch.setenv("BLUEFOLD_HOME", str(tree.parents[2]))
    team.create(root, head, tree)
    with pytest.raises(Problem, match="storage"):
        team.inspect(tree)


def test_partial_failure_rolls_back_and_cannot_hide_changes_outside_review_limits(repo, monkeypatch):
    root, head, tree = repo
    team.create(root, head, tree)
    team.edit(tree, {"main.py": "new\n", "z.py": "a" * 120000})
    (tree / "__pycache__").mkdir()
    (tree / "__pycache__/test.pyc").write_bytes(b"\x00")
    with pytest.raises(Problem, match="128 KiB"):
        team.edit(tree, {"other.txt": "b" * 12000})
    assert (tree / "other.txt").read_text() == "unrelated\n"
    patch = team.diff(tree, head)
    assert patch["files"] == ["main.py", "z.py"]
    original = team._write

    def interfere(base, name, expected, text):
        if name == "z.py":
            (base / name).write_text("just created by user\n")
        return original(base, name, expected, text)

    monkeypatch.setattr(team, "_write", interfere)
    with pytest.raises(Problem, match="affected file changed"):
        team.apply(root, tree, head, patch["stamp"])
    assert (root / "main.py").read_text() == "before\n"
    assert (root / "z.py").read_text() == "just created by user\n"


def test_concurrent_overlapping_patches_have_one_winner(repo):
    root, head, first = repo
    second = first.parents[1] / "b/tree"
    stamps = {}
    for tree, text in [(first, "first"), (second, "second")]:
        team.create(root, head, tree)
        team.edit(tree, {"main.py": text})
        stamps[tree] = team.diff(tree, head)["stamp"]

    def attempt(tree):
        try:
            team.apply(root, tree, head, stamps[tree])
        except Problem:
            return None
        return (tree / "main.py").read_text()

    with ThreadPoolExecutor(max_workers=2) as pool:
        results = list(pool.map(attempt, [first, second]))
    assert results.count(None) == 1
    assert (root / "main.py").read_text() in results
