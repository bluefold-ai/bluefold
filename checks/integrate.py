"""Merge reviewed Loopomi branches. Run from the target checkout. See CONTRIBUTING.md."""

import argparse
import os
import subprocess
import sys
import time
from pathlib import Path

if __package__:
    from . import merge_checks
else:
    import merge_checks

WEB = "bluefold/web"
NOTICES = "THIRD_PARTY_NOTICES.md"


def git(*args, capture=False):
    result = subprocess.run(["git", *args], check=True, stdout=subprocess.PIPE if capture else None)
    if capture:
        return os.fsdecode(result.stdout).rstrip("\n")


def read(*args):
    return git(*args, capture=True)


def paths(*args):
    return list(filter(None, read("diff", "--no-renames", "--name-only", "-z", *args).split("\0")))


def generated(path):
    return path.startswith(WEB + "/")


def require(condition, message):
    if not condition:
        raise SystemExit(message)


def revision(ref):
    return read("rev-parse", "--verify", "--end-of-options", ref + "^{commit}")


def upstream(local):
    if local:
        return revision("main")
    git("fetch", "--quiet", "--no-tags", "origin", "refs/heads/main:refs/remotes/origin/main")
    return revision("refs/remotes/origin/main")


def begin(ref, sync):
    """Git retains the real merge parents and the usual --abort recovery path."""
    if subprocess.run(["git", "merge-base", "--is-ancestor", ref, "HEAD"]).returncode == 0:
        print("Already up to date.")
        return False
    if sync and subprocess.run(["git", "merge-base", "--is-ancestor", "HEAD", ref]).returncode == 0:
        git("merge", "--ff-only", "--no-stat", ref)
        return False
    result = subprocess.run(["git", "merge", "--no-ff", "--no-commit", "--no-edit", ref], stdout=subprocess.PIPE)
    if result.returncode and not paths("--diff-filter=U"):
        sys.stderr.write(os.fsdecode(result.stdout))
        result.check_returncode()
    # Record the direction and both parents in this worktree only. Never
    # "continue" a manual merge or discard its generated files.
    pending().write_text(merge_id())
    return True


def pending():
    return Path(read("rev-parse", "--git-path", "BLUEFOLD_MERGE"))


def merge_id():
    # Git removes MERGE_HEAD on abort. A subsequent manual merge can
    # have the same parents but should never reuse this helper's marker.
    head = pending().with_name("MERGE_HEAD")
    if not head.exists():
        return ""
    info = head.stat()
    return f"{read('symbolic-ref', 'HEAD')} {revision('HEAD')} {revision('MERGE_HEAD')} {info.st_ino} {info.st_mtime_ns}"


def no_untracked():
    return not read("ls-files", "--others", "--exclude-standard", "-z")


def finish(sync, push):
    require(pending().is_file() and pending().read_text() == merge_id(), "No matching Loopomi merge in progress.")
    base, incoming = revision("HEAD"), revision("MERGE_HEAD")
    if push:
        require(not sync and base == revision("refs/remotes/origin/main"), "Push requires main based on origin/main.")
    require(no_untracked(), "Untracked files found. Stage or put them aside before continuing.")
    conflicts = paths("--diff-filter=U")
    changed = paths("--cached", "HEAD")
    # Resolve only generated paths. Git restore alone cannot remove every
    # unmerged add/rename from Vite's content-addressed filenames.
    if any(map(generated, conflicts)):
        git("add", "-A", "--", WEB)
    if any(map(generated, conflicts + changed)) or sync:
        git("restore", "--source", incoming if sync else base, "--staged", "--worktree", "--", WEB)
    unresolved = paths("--diff-filter=U")
    if unresolved:
        raise SystemExit("Resolve and stage these files, then run python3 checks/integrate.py continue:\n" +
                         "\n".join(unresolved) + "\nTo cancel: git merge --abort")
    require(not paths(), "Stage your resolutions before continuing.")
    if not sync:
        changes = paths("--cached", "HEAD")
        if any(merge_checks.build_input(p) for p in changes):
            merge_checks.build()
            git("add", "-A", "--", WEB, NOTICES)
        tree = read("write-tree")
        git("diff", "--cached", "--check")
        merge_checks.check(changes)
        require(read("write-tree") == tree and not paths() and no_untracked(), "Files changed during verification. Review and retry.")
    require(revision("HEAD") == base and revision("MERGE_HEAD") == incoming, "Merge parents changed. Review before committing.")
    title = "Sync main" if sync else "Merge " + read("log", "-1", "--format=%s", incoming)
    git("commit", "--quiet", "-m", title)
    pending().unlink()
    commit = revision("HEAD")
    print(f"{'Synced' if sync else 'Merged'} {incoming[:10]} at {commit[:10]}", flush=True)
    if push:
        # Never push tags or overwrite a newer remote commit.
        git("-c", "push.followTags=false", "push", "origin", commit + ":refs/heads/main")


def clean():
    if read("status", "--porcelain", "--untracked-files=normal"):
        return False
    markers = ("MERGE_HEAD", "CHERRY_PICK_HEAD", "REVERT_HEAD", "rebase-merge", "rebase-apply")
    git_dir = Path(read("rev-parse", "--absolute-git-dir"))
    return not any((git_dir / marker).exists() for marker in markers)


def synchronize(branch, local, minutes):
    while True:
        if clean():
            target = upstream(local)
            require(read("branch", "--show-current") == branch and clean(), "Checkout changed while fetching. Sync stopped.")
            if begin(target, True):
                finish(True, False)
        elif not minutes:
            raise SystemExit("Commit or put aside local changes and finish any Git operation first.")
        else:
            print("Skipping sync while the checkout is busy.", flush=True)
        if not minutes:
            return
        time.sleep(60 * minutes)
        require(read("branch", "--show-current") == branch, "Branch changed. Sync stopped.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for command, help_text in (
        ("merge", "Merge a reviewed branch into a clean main, rebuild and run affected checks"),
        ("sync", "Bring main into a clean feature branch, retaining main's generated window"),
        ("continue", "Finish a pending merge after resolving sources or fixing checks"),
        ("plan", "Show the local checks for a feature branch without changing files"),
    ):
        sub = commands.add_parser(command, help=help_text)
        if command in ("merge", "plan"):
            sub.add_argument("branch")
        if command in ("merge", "sync"):
            sub.add_argument("--local", action="store_true", help="Use local main without fetching")
        if command == "sync":
            sub.add_argument("--watch", type=int, metavar="MINUTES", help="Repeat in the foreground, skipping busy checkouts")
        if command in ("merge", "continue"):
            sub.add_argument("--push", action="store_true", help="Push the checked merge to origin/main")
    args = parser.parse_args()
    os.chdir(read("rev-parse", "--show-toplevel"))
    if args.command == "plan":
        merge_checks.describe(paths("main..." + revision(args.branch)))
        return
    branch = read("branch", "--show-current")
    require(branch, "Use a branch checkout.")
    sync = branch != "main"
    if args.command == "continue":
        finish(sync, args.push)
        return
    require(sync == (args.command == "sync"), "Run merge on main, or sync on a feature branch.")
    if sync:
        require(args.watch is None or args.watch > 0, "Use a positive number of minutes.")
        synchronize(branch, args.local, args.watch)
        return
    require(not (args.local and args.push), "Use --push with a fresh fetch, without --local.")
    require(clean(), "Commit or put aside local changes and finish any Git operation first.")
    target = upstream(args.local)
    require(read("branch", "--show-current") == branch and clean(), "Checkout changed while fetching. Merge stopped.")
    incoming = revision(args.branch)
    if revision("HEAD") != target:
        git("merge", "--ff-only", "--no-stat", target)
        require(revision("HEAD") == target, "Local main contains unpublished work. Reconcile it first or use --local.")
    if begin(incoming, False):
        finish(False, args.push)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        sys.exit(130)
    except (subprocess.CalledProcessError, OSError) as exc:
        sys.exit(f"{exc}\nIf a merge is pending, fix the issue and run python3 checks/integrate.py continue or git merge --abort.")
