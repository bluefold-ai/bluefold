"""Push one release tag from the signing Mac and publish the exact tested build."""

import argparse
import hashlib
import io
import json
import os
import re
import subprocess
import sys
import tempfile
import time
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REPO = "bluefold-ai/bluefold"
MANIFEST = "Loopomi-update.json"
KEY = Path.home() / ".config/bluefold-release/updates-v1.pem"
GH = os.environ.get("BLUEFOLD_GH", "gh")


def run(*args, timeout=120):
    return subprocess.check_output(args, cwd=ROOT, timeout=timeout)


def git(*args):
    return run("git", *args).decode().strip()


def api(endpoint):
    # Retry read-only API requests. A write with a lost response needs reconciliation.
    for pause in (3, 8, None):
        try:
            return json.loads(run(GH, "api", f"repos/{REPO}/{endpoint}"))
        except (subprocess.CalledProcessError, subprocess.TimeoutExpired):
            if pause is None:
                raise
            time.sleep(pause)


def require(ok, message):
    if not ok:
        raise ValueError(message)


def version(tag):
    require(re.fullmatch(r"v(?:0|[1-9][0-9]*)\.(?:0|[1-9][0-9]*)\.(?:0|[1-9][0-9]*)", tag), "Expected vX.Y.Z")
    return tuple(map(int, tag[1:].split(".")))


def check_ref(tag, sha, *, new=False):
    require(not git("status", "--porcelain") and git("rev-parse", "HEAD") == sha, "Use a clean checkout of the release commit")
    refs = dict(line.split()[::-1] for line in git("ls-remote", "origin", "refs/heads/main", "refs/tags/" + tag).splitlines())
    require(refs.get("refs/heads/main") == sha, "The release must match the current origin/main")
    require(refs.get("refs/tags/" + tag) == (None if new else sha), "Unexpected remote tag. Use --resume only for the same commit.")


def runner_unavailable(run_id, attempt):
    """Retry only when GitHub never assigned a runner. Never retry a failing test or a manual cancellation."""
    jobs = api(f"actions/runs/{run_id}/attempts/{attempt}/jobs?per_page=100")
    if len(jobs["jobs"]) != jobs["total_count"]:
        return False
    stopped = [j for j in jobs["jobs"] if j["conclusion"] not in ("success", "skipped")]
    if not stopped:
        return False
    for job in stopped:
        if job["conclusion"] != "cancelled" or job["runner_name"] or job["steps"]:
            return False
        annotations = api(f"check-runs/{job['id']}/annotations")
        if not any("job was not acquired by Runner of type hosted" in item["message"] for item in annotations):
            return False
    return True


def wait_for_build(tag, sha):
    deadline = time.monotonic() + 3600
    previous = None
    retried = 0
    while time.monotonic() < deadline:
        runs = api(f"actions/workflows/release.yml/runs?event=push&head_sha={sha}")["workflow_runs"]
        matches = [r for r in runs if r["event"] == "push" and r["head_branch"] == tag and r["head_sha"] == sha]
        if matches:
            require(len(matches) == 1, "Ambiguous release runs for this tag")
            job = matches[0]
            if previous != job["status"]:
                previous = job["status"]
                print(job["html_url"], previous, flush=True)
            attempt = job.get("run_attempt", 1)
            if job["status"] == "completed" and attempt > retried:
                if job["conclusion"] == "failure" and attempt < 3 and runner_unavailable(job["id"], attempt):
                    check_ref(tag, sha)
                    print("GitHub could not assign a runner. Retrying unfinished jobs.", flush=True)
                    run(GH, "run", "rerun", str(job["id"]), "--failed", "--repo", REPO)
                    retried = attempt
                    time.sleep(20)
                    continue
                require(job["conclusion"] == "success", "Build failed. Inspect Actions before resuming.")
                return job["id"]
        time.sleep(20)
    raise TimeoutError("No successful release run within one hour. Use --resume when ready.")


def unpack_checksums(raw, digest):
    require("sha256:" + hashlib.sha256(raw).hexdigest() == digest, "Unexpected artifact digest")
    with zipfile.ZipFile(io.BytesIO(raw)) as archive:
        require(archive.namelist() == ["SHA256SUMS"] and archive.infolist()[0].file_size < 65536,
                "Expected one small checksum file")
        return archive.read("SHA256SUMS")


def checksums(run_id, sha):
    items = api(f"actions/runs/{run_id}/artifacts?name=release-checksums")["artifacts"]
    require(len(items) == 1, "Missing or ambiguous checksums")
    item = items[0]
    require(item["name"] == "release-checksums" and not item["expired"] and item["size_in_bytes"] < 131072
            and item["workflow_run"]["head_sha"] == sha and item["workflow_run"]["id"] == run_id,
            "Checksums do not belong to the reviewed run")
    # The CLI may reject binary output that contains terminal escape bytes.
    # Read the ZIP only into memory. Never render it in a terminal.
    flag = ["--allow-escape-sequences"] if b"--allow-escape-sequences" in run(GH, "api", "--help") else []
    raw = run(GH, "api", *flag, f"repos/{REPO}/actions/artifacts/{item['id']}/zip")
    return unpack_checksums(raw, item["digest"])


def inspect_draft(release, tag, sha, signed=None):
    require(release["draft"] and not release["prerelease"] and release["tag_name"] == tag
            and release["target_commitish"] == sha, "Expected a stable draft for this exact commit")
    packages = []
    found = False
    for asset in release["assets"]:
        if asset["name"] != MANIFEST:
            packages.append(asset)
            continue
        require(not found and signed and asset["state"] == "uploaded" and asset["size"] == len(signed)
                and asset["digest"] == "sha256:" + hashlib.sha256(signed).hexdigest(),
                "The existing update manifest differs from the verified build")
        found = True
    require(sum(a["name"] == "SHA256SUMS" for a in packages) == 1, "Expected exactly one SHA256SUMS in the draft")
    return packages, found


def published_tip(desktop=None):
    """GitHub Latest tracks installers. Include wheel-only releases in the version floor."""
    latest = api("releases/latest")
    if desktop:
        base = "v" + desktop
        require(latest["tag_name"] == base, "The patch must target the current desktop release")
        ref = api("git/ref/tags/" + base)["object"]
        require(ref["type"] == "commit" and ref["sha"] == git("rev-parse", "refs/tags/" + base)
                and ref["sha"] == latest["target_commitish"], "Desktop tag differs from the published commit")
    tip = latest
    page = 1
    while True:
        items = api(f"releases?per_page=100&page={page}")
        for release in items:
            if release["draft"] or release["prerelease"]:
                continue
            if version(release["tag_name"]) > version(tip["tag_name"]):
                tip = release
        if len(items) < 100:
            return tip
        page += 1


def sign_and_publish(tag, sha, run_id, *, desktop=None):
    release = json.loads(run(GH, "release", "view", tag, "--repo", REPO, "--json", "databaseId"))
    endpoint = f"releases/{release['databaseId']}"
    with tempfile.TemporaryDirectory(prefix="bluefold-sign-") as tmp:
        folder = Path(tmp)
        assets, manifest = folder / "assets.json", folder / MANIFEST
        # Get the build record independently of the mutable draft, then compare all
        # six uploaded sizes and digests, including the wheel, before signing.
        (folder / "SHA256SUMS").write_bytes(checksums(run_id, sha))
        draft = api(endpoint)
        existing = next((a for a in draft["assets"] if a["name"] == MANIFEST), None)
        if existing:
            manifest.write_bytes(run(GH, "api", f"repos/{REPO}/releases/assets/{existing['id']}",
                                     "-H", "Accept: application/octet-stream"))
        packages, _ = inspect_draft(draft, tag, sha, manifest.read_bytes() if existing else None)
        assets.write_text(json.dumps(packages))
        check_ref(tag, sha)
        sign = ["node", "desktop/sign-update.cjs", "--dir", folder, "--assets", assets]
        if desktop:
            sign += ["--patch", "--version", tag[1:]]
        if not existing:
            run(*sign, "--key", KEY)
        run(*sign, "--verify")
        if not existing:
            run(GH, "release", "upload", tag, manifest, "--repo", REPO)
        packages, found = inspect_draft(api(endpoint), tag, sha, manifest.read_bytes())
        require(found, "Signed manifest missing")
        assets.write_text(json.dumps(packages))
        run(*sign, "--verify")
        check_ref(tag, sha)
        require(version(published_tip(desktop)["tag_name"]) < version(tag), "Refusing to replace a newer release")
        run(GH, "release", "edit", tag, "--repo", REPO, "--draft=false", "--latest=false" if desktop else "--latest")
        print(f"Published https://github.com/{REPO}/releases/tag/{tag}", flush=True)


def verify_public(tag, sha, pages_sha):
    """Resume the verification for this tag and Pages deployment, never a branch rehearsal."""
    workflow = "verify-release.yml"
    title = f"Verify refs/tags/{tag} for {pages_sha}"

    def matches(item):
        return (item["event"] == "workflow_dispatch" and item["head_sha"] == sha
                and item["head_branch"] == tag and item["head_repository"]["full_name"] == REPO
                and item["path"] == f".github/workflows/{workflow}" and item["display_title"] == title)

    def runs():
        result = api(f"actions/workflows/{workflow}/runs?event=workflow_dispatch&head_sha={sha}&per_page=100")
        return {item["id"]: item for item in result["workflow_runs"] if matches(item)}

    previous = runs()
    run_id = max(previous, default=None)
    if not run_id or (previous[run_id]["status"] == "completed" and previous[run_id]["conclusion"] != "success"):
        try:
            raw = run(GH, "api", f"repos/{REPO}/actions/workflows/{workflow}/dispatches",
                      "--method", "POST", "-H", "X-GitHub-Api-Version: 2026-03-10",
                      "-f", f"ref={tag}", "-f", f"inputs[pages_sha]={pages_sha}")
        except subprocess.SubprocessError:
            # The dispatch can succeed even if the response was lost. Never replay a write blindly.
            raw = None
        run_id = json.loads(raw)["workflow_run_id"] if raw else None
        if not run_id:
            for _ in range(12):
                time.sleep(5)
                new = runs().keys() - previous.keys()
                require(len(new) <= 1, "Ambiguous verification runs. Inspect Actions before resuming.")
                if new:
                    run_id = new.pop()
                    break
    require(type(run_id) is int and run_id > 0, "No verification run found. Inspect Actions and use --resume.")
    url = f"https://github.com/{REPO}/actions/runs/{run_id}"
    print(f"Checking public release and website at {url}", flush=True)
    deadline = time.monotonic() + 1200
    while time.monotonic() < deadline:
        item = api(f"actions/runs/{run_id}")
        require(item["id"] == run_id and matches(item), "Unexpected verification workflow, tag or commit")
        if item["status"] == "completed":
            require(item["conclusion"] == "success", f"Public verification failed. Inspect {url} before resuming.")
            jobs = api(f"actions/runs/{run_id}/jobs")["jobs"]
            require(sorted(j["name"] for j in jobs if j["conclusion"] == "success") == ["downloads", "website"],
                    "Expected successful download and website checks")
            print(f"Verified {tag} downloads, signature and website.", flush=True)
            return
        time.sleep(10)
    raise TimeoutError(f"Verification still pending at {url}. Use --resume to reconnect.")


def deploy(tag, sha, *, verify_locally=False):
    git("fetch", "origin", "gh-pages")
    pages_sha = git("rev-parse", "FETCH_HEAD")
    tree = git("rev-parse", sha + ":site")
    if tree != git("rev-parse", pages_sha + "^{tree}"):
        pages_sha = git("commit-tree", tree, "-p", pages_sha, "-m", "Publish website from " + sha[:8])
        git("push", "origin", pages_sha + ":refs/heads/gh-pages")
    if verify_locally:
        subprocess.run([sys.executable, "checks/verify_release.py", "--site", "--release-sha", sha],
                       check=True, cwd=ROOT)
    else:
        verify_public(tag, sha, pages_sha)


def publish(tag, resume, *, verify_locally=False):
    version(tag)
    feed = json.loads((ROOT / "site/updates.json").read_text())
    base = json.loads((ROOT / "desktop/package.json").read_text())["version"]
    require(tag == "v" + feed["version"] and base == feed["desktop"], "Version mismatch")
    desktop = base if feed["version"] != base else None
    if desktop:
        run(sys.executable, "checks/patch_compat.py", desktop)
    origins = {f"https://github.com/{REPO}.git", f"git@github.com:{REPO}.git"}
    for flags in ([], ["--push"]):
        require(git("remote", "get-url", *flags, "--all", "origin") in origins, "Unexpected release remote")
    sha = git("rev-parse", "HEAD")
    check_ref(tag, sha, new=not resume)
    latest = published_tip(desktop)
    if resume and latest["tag_name"] == tag:
        require(latest["target_commitish"] == sha, "Published release points to another commit")
    else:
        require(version(latest["tag_name"]) < version(tag), "Version must advance")
        require(KEY.is_file() and not KEY.is_symlink() and not KEY.stat().st_mode & 0o077, "Check the local signing key and permissions")
        if not resume:
            print("Pushing", tag, "at", sha, flush=True)
            git("push", "origin", sha + ":refs/tags/" + tag)
        sign_and_publish(tag, sha, wait_for_build(tag, sha), desktop=desktop)
    check_ref(tag, sha)
    deploy(tag, sha, verify_locally=verify_locally)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tag", help="New stable tag, e.g. v0.0.3")
    parser.add_argument("--resume", action="store_true", help="Finish an existing tag at the same commit")
    parser.add_argument("--verify-locally", action="store_true",
                        help="Download all packages and check the site on this machine instead of GitHub Actions.")
    args = parser.parse_args()
    try:
        publish(args.tag, args.resume, verify_locally=args.verify_locally)
    except (OSError, ValueError, KeyError, zipfile.BadZipFile, subprocess.SubprocessError) as error:
        sys.exit(f"Stopped. Check the release state before resuming. {error}")
