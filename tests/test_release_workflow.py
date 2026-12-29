"""Exercise the actual release CLI without publishing, credentials or a network."""

import hashlib
import json
import os
import shutil
import subprocess
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
CLI = ROOT / "checks/ci_release.cjs"
DESKTOP = "0.2.1"
PATCH = "0.2.123"
SUFFIXES = ("mac-arm64.dmg", "mac-x64.dmg", "win-x64.exe", "linux-x64.deb", "linux-x64.AppImage")
DOWNLOAD = "https://github.com/bluefold-ai/bluefold/releases/download/v"
pytestmark = pytest.mark.skipif(not shutil.which("node"), reason="Release checks use Node.js")
requires_hash = pytest.mark.skipif(not shutil.which("sha256sum"), reason="Installer hashes use sha256sum")


@pytest.fixture
def offline(tmp_path, monkeypatch):
    # Keep the CLI's real metadata checks, checksum computation and staging logic.
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("GITHUB_REPOSITORY", "bluefold-ai/bluefold")
    monkeypatch.setenv("GITHUB_EVENT_NAME", "push")
    monkeypatch.setenv("GITHUB_REF", "refs/heads/main")
    monkeypatch.setenv("GITHUB_SHA", "a" * 40)
    monkeypatch.setenv("GITHUB_OUTPUT", str(tmp_path / "out"))
    Path("gh.cjs").write_text("""
const api = require("node:child_process")
const fs = require("node:fs")
const run = api.execFileSync
let draft
api.execFileSync = (cmd, args, opts) => {
  if (cmd === "git") return process.env.GITHUB_SHA
  if (cmd !== "gh") return run(cmd, args, opts)
  if (process.env.LATEST === "unavailable") throw Error("offline")
  if (args[0] === "release" && args[1] === "upload") {
    for (const path of args.slice(5)) {
      const bytes = fs.readFileSync(path)
      const digest = "sha256:" + require("node:crypto").createHash("sha256").update(bytes).digest("hex")
      draft.assets.push({name: require("node:path").basename(path), state: "uploaded", size: bytes.length, digest})
    }
    fs.writeFileSync("draft.json", JSON.stringify(draft))
    return ""
  }
  const path = args[1]
  if (path.includes("/git/ref/")) return JSON.stringify({object: {type: "commit", sha: process.env.GITHUB_SHA}})
  if (path.endsWith("/latest")) return JSON.stringify({tag_name: process.env.LATEST})
  if (path.endsWith("/releases?per_page=100")) return "[]"
  if (path.endsWith("/releases") && args.includes("POST")) draft = {id: 1, assets: [], ...JSON.parse(opts.input)}
  else if (!path.endsWith("/releases/1")) throw Error("Unexpected gh invocation")
  return JSON.stringify(draft)
}
""")


def run(command, *, cli=Path("checks/ci_release.cjs"), fail=False):
    result = subprocess.run(["node", "--require", "./gh.cjs", cli, command], capture_output=True, text=True)
    assert (result.returncode != 0) == fail, result.stderr or result.stdout
    return result.stderr


@pytest.mark.parametrize(("latest", "expected"), [
    ("current", False), ("v0.0.0", True), ("v99.0.0", False), ("unavailable", False),
])
def test_main_prepares_only_an_unpublished_version(offline, monkeypatch, latest, expected):
    # Exercise the repository's own metadata even when the latest version is a patch.
    for name in ("README.md", "pyproject.toml", "bluefold/__init__.py"):
        dest = Path(name)
        dest.parent.mkdir(exist_ok=True)
        shutil.copyfile(ROOT / name, dest)
    feed = json.loads((ROOT / "site/updates.json").read_text())
    version, desktop = feed["version"], feed["desktop"]
    Path("CHANGELOG.md").write_text(f"## {version}\n\nTest release.\n")
    monkeypatch.setenv("LATEST", "v" + version if latest == "current" else latest)
    run("validate", cli=CLI)
    outputs = dict(line.split("=") for line in Path("out").read_text().splitlines())
    assert outputs["build"] == str(expected).lower()
    if expected:
        assert outputs["patch"] == str(version != desktop).lower()
        assert outputs["desktop"] == desktop


def prepare(version):
    """Produce a synthetic checkout with independently versioned installers and wheel."""
    for folder in ("checks", "desktop", "bluefold", "site"):
        Path(folder).mkdir()
    for name in ("checks/ci_release.cjs", "desktop/update-feed.cjs"):
        shutil.copyfile(ROOT / name, name)
    package = {"version": DESKTOP}
    Path("desktop/package.json").write_text(json.dumps(package))
    Path("desktop/package-lock.json").write_text(json.dumps(package | {"packages": {"": package}}))
    Path("desktop/update-runtime.json").write_text('{"runtime": 5}')
    Path("site/updates.json").write_text(json.dumps({"desktop": DESKTOP, "version": version}))
    Path("pyproject.toml").write_text(f'[project]\nversion = "{version}"\n')
    Path("bluefold/__init__.py").write_text(f'__version__ = "{version}"\n')
    Path("CHANGELOG.md").write_text(f"## {version}\n\nTest release.\n")
    table = "| Platform | Installer |\n| --- | --- |\n"
    for suffix in SUFFIXES:
        table += f"| {suffix} | [Package]({DOWNLOAD}{DESKTOP}/Yoomi-{DESKTOP}-{suffix}) |\n"
    Path("README.md").write_text(table + f"\n[Wheel]({DOWNLOAD}{version}/yoomi-{version}-py3-none-any.whl)\n")


def packages(version):
    wheel = Path("incoming/release-wheel") / f"yoomi-{version}-py3-none-any.whl"
    paths = [wheel]
    if version == DESKTOP:
        paths.extend(Path("incoming/client-" + suffix.split("-")[0]) / f"Yoomi-{version}-{suffix}" for suffix in SUFFIXES)
    for file in paths:
        file.parent.mkdir(parents=True, exist_ok=True)
        file.write_bytes(file.name.encode())
    return paths


@pytest.mark.parametrize("version", [DESKTOP, PATCH])
def test_validate_build_mode(offline, monkeypatch, version):
    prepare(version)
    monkeypatch.setenv("LATEST", "v0.2.0" if version == DESKTOP else "v" + DESKTOP)
    run("validate")
    outputs = dict(line.split("=") for line in Path("out").read_text().splitlines())
    assert outputs == {"build": "true", "desktop": DESKTOP, "patch": str(version == PATCH).lower()}


@pytest.mark.parametrize("version", ["0.2.0", "0.3.0", "1.2.3"])
def test_patch_must_advance_in_same_series(offline, monkeypatch, version):
    prepare(version)
    monkeypatch.setenv("GITHUB_EVENT_NAME", "workflow_dispatch")
    assert "must advance the patch number" in run("validate", fail=True)


@pytest.mark.parametrize(("filename", "old", "new"), [
    ("site/updates.json", "}", ', "url": "external"}'),
    ("site/updates.json", "}", "}" + " " * 1024),
    ("desktop/update-runtime.json", "5", "4"),
    ("desktop/package.json", DESKTOP, PATCH),
    ("desktop/package-lock.json", DESKTOP, PATCH),
    ("bluefold/__init__.py", PATCH, DESKTOP),
    ("pyproject.toml", PATCH, DESKTOP),
    ("CHANGELOG.md", PATCH, DESKTOP),
    ("README.md", f"v{DESKTOP}/Yoomi-{DESKTOP}-{SUFFIXES[0]}", f"v{PATCH}/Yoomi-{DESKTOP}-{SUFFIXES[0]}"),
    ("README.md", f"v{PATCH}/yoomi-{PATCH}-py3-none-any.whl", f"v{DESKTOP}/yoomi-{PATCH}-py3-none-any.whl"),
])
def test_patch_metadata_must_match_both_versions(offline, monkeypatch, filename, old, new):
    prepare(PATCH)
    monkeypatch.setenv("GITHUB_EVENT_NAME", "workflow_dispatch")
    path = Path(filename)
    text = path.read_text()
    assert old in text
    path.write_text(text.replace(old, new))
    assert "AssertionError" in run("validate", fail=True)
    assert not Path("out").exists()


@requires_hash
@pytest.mark.parametrize("version, flat", [(DESKTOP, False), (PATCH, False), (PATCH, True)])
def test_promotion_rehashes_exact_packages_and_stages_only_those_files(offline, monkeypatch, version, flat):
    prepare(version)
    paths = packages(version)
    if flat:
        folder = paths[0].parent
        paths[0] = paths[0].rename(folder.parent / paths[0].name)
        folder.rmdir()
    run("checksums")
    sums = Path("SHA256SUMS")
    assert sums.read_text().splitlines() == [hashlib.sha256(p.read_bytes()).hexdigest() + "  " + p.name for p in paths]
    trusted = Path("incoming/release-checksums")
    trusted.mkdir()
    sums.rename(trusted / sums)
    run("verify")
    monkeypatch.setenv("GITHUB_REF", "refs/tags/v" + version)
    run("draft")
    draft = json.loads(Path("draft.json").read_text())
    assert draft["draft"] and draft["tag_name"] == "v" + version
    assert draft["target_commitish"] == os.environ["GITHUB_SHA"]
    assert {a["name"] for a in draft["assets"]} == {p.name for p in paths} | {"SHA256SUMS"}
    assert DOWNLOAD + DESKTOP + "/Yoomi-" in draft["body"]
    assert DOWNLOAD + version + "/yoomi-" in draft["body"]
    assert ("Settings" in draft["body"]) == (version == PATCH)
    paths[-1].write_bytes(b"replaced")
    assert "Packages differ" in run("verify", fail=True)
    assert "Packages differ" in run("draft", fail=True)


@requires_hash
def test_patch_rejects_duplicate_flat_and_nested_wheel(offline):
    prepare(PATCH)
    wheel, = packages(PATCH)
    shutil.copy(wheel, "incoming")
    assert "duplicate package" in run("checksums", fail=True)
    assert not Path("SHA256SUMS").exists()


@requires_hash
@pytest.mark.parametrize("version", [DESKTOP, PATCH])
def test_reject_package_set_for_other_build_mode(offline, version):
    prepare(version)
    packages(version)
    if version == PATCH:
        extra = Path("incoming/client-mac-arm64")
        extra.mkdir()
        (extra / f"Yoomi-{DESKTOP}-mac-arm64.dmg").write_bytes(b"unwanted installer")
    else:
        for directory in Path("incoming").glob("client-*"):
            shutil.rmtree(directory)
    assert "AssertionError" in run("checksums", fail=True)
    assert not Path("SHA256SUMS").exists()


def test_parallel_jobs_cover_each_offline_browser_suite_once():
    checks = yaml.safe_load((ROOT / ".github/workflows/checks.yml").read_text())
    strategy = checks["jobs"]["ui-smoke"]["strategy"]
    assert strategy["fail-fast"] is False
    groups = strategy["matrix"]["include"]
    assert len(groups) > 1 and all(group["suites"].split() for group in groups)
    suites = [name for group in groups for name in group["suites"].split()]
    # clicks.mjs trains a real model and requires a local GPU and model weights.
    expected = [path.stem for path in (ROOT / "ui").glob("*.mjs")
                if path.name != "clicks.mjs" and 'from "playwright"' in path.read_text(encoding="utf-8")]
    assert sorted(suites) == sorted(expected)


def test_ui_smoke_installs_the_dev_dependencies_used_by_training_fixtures():
    job = yaml.safe_load((ROOT / ".github/workflows/checks.yml").read_text())["jobs"]["ui-smoke"]
    assert any('.venv/bin/python -m pip install -q -e ".[dev]"' in step.get("run", "") for step in job["steps"])


def test_pr_consumers_replace_the_checkout_with_the_same_fresh_window():
    jobs = yaml.safe_load((ROOT / ".github/workflows/checks.yml").read_text())["jobs"]
    pr = jobs["pr-window"]
    assert pr["if"] == "github.event_name == 'pull_request'"
    assert jobs["window"]["if"] == "github.event_name != 'pull_request'"
    assert pr["steps"][:4] == jobs["window"]["steps"][:4]
    build, = [s["run"] for s in pr["steps"] if "npm run build" in s.get("run", "")]
    assert "npm run notices" in build
    upload = pr["steps"][-1]
    assert upload["uses"].startswith("actions/upload-artifact@")
    assert upload["with"]["path"] == "bluefold/web/" and not upload["with"]["include-hidden-files"]
    assert upload["with"]["if-no-files-found"] == "error"
    for name in ("tests", "package", "ui-smoke"):
        job = jobs[name]
        assert job["needs"] == "pr-window"
        assert "github.event_name != 'pull_request' || needs.pr-window.result == 'success'" in job["if"]
        checkout, clear, download = job["steps"][:3]
        assert checkout["uses"].startswith("actions/checkout@")
        assert clear["if"] == download["if"] == pr["if"]
        assert clear["run"] == "rm -rf bluefold/web"
        assert download["uses"].startswith("actions/download-artifact@")
        assert download["with"] == {"name": upload["with"]["name"], "path": "bluefold/web/"}


@pytest.mark.skipif(not shutil.which("bash") or not shutil.which("git"), reason="Workflow runs in Bash with Git")
def test_only_pr_builds_tolerate_uncommitted_window_files(tmp_path):
    jobs = yaml.safe_load((ROOT / ".github/workflows/checks.yml").read_text())["jobs"]
    repo = tmp_path / "repo"
    subprocess.run(["git", "init", "-q", repo], check=True)

    def clean(name):
        script, = [s["run"] for s in jobs[name]["steps"] if "git status" in s.get("run", "")]
        return subprocess.run(["bash", "-e", "-c", script], cwd=repo).returncode == 0

    web = repo / "bluefold/web"
    web.mkdir(parents=True)
    (web / "index.html").write_text("rebuilt")
    assert clean("pr-window")
    assert not clean("window")
    (repo / "THIRD_PARTY_NOTICES.md").write_text("license change")
    assert not clean("pr-window")
