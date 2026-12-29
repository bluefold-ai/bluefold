"""Check a wheel-only update against the full desktop installed by its users."""

import argparse
import hashlib
import json
import os
import re
import runpy
import subprocess
import sys
import tempfile
import tomllib
import zipfile
from email.parser import BytesParser
from pathlib import Path


def git(*args):
    return subprocess.check_output(["git", *args], text=True).strip()


def version(value):
    if not isinstance(value, str) or not re.fullmatch(r"(?:0|[1-9][0-9]*)(?:\.(?:0|[1-9][0-9]*)){2}", value):
        raise ValueError("Expected a stable X.Y.Z version")
    return tuple(map(int, value.split(".")))


def check_base(desktop):
    base = version(desktop)
    feed = json.loads(Path("site/updates.json").read_bytes())
    patch = feed["version"]
    target = version(patch)
    if feed["desktop"] != desktop or target[:2] != base[:2] or target <= base:
        raise ValueError("Expected a newer patch of the selected desktop version")

    # Resolve the exact tag, never a branch with a similar name.
    commit = git("rev-parse", "--verify", f"refs/tags/v{desktop}^{{commit}}")
    if subprocess.run(["git", "merge-base", "--is-ancestor", commit, "HEAD"]).returncode:
        raise ValueError("The desktop release is not an ancestor of this patch")
    previous = json.loads(git("show", commit + ":site/updates.json"))
    if previous.get("desktop") != desktop or previous.get("version") != desktop:
        raise ValueError("The base tag must be a full desktop release")

    changed = git("diff", "--no-renames", "--name-only", commit, "--", "desktop",
                  ":(exclude)desktop/*.test.cjs", ":(exclude)desktop/test.cjs", ":(exclude)desktop/test_wsl.py")
    if changed:
        raise ValueError("Desktop changes require a full release:\n" + changed)
    runtime = json.loads(Path("desktop/update-runtime.json").read_bytes())["runtime"]
    if type(runtime) is not int or runtime < 5 or json.loads(Path("desktop/package.json").read_bytes())["version"] != desktop:
        raise ValueError("The base desktop must support wheel-only updates")

    before = tomllib.loads(git("show", commit + ":pyproject.toml"))
    after = tomllib.loads(Path("pyproject.toml").read_text(encoding="utf-8"))
    if before["project"].pop("version") != desktop or after["project"].pop("version") != patch:
        raise ValueError("The Python package versions must match their release versions")
    if before != after:
        raise ValueError("Changes to dependencies or packaging require a full release")
    init = Path("bluefold/__init__.py").read_text(encoding="utf-8")
    if f'__version__ = "{patch}"' not in init.splitlines():
        raise ValueError("The Loopomi source version differs from the patch version")
    return patch


def check_wheel(wheel, patch):
    if wheel.name != f"loopomi-{patch}-py3-none-any.whl" or not wheel.is_file() or wheel.is_symlink():
        raise ValueError("Expected the release's universal Python wheel")
    launcher = runpy.run_path("desktop/launch-update.py")
    with wheel.open("rb") as f:
        digest = hashlib.file_digest(f, "sha256").hexdigest()
    files = launcher["contents"](wheel, digest, patch)
    info = Path(f"loopomi-{patch}.dist-info")
    metadata = BytesParser().parsebytes(files[info / "METADATA"], headersonly=True)
    tags = BytesParser().parsebytes(files[info / "WHEEL"], headersonly=True)
    if (metadata["Name"] != "loopomi" or metadata["Version"] != patch
            or tags["Root-Is-Purelib"] != "true" or tags.get_all("Tag") != ["py3-none-any"]):
        raise ValueError("Invalid patch wheel metadata")

    # Include the built UI in this check. No additional or missing modules.
    expected = {Path(p) for p in git("ls-tree", "-r", "--name-only", "-z", "HEAD", "--", "bluefold", "loopomi").split("\0") if p}
    if expected != {p for p in files if p.parts[0] in ("bluefold", "loopomi")}:
        raise ValueError("The patch package file list differs from the checkout")
    for path in expected:
        if path.suffix.lower() in {".pyd", ".dll", ".dylib", ".so", ".exe"}:
            raise ValueError(f"Native code requires a full release: {path}")
        if path.read_bytes() != files[path]:
            raise ValueError(f"The patch wheel differs from the checkout: {path}")

    # The real desktop entry point checks the version and module location.
    # Closing stdin ends the isolated service immediately after its handshake.
    with tempfile.TemporaryDirectory() as tmp:
        env = {**os.environ, "HOME": tmp, "BLUEFOLD_HOME": str(Path(tmp) / "profile")}
        result = subprocess.run([sys.executable, "-I", "-B", Path("desktop/launch-update.py").resolve(),
                                 wheel.resolve(), digest, patch, Path(tmp) / "packages"],
                                cwd=tmp, env=env, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, check=True, timeout=30)
        hello = json.loads(result.stdout)
        if (hello.get("owned") is not True or hello.get("version") != patch
                or not hello.get("url", "").startswith("http://127.0.0.1:")):
            raise ValueError("The updated service did not start on the expected version")
    print(f"Verified {wheel.name} · SHA-256 {digest}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("desktop", help="Version of the full desktop release")
    parser.add_argument("--wheel", type=Path)
    args = parser.parse_args()
    patch = check_base(args.desktop)
    if args.wheel:
        if sys.version_info[:2] != (3, 12):
            raise ValueError("Test the wheel with the desktop Python version (3.12)")
        check_wheel(args.wheel, patch)
    print(f"Patch {patch} is compatible with desktop {args.desktop}")


if __name__ == "__main__":
    try:
        main()
    except (KeyError, OSError, ValueError, zipfile.BadZipFile, subprocess.SubprocessError) as error:
        sys.exit(f"Patch check failed: {error}")
