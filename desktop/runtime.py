"""Build the desktop sidecar on its target OS with Python 3.11.4+ and uv.

    uv run --no-project python desktop/runtime.py desktop/runtime

Use an empty output directory. Launch bin/python3 (python.exe on Windows)
with -I -B -m bluefold.desktop, or -I -B -m yoomi for the command line.
No virtual environment or system Python is needed.
"""

import argparse
import csv
import hashlib
import json
import os
import platform
import shutil
import subprocess
import tarfile
import tempfile
import urllib.request
from importlib.metadata import distributions
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
WINDOWS = os.name == "nt"
PYTHON = "python.exe" if WINDOWS else "bin/python3"
BIN = "Scripts" if WINDOWS else "bin"
SITE = "Lib/site-packages" if WINDOWS else "lib/python3.12/site-packages"

# Use the original relocatable files. A managed installation rewrites libpython
# and sysconfig with the machine's install path. Digests from the release's SHA256SUMS.
RELEASE = "20261215"
CPYTHON = "3.12.16"
DIGEST = {
    "aarch64-apple-darwin": "608715a9847420a9928bdf8d2fb8138b85fdd688880a5f957c25513160597255",
    "x86_64-apple-darwin": "c6383b7e07bfda82bde259e716b1a66b57e794601bc883c4a60a14d5685fa995",
    "aarch64-pc-windows-msvc": "64477f2573a4acc1c61310ea50e5d02320da04c0529a61e1f93bc52325b53fcc",
    "x86_64-pc-windows-msvc": "51ce1061f62891598a63d3adefd55d4e6381ac82f2d2dbc7fe352511789831da",
    "aarch64-unknown-linux-gnu": "377068f63325422b75679c9c1b3f9a73d5630ea545b289cfe4bc6b969dfd1c20",
    "x86_64-unknown-linux-gnu": "482ab7e324d42b0701f9ae88a8a86e9591b84a9a89d69e91d760796474609aad",
}
# PyPI publishes macOS arm64 wheels only for this release. Pin the upstream
# source for Intel Macs so all installers carry the same Python dependencies.
CRYPTO_VERSION = "51.0.1"
CRYPTO_SOURCE = ("https://files.pythonhosted.org/packages/e5/a7/"
                 "3c9b78fd33e9c264b88fb9233dba784eb3516c892386b404f93e4cb5c68b/"
                 f"cryptography-{CRYPTO_VERSION}.tar.gz")
CRYPTO_SHA256 = "1f763c5bcb70bd3edcf94ba085ea576de3e1f8ca77703b7c06838a67762d7483"
CONSTRAINTS = f"""\
annotated-types==0.8.0
backports-zstd==1.9.0
cffi==2.1.1
cryptography=={CRYPTO_VERSION}
jinja2==3.1.6
markupsafe==3.0.4
opentelemetry-proto==1.46.2
protobuf==7.37.1
pycparser==3.13
pydantic==2.14.4
pydantic-core==2.50.5
pyjwt==2.16.0
pyyaml==6.0.5
typing-extensions==4.16.0
typing-inspection==0.4.5
uv==0.14.0
"""


def python_archive(work, url, digest, filename="python.tar.gz"):
    """Verify the exact archive we unpack, including downloads restored by CI."""
    archive = work / filename
    cache = os.getenv("BLUEFOLD_PYTHON_CACHE")
    cached = Path(cache) / (digest + ".tar.gz") if cache else None

    def matches():
        with archive.open("rb") as f:
            return hashlib.file_digest(f, "sha256").hexdigest() == digest

    if cached and not cached.is_symlink() and cached.is_file():
        shutil.copyfile(cached, archive)
        if matches():
            return archive
    request = urllib.request.Request(url, headers={"User-Agent": "Yoomi-desktop"})
    with urllib.request.urlopen(request, timeout=120) as response, archive.open("wb") as out:
        shutil.copyfileobj(response, out)
    if not matches():
        raise SystemExit("The downloaded archive does not match the release checksum")
    if cached:
        cached.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=cached.parent) as tmp:
            staged = Path(tmp) / cached.name
            shutil.copyfile(archive, staged)
            staged.replace(cached)
    return archive


def unpack(work):
    machine = platform.machine().lower()
    arch = {"amd64": "x86_64", "arm64": "aarch64"}.get(machine, machine)
    system = {"Darwin": "apple-darwin", "Windows": "pc-windows-msvc", "Linux": "unknown-linux-gnu"}
    target = f"{arch}-{system.get(platform.system(), 'unknown')}"
    if target not in DIGEST:
        raise SystemExit(f"No desktop Python for {target}")
    name = f"cpython-{CPYTHON}%2B{RELEASE}-{target}-install_only_stripped.tar.gz"
    url = f"https://github.com/astral-sh/python-build-standalone/releases/download/{RELEASE}/{name}"
    archive = python_archive(work, url, DIGEST[target])
    with tarfile.open(archive) as bundle:
        bundle.extractall(work, filter="data")
    return {"python": CPYTHON, "target": target, "source": url, "sha256": DIGEST[target]}


def prepare(runtime, manifest):
    # Console launchers embed the absolute build path, including the Windows exe.
    scripts = runtime / BIN
    # Keep the legacy command available to existing jobs after an upgrade.
    launchers = {}
    for command in ("yoomi", "bluefold"):
        if WINDOWS:
            (scripts / f"{command}.exe").unlink()
            (scripts / f"{command}.cmd").write_text(f'@"%~dp0..\\python.exe" -I -B -m {command} %*\n', encoding="ascii")
            launchers[f"{command}.exe"] = f"{command}.cmd"
        else:
            (scripts / command).write_text(f'#!/bin/sh\nexec "$(dirname "$0")/python3" -I -B -m {command} "$@"\n', encoding="ascii")
            launchers[command] = command

    # Keep all bundled licence files. Drop local wheel locations and timestamps.
    site = runtime / SITE
    for info in site.glob("*.dist-info"):
        record = info / "RECORD"
        rows = []
        for row in csv.reader(record.read_text(encoding="utf-8").splitlines()):
            path = Path(row[0])
            if path.name in {"uv_cache.json", "direct_url.json"}:
                (info / path.name).unlink(missing_ok=True)
                continue
            if path.name in launchers:
                row = [path.with_name(launchers[path.name]).as_posix(), "", ""]
            rows.append(row)
        with record.open("w", encoding="utf-8", newline="") as f:
            csv.writer(f).writerows(rows)
    for cache in runtime.rglob("__pycache__"):
        shutil.rmtree(cache)
    # An unpacked app may be copied by an installer that does not preserve links.
    for link in runtime.rglob("*"):
        if link.is_symlink():
            source = link.resolve(strict=True)
            if not source.is_relative_to(runtime) or not source.is_file():
                raise SystemExit(f"Unexpected Python link: {link.name}")
            link.unlink()
            shutil.copy2(source, link)
    manifest["packages"] = dict(sorted((d.name, d.version) for d in distributions(path=[str(site)])))
    manifest["licenses"] = sorted(
        p.relative_to(runtime).as_posix() for p in runtime.rglob("*")
        if p.is_file() and ("licenses" in p.relative_to(runtime).parts or p.name.lower().startswith("license"))
    )
    (runtime / "bluefold-runtime.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")


def intel_crypto_wheel(work, python, uv):
    source = python_archive(work, CRYPTO_SOURCE, CRYPTO_SHA256, f"cryptography-{CRYPTO_VERSION}.tar.gz")
    openssl = subprocess.check_output(["brew", "--prefix", "openssl@3"], text=True).strip()
    # The installed app must not load OpenSSL from the build machine's Homebrew prefix.
    env = {**os.environ, "OPENSSL_DIR": openssl, "OPENSSL_STATIC": "1"}
    wheels = work / "wheels"
    subprocess.run([*uv, "build", "--wheel", "--python", python, "-o", wheels, source],
                   env=env, cwd=work, check=True)
    (wheel,) = wheels.glob(f"cryptography-{CRYPTO_VERSION}-*.whl")
    return wheel.relative_to(work)


def build(output):
    if output.is_symlink() or (output.exists() and (not output.is_dir() or any(output.iterdir()))):
        raise SystemExit(f"Choose a new or empty directory: {output}")
    output = output.resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
        work = Path(tmp)
        manifest = unpack(work)
        runtime = work / "python"
        python = runtime / PYTHON
        uv = ["uv", "--no-config", "--no-python-downloads"]
        wheels = work / "wheels"
        constraints = work / "constraints.txt"
        constraints.write_text(CONSTRAINTS, encoding="ascii")
        subprocess.run([*uv, "build", "--wheel", "--python", python, "-o", wheels, ROOT], cwd=work, check=True)
        (wheel,) = wheels.glob("yoomi-*.whl")
        packages = [wheel.relative_to(work)]
        if manifest["target"] == "x86_64-apple-darwin":
            packages.append(intel_crypto_wheel(work, python, uv))
        # Older uv versions split absolute constraint filenames at spaces.
        subprocess.run([*uv, "pip", "install", "--python", python, "--link-mode", "copy",
                        "--only-binary", ":all:", "-c", constraints.name, *packages], cwd=work, check=True)
        subprocess.run([*uv, "pip", "check", "--python", python], cwd=work, check=True)
        prepare(runtime, manifest)

        # Exercise a path containing spaces, away from the checkout and user packages.
        moved = runtime.rename(work / "Yoomi Runtime")
        env = {**os.environ, "BLUEFOLD_HOME": str(work / "home"), "UV_OFFLINE": "1"}
        run = [moved / PYTHON, "-I", "-B"]
        check = """import sys, pathlib, ssl, sqlite3, backports.zstd, bluefold.desktop, yoomi
from importlib.metadata import version
from bluefold.engine.tools import uv
from bluefold.agent_ingest import binary_supported
from cryptography.hazmat.bindings import _rust
import jwt
assert "RS256" in jwt.algorithms.get_default_algorithms()
assert binary_supported()
root = pathlib.Path(sys.argv[1])
assert pathlib.Path(sys.prefix).samefile(root)
assert version("yoomi") == yoomi.__version__ == bluefold.__version__
assert pathlib.Path(bluefold.__file__).resolve().is_relative_to(root)
assert pathlib.Path(uv()).samefile(sys.argv[2])
assert (pathlib.Path(bluefold.__file__).parent / "web/index.html").is_file()
"""
        binary = moved / BIN / ("uv.exe" if WINDOWS else "uv")
        subprocess.run([*run, "-c", check, moved, binary], cwd=work, env=env, check=True)
        if manifest["target"] == "x86_64-apple-darwin":
            (extension,) = (moved / SITE / "cryptography/hazmat/bindings").glob("_rust*.so")
            linked = subprocess.check_output(["otool", "-L", extension], text=True)
            if any(name in linked for name in ("libssl.", "libcrypto.")):
                raise SystemExit("The Intel extension must statically link OpenSSL")
        for command in ("yoomi", "bluefold"):
            subprocess.run([*run, "-m", command, "--version"], cwd=work, env=env, check=True)
        subprocess.run([binary, "--version"], cwd=work, env=env, check=True)
        if output.exists():
            output.rmdir()
        moved.rename(output)
    print(f"Built {output / PYTHON}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    build(parser.parse_args().output)
