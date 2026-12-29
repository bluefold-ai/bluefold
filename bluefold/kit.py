"""Bring Loopomi, its tools and models to a computer without internet, on a USB drive or in any other folder.

`pack` makes the folder on a computer with internet. On the other one, which has to be of the same kind, install.sh in
that folder installs everything and downloads nothing. The folder holds plain files only, because many drives keep no
links and no marks for programs. Packages are checked against the same hashes as in a normal install, models against the
hashes from when they were packed.
"""

import base64
import contextlib
import hashlib
import json
import os
import shutil
import subprocess
import urllib.parse
import uuid
import zipfile
from importlib import metadata
from pathlib import Path

from . import __version__
from .begin import follow
from .engine import Problem, models, tasks, tools
from .engine.files import (
    disk_size,
    home,
    human,
    locked,
    now,
    read_json,
    sha,
    write,
    write_json,
)

tasks.WORK["pack"] = tasks.WORK["unpack"] = __name__
FORMAT = "bluefold-kit-1"
PIP = "pip==26.3.1"  # uv has no command that only downloads packages

INSTALL = """#!/bin/sh
# Installs Loopomi, its tools and its models from this folder. Nothing is downloaded.
set -eu
here=$(cd "$(dirname "$0")" && pwd)
if [ "$(uname -s) $(uname -m)" != "@KIND@" ]; then
  echo "This kit was made for @KIND@, and this computer is $(uname -s) $(uname -m)." >&2
  exit 1
fi
temp=$(mktemp -d)
trap 'rm -rf "$temp"' EXIT
cp "$here/uv" "$temp/uv"
chmod +x "$temp/uv"
export UV_CACHE_DIR="$temp/cache" UV_NO_PROGRESS=1 UV_NO_CONFIG=1
"$temp/uv" python install --no-bin --mirror "file://$here/python" @PYTHON@
"$temp/uv" tool install --offline --no-index --find-links "$here/wheels" --managed-python --python @PYTHON@ --force "loopomi==@VERSION@"
loopomi="$("$temp/uv" tool dir --bin)/loopomi"
"$loopomi" unpack "$here"
echo "Start Loopomi with: $loopomi"
"""

README = """Loopomi @VERSION@ for a computer without internet

This folder is for @SYSTEM@. Copy it to the other computer, open a terminal there and run:

  sh install.sh

It installs Loopomi and what is listed in kit.json, and downloads nothing.
A drive formatted as FAT32 cannot hold files over 4 GB. exFAT can.
"""


def kind():
    system, chip, _ = tools.computer()
    return f"{system} {chip}"


def pack(folder, tools_, models_):
    """Say at once what cannot be packed, and leave the slow part to the task."""
    folder = Path(folder).expanduser().absolute()
    if folder.exists() and (not folder.is_dir() or any(p.name != ".DS_Store" for p in folder.iterdir())):
        raise Problem(f"{folder} is not empty. Choose a new folder")
    for tool in tools_:
        if why := tools.can_run(tool):
            raise Problem(why, "not_supported")
        if parts := tools.TOOLS[tool].get("source"):
            raise Problem(f"{tools.TOOLS[tool]['name']} cannot go into a kit. Some of its packages only exist as source code: {', '.join(parts)}. Choose another tool", "not_supported")
    wanted = []
    for text in models_:
        name, _, revision = text.partition("@")
        if not models.KNOWN.fullmatch(name) or ".." in name:
            raise Problem(f"Not a model name: {name}")
        if not revision:
            here = [m for m in models.listing() if m["name"] == name]
            revision = here[0]["revision"] if len(here) == 1 else models.info(name)["revision"]
        wanted.append([name, models.checked_revision(revision)])
    return tasks.begin("pack", dict(folder=str(folder), tools=list(tools_), models=models_), dict(what="pack", folder=str(folder), tools_=list(tools_), models_=wanted), id=f"pack-{uuid.uuid4().hex[:8]}")


def unpack(folder):
    folder = Path(folder).expanduser().absolute()
    made = read_json(folder / "kit.json")
    if not made or made.get("format") != FORMAT:
        raise Problem(f"{folder} holds no complete Loopomi kit", "not_found")
    if made["computer"] != kind():
        raise Problem(f"This kit was made for {made['computer']}, and this computer is {kind()}", "not_supported")
    for t in made["tools"]:
        if t["lock"] != sha(tools.lock(t["tool"])):
            raise Problem(f"This kit was made with Loopomi {made['bluefold']}, which uses other packages. Install Loopomi from the kit as well: sh install.sh", "changed")
        if why := tools.can_run(t["tool"]):
            raise Problem(why, "not_supported")
    return tasks.begin("unpack", dict(folder=str(folder)), dict(what="unpack", folder=str(folder)), id=f"unpack-{uuid.uuid4().hex[:8]}")


def work(task, what, **args):
    return (packing if what == "pack" else unpacking)(task, **args)


def packing(task, folder, tools_, models_):
    folder = Path(folder)
    downloads = home() / "cache" / task.id
    env = {k: v for k, v in os.environ.items() if not k.startswith(("VIRTUAL_ENV", "PYTHON", "PIP_"))} | dict(UV_CACHE_DIR=str(downloads), UV_NO_PROGRESS="1")
    made_folder = not folder.exists()
    try:
        folder.mkdir(parents=True, exist_ok=True)
        found = []
        for name, revision in models_:
            if not models.find_model(name, revision)[2]:
                follow(task, models.download(name, revision))
            found.append(pack_model(task, folder, name, revision))
        task.tell("Downloading Python")
        bring_python(task, folder / "python", env)
        shutil.copyfile(tools.uv(), folder / "uv")
        (folder / "uv").chmod(0o755)
        wheels = folder / "wheels"
        wheels.mkdir()
        task.tell("Downloading the packages of Loopomi")
        fetch_wheels(task, wheels, [str(own_wheel(wheels))], env, "Loopomi")
        for tool in tools_:
            task.tell(f"Downloading the packages of {tools.TOOLS[tool]['name']}")
            fetch_wheels(task, wheels, ["--require-hashes", "--no-deps", "-r", str(tools.lock(tool))], env, tools.TOOLS[tool]["name"])
        for name, text in (("install.sh", INSTALL), ("README.txt", README)):
            for old, new in (("@KIND@", kind()), ("@SYSTEM@", kind().replace("Darwin arm64", "Macs with Apple silicon")), ("@PYTHON@", tools.PYTHON), ("@VERSION@", __version__)):
                text = text.replace(old, new)
            write(folder / name, text)
        (folder / "install.sh").chmod(0o755)
        made = dict(format=FORMAT, createdAt=now(), bluefold=__version__, computer=kind(), python=tools.PYTHON,
                    tools=[dict(tool=t, version=tools.TOOLS[t]["version"], lock=sha(tools.lock(t))) for t in tools_], models=found)  # fmt: skip
        write_json(folder / "kit.json", made)  # last, so a folder without it is not complete
    except BaseException:
        for path in [folder] if made_folder else list(folder.iterdir()):
            shutil.rmtree(path, ignore_errors=True) if path.is_dir() else path.unlink(missing_ok=True)
        raise
    finally:
        shutil.rmtree(downloads, ignore_errors=True)
    return dict(folder=str(folder), size=disk_size(folder), tools=[t["tool"] for t in made["tools"]], models=[m["name"] for m in found], computer=made["computer"])


def copy(source, target, check):
    """Copy one file and give its hash."""
    h = hashlib.sha256()
    with source.open("rb") as a, target.open("wb") as b:
        while part := a.read(1 << 20):
            h.update(part)
            b.write(part)
            check()
    return h.hexdigest()


def pack_model(task, folder, name, revision):
    source = models.here(name, revision)[2]
    place = f"models/{name.replace('/', '--')}/{revision}"
    (folder / place).mkdir(parents=True)
    files = {}
    for f in sorted(source.iterdir()):
        if f.is_file() and models.WANTED.fullmatch(f.name):
            task.tell(f"Copying {f.name} of {name}")
            files[f.name] = copy(f, folder / place / f.name, task.check)
    about = models.describe(name, revision, source, "")
    return dict(name=name, revision=revision, license=about["license"], folder=place, files=files)


def bring_python(task, folder, env):
    """The archive that `uv python install` takes from this folder instead of the internet.
    https://docs.astral.sh/uv/reference/environment/#uv_python_install_mirror"""
    out = subprocess.run([tools.uv(), "python", "list", tools.PYTHON, "--only-downloads", "--show-urls", "--output-format", "json"], capture_output=True, text=True, env=env, timeout=60)
    found = next((p["url"] for p in json.loads(out.stdout or "[]") if p["implementation"] == "cpython" and p["variant"] == "default"), None)
    if not found:
        raise Problem("uv offers no Python for this computer", "tool_failed", detail=out.stderr[-1500:])
    release, name = map(urllib.parse.unquote, found.split("/")[-2:])
    target = folder / release / name
    target.parent.mkdir(parents=True)

    def parts():
        with models.fetch(found, page=found) as answer:
            while part := answer.read(1 << 18):
                yield part

    with target.open("wb") as f:
        for part in models.aside(task, parts):
            f.write(part)


def fetch_wheels(task, folder, what, env, name):
    """https://pip.pypa.io/en/stable/cli/pip_download/"""
    count = len(list(folder.iterdir()))

    def line(text):
        if text.startswith("Saved "):
            task.tell(f"Downloading the packages of {name}, {len(list(folder.iterdir())) - count} so far")

    command = [tools.uv(), "run", "--no-project", "--isolated", "--python", tools.PYTHON, "--with", PIP, "python", "-m", "pip", "download"]
    code, last = task.run([*command, "--disable-pip-version-check", "--no-input", "--no-cache-dir", "--progress-bar", "off", "--only-binary", ":all:", "--dest", str(folder), *what], line, env=env)
    if code:
        raise tools.install_problem(name, last)


def own_wheel(folder):
    """Loopomi itself as a package, made from the files that are running now.
    https://packaging.python.org/en/latest/specifications/binary-distribution-format/"""
    dist, rows = metadata.distribution("loopomi"), []
    info = f"loopomi-{dist.version}.dist-info"
    target = folder / f"loopomi-{dist.version}-py3-none-any.whl"
    with zipfile.ZipFile(target, "w", zipfile.ZIP_DEFLATED) as z:

        def put(name, data):
            z.writestr(name, data)
            rows.append(f"{name},sha256={base64.urlsafe_b64encode(hashlib.sha256(data).digest()).rstrip(b'=').decode()},{len(data)}")

        root = Path(__file__).parent.parent
        for package in ("bluefold", "loopomi"):
            for f in sorted((root / package).rglob("*")):
                if f.is_file() and "__pycache__" not in f.parts and f.name != ".DS_Store":
                    put(f.relative_to(root).as_posix(), f.read_bytes())
        licenses = [f"licenses/{name}" for name in dist.metadata.get_all("License-File") or []]
        for name in ("METADATA", "entry_points.txt", *licenses):
            if (text := dist.read_text(name)) is not None:
                put(f"{info}/{name}", text.encode())
        put(f"{info}/WHEEL", b"Wheel-Version: 1.0\nGenerator: loopomi\nRoot-Is-Purelib: true\nTag: py3-none-any\n")
        z.writestr(f"{info}/RECORD", "\n".join([*rows, f"{info}/RECORD,,"]) + "\n")
    return target


def unpacking(task, folder):
    folder = Path(folder)
    made = read_json(folder / "kit.json")
    needed = sum((folder / m["folder"] / f).stat().st_size for m in made["models"] for f in m["files"])
    if needed > (free := shutil.disk_usage(models.existing(home())).free):
        raise Problem(f"Not enough free space: the models need {human(needed)}, and {human(free)} is free", "no_space")
    # The installs below are tasks of their own, and inherit these.
    os.environ.update(UV_FIND_LINKS=str(folder / "wheels"), UV_NO_CONFIG="1")
    if made["tools"] and subprocess.run([tools.uv(), "python", "find", "--offline", made["python"]], capture_output=True, timeout=60).returncode:
        task.tell("Installing Python")
        code, last = task.run([tools.uv(), "python", "install", "--no-bin", "--mirror", (folder / "python").as_uri(), made["python"]])
        if code:
            raise Problem("Python could not be installed from the kit", "tool_failed", detail="\n".join(last)[-1500:])
    os.environ["UV_OFFLINE"] = "1"
    for t in made["tools"]:
        if not tools.ready(t["tool"]):
            follow(task, tools.install(t["tool"]))
    for m in made["models"]:
        unpack_model(task, folder, m)
    return dict(folder=str(folder), tools=[t["tool"] for t in made["tools"]], models=[m["name"] for m in made["models"]])


def unpack_model(task, folder, m):
    name, revision = m["name"], models.checked_revision(m["revision"])
    if not models.KNOWN.fullmatch(name) or ".." in name:
        raise Problem(f"Not a model name: {name}", "wrong_file")
    if models.find_model(name, revision)[2]:
        return
    target = models.model_folder(name, revision)
    part = target.with_name(f".{revision}")
    shutil.rmtree(part, ignore_errors=True)
    part.mkdir(parents=True)
    try:
        for file, want in m["files"].items():
            if not models.WANTED.fullmatch(file):
                raise Problem(f"{file} does not belong to a model", "wrong_file")
            task.tell(f"Copying {file} of {name}")
            if copy(folder / "models" / name.replace("/", "--") / revision / file, part / file, task.check) != want:
                raise Problem(f"{file} of {name} is not the file that was packed. Copy the kit again", "wrong_file")
        if target.is_symlink():
            target.unlink()
        elif target.exists():
            shutil.rmtree(target)  # an incomplete one
        os.replace(part, target)
    finally:
        with contextlib.suppress(OSError):
            shutil.rmtree(part, ignore_errors=True)
    if m.get("license"):
        with locked(home() / "models/.lock"):
            write_json(home() / "models/licenses.json", {**(read_json(home() / "models/licenses.json", {}) or {}), f"{name}@{revision}": m["license"]})
