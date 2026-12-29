"""Run a desktop update with the bundled interpreter, leaving its installation intact.

The desktop shell authenticates the release. Verify the exact bytes passed across
the process boundary, including when WSL reads the file from a Windows volume.
"""

import hashlib
import io
import os
import re
import runpy
import stat
import sys
import tempfile
import zipfile
from pathlib import Path

LIMIT = 64 * 1024 * 1024


def contents(wheel, digest, version):
    with wheel.open("rb") as source:
        data = source.read(LIMIT + 1)
    if len(data) > LIMIT or hashlib.sha256(data).hexdigest() != digest:
        raise ValueError("The update checksum did not match")
    metadata = f"loopomi-{version}.dist-info"
    files = {}
    with zipfile.ZipFile(io.BytesIO(data)) as archive:
        if len(archive.filelist) > 4096 or sum(item.file_size for item in archive.filelist) > LIMIT:
            raise ValueError("The update is too large")
        for item in archive.filelist:
            parts = item.orig_filename.split("/")
            if (len(parts) < 2 or parts[0] not in ("bluefold", "loopomi", metadata)
                    or any(not re.fullmatch(r"[a-zA-Z0-9_@-][a-zA-Z0-9_@.-]*", p) or p.endswith(".") for p in parts)
                    or stat.S_IFMT(item.external_attr >> 16) not in (0, stat.S_IFREG)):
                raise ValueError("Unexpected update entry")
            relative = Path(*parts)
            if relative in files:
                raise ValueError("Duplicate update entry")
            files[relative] = archive.read(item)
    for name in ("bluefold/__init__.py", "bluefold/desktop.py", "bluefold/web/index.html", metadata + "/METADATA"):
        if Path(name) not in files:
            raise ValueError("Incomplete update")
    return files


def install(base, digest, files):
    # Each digest gets a separate location. A detached worker can continue
    # importing the previous version after the user switches to a new one.
    base.mkdir(parents=True, exist_ok=True, mode=0o700)
    target = base / ("update-" + digest)
    if os.pathsep in str(target):
        raise ValueError("The update folder contains a Python path separator")
    if not target.exists():
        with tempfile.TemporaryDirectory(dir=base) as tmp:
            stage = Path(tmp) / "package"
            for relative, data in files.items():
                path = stage / relative
                path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
                with path.open("xb") as out:
                    out.write(data)
            stage.rename(target)
    # A wheel digest cannot authenticate an old, mutable extraction. Also
    # reject extra files such as a module that could shadow a dependency.
    for path in (target, *target.rglob("*")):
        if path.is_symlink() or (hasattr(path, "is_junction") and path.is_junction()):
            raise ValueError("Unexpected link in the installed update")
        if path.is_dir():
            continue
        expected = files.pop(path.relative_to(target), None)
        if expected is None or not path.is_file() or path.stat().st_size != len(expected) or path.read_bytes() != expected:
            raise ValueError("The installed update has changed")
    if files:
        raise ValueError("The installed update is incomplete")
    return target


def main(wheel, digest, version, base):
    installed = install(Path(base), digest, contents(Path(wheel), digest, version))
    # -I ignores ambient import paths. Loopomi's detached workers use the
    # same interpreter with -m, so give them only this verified package path.
    sys.path.insert(0, str(installed))
    os.environ.update(PYTHONPATH=str(installed), PYTHONDONTWRITEBYTECODE="1")
    import bluefold

    if bluefold.__version__ != version or Path(bluefold.__file__) != installed / "bluefold/__init__.py":
        raise ValueError("The update does not match the requested version")
    runpy.run_module("bluefold.desktop", run_name="__main__")


if __name__ == "__main__":
    main(*sys.argv[1:])
