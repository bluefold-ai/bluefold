"""Start each packaged desktop client with a clean profile and check the rendered UI.

Checks Loopomi Dev from `npm run build`. Add --release after `npm run build:release`.
"""

import argparse
import json
import os
import platform
import plistlib
import subprocess
import tempfile
import time
from pathlib import Path

DESKTOP = Path(__file__).resolve().parent
OUT = DESKTOP / "out"
VERSION = json.loads((DESKTOP / "package.json").read_text())["version"]
ARCH = "arm64" if platform.machine().lower() in ("arm64", "aarch64") else "x64"


def asset(extension, system, release):
    prefix = "Loopomi" if release else "Loopomi-Dev"
    # Both kinds of build may be in this folder.
    matches = list(OUT.glob(f"{prefix}-{VERSION}-*.{extension}"))
    if len(matches) != 1:
        raise RuntimeError(f"Expected one {prefix} {extension} installer, found {matches}")
    file = matches[0]
    name = f"{prefix}-{VERSION}-{system}-{ARCH}.{extension}"
    return file if file.name == name else file.rename(OUT / name)


def launch(exe, work, release):
    with tempfile.TemporaryDirectory(dir=work, ignore_cleanup_errors=True) as tmp:
        home = Path(tmp)
        env = dict(os.environ, HOME=tmp, USERPROFILE=tmp, BLUEFOLD_HOME=str(home / ".bluefold"),
                   TEMP=tmp, TMP=tmp, TMPDIR=tmp, UV_OFFLINE="1")
        if exe.name == "AppRun":
            env.update(APPIMAGE=str(work / "Loopomi.AppImage"), APPDIR=str(exe.parent), XDG_DATA_HOME=str(home / "data"))
        print("Launching", exe.name, flush=True)
        try:
            subprocess.run([exe, "--bluefold-smoke"], cwd=home, env=env, timeout=150, check=True)
        finally:
            for log in home.glob("bluefold-test-*/smoke.log"):
                print(log.read_text(encoding="utf-8"), flush=True)
        # The Python process shuts down asynchronously on EOF from Electron.
        for _ in range(80):
            if not (home / ".bluefold/window.json").exists():
                break
            time.sleep(0.1)
        else:
            raise RuntimeError("The desktop service did not close")
        (marker,) = home.glob("bluefold-test-*/smoke.json")
        status = json.loads(marker.read_text())
        if not status["isolated"] or status["version"] != VERSION or not status["count"] or status["release"] is not release:
            raise RuntimeError(f"Unexpected UI result: {status}")
        print(exe.name, status, flush=True)


def check(work, release):
    name = "Loopomi" if release else "Loopomi Dev"
    if platform.system() == "Darwin":
        dmg = asset("dmg", "mac", release)
        mount = work / "image"
        subprocess.run(["hdiutil", "attach", "-nobrowse", "-readonly", "-mountpoint", mount, dmg], check=True)
        try:
            app = mount / f"{name}.app"
            info = plistlib.loads((app / "Contents/Info.plist").read_bytes())
            if info["CFBundleIdentifier"] != "org.bluefold.desktop" + ("" if release else ".dev"):
                raise RuntimeError(f"Unexpected bundle identifier: {info['CFBundleIdentifier']}")
            subprocess.run(["codesign", "--verify", "--deep", "--strict", app], check=True)
            launch(app / "Contents/MacOS" / name, work, release)
        finally:
            for attempt in range(6):
                time.sleep(1)
                if subprocess.run(["hdiutil", "detach", mount], check=attempt == 5).returncode == 0:
                    break
    elif platform.system() == "Windows":
        installer = asset("exe", "win", release)
        if os.environ.get("GITHUB_ACTIONS") == "true":
            # Exercise NSIS only on the disposable build machine.
            dest = work / "Loopomi"
            subprocess.run([installer, "/S", f"/D={dest}"], check=True, timeout=180)
            # Check that the files survived NSIS compression and extraction.
            python = dest / "resources/runtime/python.exe"
            subprocess.run([python, "-I", "-B", "-m", "loopomi", "--version"], cwd=work, timeout=90, check=True)
            launch(dest / f"{name}.exe", work, release)
        else:
            launch(OUT / "win-unpacked" / f"{name}.exe", work, release)
    else:
        image, deb = asset("AppImage", "linux", release), asset("deb", "linux", release)
        subprocess.run([image, "--appimage-extract"], cwd=work, stdout=subprocess.DEVNULL, check=True)
        launch(work / "squashfs-root/AppRun", work, release)
        subprocess.run(["dpkg-deb", "-x", deb, work / "deb"], check=True)
        (binary,) = (work / "deb/opt").glob("*/bluefold-desktop" + ("" if release else "-dev"))
        launch(binary, work, release)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--release", action="store_true", help="check the published app instead of Loopomi Dev")
    args = parser.parse_args()
    with tempfile.TemporaryDirectory(prefix="bluefold-check-", ignore_cleanup_errors=True) as root:
        check(Path(root), args.release)
