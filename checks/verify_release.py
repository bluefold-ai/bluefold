"""Verify the anonymous public release from a matching checkout. Requires Python 3.11+ and Node 24."""

import argparse
import hashlib
import json
import re
import subprocess
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from http.client import HTTPException
from pathlib import Path
from urllib.parse import quote, urlsplit
from urllib.request import HTTPRedirectHandler, Request, build_opener

ROOT = Path(__file__).resolve().parents[1]
RELEASES = "https://api.github.com/repos/bluefold-ai/bluefold/releases/"
LATEST = RELEASES + "latest"
DOWNLOAD = "https://github.com/bluefold-ai/bluefold/releases/download/v"
SITE = "https://bluefold-ai.github.io/bluefold/"
TARGETS = ("mac-arm64.dmg", "mac-x64.dmg", "win-x64.exe", "linux-x64.AppImage", "linux-x64.deb")
MIB = 1024 * 1024


class ReleaseRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        url = urlsplit(newurl)
        if url.scheme != "https" or url.netloc != "release-assets.githubusercontent.com":
            raise ValueError("Unexpected download redirect")
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def fetch(url):
    request = Request(url, headers={"User-Agent": "Loopomi-release-check", "Cache-Control": "no-cache"})
    return build_opener(ReleaseRedirect()).open(request, timeout=60)


def retry(label, operation, delays=(2, 5, 10)):
    for pause in (*delays, None):
        try:
            return operation()
        except (OSError, HTTPException, ValueError) as exc:
            # Never log the temporary query parameters on a download redirect.
            reason = str(exc) if type(exc) is ValueError else type(exc).__name__
            if pause is None:
                raise RuntimeError(f"{label} failed ({reason})") from None
            print(f"{label} · {reason}. Retrying in {pause}s.", flush=True)
            time.sleep(pause)


def release_brand(version):
    # The public installer and its signed patch predate the rename.
    return "Bluefold" if version in ("0.2.3", "0.2.4") else "Loopomi"


def installers(version):
    return {f"{release_brand(version)}-{version}-{target}" for target in TARGETS}


def stable(url, version):
    with fetch(f"{url}?verify={time.time_ns()}") as response:
        release = json.loads(response.read(MIB))
    if (not isinstance(release, dict) or release.get("tag_name") != "v" + version
            or release.get("draft") is not False or release.get("prerelease") is not False):
        raise ValueError("Expected stable release v" + version)
    return release


def latest(version, release_sha=None, *, desktop=None):
    release = stable(LATEST, desktop or version)
    if desktop:
        release = stable(RELEASES + "tags/v" + version, version)
    if release_sha is not None and release.get("target_commitish") != release_sha:
        raise ValueError("Published release points to another commit")
    sizes = {} if desktop else dict.fromkeys(installers(version), 1024 * MIB)
    sizes[f"{release_brand(version).lower()}-{version}-py3-none-any.whl"] = 64 * MIB
    sizes.update({"SHA256SUMS": 65536, f"{release_brand(version)}-update.json": 65536})
    assets = release.get("assets")
    if not isinstance(assets, list) or len(assets) != len(sizes):
        raise ValueError(f"Expected exactly {len(sizes)} assets")
    for asset in assets:
        name = asset.get("name") if isinstance(asset, dict) else None
        if not isinstance(name, str) or name not in sizes:
            raise ValueError("Unexpected or duplicate asset")
        if (asset.get("state") != "uploaded" or type(asset.get("size")) is not int
                or not 0 < asset["size"] <= sizes.pop(name)
                or not re.fullmatch("sha256:[0-9a-f]{64}", str(asset.get("digest")))
                or asset.get("browser_download_url") != f"{DOWNLOAD}{version}/{name}"):
            raise ValueError(f"Invalid metadata for {name}")
    return assets


def download(asset, folder):
    name = asset["name"]
    size = 0
    digest = hashlib.sha256()
    with fetch(asset["browser_download_url"]) as response, (folder / name).open("wb") as dest:
        while chunk := response.read(MIB):
            size += len(chunk)
            if size > asset["size"]:
                raise ValueError("Download exceeds expected size")
            digest.update(chunk)
            dest.write(chunk)
    if size != asset["size"] or "sha256:" + digest.hexdigest() != asset["digest"]:
        raise ValueError("Size or SHA-256 mismatch")
    print(f"Verified {name} ({size:,} bytes)", flush=True)


def verify_site(version):
    site = ROOT / "site"
    html = (site / "index.html").read_text(encoding="utf-8")
    urls = {f"{DOWNLOAD}{version}/{name}" for name in installers(version) | {"SHA256SUMS"}}
    links = set(re.findall(r'href="([^"]+/releases/download/[^"]+)"', html))
    if links != urls or f"Desktop release · {version}<" not in html:
        raise ValueError("Incorrect desktop version or download links in site/index.html")

    def compare(path):
        name = path.relative_to(site).as_posix()
        url = SITE + ("" if name == "index.html" else quote(name))
        expected = path.read_bytes()

        def check():
            with fetch(f"{url}?verify={time.time_ns()}") as response:
                if response.read(len(expected) + 1) != expected:
                    raise ValueError("Published file differs from checkout")

        retry(name, check, (3, 6, 12, 20, 30, 45, 60))

    files = [p for p in site.rglob("*") if p.is_file() and not p.is_symlink()
             and not any(part.startswith(".") for part in p.relative_to(site).parts)]
    with ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(compare, files))
    print(f"Verified {len(files)} website files, release version and download links.")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dir", type=Path, help="Keep all verified files in a new or empty directory.")
    parser.add_argument("--release-sha", help="Require this exact release target commit.")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--site", action="store_true", help="Also wait for the published website to match site/.")
    mode.add_argument("--site-only", action="store_true", help="Check only the website and its download links.")
    args = parser.parse_args(argv)
    desktop = json.loads((ROOT / "desktop/package.json").read_text(encoding="utf-8"))["version"]
    feed = json.loads((ROOT / "site/updates.json").read_text(encoding="utf-8"))
    version = feed["version"]
    if (feed["desktop"] != desktop or not all(re.fullmatch(r"[0-9]+\.[0-9]+\.[0-9]+", v) for v in (desktop, version))
            or version.rsplit(".", 1)[0] != desktop.rsplit(".", 1)[0]
            or int(version.split(".")[-1]) < int(desktop.split(".")[-1])):
        raise ValueError("Expected a stable release for this desktop")
    patch = version != desktop
    if args.site_only:
        if args.dir or args.release_sha:
            parser.error("--site-only does not check or save release assets")
        verify_site(desktop)
        return
    if args.dir:
        args.dir.mkdir(parents=True, exist_ok=True)
        if args.dir.is_symlink() or any(args.dir.iterdir()):
            raise ValueError("Choose a new or empty output directory")

    assets = retry("Public release", lambda: latest(version, args.release_sha, desktop=desktop if patch else None),
                   (2, 5, 10, 20, 30))
    with tempfile.TemporaryDirectory(dir=args.dir) as tmp:
        folder = Path(tmp)

        def verify(asset):
            retry(asset["name"], lambda: download(asset, folder))

        with ThreadPoolExecutor(max_workers=3) as pool:
            list(pool.map(verify, assets))
        options = ["--patch", "--version", version] if patch else []
        subprocess.run(["node", "desktop/sign-update.cjs", "--dir", folder.resolve(), *options, "--verify"],
                       cwd=ROOT, check=True, timeout=120, stdout=subprocess.DEVNULL)
        if args.dir:
            for path in folder.iterdir():
                path.rename(args.dir / path.name)
    print(f"Verified v{version}, SHA256SUMS and signed desktop update.", flush=True)
    if args.site:
        verify_site(desktop)


if __name__ == "__main__":
    try:
        main()
    except (ValueError, RuntimeError, OSError, subprocess.SubprocessError) as exc:
        raise SystemExit(f"Release verification failed. {exc}") from None
