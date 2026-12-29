"""Public release checks with synthetic, offline responses."""

import hashlib
import io
import json
import subprocess
from pathlib import Path

import pytest

from checks import verify_release as check

VERSION = "1.2.3"


@pytest.fixture
def release(monkeypatch):
    names = [*sorted(check.installers(VERSION)), "loopomi-1.2.3-py3-none-any.whl", "SHA256SUMS", "Loopomi-update.json"]
    assets = [dict(name=name, size=len(name), digest="sha256:" + hashlib.sha256(name.encode()).hexdigest(),
                   state="uploaded", browser_download_url=check.DOWNLOAD + VERSION + "/" + name) for name in names]
    result = dict(tag_name="v" + VERSION, draft=False, prerelease=False, assets=assets)
    monkeypatch.setattr(check, "fetch", lambda url: io.BytesIO(json.dumps(result).encode()))
    monkeypatch.setattr(check.time, "sleep", lambda delay: None)
    return result


@pytest.mark.parametrize("change", [
    {"tag_name": "v1.2.2"}, {"draft": True}, {"prerelease": True}, {"assets": []},
])
def test_require_complete_latest_release(release, change):
    release.update(change)
    with pytest.raises(ValueError):
        check.latest(VERSION)


@pytest.mark.parametrize("change", [
    {"state": "new"}, {"digest": ""}, {"size": 0}, {"size": True}, {"size": 65537},
    {"browser_download_url": "https://example.org/download"}, {"name": "../other"}, {"name": "SHA256SUMS"},
])
def test_require_expected_assets(release, change):
    release["assets"][-1].update(change)
    with pytest.raises(ValueError):
        check.latest(VERSION)


@pytest.mark.parametrize("data", [b"x", b"x" * 10, b"x" * 100])
def test_download_checks_actual_size_and_digest(release, tmp_path, monkeypatch, data):
    checksums = release["assets"][-2]
    monkeypatch.setattr(check, "fetch", lambda url: io.BytesIO(data))
    with pytest.raises(ValueError):
        check.download(checksums, tmp_path)


@pytest.mark.parametrize("valid", [True, False])
@pytest.mark.parametrize("patch", [False, True])
def test_keep_files_only_after_signature_verification(release, tmp_path, monkeypatch, valid, patch):
    monkeypatch.setattr(check, "ROOT", tmp_path)
    (tmp_path / "desktop").mkdir()
    desktop = "1.2.1" if patch else VERSION
    (tmp_path / "desktop/package.json").write_text(json.dumps(dict(version=desktop)))
    (tmp_path / "site").mkdir()
    (tmp_path / "site/updates.json").write_text(json.dumps(dict(version=VERSION, desktop=desktop)))
    if patch:
        release["assets"] = release["assets"][-3:]
    downloads = {a["browser_download_url"]: a["name"].encode() for a in release["assets"]}
    calls = []

    def fetch(url):
        if url.startswith(check.LATEST + "?"):
            return io.BytesIO(json.dumps(dict(tag_name="v" + desktop, draft=False, prerelease=False) if patch else release).encode())
        if patch and url.startswith(check.RELEASES + "tags/v" + VERSION + "?"):
            return io.BytesIO(json.dumps(release).encode())
        calls.append(url)
        if url.endswith("/SHA256SUMS") and calls.count(url) == 1:
            raise TimeoutError
        return io.BytesIO(downloads[url])

    def node(command, **kwargs):
        assert command[:3] == ["node", "desktop/sign-update.cjs", "--dir"] and command[-1] == "--verify"
        assert command[4:-1] == (["--patch", "--version", VERSION] if patch else [])
        assert kwargs["cwd"] == tmp_path and kwargs["check"] and kwargs["timeout"]
        assert {p.read_bytes() for p in Path(command[3]).iterdir()} == set(downloads.values())
        if not valid:
            raise subprocess.CalledProcessError(1, command)

    monkeypatch.setattr(check, "fetch", fetch)
    monkeypatch.setattr(check.subprocess, "run", node)
    output = tmp_path / "public"
    args = ["--dir", str(output)]
    if valid:
        check.main(args)
        assert len(calls) == len(downloads) + 1
        assert {p.name.encode() for p in output.iterdir()} == set(downloads.values())
        with pytest.raises(ValueError, match="empty"):
            check.main(args)
    else:
        with pytest.raises(subprocess.CalledProcessError):
            check.main(args)
        assert not list(output.iterdir())


def test_wait_for_pages_and_verify_every_public_file(release, tmp_path, monkeypatch):
    monkeypatch.setattr(check, "ROOT", tmp_path)
    site = tmp_path / "site"
    (site / "assets").mkdir(parents=True)
    links = [asset["browser_download_url"] for asset in release["assets"] if not asset["name"].endswith((".json", ".whl"))]
    html = f"<p>Desktop release · {VERSION}</p>" + "".join(f'<a href="{link}">Download</a>' for link in links)
    (site / "index.html").write_text(html, encoding="utf-8")
    (site / "assets/a b.svg").write_bytes(b"current")
    (site / ".nojekyll").touch()
    seen = []

    def fetch(url):
        base, query = url.split("?verify=")
        assert query.isdigit()
        if base == check.SITE:
            return io.BytesIO(html.encode())
        assert base == check.SITE + "assets/a%20b.svg"
        seen.append(query)
        return io.BytesIO(b"old" if len(seen) == 1 else b"current")

    monkeypatch.setattr(check, "fetch", fetch)
    check.verify_site(VERSION)
    assert len(set(seen)) == 2
    for wrong in (html.replace("release · 1", "release · 2"), html.replace(links[0], "bad")):
        (site / "index.html").write_text(wrong, encoding="utf-8")
        with pytest.raises(ValueError, match="download links"):
            check.verify_site(VERSION)


def test_patch_requires_stable_desktop_exact_tag_commit_and_only_three_assets(release, monkeypatch):
    desktop = dict(tag_name="v1.2.1", draft=False, prerelease=False)
    release["target_commitish"] = "good"
    monkeypatch.setattr(check, "fetch", lambda url: io.BytesIO(json.dumps(desktop if url.startswith(check.LATEST) else release).encode()))

    def verify():
        return check.latest(VERSION, "good", desktop="1.2.1")

    with pytest.raises(ValueError, match="3 assets"):
        verify()
    release["assets"] = release["assets"][-3:]
    assert verify() == release["assets"]
    for data, key, bad in [(desktop, "tag_name", "v1.2.0"), (desktop, "draft", True), (release, "tag_name", "v1.2.4"),
                           (release, "prerelease", True), (release, "target_commitish", "other"),
                           (release["assets"][0], "browser_download_url", "https://example.org/package")]:
        original = data[key]
        data[key] = bad
        with pytest.raises(ValueError):
            verify()
        data[key] = original
