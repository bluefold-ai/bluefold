"""A restored CI cache may be absent, stale or corrupt."""

import hashlib
import io

import pytest

from desktop import runtime

ARCHIVE = b"relocatable CPython"
DIGEST = hashlib.sha256(ARCHIVE).hexdigest()
URL = "https://example.test/python.tar.gz"


def test_runtime_cache_checks_each_archive_before_unpacking(tmp_path, monkeypatch):
    cache = tmp_path / "shared"
    monkeypatch.setenv("BLUEFOLD_PYTHON_CACHE", str(cache))
    requests = []

    def download(request, timeout):
        requests.append(request.full_url)
        return io.BytesIO(ARCHIVE)

    monkeypatch.setattr(runtime.urllib.request, "urlopen", download)
    for attempt in ("cold", "warm", "corrupt"):
        if attempt == "corrupt":
            (cache / (DIGEST + ".tar.gz")).write_bytes(b"corrupt")
        work = tmp_path / attempt
        work.mkdir()
        assert runtime.python_archive(work, URL, DIGEST).read_bytes() == ARCHIVE
        assert len(requests) == (2 if attempt == "corrupt" else 1)
    assert (cache / (DIGEST + ".tar.gz")).read_bytes() == ARCHIVE


@pytest.mark.parametrize("cached", [True, False])
def test_bad_runtime_download_is_never_cached_or_used(tmp_path, monkeypatch, cached):
    cache = tmp_path / "shared"
    monkeypatch.delenv("BLUEFOLD_PYTHON_CACHE", raising=False)
    if cached:
        monkeypatch.setenv("BLUEFOLD_PYTHON_CACHE", str(cache))
    monkeypatch.setattr(runtime.urllib.request, "urlopen", lambda *a, **kw: io.BytesIO(b"invalid"))
    with pytest.raises(SystemExit, match="checksum"):
        runtime.python_archive(tmp_path, URL, DIGEST)
    assert not cache.exists()


def test_intel_build_verifies_crypto_source_and_links_openssl_statically(tmp_path, monkeypatch):
    monkeypatch.delenv("BLUEFOLD_PYTHON_CACHE", raising=False)
    monkeypatch.setattr(runtime.urllib.request, "urlopen", lambda *a, **kw: io.BytesIO(ARCHIVE))
    python = tmp_path / "python/bin/python3"
    uv = ["uv", "--no-config", "--no-python-downloads"]
    with pytest.raises(SystemExit, match="checksum"):
        runtime.intel_crypto_wheel(tmp_path, python, uv)
    monkeypatch.setattr(runtime, "CRYPTO_SHA256", DIGEST)
    monkeypatch.setattr(runtime.subprocess, "check_output", lambda *a, **kw: "/usr/local/opt/openssl@3\n")
    out = tmp_path / "wheels"
    out.mkdir()
    wheel = out / f"cryptography-{runtime.CRYPTO_VERSION}-cp312-abi3-macosx_12_0_x86_64.whl"

    def build(command, *, env, cwd, check):
        assert command == [*uv, "build", "--wheel", "--python", python, "-o", out,
                           tmp_path / runtime.CRYPTO_SOURCE.rsplit("/", 1)[1]]
        assert env["OPENSSL_DIR"] == "/usr/local/opt/openssl@3" and env["OPENSSL_STATIC"] == "1"
        assert check and cwd == tmp_path
        wheel.touch()

    monkeypatch.setattr(runtime.subprocess, "run", build)
    assert runtime.intel_crypto_wheel(tmp_path, python, uv) == wheel.relative_to(tmp_path)
    assert f"cryptography=={runtime.CRYPTO_VERSION}" in runtime.CONSTRAINTS
