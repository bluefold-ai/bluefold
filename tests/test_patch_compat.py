"""Exercise patch eligibility and the real bundled wheel extractor in an offline repo."""

import json
import shutil
import subprocess
import sys
from pathlib import Path
from zipfile import ZipFile

import pytest

from checks import patch_compat

ROOT = Path(__file__).resolve().parents[1]
BASE = "0.2.1"
PATCH = "0.2.123"


def git(*args):
    subprocess.run(["git", "-c", "user.name=Test", "-c", "user.email=test@example.org", "-c", "commit.gpgsign=false",
                    "-c", "tag.gpgsign=false", *args], check=True, capture_output=True)


def release(version, desktop=BASE):
    Path("site/updates.json").write_text(json.dumps({"desktop": desktop, "version": version}))
    Path("pyproject.toml").write_text(f'[project]\nversion = "{version}"\ndependencies = ["example>=1"]\n')
    Path("bluefold/__init__.py").write_text(f'__version__ = "{version}"\n')
    git("add", ".")
    git("commit", "-m", version)


@pytest.fixture
def repo(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    git("init", "-b", "main")
    for path in ("site", "desktop", "bluefold/web"):
        Path(path).mkdir(parents=True)
    shutil.copyfile(ROOT / "desktop/launch-update.py", "desktop/launch-update.py")
    Path("desktop/package.json").write_text(json.dumps({"version": BASE}))
    Path("desktop/update-runtime.json").write_text('{"runtime":5}')
    Path("desktop/main.cjs").write_text("app()")
    Path("bluefold/desktop.py").write_text(
        'import json, bluefold\nprint(json.dumps(dict(version=bluefold.__version__, owned=True, url="http://127.0.0.1:8080/")))'
    )
    Path("bluefold/web/index.html").write_text("Hello")
    release(BASE)
    git("tag", "v" + BASE)
    release(PATCH)


def wheel():
    path = Path(f"loopomi-{PATCH}-py3-none-any.whl")
    dist = f"loopomi-{PATCH}.dist-info"
    with ZipFile(path, "w") as z:
        for src in Path("bluefold").rglob("*"):
            if src.is_file():
                z.write(src)
        z.writestr(dist + "/METADATA", f"Name: loopomi\nVersion: {PATCH}\n")
        z.writestr(dist + "/WHEEL", "Root-Is-Purelib: true\nTag: py3-none-any\n")
    return path


def test_real_extractor_loads_patch_in_isolation(repo):
    path = wheel()
    assert patch_compat.check_base(BASE) == PATCH
    patch_compat.check_wheel(path, PATCH)
    if sys.version_info[:2] == (3, 12):
        subprocess.run([sys.executable, ROOT / "checks/patch_compat.py", BASE, "--wheel", path], check=True)


def test_refuse_changed_or_extra_modules(repo):
    path = wheel()
    Path("bluefold/web/index.html").write_text("different")
    with pytest.raises(ValueError, match="index.html"):
        patch_compat.check_wheel(path, PATCH)
    with ZipFile(path, "a") as z:
        z.writestr("bluefold/extra.py", "pass")
    with pytest.raises(ValueError, match="file list"):
        patch_compat.check_wheel(path, PATCH)


@pytest.mark.parametrize(("name", "value", "expected"), [
    ("desktop/main.cjs", "update()", "Desktop changes"),
    ("desktop/update-runtime.json", '{"runtime":6}', "Desktop changes"),
    ("bluefold/__init__.py", '__version__ = "0.2.12"', "source version"),
    ("pyproject.toml", f'[project]\nversion = "{PATCH}"\ndependencies = ["example>=2"]', "dependencies"),
    ("site/updates.json", '{"version":"0.2.1","desktop":"0.2.1"}', "newer patch"),
    ("site/updates.json", '{"version":"0.3.0","desktop":"0.2.1"}', "newer patch"),
    ("site/updates.json", '{"version":"0.2.123","desktop":"0.2.2"}', "newer patch"),
])
def test_reject_incompatible_patch(repo, name, value, expected):
    Path(name).write_text(value)
    with pytest.raises(ValueError, match=expected):
        patch_compat.check_base(BASE)


def test_reject_wheel_only_or_unrelated_base_tag(repo):
    git("tag", "-f", "v" + BASE, "HEAD")
    with pytest.raises(ValueError, match="full desktop"):
        patch_compat.check_base(BASE)
    git("checkout", "-b", "other")
    release("0.2.124")
    git("tag", "-f", "v" + BASE, "HEAD")
    git("checkout", "main")
    with pytest.raises(ValueError, match="ancestor"):
        patch_compat.check_base(BASE)


def test_loader_rejects_fallback_to_an_existing_service(repo):
    path = Path("bluefold/desktop.py")
    path.write_text(path.read_text().replace("owned=True", "owned=False"))
    with pytest.raises(ValueError, match="service did not start"):
        patch_compat.check_wheel(wheel(), PATCH)
