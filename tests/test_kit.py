"""The kit for computers without internet. The downloads are left out here; checks/offline.py does all of it for real."""

import json
import subprocess
import sys
import types
import zipfile

import pytest

from bluefold import __version__, api, kit
from bluefold.engine import Problem, models, tools
from bluefold.engine.files import read_json, sha, write_json

from .test_improve import done

NAME, REVISION = "some/model", "a" * 40


@pytest.fixture
def task():
    return types.SimpleNamespace(id="pack-test", tell=lambda *a, **k: None, check=lambda: None)


@pytest.fixture
def packed(place, tmp_path, task, monkeypatch):
    def python(task, folder, env):
        (folder / "20260101").mkdir(parents=True)
        (folder / "20260101/python.tar.gz").write_text("python")

    monkeypatch.setattr(kit, "bring_python", python)
    monkeypatch.setattr(kit, "fetch_wheels", lambda task, folder, what, env, name: (folder / f"{name}.whl").write_text("wheel"))
    monkeypatch.setattr(tools, "can_run", lambda *a: None)
    models.link_model(NAME, REVISION, tmp_path / "models--some--model/snapshots" / REVISION)
    folder = tmp_path / "usb drive"
    made = kit.packing(task, str(folder), ["trl"], [[NAME, REVISION]])
    assert made["tools"] == ["trl"] and made["models"] == [NAME] and made["size"] > 0
    return folder


def test_what_is_in_it(packed):
    made = read_json(packed / "kit.json")
    assert made["computer"] == kit.kind() and made["tools"][0]["lock"] == sha(tools.lock("trl"))
    place = packed / made["models"][0]["folder"]
    assert {f.name: sha(f) for f in place.iterdir()} == made["models"][0]["files"] and "model.safetensors" in made["models"][0]["files"]
    # Plain files only: a USB drive keeps no links.
    assert not any(f.is_symlink() for f in packed.rglob("*"))
    text = (packed / "install.sh").read_text()
    assert "@" not in text.replace('"$', "") and f"loopomi=={__version__}" in text and kit.kind() in text
    assert subprocess.run(["/bin/sh", "-n", packed / "install.sh"]).returncode == 0
    assert (packed / "uv").stat().st_size > 1_000_000


def test_bluefold_itself_installs_from_it(packed, tmp_path):
    wheel = packed / f"wheels/loopomi-{__version__}-py3-none-any.whl"
    with zipfile.ZipFile(wheel) as z:
        names = z.namelist()
        record = z.read(f"loopomi-{__version__}.dist-info/RECORD").decode()
    assert {"loopomi/__main__.py", "loopomi/api.py", "bluefold/cli.py", "bluefold/engine/locks/trl.lock", "bluefold/engine/templates/run.sh"} <= set(names) and not any("__pycache__" in n for n in names)
    assert all(n in record for n in names)
    target = tmp_path / "installed"
    subprocess.run([tools.uv(), "pip", "install", "-q", "--offline", "--no-index", "--no-deps", "--python", sys.executable, "--target", target, wheel], check=True)
    out = subprocess.run([sys.executable, "-c", "import bluefold.cli as c, bluefold; print(bluefold.__file__); c.main(['--version'])"], cwd=tmp_path, env={"PYTHONPATH": str(target)}, capture_output=True, text=True)
    assert str(target) in out.stdout and __version__ in out.stdout, out.stderr


def test_unpack(packed, place, tmp_path, monkeypatch):
    monkeypatch.setenv("BLUEFOLD_HOME", str(tmp_path / "other"))
    monkeypatch.setenv("HF_HUB_CACHE", str(tmp_path / "no-cache"))
    made = read_json(packed / "kit.json")
    write_json(packed / "kit.json", {**made, "tools": []})  # the stand-in wheels cannot be installed
    task = done(api.unpack(str(packed)))
    assert task["state"] == "done" and task["result"]["models"] == [NAME], task
    found = api.models()
    assert [(m["name"], m["revision"], m["from"]) for m in found] == [(NAME, REVISION, "downloaded")]
    assert not any(p.name.startswith(".") for p in (tmp_path / "other/models/models--some--model/snapshots").iterdir())
    assert done(api.unpack(str(packed)))["state"] == "done"  # once more does no harm


def test_a_damaged_file_is_refused(packed, tmp_path, monkeypatch):
    monkeypatch.setenv("BLUEFOLD_HOME", str(tmp_path / "other"))
    monkeypatch.setenv("HF_HUB_CACHE", str(tmp_path / "no-cache"))
    made = read_json(packed / "kit.json")
    write_json(packed / "kit.json", {**made, "tools": []})
    (packed / made["models"][0]["folder"] / "model.safetensors").write_text("other weights")
    task = done(api.unpack(str(packed)))
    assert (task["state"], task["code"]) == ("failed", "wrong_file") and "is not the file that was packed" in task["reason"]
    assert api.models() == [] and list((tmp_path / "other/models/models--some--model/snapshots").iterdir()) == []


@pytest.mark.parametrize("change, text", [
    (dict(computer="Linux x86_64"), "was made for Linux x86_64"), (dict(format="other"), "no complete Loopomi kit"),
    (dict(tools=[dict(tool="trl", version="0", lock="other")]), "uses other packages"),
])  # fmt: skip
def test_the_wrong_kit(packed, change, text):
    if kit.kind() == change.get("computer"):
        change = dict(computer="Darwin arm64")
        text = "was made for Darwin arm64"
    write_json(packed / "kit.json", {**read_json(packed / "kit.json"), **change})
    with pytest.raises(Problem, match=text):
        api.unpack(str(packed))


def test_what_cannot_be_packed(place, tmp_path, task, monkeypatch):
    with pytest.raises(Problem, match="is not empty"):
        api.pack(str(place), ["trl"], [])
    with pytest.raises(Problem, match="does not run"):
        api.pack(str(tmp_path / "new"), ["verl"], [])
    with pytest.raises(Problem, match="only exist as source code: crcmod"):
        api.pack(str(tmp_path / "new"), ["ms-swift"], [])
    with pytest.raises(Problem, match="Not a model name"):
        api.pack(str(tmp_path / "new"), [], ["../x"])
    with pytest.raises(Problem, match="40-character"):
        api.pack(str(tmp_path / "new"), [], ["some/model@main"])
    # Whatever goes wrong, nothing half-made stays behind.
    monkeypatch.setattr(kit, "bring_python", lambda *a: 1 / 0)
    with pytest.raises(ZeroDivisionError):
        kit.packing(task, str(tmp_path / "new"), [], [])
    assert not (tmp_path / "new").exists()
    (tmp_path / "usb").mkdir()
    with pytest.raises(ZeroDivisionError):
        kit.packing(task, str(tmp_path / "usb"), [], [])
    assert list((tmp_path / "usb").iterdir()) == []
    assert json.dumps(api.tasks()) == "[]"
