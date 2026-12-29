"""A rename must keep existing profiles, callers and release channels working."""

import json
import subprocess
import sys
from importlib import metadata
from pathlib import Path

from bluefold import api as previous_api
from bluefold import projects
from bluefold.engine.files import home
from yoomi import __version__, api


def test_existing_profile_keeps_projects_and_both_import_paths(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.delenv("BLUEFOLD_HOME", raising=False)
    monkeypatch.delenv("YOOMI_HOME", raising=False)
    monkeypatch.delenv("POMI_HOME", raising=False)
    monkeypatch.delenv("LOOPOMI_HOME", raising=False)
    old = tmp_path / "Bluefold" / "Trials"
    old.mkdir(parents=True)
    profile = tmp_path / ".bluefold"
    profile.mkdir()
    (profile / "projects.json").write_text(json.dumps({str(old): "2026-01-01T00:00:00Z"}))
    assert api.projects is previous_api.projects and api.Problem is previous_api.Problem
    assert api.projects()[0]["folder"] == str(old)
    assert projects.place() == tmp_path / "Yoomi"
    monkeypatch.setenv("LOOPOMI_HOME", str(profile))
    assert home() == profile and api.projects()[0]["folder"] == str(old)
    monkeypatch.setenv("POMI_HOME", str(tmp_path / "previous"))
    assert home() == tmp_path / "previous"
    monkeypatch.setenv("YOOMI_HOME", str(tmp_path / "isolated"))
    assert home() == tmp_path / "isolated" and api.projects() == []
    monkeypatch.setenv("BLUEFOLD_HOME", str(profile))
    assert home() == profile and api.projects()[0]["folder"] == str(old)


def test_installed_commands_and_modules(tmp_path):
    dist = metadata.distribution("yoomi")
    entries = {entry.name: entry.value for entry in dist.entry_points if entry.group == "console_scripts"}
    assert entries["yoomi"] == entries["bluefold"]
    assert dist.version == __version__ == api.version()
    for name in ("yoomi", "bluefold"):
        version = subprocess.check_output([sys.executable, "-I", "-m", name, "--version"], cwd=tmp_path, text=True)
        assert __version__ in version
    for name in ("yoomi", "yoomi.trace_watch", "yoomi.mcp_server"):
        help_text = subprocess.check_output([sys.executable, "-I", "-m", name, "--help"], cwd=tmp_path, text=True)
        assert "yoomi" in help_text.lower()


def test_website_and_packaged_update_paths_are_stable():
    root = Path(__file__).resolve().parents[1]
    feed = (root / "desktop/update-feed.cjs").read_text()
    assert "https://bluefold-ai.github.io/bluefold/updates.json" in feed
    assert "https://api.github.com/repos/bluefold-ai/bluefold/releases/latest" in feed
    assert "https://github.com/bluefold-ai/bluefold/releases/download/" in feed
