"""Client preferences are shared within a Yoomi home and never contain user text."""

import errno
import json
import os
from concurrent.futures import ThreadPoolExecutor

import pytest

from bluefold import api
from bluefold.engine import files


@pytest.fixture
def settings(tmp_path, monkeypatch):
    monkeypatch.setenv("BLUEFOLD_HOME", str(tmp_path))
    return tmp_path / "client-preferences.json"


def test_merge_reset_and_home_isolation(settings, monkeypatch):
    assert api.client_preferences() == {} and not settings.exists()
    api.set_agent_preference("codex")
    assert api.set_client_preferences({"theme": "dark", "showRecent": False}) == {"theme": "dark", "showRecent": False}
    changed = api.set_client_preferences({"fontSize": 14, "theme": None})
    assert changed == {"showRecent": False, "fontSize": 14}
    assert api.set_client_preferences({}) == json.loads(settings.read_text()) == api.client_preferences() == changed
    if os.name != "nt":
        assert settings.stat().st_mode & 0o077 == 0
    with monkeypatch.context() as other:
        other.setenv("BLUEFOLD_HOME", str(settings.parent / "other"))
        assert api.client_preferences() == {}
    assert api.client_preferences() == changed
    assert api.set_client_preferences(dict.fromkeys(changed)) == {}
    assert not settings.exists()
    assert api.agent_preference()["agent"] == "codex"


@pytest.mark.parametrize("palette", ["bluefold", "github", "vscode", "solarized"])
def test_color_theme_is_independent_of_light_and_dark_mode(settings, palette):
    api.set_client_preferences({"theme": "dark"})
    api.set_client_preferences({"colorTheme": palette})
    assert api.client_preferences() == {"theme": "dark", "colorTheme": palette}
    api.set_client_preferences({"theme": "system"})
    assert api.client_preferences() == {"theme": "system", "colorTheme": palette}
    api.set_client_preferences({"colorTheme": None})
    assert api.client_preferences() == {"theme": "system"}


@pytest.mark.parametrize("bad", [
    None, [], "dark", {1: True}, {"agent": None}, {"token": "private"}, {"automatic": True},
    {"theme": "blue"}, {"font": "private"}, {"fontSize": "14"}, {"fontSize": 14.0},
    {"colorTheme": "dark"}, {"colorTheme": False}, {"readingSize": 33}, {"readingFont": "private"},
    {"readingWidth": "private"}, {"readingWidth": 800}, {"reduceMotion": 1}, {"rememberLogs": "false"}, {"workflowAttempts": True},
    {"readingSpacing": "large"}, {"readingSpacing": 1.7}, {"openReadingAssistant": "false"}, {"openReadingAssistant": 0},
    {"readingBackground": "#fff"}, {"readingBackground": "ffeedd"}, {"readingBackground": "#ffeeddaa"},
    {"readingBackground": "#f1234z"}, {"readingBackground": "#ffeedd\n"}, {"readingBackground": "AUTO"},
    {"readingBackground": "url(private)"}, {"readingBackground": False}, {"readingBackground": ["auto"]},
    {"workflowAttempts": 6}, {"startPage": []}, {"codeFont": {}}, {"logRefresh": 1}, {"liveRefresh": 0},
])
def test_reject_whole_patch_without_echoing_input(settings, bad):
    first = api.set_client_preferences({"theme": "dark"})
    if isinstance(bad, dict):
        bad = {"theme": "light", **bad}
    with pytest.raises(api.Problem) as caught:
        api.set_client_preferences(bad)
    assert caught.value.code == "bad_input" and "private" not in str(caught.value)
    assert api.client_preferences() == first


def test_retired_training_method_does_not_override_new_runs_or_reset_other_settings(settings):
    saved = {"theme": "dark", "workflowAttempts": 3, "showRecent": False}
    settings.write_text(json.dumps({**saved, "trainingMethod": "dpo"}))
    assert api.client_preferences() == saved
    with pytest.raises(api.Problem, match="Unknown client preference"):
        api.set_client_preferences({"trainingMethod": "sft"})
    api.set_client_preferences({"logRefresh": 10})
    assert json.loads(settings.read_text()) == {**saved, "logRefresh": 10}


def test_damaged_preferences_recover_and_filter_unknown_fields(settings):
    for broken in [b"{", b"[]", b"true", b"\xff"]:
        settings.write_bytes(broken)
        assert api.client_preferences() == {}
    settings.write_text('{"logRefresh": 10, "fontSize": false, "token": "private", "showRecent":null, "colorTheme":"unknown"}')
    assert api.client_preferences() == {"logRefresh": 10}
    api.set_client_preferences({"font": "system"})
    assert json.loads(settings.read_text()) == {"logRefresh": 10, "font": "system"}


@pytest.mark.parametrize("width", ["compact", "wide", "full"])
def test_reading_preferences_are_independent_of_interface_type(settings, width):
    api.set_client_preferences({"fontSize": 12, "font": "mono"})
    api.set_client_preferences({"readingSize": 19, "readingFont": "serif"})
    api.set_client_preferences({"readingWidth": width})
    assert api.client_preferences()["readingWidth"] == width
    api.set_client_preferences({"readingWidth": None})
    assert api.client_preferences() == {"fontSize": 12, "font": "mono", "readingSize": 19, "readingFont": "serif"}


@pytest.mark.parametrize("spacing", ["tight", "normal", "relaxed"])
def test_reader_spacing_and_auto_open_reset_independently(settings, spacing):
    api.set_client_preferences({"readingSpacing": spacing, "openReadingAssistant": False})
    assert api.client_preferences() == {"readingSpacing": spacing, "openReadingAssistant": False}
    assert api.set_client_preferences({"readingSpacing": None}) == {"openReadingAssistant": False}
    assert api.set_client_preferences({"openReadingAssistant": None}) == {}


def test_reading_background_persists_and_resets_without_changing_theme(settings):
    other = {"theme": "dark", "readingFont": "serif"}
    api.set_client_preferences(other)
    for color in ("#000000", "#FFFFFF", "#D8e4aB", "auto"):
        api.set_client_preferences({"readingBackground": color})
        assert api.client_preferences() == {**other, "readingBackground": color}
    assert api.set_client_preferences({"readingBackground": None}) == other
    settings.write_text(json.dumps({**other, "readingBackground": "var(--background)"}))
    assert api.client_preferences() == other


def test_deep_research_can_be_the_first_tab(settings):
    api.set_client_preferences({"researchTab": "deep"})
    assert api.client_preferences()["researchTab"] == "deep"


def test_concurrent_partial_updates(settings):
    changes = {
        "theme": "light", "font": "inter", "fontSize": 16, "codeFont": "consolas", "reduceMotion": True,
        "sidebarCollapsed": False, "startPage": "research", "homeMode": "agent", "showRecent": True,
        "rememberLogs": False, "liveRefresh": 2, "logRefresh": 30, "workflowAttempts": 5,
        "researchTab": "library",
    }
    with ThreadPoolExecutor(max_workers=6) as pool:
        list(pool.map(api.set_client_preferences, [{k: v} for k, v in changes.items()]))
    assert api.client_preferences() == changes


def test_failed_replace_keeps_last_good_settings(settings, monkeypatch):
    first = api.set_client_preferences({"theme": "dark"})

    def failed(*args):
        raise OSError(errno.ENOSPC, "full")

    monkeypatch.setattr(files.os, "replace", failed)
    with pytest.raises(api.Problem) as caught:
        api.set_client_preferences({"theme": "light"})
    assert caught.value.code == "no_space"
    assert api.client_preferences() == first
    assert not list(settings.parent.glob(".client-preferences.json.*"))


@pytest.mark.skipif(os.name == "nt", reason="Creating symlinks can require elevated privileges on Windows")
def test_symlink_is_never_a_source_or_destination(settings):
    other = settings.parent / "other.json"
    other.write_text('{"theme":"dark"}')
    settings.symlink_to(other)
    assert api.client_preferences() == {}
    with pytest.raises(api.Problem, match="regular file"):
        api.set_client_preferences({"theme": "light"})
    assert settings.is_symlink() and other.read_text() == '{"theme":"dark"}'
