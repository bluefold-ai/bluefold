"""Client defaults shared by windows using the same Yoomi home."""

import re

from .engine import Problem
from .engine.api import call
from .engine.files import home, locked, read_json, write_json

# Only predefined choices belong here. Agent selections and update consent have their own stores.
_CHOICES = {
    "theme": ("system", "light", "dark"),
    "colorTheme": ("bluefold", "github", "vscode", "solarized"),
    "font": ("system", "inter", "serif", "mono"),
    "readingSize": (15, 17, 19, 21, 23),
    "readingFont": ("app", "serif"),
    "readingWidth": ("compact", "wide", "full"),
    "readingSpacing": ("tight", "normal", "relaxed"),
    "readingBackground": re.compile(r"auto|#[0-9A-Fa-f]{6}"),
    "openReadingAssistant": (True, False),
    "automaticAnnouncements": (True, False),
    "taskNotifications": (True, False),
    "notificationBanners": (True, False),
    "fontSize": (12, 13, 14, 15, 16),
    "codeFont": ("system", "menlo", "consolas", "courier"),
    "reduceMotion": (True, False),
    "sidebarCollapsed": (True, False),
    "startPage": ("home", "eval", "runs", "research", "experiments"),
    "workspace": ("agent", "training", "inference"),
    "homeMode": ("manual", "agent"),
    "showRecent": (True, False),
    "rememberLogs": (True, False),
    "liveRefresh": (1, 2, 5, 10),
    "logRefresh": (2, 5, 10, 30),
    "workflowAttempts": (1, 2, 3, 4, 5),
    "researchTab": ("discover", "deep", "library", "questions", "compare"),
}


def _valid(key, value):
    options = _CHOICES[key]
    if isinstance(options, re.Pattern):
        return type(value) is str and options.fullmatch(value) is not None
    # JSON booleans and floating-point numbers can compare equal to integers in Python.
    return type(value) is type(options[0]) and value in options


def _read(path):
    if path.is_symlink() or not path.is_file() or path.stat().st_size > 16_384:
        return {}
    try:
        saved = read_json(path)
    except (ValueError, RecursionError):
        return {}
    if not isinstance(saved, dict):
        return {}
    return {k: v for k, v in saved.items() if k in _CHOICES and _valid(k, v)}


@call
def client_preferences():
    """Return saved overrides only. Invalid entries never prevent startup."""
    path = home() / "client-preferences.json"
    if not path.exists():
        return {}
    # Keep reads out of a concurrent replacement on Windows.
    with locked(path.parent / ".client-preferences.lock"):
        return _read(path)


@call
def set_client_preferences(changes):
    """Merge one validated patch. A null value removes that key's override."""
    if not isinstance(changes, dict):
        raise Problem("Provide client preferences as an object.")
    changes = changes.copy()
    for key, value in changes.items():
        if key not in _CHOICES:
            raise Problem("Unknown client preference.")
        if value is not None and not _valid(key, value):
            raise Problem(f"Choose a supported value for {key}.")
    path = home() / "client-preferences.json"
    with locked(path.parent / ".client-preferences.lock"):
        if path.is_symlink():
            raise Problem("Use a regular file for client preferences.", "file_error")
        saved = _read(path)
        updated = {k: v for k, v in (saved | changes).items() if v is not None}
        if updated != saved:
            if updated:
                write_json(path, updated)
                path.chmod(0o600)
            else:
                path.unlink(missing_ok=True)
        return updated
