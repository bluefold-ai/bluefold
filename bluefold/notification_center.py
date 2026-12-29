"""The notification API. Only a check can contact the official public feed."""

import http.client
from datetime import UTC, datetime
from pathlib import Path

from . import __version__, notifications
from .announcement_feed import MAX_BYTES, parse_feed
from .engine import Problem
from .engine.api import call
from .engine.files import home, locked, now, read_json, write_json
from .preferences import client_preferences

_BUNDLE = Path(__file__).with_name("announcements.json")
_INTERVAL = 15 * 60


def _status():
    path = home() / "announcement-check.json"
    if path.is_file() and not path.is_symlink() and path.stat().st_size < 1024:
        try:
            data = read_json(path)
            if isinstance(data, dict):
                result = {"failed": data.get("failed") is True}
                if data.get("bundle") == __version__:
                    result["bundle"] = __version__
                for key in ("attemptedAt", "checkedAt"):
                    if key in data:
                        value = datetime.fromisoformat(data[key])
                        if value.tzinfo != UTC or value.isoformat() != data[key]:
                            return {}
                        result[key] = data[key]
                return result
        except (ValueError, TypeError, RecursionError):
            pass
    return {}


def _save(state):
    write_json(home() / "announcement-check.json", state)


def _include_bundle():
    # Start offline after an install or upgrade. Never resurrect an older
    # announcement that a successful check has already withdrawn.
    with locked(home() / ".announcement-check.lock", wait=0) as acquired:
        if acquired is None:
            return
        state = _status()
        if state.get("bundle") == __version__:
            return
        try:
            with _BUNDLE.open("rb") as stream:
                items = parse_feed(stream.read(MAX_BYTES + 1))
        except (OSError, ValueError):
            return  # A broken installation must not hide local messages.
        if state.get("checkedAt"):
            checked = datetime.fromisoformat(state["checkedAt"])
            items = [item for item in items if datetime.fromisoformat(item["createdAt"]) > checked]
        if items or not state.get("checkedAt"):
            notifications.accept_announcements(items, snapshot=bool(state.get("checkedAt")))
        _save({**state, "bundle": __version__})


def _fetch():
    # A fixed public URL, no redirects, cookies, device IDs or project data.
    connection = http.client.HTTPSConnection("raw.githubusercontent.com", timeout=8)
    try:
        connection.request("GET", "/yoomi-labs/yoomi/main/bluefold/announcements.json")
        with connection.getresponse() as response:
            size = response.length
            if response.status != 200 or (size is not None and size > MAX_BYTES):
                raise ValueError
            data = response.read(MAX_BYTES + 1)
            if size is not None and len(data) != size:
                raise ValueError
            return parse_feed(data)
    finally:
        connection.close()


@call
def check_announcements(automatic=False):
    """Manual checks are explicit. Only opted-in clients may poll in the background."""
    if type(automatic) is not bool:
        raise Problem("Choose manual or automatic checks.")
    with locked(home() / ".announcement-check.lock", wait=0) as acquired:
        if acquired is None:
            if automatic:
                return False
            raise Problem("Yoomi is already checking for announcements. Try again shortly.", "busy")
        state = _status()
        if automatic:
            if not client_preferences().get("automaticAnnouncements"):
                return False
            if state.get("attemptedAt"):
                age = (datetime.now(UTC) - datetime.fromisoformat(state["attemptedAt"])).total_seconds()
                if 0 <= age < _INTERVAL:
                    return False
        try:
            items = _fetch()
        except (OSError, ValueError, http.client.HTTPException):
            _save({**state, "attemptedAt": now(), "failed": True})
            raise Problem("Could not check Yoomi announcements on GitHub. Your saved notifications are still available.", "unavailable") from None
        notifications.accept_announcements(items)
        stamp = now()
        _save({"checkedAt": stamp, "attemptedAt": stamp, "failed": False, "bundle": __version__})
        return True


@call
def notification_inbox(revision=None):
    if revision is None:
        _include_bundle()
    state = _status()
    return dict(notifications.inbox_if_changed(revision), checkedAt=state.get("checkedAt"), failed=state.get("failed") is True)


@call
def send_notification(title, body, level="info"):
    return notifications.send(title, body, level)


@call
def mark_notifications_read(ids):
    return notifications.mark_read(ids)


@call
def dismiss_notification(id):
    return notifications.dismiss(id)
