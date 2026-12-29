"""One local inbox for all windows and projects in a Yoomi home."""

import re
import uuid
from collections import OrderedDict
from datetime import UTC, datetime

from .announcement_feed import LEVELS, MAX_ITEMS, valid_text
from .engine import Problem
from .engine.files import digest, home, locked, read_json, write_json

_ANNOUNCEMENT = re.compile(r"announcement:[a-z0-9][a-z0-9_-]{0,63}")
_LOCAL = re.compile(r"(?:local|task):[a-f0-9]{32}")
_FIELDS = {"id", "source", "title", "body", "createdAt", "read", "level"}
_LOCAL_LIMIT, _DISMISSED_LIMIT = 100, 200
_FILE_ERROR = "Could not open or save notifications. Check the Yoomi data folder."


def _id(value):
    return isinstance(value, str) and (_LOCAL.fullmatch(value) or _ANNOUNCEMENT.fullmatch(value))


def _utc(value):
    parsed = datetime.fromisoformat(value)
    return parsed.tzinfo == UTC and value in (parsed.isoformat(), parsed.isoformat().replace("+00:00", "Z"))


def _valid(item):
    if not isinstance(item, dict):
        return False
    official = item.get("source") == "announcement"
    if item.keys() != (_FIELDS | {"expiresAt"} if official else _FIELDS):
        return False
    try:
        return (_id(item["id"]) and item["id"].partition(":")[0] == item["source"]
                and type(item["read"]) is bool and item["level"] in LEVELS
                and valid_text(item["title"], 100) and valid_text(item["body"], 1000, multiline=True)
                and _utc(item["createdAt"])
                and (not official or _utc(item["expiresAt"])))
    except (ValueError, TypeError, OverflowError):
        return False


def _load(path):
    if path.is_file() and path.stat().st_size <= 1_048_576:
        try:
            data = read_json(path)
            if isinstance(data, dict) and isinstance(data.get("items"), list) and isinstance(data.get("dismissed"), list):
                return data
        except (ValueError, RecursionError):
            pass
    return {"items": [], "dismissed": []}


def _retained(records, dismissed, now):
    # Local activity cannot crowd out an active announcement (or vice versa).
    remaining = {True: MAX_ITEMS, False: _LOCAL_LIMIT}
    for row in sorted(records.values(), key=lambda row: datetime.fromisoformat(row["createdAt"]), reverse=True):
        official = row["source"] == "announcement"
        if not remaining[official] or row["id"] in dismissed:
            continue
        if official and datetime.fromisoformat(row["expiresAt"]) <= now:
            continue
        remaining[official] -= 1
        yield row


def _store(change=None, *, wait=None):
    path = home() / "notifications.json"
    lock = path.with_name(".notifications.lock")
    try:
        if change is None and not path.is_file():
            return []
        if lock.is_symlink() or path.is_symlink() or path.exists() and not path.is_file():
            raise Problem("Use regular files for notifications.", "file_error")
        with locked(lock, wait=wait) as acquired:
            if acquired is None:
                return None
            saved = _load(path)
            dismissed = [k for k in saved["dismissed"][-_DISMISSED_LIMIT:] if isinstance(k, str) and _ANNOUNCEMENT.fullmatch(k)]
            records = OrderedDict((row["id"], row.copy()) for row in saved["items"] if _valid(row))
            if change:
                change(records, dismissed)
            now = datetime.now(UTC)
            items = list(_retained(records, set(dismissed), now))
            state = {"items": items, "dismissed": dismissed[-_DISMISSED_LIMIT:]}
            if change and state != saved:
                write_json(path, state)
                path.chmod(0o600)
            # Retain scheduled announcements on disk so they appear even offline.
            return [row for row in items if row["source"] != "announcement" or datetime.fromisoformat(row["createdAt"]) <= now]
    except OSError:
        raise Problem(_FILE_ERROR, "file_error") from None


def inbox():
    return _store()


def inbox_if_changed(revision=None):
    """Poll cheaply between writes, refreshing on minute boundaries for scheduled notices."""
    try:
        stat = (home() / "notifications.json").lstat()
    except FileNotFoundError:
        stamp = "empty"
    except OSError:
        raise Problem(_FILE_ERROR, "file_error") from None
    else:
        stamp = digest([stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns, int(datetime.now(UTC).timestamp()) // 60])
    return {"revision": stamp, "items": None if revision == stamp else inbox()}


def _send(source, title, body, level):
    if not valid_text(title, 100):
        raise Problem("Enter a single-line title of up to 100 characters.")
    if not valid_text(body, 1000, multiline=True):
        raise Problem("Enter a message of up to 1,000 characters.")
    if level not in LEVELS:
        raise Problem("Choose a supported notification level.")
    key = source + ":" + uuid.uuid4().hex
    item = dict(id=key, title=title.strip(), body=body.strip(), source=source, level=level, read=False)

    def insert(records, _):
        item["createdAt"] = datetime.now(UTC).isoformat()
        records[key] = item
        records.move_to_end(key, last=False)  # Newest first even when two writes share a timestamp.

    # A background worker must be able to finish even if the inbox lock is busy.
    saved = _store(insert, wait=0.15 if source == "task" else None)
    return item if saved is not None else None


def send(title, body, level="info"):
    return _send("local", title, body, level)


def task_notice(title, body, level):
    return _send("task", title, body, level)


def mark_read(ids):
    if not isinstance(ids, list) or len(ids) > _LOCAL_LIMIT + MAX_ITEMS or not all(map(_id, ids)):
        raise Problem("Select notifications from the inbox.")

    def mark(records, _):
        for key in ids:
            if key in records:
                records[key]["read"] = True

    return _store(mark)


def dismiss(id):
    if not _id(id):
        raise Problem("Select a notification from the inbox.")

    def remove(records, dismissed):
        if records.pop(id, None) and _ANNOUNCEMENT.fullmatch(id):
            dismissed.append(id)

    return _store(remove)


def accept_announcements(items, *, snapshot=False):
    """A live feed can withdraw items. An offline upgrade can only add to that feed."""
    def replace(records, _):
        previous = {} if snapshot else {key: records.pop(key) for key in list(records) if _ANNOUNCEMENT.fullmatch(key)}
        for item in items:
            key = "announcement:" + item["id"]
            if key not in records:
                records[key] = dict(item, id=key, source="announcement", read=previous.get(key, {}).get("read", False))

    return _store(replace)
