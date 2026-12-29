"""Shared checks for official announcements in the app and the repository."""

import json
import re
import unicodedata
from datetime import datetime

MAX_BYTES = 64 * 1024
MAX_ITEMS = 50
LEVELS = ("info", "success", "warning", "error")
_FIELDS = {"id", "title", "body", "level", "createdAt", "expiresAt"}


def valid_text(value, limit, *, multiline=False):
    if not isinstance(value, str) or len(value) > limit:
        return False
    # Reject hidden format controls (including bidi overrides). Allow joiners
    # for scripts and emoji that need them, and line breaks in the body only.
    text = value.replace("\u200c", "").replace("\u200d", "")
    return bool(text.strip()) and all(
        (multiline and c == "\n") or unicodedata.category(c) not in {"Cc", "Cf", "Cs", "Zl", "Zp"} for c in text
    )


def _unique(pairs):
    obj = dict(pairs)
    if len(obj) != len(pairs):
        raise ValueError
    return obj


def _time(value):
    if not isinstance(value, str) or not re.fullmatch(r"[0-9]{4}-[0-9]{2}-[0-9]{2}T[0-9]{2}:[0-9]{2}:[0-9]{2}Z", value):
        raise ValueError("Use UTC dates in YYYY-MM-DDTHH:MM:SSZ format.")
    return datetime.fromisoformat(value)


def parse_feed(data: bytes) -> list[dict]:
    """Check the entire feed before accepting any record. The caller handles expiry."""
    if not isinstance(data, bytes) or len(data) > MAX_BYTES:
        raise ValueError("Use an announcement feed of at most 64 KiB.")
    try:
        feed = json.loads(data.decode("utf-8"), object_pairs_hook=_unique)
    except (ValueError, RecursionError):
        raise ValueError("Use valid UTF-8 JSON with unique keys.") from None
    if (not isinstance(feed, dict) or feed.keys() != {"schema", "announcements"}
            or type(feed["schema"]) is not int or feed["schema"] != 1):
        raise ValueError("Use schema 1 and an announcements list.")
    items = feed["announcements"]
    if not isinstance(items, list) or len(items) > MAX_ITEMS:
        raise ValueError(f"Keep at most {MAX_ITEMS} announcements in the list.")
    seen = set()
    for i, item in enumerate(items, 1):
        if not isinstance(item, dict) or item.keys() != _FIELDS:
            raise ValueError(f"Check the fields in announcement {i}.")
        key = item["id"]
        if not isinstance(key, str) or not re.fullmatch("[a-z0-9][a-z0-9_-]{0,63}", key) or key in seen:
            raise ValueError(f"Choose a unique lowercase ID for announcement {i}.")
        seen.add(key)
        if not valid_text(item["title"], 100) or not valid_text(item["body"], 1000, multiline=True):
            raise ValueError(f"Use plain text for {key}, with up to 100 characters in the title and 1,000 in the body.")
        if item["level"] not in LEVELS:
            raise ValueError(f"Choose a level for {key} from {', '.join(LEVELS)}.")
        if _time(item["expiresAt"]) <= _time(item["createdAt"]):
            raise ValueError(f"Set the expiry for {key} after its creation time.")
    return items
