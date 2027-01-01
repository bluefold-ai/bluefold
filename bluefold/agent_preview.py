"""Display only the known leading text fields of a provider's in-progress JSON."""

import json
import re

CREDENTIAL = re.compile(
    r"(?i)\b(?:sk-|gh[pousr]_|github_pat_|xox[baprs]-|AKIA[A-Z0-9]{16}|bearer\s|eyJ[\w-]+\.)"
    r"|(?:api[ _-]?key|secret|password|token|authorization)\s*['\"]?\s*[:=]|-----BEGIN .*PRIVATE KEY"
)


_KEY = re.compile(r'\s*"(\w{1,64})"\s*:\s*(?=")')
_OPEN = re.compile(r"\s*\{")
_NEXT = re.compile(r"\s*,")


def first_string(raw, prefix_pattern):
    """Decode just the first JSON string field, never partial edits or tool data."""
    prefix = prefix_pattern.match(raw)
    return _string(raw, prefix.end())[0] if prefix else ""


def string_fields(raw, names):
    """Text fields in the order they arrive. An unknown name or any other value ends the preview."""
    found = {}
    place = _OPEN.match(raw)
    while place and (key := _KEY.match(raw, place.end())) and key[1] in names and key[1] not in found:
        found[key[1]], end = _string(raw, key.end())
        if end is None:
            break
        place = _NEXT.match(raw, end)
    return found


def _string(raw, start):
    """The string at `start` and where it ends, or None while it is still arriving."""
    try:
        return json.JSONDecoder().raw_decode(raw, start)
    except ValueError:
        # A chunk may end half way through an escape, a surrogate pair, or
        # a credential. Wait until we have a complete word before displaying.
        try:
            text = json.loads(raw[start:] + '"')
        except ValueError:
            return "", None
        # An unfinished Latin word can be an API key. East Asian text
        # generally has no spaces and can safely stream between characters.
        return re.sub(r"(?<![\x21-\x7e])[\x21-\x7e]+$", "", text), None
