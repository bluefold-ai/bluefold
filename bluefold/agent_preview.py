"""Display only the leading text field of a provider's in-progress JSON."""

import json
import re

CREDENTIAL = re.compile(
    r"(?i)\b(?:sk-|gh[pousr]_|github_pat_|xox[baprs]-|AKIA[A-Z0-9]{16}|bearer\s|eyJ[\w-]+\.)"
    r"|(?:api[ _-]?key|secret|password|token|authorization)\s*['\"]?\s*[:=]|-----BEGIN .*PRIVATE KEY"
)


def first_string(raw, prefix_pattern):
    """Decode just the first JSON string field, never partial edits or tool data."""
    prefix = prefix_pattern.match(raw)
    if not prefix:
        return ""
    try:
        text, _ = json.JSONDecoder().raw_decode(raw, prefix.end())
    except ValueError:
        # A chunk may end half way through an escape, a surrogate pair, or
        # a credential. Wait until we have a complete word before displaying.
        try:
            text = json.loads(raw[prefix.end():] + '"')
        except ValueError:
            return ""
        # An unfinished Latin word can be an API key. East Asian text
        # generally has no spaces and can safely stream between characters.
        text = re.sub(r"(?<![\x21-\x7e])[\x21-\x7e]+$", "", text)
    return text
