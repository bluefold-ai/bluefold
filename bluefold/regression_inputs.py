"""Score JSONL files or their contents through Verify without opening the user's project."""

import io
import json
import os
import stat
import tempfile
from pathlib import Path

from . import api
from .engine import Problem

_MAX_BYTES = 8 * 1024 * 1024
_MAX_ROWS = 5000
_REQUIRED = {"id", "prompt", "expected", "response"}
_FIELDS = _REQUIRED | {"verdict", "check", "state", "simulated", "capped", "truncated",
                       "durationMs", "generationMs", "costUsd", "inputTokens", "outputTokens"}


def _unique(pairs):
    result = dict(pairs)
    if len(result) != len(pairs):
        raise ValueError
    return result


def _invalid_number(value):
    # Python's JSON parser otherwise accepts NaN and infinities.
    raise ValueError


def _read(path, side):
    # Opening a pipe for reading must not leave a CI job waiting for a writer.
    def opener(name, flags):
        return os.open(name, flags | getattr(os, "O_NONBLOCK", 0))

    try:
        with open(Path(path), "rb", opener=opener) as stream:
            info = os.fstat(stream.fileno())
            if not stat.S_ISREG(info.st_mode):
                raise Problem(f"Use a regular JSONL file for the {side}.")
            data = stream.read(_MAX_BYTES + 1)
    except (OSError, TypeError, ValueError):
        raise Problem(f"Cannot read the {side} file. Check the path and permissions.") from None
    return info, data


def _text(value, side):
    if not isinstance(value, str):
        raise Problem(f"Supply the {side} as UTF-8 JSONL text.")
    try:
        return None, value.encode("utf-8")
    except UnicodeError:
        raise Problem(f"Supply the {side} as UTF-8 JSONL text.") from None


def _rows(data, side):
    if len(data) > _MAX_BYTES:
        raise Problem(f"Use a {side} file of at most 8 MiB.")
    rows = []
    for line, raw in enumerate(io.BytesIO(data), 1):
        where = f"{side.capitalize()} line {line}"
        try:
            text = raw.decode("utf-8-sig" if line == 1 else "utf-8")
            if not text.strip():
                continue
            row = json.loads(text, object_pairs_hook=_unique, parse_constant=_invalid_number)
        except (ValueError, RecursionError):
            raise Problem(f"{where} needs valid UTF-8 JSON with unique keys and finite numbers.") from None
        if len(rows) >= _MAX_ROWS:
            raise Problem(f"Use at most 5,000 results in the {side} file.")
        if not isinstance(row, dict) or not _REQUIRED.issubset(row):
            raise Problem(f"{where} needs an object with id, prompt, expected and response.")
        if "trial" in row:
            raise Problem(f"{where} contains a trial. Use one result per task.")
        if row.keys() - _FIELDS:
            raise Problem(f"{where} contains unsupported fields. Check the JSONL schema and spelling.")
        rows.append(row)
    if not rows:
        raise Problem(f"The {side} file needs at least one result.")
    return rows


def _import(project, read, side, source, previous=None):
    info, data = read(source, side)
    if previous and os.path.samestat(previous, info):
        raise Problem("Choose separate baseline and candidate files.")
    rows = _rows(data, side)
    try:
        api.import_agent_run(project, side, rows)
    except Problem as error:
        # Only the importer's validation messages are safe to print in CI.
        if error.code == "bad_input":
            raise Problem(f"{side.capitalize()} {error}") from None
        raise
    return info


def score_files(baseline, candidate, **limits):
    return _score(_read, baseline, candidate, **limits)


def score_data(baseline, candidate, **limits):
    """Read only the provided text. A path can never select a file on the server."""
    return _score(_text, baseline, candidate, **limits)


def _score(read, baseline, candidate, *, require_checks=False, deadline_ms=None, budget_usd=None):
    """Keep both full suites so Verify can identify missing or changed tasks in either direction."""
    try:
        with tempfile.TemporaryDirectory(prefix="bluefold-regression-") as project:
            first = _import(project, read, "baseline", baseline)
            _import(project, read, "candidate", candidate, first)
            return api.agent_scorecard(project, "baseline", "candidate", require_checks=require_checks,
                                       deadline_ms=deadline_ms, budget_usd=budget_usd, for_regression=True)
    except (OSError, Problem) as error:
        if isinstance(error, Problem) and error.code == "bad_input":
            raise
        raise Problem("Cannot use the temporary regression workspace. Check disk space and permissions.") from None
