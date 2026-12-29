"""Follow one explicitly selected trace file. Only the opt-in command saves anything."""

import argparse
import codecs
import hashlib
import json
import os
import stat
import sys
import time
from pathlib import Path

from .engine import Problem
from .trace_readers import INCOMPLETE, parse_trace

LIMIT = 2 * 1024 * 1024


def _file(path):
    if not isinstance(path, str) or not path or path.startswith(("//", "\\\\")) or (path.startswith("~") and not path.startswith(("~/", "~\\"))):
        raise Problem("Choose one local trace file by its full path")
    try:
        file = Path(path).expanduser()
        if not file.is_absolute() or file.drive.startswith("\\\\"):
            raise Problem("Use the full path of the trace file, or start with ~/")
        return file
    except (OSError, RuntimeError, ValueError):
        raise Problem("Check the path of the trace file") from None


def _read(path):
    """Reopen every time to follow rotation. Refuse pipes and links before opening and check the handle too."""
    file = _file(path)

    def check(info):
        if not stat.S_ISREG(info.st_mode):
            raise Problem("Choose a regular trace file")
        if info.st_size > LIMIT:
            raise Problem("The trace file exceeds 2 MiB. Rotate it between runs")

    try:
        check(file.lstat())
        flags = getattr(os, "O_NONBLOCK", 0) | getattr(os, "O_NOFOLLOW", 0)
        with open(file, "rb", opener=lambda name, mode: os.open(name, mode | flags)) as source:
            check(os.fstat(source.fileno()))
            data = source.read(LIMIT + 1)
        if len(data) > LIMIT:
            raise Problem("The trace file exceeds 2 MiB. Rotate it between runs")
        return data
    except FileNotFoundError:
        raise Problem("The selected trace file is missing. Check the path or wait for the next file", "not_found") from None
    except (OSError, ValueError):
        raise Problem("Cannot read the selected trace file. Check the path and permissions") from None


def _text(data):
    try:
        # Keep a partial last row even if the writer stopped in the middle of a character.
        return codecs.getincrementaldecoder("utf-8-sig")().decode(data).replace("\r\n", "\n").replace("\r", "\n")
    except UnicodeDecodeError:
        raise Problem("Choose a UTF-8 JSON or JSON Lines trace file") from None


def _parse(text):
    if not text.strip():
        return None
    try:
        return parse_trace(text)
    except Problem:
        # The first JSONL row or a pretty-printed OTLP object may still be arriving.
        first = text.lstrip().partition("\n")[0].strip()
        if first.startswith("{") and not first.endswith("}") and not text.rstrip().endswith("}"):
            return None
        raise


def poll(project: str | None, path: str, previous: str | None = None) -> dict:
    """A read-only snapshot. The project is only needed if the user separately chooses to save it."""
    data = _read(path)
    cursor = hashlib.sha256(data).hexdigest()
    changed = cursor != previous
    return dict(cursor=cursor, changed=changed, trace=_parse(_text(data)) if changed else None)


def _finished(text):
    """Yield completed JSONL turns separately, even if several arrived between polls, or one OTLP export."""
    if not text.strip():
        return
    if "resourceSpans" in _object(text):
        yield text.strip()
        return

    rows = text.rstrip().split("\n", 5000)
    if len(rows) > 5000:
        raise Problem("Rotate the trace file before it exceeds 5,000 lines")
    start = end = 0
    for row in rows:
        end += len(row) + 1
        if row.strip() and _object(row).get("type") in ("turn.completed", "turn.failed", "result"):
            yield text[start:end].strip()
            start = end


def _object(row):
    try:
        obj = json.loads(row)
        if isinstance(obj, dict):
            return obj
    except (ValueError, RecursionError):
        pass
    return {}


def _collect(args):
    from .api import import_trace

    previous = None
    known = set()
    while True:
        try:
            data = _read(args.path)
        except Problem as error:
            if error.code != "not_found" or args.once:
                raise
            data = None
        if previous is None and not args.once:
            # The startup snapshot is fixed before callers see this signal.
            print("Watching for new completed traces. Press Ctrl+C to stop.", flush=True)
        if data is None:
            # Rotation or a file that has not yet been created.
            previous = b""
            time.sleep(args.interval)
            continue

        cursor = hashlib.sha256(data).digest()
        if cursor != previous:
            current = set()
            saved = 0
            for index, text in enumerate(_finished(_text(data))):
                key = (index, hashlib.sha256(text.encode()).digest())
                if (args.once or previous is not None) and key not in known:
                    trace = _parse(text)
                    if trace and INCOMPLETE not in trace["notes"]:
                        import_trace(project=args.project, text=text, name=args.name, version=args.version)
                        saved += 1
                current.add(key)
            if saved:
                print(f"Completed traces saved: {saved}", flush=True)
            elif args.once:
                print("No completed trace to save.", flush=True)
            previous, known = cursor, current
        if args.once:
            return
        time.sleep(args.interval)


def main(argv=None):
    parser = argparse.ArgumentParser(description="Save new completed traces from one local log while the Loopomi window is closed.")
    parser.add_argument("--project", required=True, help="Existing Loopomi project folder")
    parser.add_argument("--path", required=True, help="Full path to a JSONL event stream or OTLP JSON file")
    parser.add_argument("--name", required=True, help="Name to show in Eval")
    parser.add_argument("--version", required=True, help="Agent version to show in Eval")
    parser.add_argument("--interval", type=float, default=2, help="Seconds between reads (0.5 to 3600, default 2)")
    parser.add_argument("--once", action="store_true", help="Import completed traces present now and exit")
    args = parser.parse_args(argv)
    if not 0.5 <= args.interval <= 3600:
        parser.error("Choose an interval from 0.5 to 3600 seconds")
    if not all(value.isprintable() and value.strip() and len(value) <= limit for value, limit in ((args.name, 80), (args.version, 40))):
        parser.error("Provide a short printable name and version")
    try:
        project = Path(args.project).expanduser().absolute()
        if not project.is_dir():
            raise Problem("Choose an existing project folder")
        args.project = str(project)
        _collect(args)
    except KeyboardInterrupt:
        return 0
    except (Problem, OSError, ValueError, RuntimeError):
        # Import errors can contain project paths or file details. Never print these.
        print("Could not collect the trace. Check the file, format, size and project permissions.", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
