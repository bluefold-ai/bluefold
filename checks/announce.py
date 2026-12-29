"""Prepare a public Yoomi announcement for review. All changes stay in the checkout."""

import argparse
import json
import sys
import tempfile
from datetime import UTC, datetime, timedelta
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if __name__ == "__main__":
    sys.path.insert(0, str(ROOT))

from bluefold.announcement_feed import LEVELS, MAX_BYTES, parse_feed  # noqa: E402

FEED = ROOT / "bluefold" / "announcements.json"


def _stamp(date):
    return date.strftime("%Y-%m-%dT%H:%M:%SZ")


def _change(args, items):
    now = datetime.now(UTC)
    created = _stamp(now)
    exists = any(row["id"] == args.id for row in items)
    keep = [row for row in items if row["expiresAt"] > created]
    if args.command == "withdraw":
        if not exists:
            raise ValueError("Unknown announcement. Run check to list the IDs.")
        return [row for row in keep if row["id"] != args.id]
    if exists:
        raise ValueError("This ID already exists. Use a new ID for each announcement.")
    if args.days <= 0:
        raise ValueError("Use a positive number of days.")
    new = dict(id=args.id, title=args.title, body=args.body, level=args.level,
               createdAt=created, expiresAt=_stamp(now + timedelta(days=args.days)))
    return [new, *keep]


def _save(path, data):
    with tempfile.TemporaryDirectory(dir=path.parent) as folder:
        tmp = Path(folder) / path.name
        tmp.write_bytes(data)
        tmp.replace(path)


def main(argv=None, *, path=FEED):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("check", help="Validate and list announcements")
    add = sub.add_parser("add", help="Add a public message and prune expired entries")
    withdraw = sub.add_parser("withdraw", help="Remove a message and prune expired entries")
    for command in (add, withdraw):
        command.add_argument("id", help="Unique lowercase ID, e.g. maintenance-2027-01")
        command.add_argument("--preview", action="store_true", help="Show the proposed feed without writing")
    add.add_argument("--title", required=True, help="Up to 100 characters")
    add.add_argument("--body", required=True, help="Up to 1,000 characters of plain text")
    add.add_argument("--level", choices=LEVELS, default="info")
    add.add_argument("--days", type=int, default=7, help="Days until expiry (default 7)")
    args = parser.parse_args(argv)
    try:
        with path.open("rb") as source:
            items = parse_feed(source.read(MAX_BYTES + 1))
        if args.command == "check":
            print("Announcement feed is valid.")
            for row in items:
                print(row["id"], row["expiresAt"], row["level"], row["title"], sep="  ")
            return
        proposal = {"schema": 1, "announcements": _change(args, items)}
        data = (json.dumps(proposal, ensure_ascii=False, indent=2) + "\n").encode("utf-8")
        parse_feed(data)
        if args.preview:
            print(data.decode("utf-8"), end="")
            return
        _save(path, data)
        print("Updated bluefold/announcements.json locally. Review the diff before publishing.")
    except (OSError, ValueError, OverflowError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
