"""Compare two agents that both reply 'saved' using a temporary SQLite store."""

import argparse
import hashlib
import json
import sqlite3
import uuid
from contextlib import closing
from pathlib import Path
from tempfile import TemporaryDirectory

from loopomi import api


def attempt(database, *, write, reply_only=False):
    """Run one task against a fresh store. The harness supplies the fresh target."""
    run_id = uuid.uuid4().hex
    target = "item-" + uuid.uuid4().hex
    with closing(sqlite3.connect(database)) as writer, writer:
        writer.execute("CREATE TABLE items (value TEXT NOT NULL)")
        writer.execute("INSERT INTO items VALUES ('old')")
        if write:
            writer.execute("UPDATE items SET value = ?", (target,))
    response = "saved"

    # Read after the writer has committed and closed, even for the weaker check.
    with closing(sqlite3.connect(database)) as reader:
        observed, = reader.execute("SELECT value FROM items").fetchone()

    if reply_only:
        passed = response == "saved"
        rule = dict(kind="reply", fingerprint="reply-equals-saved")
    else:
        passed = observed == target
        rule = dict(kind="state", fingerprint="fresh-read-equals-current-target")
    return {
        "id": "save-item", "prompt": "Save this run's item.", "expected": "saved",
        "response": response, "verdict": "pass" if passed else "fail", "simulated": True,
        "check": dict(id="save@1", name="Save item", **rule),
        "state": dict(source="live", fingerprint=hashlib.sha256(observed.encode()).hexdigest(), runId=run_id),
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("project", type=Path, nargs="?", help="New folder for a Loopomi project and three JSONL files")
    args = parser.parse_args(argv)
    with TemporaryDirectory() as tmp:
        work = Path(tmp)
        project = args.project or work / "project"
        try:
            project.mkdir(mode=0o700)
        except FileExistsError:
            parser.error("Choose a new project folder.")

        baseline = attempt(work / "before.db", write=False)
        candidates = {
            "committed": attempt(work / "committed.db", write=True),
            "reply-only": attempt(work / "skipped.db", write=False, reply_only=True),
        }
        for name, row in {"baseline": baseline, **candidates}.items():
            (project / f"{name}.jsonl").write_text(json.dumps(row) + "\n", encoding="utf-8")

        api.import_agent_run(project, "baseline", [baseline])
        stamp = api.regression_suite(project, "baseline")["stamp"]
        for name, row in candidates.items():
            api.score_traces(project, "baseline", name, stamp, [row])
            card = api.agent_scorecard(project, "baseline", name, require_checks=True)
            case, = card["rows"]
            print(f"{name}: {case['before']['checked']} -> {case['after']['checked']}, "
                  f"check {case['checkComparison']}, state {case['stateComparison']}, "
                  f"{card['fixed']} fixed, {card['unknown']} unknown")
        if args.project:
            print(f"Open {project} in Loopomi and choose Regression.")


if __name__ == "__main__":
    main()
