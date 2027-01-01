"""One-use workflow families and recoverable blind submissions for local studies."""

import copy
import hashlib
import json
import sqlite3
from contextlib import closing

from . import benchmark

_FIELDS = ("id", "source", "family", "workflow")


def digest(value):
    raw = json.dumps(value, sort_keys=True, allow_nan=False, separators=(",", ":"))
    return hashlib.sha256(raw.encode()).hexdigest()


def _keys(rows):
    if not rows or any(
        not isinstance(r, dict)
        or any(not isinstance(r.get(k), str) or not r[k].strip() for k in _FIELDS)
        for r in rows
    ):
        raise ValueError("Supply stable task, source, family and workflow identifiers.")
    return {k: {r[k].strip().casefold() for r in rows} for k in _FIELDS}


def audit(history, panel):
    """Count source reuse separately from paraphrases of known workflows."""
    past, future = _keys(history), _keys(panel)
    if len(future["id"]) != len(panel):
        raise ValueError("Duplicate panel IDs.")
    overlaps = {k: len(past[k] & values) for k, values in future.items()}
    unique = len(future["workflow"]) == len(panel)
    return dict(
        history=len(history),
        cases=len(panel),
        distinct={k: len(v) for k, v in future.items()},
        overlaps=overlaps,
        knownWorkflows=sum(
            r["workflow"].strip().casefold() in past["workflow"] for r in panel
        ),
        eligible=unique and not any(overlaps.values()),
    )


def _reserve(ledger, panel, freeze):
    # One transaction covers individual keys. Changing a folder, order, task
    # ID, policy or a subset of the panel cannot buy another look.
    ledger.parent.mkdir(parents=True, exist_ok=True)
    with closing(sqlite3.connect(ledger)) as db, db:
        db.execute("CREATE TABLE IF NOT EXISTS freezes (freeze TEXT PRIMARY KEY)")
        db.execute(
            "CREATE TABLE IF NOT EXISTS used (item TEXT PRIMARY KEY, freeze TEXT NOT NULL)"
        )
        try:
            db.execute("INSERT INTO freezes VALUES (?)", (freeze,))
            db.executemany(
                "INSERT INTO used VALUES (?,?)",
                (
                    (digest([k, v]), freeze)
                    for k, values in _keys(panel).items()
                    for v in values
                ),
            )
        except sqlite3.IntegrityError as exc:
            raise ValueError("This workflow panel is already spent.") from exc


def submit(
    *,
    verify,
    history,
    panel,
    previous_inputs,
    requests,
    predict,
    ledger,
    folder,
    freeze,
):
    """Recompute the frozen development decision *before* consuming any input.

    The host owns all callbacks and the shared ledger. No scorer is called.
    Interrupted inference spends the panel. Once predictions are written, a
    grading interruption can resume only from that exact blind submission.
    """
    search = verify()
    if search["status"] != "improved" or not search["winner"]:
        raise ValueError("No eligible development winner. Keep the panel sealed.")
    if not audit(history, panel)["eligible"]:
        raise ValueError("Repeated workflow, family or source. Use a fresh panel.")
    path = folder / "blind.json"
    if path.exists():
        raise FileExistsError(path)
    if not isinstance(freeze, str) or len(freeze) != 64:
        raise ValueError("Require the pinned study digest.")
    folder.mkdir(parents=True, exist_ok=True)
    _reserve(ledger, panel, freeze)
    rows = requests()
    if (
        not isinstance(rows, list)
        or any(not isinstance(r, dict) or r.keys() != {"id", "input"} for r in rows)
        or [r["id"] for r in rows] != [r["id"] for r in panel]
    ):
        raise ValueError("Use exactly the frozen, unlabeled requests in order.")
    separation = benchmark.separation(dict(history=previous_inputs, acceptance=rows))
    if separation["nearPairs"]:
        raise ValueError("Near-duplicate acceptance request.")

    submission = dict(
        freeze=freeze,
        requests=digest(rows),
        panel=digest(panel),
        separation=separation,
        document=predict(copy.deepcopy(rows), search["winner"]["policy"]),
    )
    payload = json.dumps(submission, allow_nan=False, ensure_ascii=False)
    with path.open("x", encoding="utf-8") as fp:
        fp.write(payload)
    with closing(sqlite3.connect(ledger)) as db, db:
        db.execute(
            "CREATE TABLE IF NOT EXISTS submissions (freeze TEXT PRIMARY KEY, blind TEXT NOT NULL)"
        )
        db.execute("INSERT INTO submissions VALUES (?,?)", (freeze, digest(submission)))
    return submission


def resume(ledger, folder, freeze):
    """Return only the already recorded submission. Never retry a predictor."""
    data = json.loads((folder / "blind.json").read_text(encoding="utf-8"))
    with closing(sqlite3.connect(ledger)) as db:
        record = db.execute(
            "SELECT blind FROM submissions WHERE freeze=?", (freeze,)
        ).fetchone()
    if not record or record[0] != digest(data) or data["freeze"] != freeze:
        raise ValueError("Missing or changed blind submission.")
    return data
