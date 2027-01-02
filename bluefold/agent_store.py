"""Private investigation checkpoints, scoped to one project in the current Yoomi profile."""

import contextlib
import json
import sqlite3

from .core.agent import Event
from .core.control import resume
from .engine import Problem, tasks
from .engine.files import digest, home, locked


class Store:
    def __init__(self, project, run):
        self.path = home() / "agent-runs" / (digest(project) + ".sqlite3")
        self.run = run

    def job(self, id, attempt=1):
        # Keep the original task address readable. A retry gets a separate cancel flag and lock.
        parts = [self.path.stem, self.run, id]
        return "investigation-" + digest(parts if attempt == 1 else [*parts, attempt])[:32]

    def lock(self):
        # Serialize launch with interruption checks. Never hold this lock during a provider turn.
        path = self.path.parent / (self.job("") + ".lock")
        if path.parent.is_symlink() or path.is_symlink():
            raise Problem("Choose a local folder for investigation history.")
        path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
        return locked(path)

    @contextlib.contextmanager
    def transaction(self, *, create=False, writing=False):
        path = self.path
        if path.is_symlink() or path.parent.is_symlink():
            raise Problem("Choose a local folder for investigation history.")
        if not create and not path.exists():
            yield None
            return
        try:
            path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
            with contextlib.closing(sqlite3.connect(path, timeout=5)) as db, db:
                db.execute("PRAGMA trusted_schema=OFF")
                db.execute("PRAGMA secure_delete=ON")
                db.execute("BEGIN IMMEDIATE" if writing else "BEGIN")
                if create:
                    path.chmod(0o600)
                    db.execute("""CREATE TABLE IF NOT EXISTS runs (
                        id TEXT PRIMARY KEY, source TEXT NOT NULL, stamp TEXT NOT NULL,
                        state TEXT NOT NULL, body TEXT)""")
                    db.execute("CREATE INDEX IF NOT EXISTS by_source ON runs(source)")
                    db.execute("""CREATE TABLE IF NOT EXISTS continuations (
                        id TEXT PRIMARY KEY, selection TEXT NOT NULL, checkpoint TEXT NOT NULL)""")
                yield db
        except (sqlite3.Error, json.JSONDecodeError) as exc:
            raise Problem("Could not access the local investigation history.", "not_ready") from exc

    def create(self, row, stamp, selection=None):
        """An approval can only start one attempt, even after the visible record is deleted."""
        with self.transaction(create=True, writing=True) as db:
            old = db.execute("SELECT source, stamp, body FROM runs WHERE id=?", (row["id"],)).fetchone()
            if old:
                if old[:2] != (self.run, stamp) or old[2] is None:
                    raise Problem("Review a new investigation before starting.", "changed")
                return json.loads(old[2])
            db.execute("INSERT INTO runs VALUES(?,?,?,?,?)",
                       (row["id"], self.run, stamp, "running", json.dumps(row, allow_nan=False)))

            db.execute("INSERT INTO continuations VALUES(?,?,?)",
                       (row["id"], json.dumps(selection), digest([row, selection, stamp])))

    def continuation(self, row):
        """Private selection handles never appear in status or task listings."""
        with self.transaction() as db:
            saved = db.execute("""SELECT r.stamp, c.selection, c.checkpoint FROM runs r
                                  JOIN continuations c USING(id) WHERE r.id=? AND r.source=? AND r.state=?""",
                               (row["id"], self.run, row["state"])).fetchone() if db else None
            if saved:
                stamp, encoded, checkpoint = saved
                selection = json.loads(encoded)
                if digest([row, selection, stamp]) == checkpoint:
                    return selection, stamp
        raise Problem("The saved investigation changed. Start a new investigation.", "changed")

    def load(self, id=None):
        with self.transaction() as db:
            if db is not None:
                if id is None:
                    item = db.execute("SELECT body FROM runs WHERE source=? AND body IS NOT NULL ORDER BY (state='running') DESC, rowid DESC LIMIT 1",
                                      (self.run,)).fetchone()
                else:
                    item = db.execute("SELECT body FROM runs WHERE source=? AND id=?", (self.run, id)).fetchone()
                if item and item[0]:
                    return json.loads(item[0])
        if id is not None:
            raise Problem("This investigation is unavailable for this source.", "not_found")

    def summaries(self, validate=None):
        with self.transaction() as db:
            if db is None:
                return []
            if validate:
                # Recheck citations locally before advertising an answer as complete.
                rows = db.execute("""SELECT body FROM runs WHERE source=? AND body IS NOT NULL
                                     ORDER BY (state='running') DESC, rowid DESC""", (self.run,))
                fields = ("id", "state", "question", "startedAt", "agent")
                return [{k: row[k] for k in fields} for row in (validate(json.loads(body)) for body, in rows)]
            rows = db.execute("""SELECT id, state, json_extract(body, '$.question'),
                                        json_extract(body, '$.startedAt'), json_extract(body, '$.agent')
                                 FROM runs WHERE source=? AND body IS NOT NULL ORDER BY (state='running') DESC, rowid DESC""", (self.run,))
            return [dict(id=id, state=state, question=question, startedAt=at, agent=agent)
                    for id, state, question, at, agent in rows]

    def archives(self):
        """Read closed observations in one transaction without loading live attempts."""
        with self.transaction() as db:
            if db is not None:
                sql = """SELECT body FROM runs WHERE source=? AND body IS NOT NULL AND
                         state NOT IN ('running', 'interrupted') ORDER BY rowid DESC"""
                for body, in db.execute(sql, (self.run,)):
                    yield json.loads(body)

    def _replace(self, db, previous, row):
        # Compare the durable revision inside the same transaction as the event append.
        if not db or not db.execute(
            "UPDATE runs SET body=?,state=? WHERE id=? AND source=? AND state=? AND body=?",
            (json.dumps(row, allow_nan=False), row["state"], row["id"], self.run, previous["state"], json.dumps(previous)),
        ).rowcount:
            raise tasks.Cancelled
        if "attempt" not in row:  # Prior releases have no continuation table.
            return
        if row["state"] in ("done", "cancelled", "failed"):
            db.execute("DELETE FROM continuations WHERE id=?", (row["id"],))
            return
        saved = db.execute("""SELECT stamp,selection,checkpoint FROM runs
                              JOIN continuations USING(id) WHERE id=?""", (row["id"],)).fetchone()
        if not saved:
            raise Problem("The saved checkpoint is unavailable.", "changed")
        stamp, selection, checkpoint = saved
        handles = json.loads(selection)
        if checkpoint != digest([previous, handles, stamp]):
            raise Problem("The saved checkpoint changed.", "changed")
        db.execute("UPDATE continuations SET checkpoint=? WHERE id=?", (digest([row, handles, stamp]), row["id"]))

    def restart(self, row):
        updated = resume(row)
        with self.transaction(writing=True) as db:
            self._replace(db, row, updated)
        return updated

    def _current(self, db, id):
        item = db.execute("SELECT body FROM runs WHERE id=? AND source=?", (id, self.run)).fetchone() if db else None
        return json.loads(item[0]) if item and item[0] else None

    def save(self, row):
        with self.transaction(writing=True) as db:
            previous = self._current(db, row["id"])
            if (not previous or previous["state"] != "running" or previous.get("attempt") != row.get("attempt")
                    or previous.get("events", []) != row["events"][:len(previous.get("events", []))]
                    or len(row["events"]) <= len(previous.get("events", []))):
                raise tasks.Cancelled
            self._replace(db, previous, row)

    def delete(self, id):
        with self.transaction(writing=True) as db:
            if db is None or not db.execute(
                "UPDATE runs SET body=NULL WHERE source=? AND id=? AND state!='running' AND body IS NOT NULL",
                (self.run, id),
            ).rowcount:
                raise Problem("Stop the investigation before removing its record.", "not_ready")
            if db.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='continuations'").fetchone():
                db.execute("DELETE FROM continuations WHERE id=?", (id,))

    def end(self, id, state, reason, *, attempt=1):
        """A worker that lost its lease cannot settle a later attempt."""
        with self.transaction(writing=True) as db:
            row = self._current(db, id)
            if not row:
                raise Problem("This investigation is no longer available.", "not_found")
            if row["state"] != "running" or row.get("attempt", 1) != attempt:
                return row
            updated = dict(row, state=state, reason=reason, result=None, events=list(row.get("events", [])))
            Event(state, row["requests"]).record(updated["events"])
            self._replace(db, row, updated)
            return updated
