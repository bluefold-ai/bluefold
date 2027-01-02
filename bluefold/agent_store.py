"""Private investigation checkpoints, scoped to one project in the current Yoomi profile."""

import contextlib
import json
import sqlite3

from .core.agent import Event
from .engine import Problem, tasks
from .engine.files import digest, home, locked


class Store:
    def __init__(self, project, run):
        self.path = home() / "agent-runs" / (digest(project) + ".sqlite3")
        self.run = run

    def job(self, id):
        return "investigation-" + digest([self.path.stem, self.run, id])[:32]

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
                yield db
        except (sqlite3.Error, json.JSONDecodeError) as exc:
            raise Problem("Could not access the local investigation history.", "not_ready") from exc

    def create(self, row, stamp):
        """An approval can only start one attempt, even after the visible record is deleted."""
        with self.transaction(create=True, writing=True) as db:
            old = db.execute("SELECT source, stamp, body FROM runs WHERE id=?", (row["id"],)).fetchone()
            if old:
                if old[:2] != (self.run, stamp) or old[2] is None:
                    raise Problem("Review a new investigation before starting.", "changed")
                return json.loads(old[2])
            db.execute("INSERT INTO runs VALUES(?,?,?,?,?)",
                       (row["id"], self.run, stamp, "running", json.dumps(row, allow_nan=False)))

    def load(self, id=None):
        with self.transaction() as db:
            if db is not None:
                if id is None:
                    item = db.execute("SELECT body FROM runs WHERE source=? AND body IS NOT NULL ORDER BY rowid DESC LIMIT 1",
                                      (self.run,)).fetchone()
                else:
                    item = db.execute("SELECT body FROM runs WHERE source=? AND id=?", (self.run, id)).fetchone()
                if item and item[0]:
                    return json.loads(item[0])
        if id is not None:
            raise Problem("This investigation is unavailable for this source.", "not_found")

    def summaries(self):
        with self.transaction() as db:
            if db is None:
                return []
            rows = db.execute("""SELECT id, state, json_extract(body, '$.question'),
                                        json_extract(body, '$.startedAt'), json_extract(body, '$.agent')
                                 FROM runs WHERE source=? AND body IS NOT NULL ORDER BY rowid DESC""", (self.run,))
            return [dict(id=id, state=state, question=question, startedAt=at, agent=agent)
                    for id, state, question, at, agent in rows]

    def save(self, row):
        # Terminal transitions are final. A delayed worker cannot publish after Stop.
        with self.transaction(writing=True) as db:
            if db is None or not db.execute(
                "UPDATE runs SET body=?, state=? WHERE id=? AND source=? AND state='running'",
                (json.dumps(row, allow_nan=False), row["state"], row["id"], self.run),
            ).rowcount:
                raise tasks.Cancelled

    def delete(self, id):
        with self.transaction(writing=True) as db:
            if db is None or not db.execute(
                "UPDATE runs SET body=NULL WHERE source=? AND id=? AND state!='running' AND body IS NOT NULL",
                (self.run, id),
            ).rowcount:
                raise Problem("Stop the investigation before removing its record.", "not_ready")

    def end(self, id, state, reason):
        """Stop using the latest committed counters, even if a reservation just landed."""
        with self.transaction(writing=True) as db:
            item = db.execute("SELECT body FROM runs WHERE id=? AND source=?", (id, self.run)).fetchone() if db else None
            if not item or not item[0]:
                raise Problem("This investigation is no longer available.", "not_found")
            row = json.loads(item[0])
            if row["state"] == "running":
                row.update(state=state, reason=reason, result=None)
                Event(state, row["requests"]).record(row.setdefault("events", []))
                db.execute("UPDATE runs SET body=?, state=? WHERE id=?", (json.dumps(row), state, id))
            return row
