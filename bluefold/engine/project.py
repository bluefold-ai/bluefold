"""The project folder: the user's data with right answers, the runs, and a history that is only ever added to."""

import contextlib
import json
import os
import re
from pathlib import Path

from . import Problem, data
from .files import digest, lines, locked, now, read_json, read_lines, write

STATES = ("ready", "waiting", "running", "stalled", "finished", "failed", "stopped", "unknown")
ENDED = ("finished", "failed", "stopped", "unknown")


class Project:
    def __init__(self, root):
        self.root = Path(root).absolute()
        self.history = self.root / "history.jsonl"
        self.names = {}

    @contextlib.contextmanager
    def lock(self):
        with locked(self.root / ".lock"):
            yield

    def add(self, event, run=None, **values):
        """Append one line and make sure it is on disk before anything depends on it. Call with the lock held."""
        text = json.dumps({"at": now(), "event": event, "run": run, **values}, ensure_ascii=False, allow_nan=False) + "\n"
        with self.history.open("a+b") as f:
            # A line cut off by a crash must not swallow this one.
            if f.tell() and (f.seek(-1, os.SEEK_END) or True) and f.read(1) != b"\n":
                f.write(b"\n")
            f.write(text.encode())
            f.flush()
            os.fsync(f.fileno())

    def events(self):
        if not self.history.exists():
            return []
        result = []
        for line in self.history.read_text(encoding="utf-8").split("\n"):
            with contextlib.suppress(ValueError):
                result.append(json.loads(line))
        return result

    def folder(self, run):
        if not re.fullmatch(r"run-\d{4,}", str(run)):
            raise Problem(f"Not a run name: {run}", "not_found")
        return self.root / "runs" / run

    def next_run(self):
        """Call with the lock held. Counts history, so a deleted folder's name is never used again."""
        number = max((int(e["run"][4:]) for e in self.events() if e["event"] == "created"), default=0) + 1
        while self.folder(f"run-{number:04d}").exists():
            number += 1  # left by a crash before the run was written down
        return f"run-{number:04d}"

    def tagged(self, tag):
        """The run that was made with this tag."""
        return next((e for e in self.events() if e["event"] == "created" and tag and e.get("tag") == tag), None)

    def time_limit(self, run):
        """Minutes, or None. The history is the only place that says so: as made, and every change since."""
        found = None
        for e in self.events():
            if e["run"] == run and e["event"] == "created":
                found = (e.get("settings") or {}).get("timeLimitMinutes")
            elif e["run"] == run and e["event"] == "time limit":
                found = e["minutes"]
        return found

    def made(self, run):
        self.folder(run)
        found = next((e for e in self.events() if e["event"] == "created" and e["run"] == run), None)
        if not found:
            raise Problem(f"No run called {run}", "not_found")
        return found

    # Data sets. Right answers and test questions live here and nowhere else.

    def keep_rows(self, path, rows):
        if not path.exists():
            write(path, lines(data.stored(rows)))
            path.chmod(0o600)

    def save_set(self, parts):
        """Training and practice rows name the data. Test questions are kept apart, because they may come later."""
        name = digest({k: data.stored(parts[k]) for k in ("train", "practice")})[:12]
        for part in ("train", "practice"):
            self.keep_rows(self.root / "data" / name / f"{part}.jsonl", parts[part])
        return name

    def save_test(self, rows):
        name = digest(data.stored(rows))[:12]
        self.keep_rows(self.root / "data/tests" / f"{name}.jsonl", rows)
        return name

    def set_name(self, name):
        """Version 0.2 also counted the test questions in the name. This is the name the same rows have now."""
        if not name or not (self.root / "data" / name / "test.jsonl").exists():
            return name
        if name not in self.names:
            self.names[name] = digest({k: data.stored(self.rows(name, k)) for k in ("train", "practice")})[:12]
        return self.names[name]

    def read_rows(self, path, what):
        try:
            return [data.Row(**r) for r in read_lines(path)]
        except FileNotFoundError:
            raise Problem(f"The {what} are missing from this project", "not_found") from None

    def rows(self, name, part):
        """Training or practice rows of a data set."""
        return self.read_rows(self.root / "data" / name / f"{part}.jsonl", f"{part} questions of data set {name}")

    def same_test(self, name):
        """The newest test questions given to this data, for a run that is made elsewhere or copied."""
        files, name = self.test_files(), self.set_name(name)
        with_data = [e["run"] for e in self.events() if e["event"] == "created" and e.get("set") and self.set_name(e["set"]) == name]
        found = next((files[run][-1] for run in reversed(with_data) if run in files), None)
        return self.save_test(self.read_rows(found, "test questions")) if found else None

    def test_files(self):
        """{run: [every file with test questions it was ever given, the newest last]}"""
        found = {}
        for e in self.events():
            if e["event"] in ("created", "test given"):
                if e.get("testSet"):
                    found.setdefault(e["run"], []).append(self.root / "data/tests" / f"{e['testSet']}.jsonl")
                elif e["event"] == "created" and e.get("set") and "testSet" not in e:  # version 0.2
                    found.setdefault(e["run"], []).append(self.root / "data" / e["set"] / "test.jsonl")
        return found

    def has_test(self, run):
        return bool(self.test_files().get(run))

    def test(self, run):
        """The test questions of a run."""
        files = self.test_files().get(run)
        if not files:
            raise Problem(f"{run} has no test questions yet. Give it some first", "not_ready")
        return self.read_rows(files[-1], f"test questions of {run}")

    def part(self, run, part):
        return self.test(run) if part == "test" else self.rows(self.made(run)["set"], part)

    def kept_back(self):
        """Every test question this project was ever given."""
        return {r.key for f in {f for files in self.test_files().values() for f in files} for r in self.read_rows(f, "test questions")}

    # Test questions work once.

    def used(self):
        """{question: run} for every test question that was released or answered."""
        return {q: e["run"] for e in self.events() if e["event"] == "test used" for q in e["questions"]}

    def give_test(self, run, rows, ignored):
        """New test questions for a run, instead of the ones it has, until they are released."""
        made = self.made(run)
        if not made.get("set"):
            raise Problem(f"{run} has no data here, so its test questions cannot be checked", "not_supported")
        own = {part: {r.key for r in self.rows(made["set"], part)} for part in ("train", "practice")}
        with self.lock():
            used = self.used()
            if run in used.values():
                raise Problem(f"The test questions of {run} were already released, so they stay as they are", "test_questions")
            for text, code, bad in (
                ("in this run's training rows", "bad_input", [r.id for r in rows if r.key in own["train"]]),
                ("in this run's practice rows", "bad_input", [r.id for r in rows if r.key in own["practice"]]),
                ("already used in this project", "test_questions", [r.id for r in rows if r.key in used]),
            ):
                if bad:
                    shown = ", ".join(bad[:3]) + (" and more" if len(bad) > 3 else "")
                    raise Problem(f"{len(bad)} of the {len(rows)} test questions {'is' if len(bad) == 1 else 'are'} {text}: {shown}", code, detail="\n".join(bad))
            name = self.save_test(rows)
            self.add("test given", run, testSet=name, rows=len(rows), ignored=ignored)
        return name

    def use_test(self, run, how):
        """Record the use first. If anything goes wrong afterwards the questions still count as used."""
        with self.lock():
            rows = self.test(run)
            taken = self.used()
            if clash := sorted({taken[r.key] for r in rows if r.key in taken}):
                raise Problem(
                    f"These test questions were already used by {', '.join(clash)}. They work once. "
                    "Bring new test questions to check another version.",
                    "test_questions",
                )
            self.add("test used", run, how=how, questions=[r.key for r in rows])
        return rows

    def runs(self):
        """Every run ever made, from the history, with its folder's latest status on top."""
        result = {}
        for e in self.events():
            run = e.get("run")
            if e["event"] == "created":
                result[run] = {k: v for k, v in e.items() if k not in ("event", "at", "jobSha")} | {"createdAt": e["at"], "state": "ready"}
                result[run]["set"] = self.set_name(e.get("set"))
            elif run in result:
                if e["event"] in ("state", "ended"):
                    result[run].update({k: v for k, v in e.items() if k not in ("event", "at", "run")})
                    result[run]["changedAt"] = e["at"]
                elif e["event"] == "test given":
                    result[run]["rows"] = {**(result[run].get("rows") or {}), "test": e["rows"]}
                    result[run]["ignored"] = {**(result[run].get("ignored") or {}), "test": e["ignored"]}
                    result[run]["testSet"] = e["testSet"]
                elif e["event"] == "time limit":
                    result[run]["settings"] = {**(result[run].get("settings") or {}), "timeLimitMinutes": e["minutes"]}
                elif e["event"] == "test used":
                    result[run]["testQuestions"] = e["how"]
                elif e["event"] == "answered":
                    result[run].setdefault("answers", {})[e["part"]] = {"atOnce": None} | {k: e[k] for k in ("rows", "matches", "note", "atOnce") if k in e}
                    other = e["part"].removesuffix("-before") + ("" if e["part"].endswith("-before") else "-before")
                    if e.get("atOnce") and other in result[run]["answers"]:
                        result[run]["answers"][other]["atOnce"] = e["atOnce"]  # it speaks about both sides
        for run, row in result.items():
            status = read_json(self.folder(run) / "status.json")
            if status is None:
                if row["state"] not in ("ready", "waiting") or not self.folder(run).exists():
                    row["note"] = " ".join(filter(None, ("The run folder is missing. This is what the history kept.", row.get("note"))))
            else:
                row.update({k: status[k] for k in ("state", "reason", "step", "totalSteps", "practiceLoss", "practiceLossBefore", "practiceLossAfter", "practiceLossWhy", "warnings", "endedBy", "secondsLeft", "startedAt", "endedAt", "logTail", "note") if k in status})
        return list(result.values())
