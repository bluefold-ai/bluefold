"""Private, project-scoped history of completed, approved Home exchanges."""

import contextlib
import datetime
import json
import os
import re
import sqlite3
import uuid
from pathlib import Path

from . import benchmark_optimization, flow_advisor, traces, training_recipe
from .engine import Problem
from .engine.api import call
from .engine.files import digest, home

_LIMIT = 100
_FIELDS = ("id", "agent", "workspace", "question", "answer", "experiment", "verification", "tool", "result", "data", "stamp")
_SUMMARY = """SELECT id, title, updatedAt,
    (SELECT COUNT(*) FROM turns WHERE chat=chats.id) AS count FROM chats"""


def _id(value):
    if not isinstance(value, str) or not re.fullmatch(r"[0-9a-f]{8}(?:-[0-9a-f]{4}){3}-[0-9a-f]{12}", value, re.I):
        raise Problem("Use a UUID for the chat or turn ID.")
    return value.lower()


def _path(project):
    if project is not None:
        if not isinstance(project, (str, Path)) or not str(project).strip() or "\0" in str(project) or re.search(r"[\ud800-\udfff]", str(project)):
            raise Problem("Choose a project folder for this chat.")
        project = os.path.normcase(os.path.abspath(project))
    return home() / "home-chats" / (digest(project) + ".sqlite3")


@contextlib.contextmanager
def _store(project, *, writing=False, create=False):
    path = _path(project)
    if path.parent.is_symlink() or path.is_symlink():
        raise Problem("Use a local folder and database for Home chats.")
    if not create and not path.exists():
        yield None
        return
    try:
        path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        with contextlib.closing(sqlite3.connect(path, timeout=5)) as db, db:
            db.row_factory = sqlite3.Row
            db.execute("PRAGMA trusted_schema=OFF")
            db.execute("PRAGMA foreign_keys=ON")
            db.execute("PRAGMA secure_delete=ON")
            db.execute("BEGIN IMMEDIATE" if writing else "BEGIN")
            if create:
                path.chmod(0o600)
                db.execute("""CREATE TABLE IF NOT EXISTS chats (
                    id TEXT PRIMARY KEY, title TEXT NOT NULL, updatedAt TEXT NOT NULL, source TEXT NOT NULL)""")
                db.execute("""CREATE TABLE IF NOT EXISTS turns (
                    seq INTEGER PRIMARY KEY, chat TEXT NOT NULL REFERENCES chats(id) ON DELETE CASCADE,
                    id TEXT NOT NULL, body TEXT NOT NULL, UNIQUE(chat,id))""")
                db.execute("""CREATE TABLE IF NOT EXISTS favorites (
                    chat TEXT PRIMARY KEY REFERENCES chats(id) ON DELETE CASCADE)""")
                db.execute("""CREATE TABLE IF NOT EXISTS drafts (
                    id TEXT PRIMARY KEY, chat TEXT REFERENCES chats(id) ON DELETE CASCADE,
                    updated TEXT NOT NULL, payload TEXT NOT NULL)""")
                db.execute("CREATE INDEX IF NOT EXISTS by_chat ON turns(chat,seq)")
            elif not db.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='chats'").fetchone():
                # A reader can arrive just before the first write commits.
                yield None
                return
            yield db
    except (sqlite3.Error, json.JSONDecodeError, OSError) as error:
        raise Problem("Cannot read or update Home chats. Check the Yoomi data folder.", "not_ready") from error


def _now():
    return datetime.datetime.now(datetime.UTC).isoformat(timespec="microseconds")


def _summary(db, chat_id):
    row = db.execute(_SUMMARY + " WHERE id=?", (chat_id,)).fetchone() if db is not None else None
    if row is None:
        raise Problem("This chat is no longer available in this project.", "not_found")
    return dict(row)


def _source_key(source):
    if source is None:
        return None
    if (not isinstance(source, dict) or source.keys() != {"source", "run", "label"}
            or source["source"] not in ("training", "inference")):
        raise Problem("Choose a training run or benchmark for this chat.")
    traces.field(source["run"], 256, "a run or benchmark ID")
    traces.field(source["label"], 512, "a context label")
    pattern = r"run-[0-9]{4,}" if source["source"] == "training" else r"benchmark-[a-f0-9]{32}"
    if source["run"] != "example" and not re.fullmatch(pattern, source["run"]):
        raise Problem("Choose a valid training run or benchmark.")
    return source["source"], source["run"]


def _result(tool, result):
    # A restored card can populate a recipe or benchmark editor. Check only
    # inert values, without running a tool or reading the current project.
    if tool == "none" and result is None:
        return
    traces.field(result["summary"], 900, "a local result", multiline=True)
    keys = result.keys() - {"summary"}
    if tool == "compare_practice" and not keys:
        return
    if tool == "training_recipe" and keys == {"recipe"}:
        recipe = result["recipe"]
        if (recipe.keys() == {"model", "template", "method", "tuning"} and recipe["method"] in ("sft", "dpo")
                and recipe["tuning"] in ("lora", "qlora")):
            training_recipe._validated(recipe)
            return
    if tool == "training_trial" and keys == {"change", "settings"}:
        change = result["change"]
        if change["setting"] != "none" and flow_advisor._proposal(flow_advisor._settings(result["settings"]), change) == change:
            return
    if tool == "rank_benchmark":
        if not keys:
            return  # Cost ranking unavailable.
        if keys not in ({"report"}, {"report", "sweep"}) or not _rows(result["report"]["rows"]):
            raise ValueError("Invalid saved ranking")
        if "sweep" not in keys:
            return
        keys.remove("report")
    if tool in ("rank_benchmark", "plan_benchmark") and keys == {"sweep"}:
        sweep = result["sweep"]
        levels = sweep["levels"]
        if (sweep.keys() == {"levels", "goal"} and sweep["goal"] in benchmark_optimization.OBJECTIVES
                and isinstance(levels, list) and 2 <= len(levels) <= 8 and all(type(n) is int and 1 <= n <= 8 for n in levels)
                and levels == sorted(set(levels))):
            return
    raise ValueError("Invalid saved result")


def _rows(values):
    return isinstance(values, list) and all(isinstance(item, dict) and all(
        value is None or type(value) in (str, int, float, bool) for value in item.values()) for item in values)


def _target(value):
    from . import agents

    if not isinstance(value, dict) or value.keys() != {"agent", "account", "model", "effort"}:
        raise Problem("Invalid saved agent selection.")
    return agents.session_target(**value)


def _read_turn(row):
    if len(row["body"].encode()) > 65536:
        raise ValueError("Oversized saved turn")
    turn = json.loads(row["body"])
    target = _target(turn.pop("target")) if "target" in turn else None
    execution = turn.pop("execution", None)
    if turn.keys() != set(_FIELDS) or _id(turn["id"]) != row["id"] or turn["workspace"] not in ("training", "inference", "agent"):
        raise ValueError("Invalid saved turn")
    for key, limit in (("question", 1200), ("answer", 2400), ("experiment", 900), ("verification", 900), ("agent", 512), ("stamp", 128)):
        traces.field(turn[key], limit, key, multiline=True, optional=key in ("verification", "experiment"))
    if target:
        turn["target"] = target
    _result(turn["tool"], turn["result"])
    if execution is not None:
        if not isinstance(execution, dict) or not isinstance(execution.get("arguments"), dict) or any(
            type(execution.get(k)) is not int or execution[k] < 0 for k in ("agentMs", "toolMs")
        ):
            raise ValueError("Invalid saved execution")
        files = execution.get("files")
        if not isinstance(files, list) or len(files) > 4 or not all(isinstance(name, str) for name in files):
            raise ValueError("Invalid attachment names")
        turn["execution"] = execution
    data = turn["data"]
    if data is not None:
        if "metrics" in data:
            if (not _rows(data["metrics"]) or not _rows(data.get("comparisons", [])) or not isinstance(data["practice"], dict)
                    or not _rows([data["practice"].get("practice") or {}])
                    or not isinstance(data["signals"], list) or not all(isinstance(v, str) for v in data["signals"])):
                raise ValueError("Invalid saved metrics")
        elif not _rows(data["rows"]):
            raise ValueError("Invalid saved benchmark")
    json.dumps(turn, ensure_ascii=False, allow_nan=False).encode()
    return turn


def _check(db, chat_id, previous, source):
    key = _source_key(source)
    if previous is not None:
        previous = _id(previous)
    row = db.execute("""SELECT source, (SELECT id FROM turns WHERE chat=chats.id ORDER BY seq DESC LIMIT 1) AS last
                        FROM chats WHERE id=?""", (chat_id,)).fetchone() if db is not None else None
    if row is None:
        if previous is None:
            return
        raise Problem("This chat is no longer available in this project.", "not_found")
    if previous is None or previous != row["last"] or key != _source_key(json.loads(row["source"])):
        raise Problem("This chat changed. Reopen it and review your question again.", "changed")


def validate_target(project, chat_id, previous, source):
    """Check before contacting an agent. Do not create an empty chat on preview or failure."""
    with _store(project) as db:
        _check(db, _id(chat_id), previous, source)


def append_turn(project, chat_id, source, turn, *, previous):
    """Write only a final, validated reply. Never recreate a chat deleted during generation."""
    chat_id = _id(chat_id)
    saved = {key: turn[key] for key in _FIELDS}
    if "target" in turn:
        saved["target"] = _target(turn["target"])
    if "execution" in turn:
        saved["execution"] = turn["execution"]
    saved["id"] = _id(saved["id"])
    body = json.dumps(saved, allow_nan=False, ensure_ascii=False)
    if len(body.encode()) > 65536:
        raise Problem("The reply is too large to save in Home chats.")
    with _store(project, writing=True, create=True) as db:
        _check(db, chat_id, previous, source)
        context = json.dumps(source, ensure_ascii=False)
        if previous is None:
            title = " ".join(saved["question"].split())[:100]
            db.execute("INSERT INTO chats VALUES(?,?,?,?)", (chat_id, title, _now(), context))
        else:
            db.execute("UPDATE chats SET updatedAt=?, source=? WHERE id=?", (_now(), context, chat_id))
        if not db.execute("INSERT OR IGNORE INTO turns(chat,id,body) VALUES(?,?,?)", (chat_id, saved["id"], body)).rowcount:
            raise Problem("This turn was already saved. Reopen the chat.", "changed")
        db.execute("""DELETE FROM turns WHERE chat=? AND seq IN
                      (SELECT seq FROM turns WHERE chat=? ORDER BY seq DESC LIMIT -1 OFFSET ?)""", (chat_id, chat_id, _LIMIT))
        return _summary(db, chat_id)


@call
def list_home_chats(project=None):
    """Return titles and counts only, newest activity first."""
    with _store(project) as db:
        if db is None:
            return []
        favorites = {row[0] for row in db.execute("SELECT chat FROM favorites")} if _table(db, "favorites") else set()
        rows = [dict(row) for row in db.execute(_SUMMARY + " ORDER BY updatedAt DESC, rowid DESC")]
        for row in rows:
            if row["id"] in favorites:
                row["favorite"] = True
        return sorted(rows, key=lambda row: row["id"] not in favorites)


@call
def home_chat(chat_id, project=None):
    """Load a saved conversation without contacting an agent or executing its tools."""
    chat_id = _id(chat_id)
    with _store(project) as db:
        summary = _summary(db, chat_id)
        try:
            source = json.loads(db.execute("SELECT source FROM chats WHERE id=?", (chat_id,)).fetchone()[0])
            _source_key(source)
            if not 1 <= summary["count"] <= _LIMIT:
                raise ValueError("Invalid saved turn count")
            turns = db.execute("SELECT id,body FROM turns WHERE chat=? ORDER BY seq", (chat_id,))
            items = [_read_turn(row) for row in turns]
            if _table(db, "turn_ratings"):
                votes = dict(db.execute("SELECT id, helpful FROM turn_ratings WHERE chat=?", (chat_id,)))
                for item in items:
                    if item["id"] in votes:
                        item["helpful"] = bool(votes[item["id"]])
            return dict(**summary, source=source, turns=items)
        except (Problem, AttributeError, TypeError, KeyError, ValueError, OverflowError, RecursionError) as exc:
            raise Problem("Cannot open this saved chat. Check the Yoomi data folder.", "not_ready") from exc


@call
def rename_home_chat(chat_id, title, project=None):
    chat_id = _id(chat_id)
    title = traces.field(title, 100, "a chat title")
    with _store(project, writing=True) as db:
        summary = _summary(db, chat_id)
        updated = _now()
        db.execute("UPDATE chats SET title=?, updatedAt=? WHERE id=?", (title, updated, chat_id))
        return dict(summary, title=title, updatedAt=updated)


@call
def delete_home_chat(chat_id, project=None):
    chat_id = _id(chat_id)
    with _store(project, writing=True) as db:
        _summary(db, chat_id)
        db.execute("DELETE FROM chats WHERE id=?", (chat_id,))
        return dict(removed=True)


def _table(db, name):
    # Pre-existing chat databases are upgraded lazily on the first write.
    return db is not None and db.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name=?", (name,)).fetchone()


@call
def rate_home_turn(chat_id, turn_id, helpful, project=None):
    """Record one local judgment per original answer. Copies cannot multiply its weight."""
    chat_id, turn_id = _id(chat_id), _id(turn_id)
    if helpful is not None and type(helpful) is not bool:
        raise Problem("Choose helpful, unhelpful or clear the rating.")
    with _store(project, writing=True) as db:
        _summary(db, chat_id)
        row = db.execute("SELECT id,body FROM turns WHERE chat=? AND id=?", (chat_id, turn_id)).fetchone()
        turn = _read_turn(row) if row else {}
        target = turn.get("target")
        task = turn.get("execution", {}).get("routingTask", "analysis")
        if not target:
            raise Problem("This answer has no saved agent selection.", "not_found")
        db.execute("""CREATE TABLE IF NOT EXISTS turn_ratings (
            id TEXT PRIMARY KEY, chat TEXT NOT NULL, agent TEXT NOT NULL, account TEXT, model TEXT, task TEXT NOT NULL, helpful INTEGER NOT NULL,
            FOREIGN KEY(chat,id) REFERENCES turns(chat,id) ON DELETE CASCADE)""")
        if helpful is None:
            db.execute("DELETE FROM turn_ratings WHERE chat=? AND id=?", (chat_id, turn_id))
        else:
            db.execute("INSERT OR REPLACE INTO turn_ratings VALUES(?,?,?,?,?,?,?)",
                       (turn_id, chat_id, target["agent"], target["account"], target["model"], task, helpful))
        return dict(helpful=helpful)


def routing_feedback(project, task="analysis"):
    """Only totals from this project's ratings. No prompts, labels or answers."""
    with _store(project) as db:
        if not _table(db, "turn_ratings"):
            return {}
        rows = db.execute("""SELECT agent, account, model, sum(helpful), count(*) FROM turn_ratings
                             WHERE task=? GROUP BY agent, account, model""", (task,))
        return {(a, p, m): (yes, n) for a, p, m, yes, n in rows}


@call
def favorite_home_chat(chat_id, favorite, project=None):
    chat_id = _id(chat_id)
    if type(favorite) is not bool:
        raise Problem("Choose whether to star this chat.")
    with _store(project, writing=True, create=True) as db:
        _summary(db, chat_id)
        db.execute("INSERT OR IGNORE INTO favorites VALUES(?)" if favorite else "DELETE FROM favorites WHERE chat=?", (chat_id,))
        return dict(favorite=favorite)


@call
def copy_home_chat(chat_id, project=None, through=None):
    """Snapshot an exact prefix. A copy shares neither mutable turns nor private drafts."""
    original = home_chat(chat_id, project)
    turns = original["turns"]
    for turn in turns:
        turn.pop("helpful", None)
    if through is not None:
        end = _id(through)
        index = next((i for i, item in enumerate(turns) if item["id"] == end), None)
        if index is None:
            raise Problem("This turn is no longer available. Reopen the chat.", "changed")
        turns = turns[:index + 1]
    new_id = str(uuid.uuid4())
    base = re.sub(r"^(?:(?:Branch|Copy)(?: [0-9]+)? · )+", "", original["title"])
    label = "Branch" if through else "Copy"
    with _store(project, writing=True) as db:
        _check(db, original["id"], original["turns"][-1]["id"], original["source"])
        titles = {row[0] for row in db.execute("SELECT title FROM chats")}
        title = f"{label} · {base}"[:100]
        number = 2
        while title in titles:
            title = f"{label} {number} · {base}"[:100]
            number += 1
        db.execute("INSERT INTO chats VALUES(?,?,?,?)", (new_id, title, _now(), json.dumps(original["source"])))
        db.executemany("INSERT INTO turns(chat,id,body) VALUES(?,?,?)",
                       [(new_id, t["id"], json.dumps(t, ensure_ascii=False)) for t in turns])
    return home_chat(new_id, project)


def _draft(payload):
    if not isinstance(payload, dict) or set(payload) != {"question", "queue", "source"}:
        raise Problem("Choose a draft to save.")
    _source_key(payload["source"])
    question, queue = payload["question"], payload["queue"]
    if (not isinstance(queue, list) or len(queue) > 5 or not isinstance(question, str)
            or len(question) > 1200 or not (question.strip() or queue)):
        raise Problem("Save up to 1,200 characters and five queued questions.")
    traces.field(question, 1200, "draft", multiline=True, optional=True)
    for text in queue:
        traces.field(text, 1200, "draft", multiline=True)
    return payload


@call
def save_home_draft(payload, project=None, chat_id=None):
    """Only explicit text snapshots. No attachment bytes, provider or confirmation state."""
    body = _draft(payload)
    key = str(uuid.uuid4())
    with _store(project, writing=True, create=True) as db:
        if chat_id is not None:
            chat_id = _id(chat_id)
            _summary(db, chat_id)
            source = db.execute("SELECT source FROM chats WHERE id=?", (chat_id,)).fetchone()[0]
            if _source_key(json.loads(source)) != _source_key(body["source"]):
                raise Problem("The draft belongs to a different context.")
        db.execute("INSERT INTO drafts VALUES(?,?,?,?)", (key, chat_id, _now(), json.dumps(body)))
    return dict(id=key)


@call
def list_home_drafts(project=None):
    with _store(project) as db:
        if not _table(db, "drafts"):
            return []
        return [dict(id=_id(row["id"]), chatId=row["chat"], updated=row["updated"], **_draft(json.loads(row["payload"])))
                for row in db.execute("SELECT * FROM drafts ORDER BY updated DESC")]


@call
def delete_home_draft(draft_id, project=None):
    with _store(project, writing=True) as db:
        if not _table(db, "drafts") or not db.execute("DELETE FROM drafts WHERE id=?", (_id(draft_id),)).rowcount:
            raise Problem("Draft not found.", "not_found")
    return dict(removed=True)
