"""Local reading library. Only records retrieved from a supported source can enter an agent prompt."""

import contextlib
import json
import os
import re
import secrets
import sqlite3
import tempfile
import threading
from collections import OrderedDict

from . import paper_agent, paper_reader, paper_sources, topics
from .engine import Problem
from .engine.files import digest, home, now

# Unsaved search results are short-lived. A reference binds a selection to the exact abstract shown.
_recent = OrderedDict()
_guard = threading.Lock()
_FIGURE_BUDGET = 64 * 1024 * 1024


def _preview(paper):
    record = dict(paper, ref=digest(paper))
    key = (home(), record["ref"])
    with _guard:
        _recent[key] = record
        _recent.move_to_end(key)
        if len(_recent) > 256:
            _recent.popitem(last=False)
    return record


def previews(identifier):
    """Local unsaved abstracts for a specific version, including search and report previews."""
    current = home()
    with _guard:
        return [row for (folder, _), row in _recent.items() if folder == current and row["id"] == identifier]


def search(query):
    return [_preview(row) for row in paper_sources.search(query)]


def lookup(identifier):
    return _preview(paper_sources.lookup(identifier))


@contextlib.contextmanager
def _store(*, writing=False):
    path = home() / "research.sqlite3"
    if path.is_symlink():
        raise Problem("Use a local file for the research library")
    if not writing and not path.exists():
        yield None
        return
    path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    try:
        with contextlib.closing(sqlite3.connect(path, timeout=5)) as db, db:
            db.execute("PRAGMA trusted_schema=OFF")
            db.execute("PRAGMA secure_delete=ON")
            if writing:
                path.chmod(0o600)
                db.execute("BEGIN IMMEDIATE")
                db.execute("""CREATE TABLE IF NOT EXISTS papers (
                    id TEXT PRIMARY KEY, ref TEXT UNIQUE, metadata TEXT NOT NULL, saved TEXT NOT NULL,
                    notes TEXT DEFAULT '', finished INTEGER DEFAULT 0, revision INTEGER NOT NULL, body TEXT)""")
                db.execute("""CREATE TABLE IF NOT EXISTS paper_figures (
                    id TEXT NOT NULL, path TEXT NOT NULL, data BLOB NOT NULL, PRIMARY KEY (id,path))""")
                db.execute("CREATE TABLE IF NOT EXISTS places (id TEXT PRIMARY KEY, page INTEGER NOT NULL)")
                db.execute("""CREATE TABLE IF NOT EXISTS reading_places (
                    kind TEXT NOT NULL, id TEXT NOT NULL, mode TEXT NOT NULL, position INTEGER NOT NULL,
                    PRIMARY KEY (kind,id))""")
                db.execute("""CREATE TABLE IF NOT EXISTS posts (
                    id TEXT PRIMARY KEY, metadata TEXT NOT NULL, saved TEXT NOT NULL,
                    notes TEXT DEFAULT '', finished INTEGER DEFAULT 0, revision INTEGER NOT NULL)""")
            else:
                db.execute("BEGIN")
            yield db
    except (sqlite3.Error, json.JSONDecodeError) as e:
        raise Problem("Could not open the research library. Check the Loopomi data folder.", "not_ready") from e


def _has(db, table):
    """A library from an earlier version gets its newer tables when something is saved again."""
    return db is not None and db.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name=?", (table,)).fetchone() is not None


def _selection(refs):
    if not isinstance(refs, list) or not 1 <= len(refs) <= 12 or not all(isinstance(ref, str) and re.fullmatch("[a-f0-9]{64}", ref) for ref in refs):
        raise Problem("Select one to twelve papers from the results or library")
    selected = []
    with _store() as db:
        for ref in refs:
            with _guard:
                row = _recent.get((home(), ref))
            if row is None and db is not None:
                result = db.execute("SELECT metadata FROM papers WHERE ref=?", (ref,)).fetchone()
                if result:
                    row = json.loads(result[0])
            if row is None:
                raise Problem("These results expired. Search again or reopen a saved paper.", "not_found")
            selected.append(row)
    if len({row["id"] for row in selected}) != len(selected):
        raise Problem("Choose each paper only once")
    return selected


def recommend(topic, refs, agent, model=None, effort=None):
    # Strip any previous reading guide, private notes and full text.
    selected = _selection(refs)
    papers = {row["id"]: {k: v for k, v in row.items() if k not in ("ref", "guide")} for row in selected}
    notes = paper_agent.recommend(topic, list(papers.values()), agent, model, effort)
    return [_preview(dict(papers[note["id"]], guide=dict(note, agent=agent, model=model, generatedAt=now()))) for note in notes]


def _reading_places(db, kind):
    if not _has(db, "reading_places"):
        return {}
    rows = db.execute("SELECT id,mode,position FROM reading_places WHERE kind=?", (kind,))
    return {id: dict(mode=mode, position=position) for id, mode, position in rows}


def library():
    with _store() as db:
        if db is None:
            return []
        places = dict(db.execute("SELECT id,page FROM places")) if _has(db, "places") else {}
        reading = _reading_places(db, "paper")
        rows = db.execute("SELECT id,metadata,saved,notes,finished,revision,body IS NOT NULL FROM papers ORDER BY rowid DESC").fetchall()
    saved = []
    for id, meta, at, notes, read, rev, body in rows:
        paper = json.loads(meta)
        saved.append(dict(paper, savedAt=at, notes=notes, read=bool(read), revision=rev, hasText=bool(body), hasPdf=pdf(id).is_file(),
                          page=places.get(id, 1), readingPlace=reading.get(id), topics=topics.of(paper["title"], paper["abstract"])))
    return saved


def save(refs):
    """Import a whole selection atomically. Preserve the user's notes and a previously downloaded article."""
    rows = _selection(refs)
    with _store(writing=True) as db:
        for row in reversed(rows):
            old = db.execute("SELECT metadata FROM papers WHERE id=?", (row["id"],)).fetchone()
            if old:
                # Re-import is a no-op unless the user explicitly saves a new study guide.
                previous = json.loads(old[0])
                if not row.get("guide") or previous["ref"] == row["ref"]:
                    continue
                if previous["abstract"] != row["abstract"]:
                    raise Problem("The abstract changed. Create a new guide from the saved paper.", "changed")
                db.execute("UPDATE papers SET ref=?,metadata=?,revision=revision+1 WHERE id=?", (row["ref"], json.dumps(row), row["id"]))
            else:
                # Separate lifetimes of the same ID, even after removal and re-import in another window.
                revision = secrets.randbits(48) + 1
                db.execute("INSERT INTO papers(id,ref,metadata,saved,revision) VALUES(?,?,?,?,?)", (row["id"], row["ref"], json.dumps(row), now(), revision))
    return [row["id"] for row in rows]


def _check(db, id, revision=None, table="papers"):
    """`table` is one of our own two names, papers or posts."""
    if not isinstance(id, str) or len(id) > 40:
        raise Problem("Select a saved paper")
    found = db.execute(f"SELECT revision FROM {table} WHERE id=?", (id,)).fetchone() if _has(db, table) else None
    if not found:
        raise Problem(f"This {table[:-1]} is not in the library", "not_found")
    if revision is not None and (type(revision) is not int or revision != found[0]):
        raise Problem(f"This {table[:-1]} changed in another window. Reload the library first.", "changed")
    return found[0]


def update(id, revision, notes, read, table="papers"):
    if type(revision) is not int or type(read) is not bool or not isinstance(notes, str) or len(notes) > 20000 or any(0xD800 <= ord(c) <= 0xDFFF for c in notes):
        raise Problem("Supply a reading status and notes of up to 20,000 characters")
    with _store(writing=True) as db:
        _check(db, id, revision, table)
        db.execute(f"UPDATE {table} SET notes=?,finished=?,revision=revision+1 WHERE id=?", (notes, read, id))
    return revision + 1


def remove(id, revision):
    if type(revision) is not int:
        raise Problem("Select a saved paper")
    with _store(writing=True) as db:
        _check(db, id, revision)
        pdf(id).unlink(missing_ok=True)
        db.execute("DELETE FROM places WHERE id=?", (id,))
        db.execute("DELETE FROM reading_places WHERE kind='paper' AND id=?", (id,))
        db.execute("DELETE FROM paper_figures WHERE id=?", (id,))
        db.execute("DELETE FROM papers WHERE id=?", (id,))


def read_text(id, *, download=False, figures=False):
    if type(figures) is not bool:
        raise Problem("Choose whether to check this copy for figures")
    with _store() as db:
        revision = _check(db, id)
        body = db.execute("SELECT body FROM papers WHERE id=?", (id,)).fetchone()[0]
        if body is not None:
            saved = json.loads(body)
            if not figures or any("figures" in section for section in saved):
                return saved
    if not download:
        raise Problem("Download the reading copy first", "not_ready")
    # Never hold the library lock across a network request.
    sections = paper_reader.fetch_text(id)
    if body is not None:
        # Older copies have no figure locations. Preserve the exact text, offsets,
        # formula and citation markers used by notes, highlights and evidence.
        if len(saved) != len(sections) or any(
            old["heading"] != new["heading"] or old["paragraphs"] != new["paragraphs"]
            for old, new in zip(saved, sections, strict=True)
        ):
            raise Problem("The text on arXiv has changed. Open the PDF to see the figures. Your saved text is unchanged.", "changed")
        for old, new in zip(saved, sections, strict=True):
            if "figures" in new:
                old["figures"] = new["figures"]
        sections = saved
    with _store(writing=True) as db:
        _check(db, id, revision)
        db.execute("UPDATE papers SET body=?, revision=revision+? WHERE id=?", (json.dumps(sections, ensure_ascii=False), int(body is None), id))
    return sections


def _figure_path(db, id, section, index):
    _check(db, id)
    body = db.execute("SELECT body FROM papers WHERE id=?", (id,)).fetchone()[0]
    try:
        return json.loads(body)[section]["figures"][index]["path"]
    except (IndexError, KeyError, TypeError) as exc:
        raise Problem("This figure is not in the reading copy", "not_found") from exc


def figure(id, section, index, *, download=False, retry=False):
    """The window names a position in a saved paper. It never supplies a URL."""
    with _store() as db:
        path = _figure_path(db, id, section, index)
        mime = paper_reader.figure_type(id, path)
        if _has(db, "paper_figures") and not (download and retry):
            row = db.execute("SELECT data FROM paper_figures WHERE id=? AND path=?", (id, path)).fetchone()
            if row:
                return row[0], mime
    if not download:
        raise Problem("This figure has not been downloaded", "not_ready")
    data = paper_reader.fetch_figure(id, path)
    with _store(writing=True) as db:
        # The paper may have been removed or replaced while arXiv was responding.
        if _figure_path(db, id, section, index) != path:
            raise Problem("The reading copy has changed", "changed")
        used = db.execute("SELECT sum(length(data)) FROM paper_figures WHERE id=? AND path!=?", (id, path)).fetchone()[0] or 0
        if used + len(data) <= _FIGURE_BUDGET:
            db.execute("INSERT OR REPLACE INTO paper_figures(id,path,data) VALUES(?,?,?)", (id, path, data))
    return data, mime


def keep(path, data):
    """Write a downloaded file in one step, readable for this user only."""
    path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    part = tempfile.NamedTemporaryFile(dir=path.parent, suffix=".part", delete=False)
    try:
        with part:
            part.write(data)
        os.replace(part.name, path)
    except BaseException:
        os.unlink(part.name)
        raise


def pdf(id):
    """Where the PDF of a saved paper lies. The name comes from the checked identifier only."""
    return home() / "papers" / f"{paper_sources.normalize_id(id)}.pdf"


def download_pdf(id):
    with _store() as db:
        _check(db, id)
    path = pdf(id)
    if path.is_file():
        return
    data = paper_reader.fetch_pdf(id)
    # Notes may change during the download. Only a paper removed in the meantime stays without its file.
    with _store(writing=True) as db:
        _check(db, id)
        keep(path, data)


def keep_place(id, page):
    """Remember the page where reading stopped. This is no edit, so open notes stay valid."""
    if type(page) is not int or not 1 <= page <= 100_000:
        raise Problem("Give the page of the paper as a whole number")
    with _store(writing=True) as db:
        _check(db, id)
        db.execute("INSERT INTO places(id,page) VALUES(?,?) ON CONFLICT(id) DO UPDATE SET page=excluded.page", (id, page))


def keep_reading_place(kind, id, position, mode):
    """Remember the view and text scroll fraction independently of the PDF page and notes."""
    if kind not in ("paper", "post") or mode not in (("text", "pdf", "overview") if kind == "paper" else ("text",)):
        raise Problem("Choose text for a post, or text, PDF or overview for a paper")
    if type(position) is not int or not 0 <= position <= 10000:
        raise Problem("Give the text position as a whole number from 0 to 10000")
    if not isinstance(id, str) or not id.isascii():
        raise Problem("Select a saved paper or post")
    with _store(writing=True) as db:
        # Check and write in one transaction so a late scroll event cannot undo removal.
        _check(db, id, table="papers" if kind == "paper" else "posts")
        db.execute("""INSERT INTO reading_places(kind,id,mode,position) VALUES(?,?,?,?)
                      ON CONFLICT(kind,id) DO UPDATE SET mode=excluded.mode,
                        position=CASE WHEN excluded.mode='text' THEN excluded.position ELSE reading_places.position END""",
                   (kind, id, mode, position if mode == "text" else 0))

