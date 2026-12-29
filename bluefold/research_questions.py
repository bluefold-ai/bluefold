"""Local research questions. Reader excerpts never become sources for an agent prompt."""

import datetime
import json
import re
import secrets
from urllib.parse import urlsplit

from . import paper_agent, paper_sources, papers, reading, studies
from .engine import Problem
from .engine.api import call
from .engine.files import digest

_FIELDS = {"kind", "sourceId", "title", "url", "mode", "quote", "context", "section", "page"}


def _now():
    # A question may be edited several times within a second. Sort by last edit, not creation.
    return datetime.datetime.now(datetime.UTC).isoformat(timespec="microseconds")


def _id(value):
    if not isinstance(value, str) or not re.fullmatch("[a-f0-9]{32}", value):
        raise Problem("Choose a saved research item")


def _check(db, id):
    _id(id)
    if not papers._has(db, "research_questions") or not db.execute(
            "SELECT 1 FROM research_questions WHERE id=?", (id,)).fetchone():
        raise Problem("This research question no longer exists", "not_found")


def _validate(excerpt):
    if (not isinstance(excerpt, dict) or excerpt.keys() - {"offset"} != _FIELDS
            or ("offset" in excerpt and (type(excerpt["offset"]) is not int or not 0 <= excerpt["offset"] <= 2**53 - 1))
            or not paper_agent._text(excerpt["quote"], 4000)
            or not paper_agent._text(excerpt["title"], 500)
            or not paper_agent._text(excerpt["url"], 4096)
            or not all(excerpt[k] == "" or paper_agent._text(excerpt[k], limit)
                       for k, limit in (("context", 1000), ("section", 300)))):
        raise Problem("Choose a passage of up to 4,000 characters from a paper or post")
    source, url, mode, page = (excerpt[k] for k in ("sourceId", "url", "mode", "page"))
    if excerpt["kind"] == "paper":
        if (mode not in ("abstract", "text", "pdf") or paper_sources.normalize_id(source) != source
                or url != f"https://arxiv.org/abs/{source}"):
            raise Problem("Choose a paper and its original arXiv link")
    elif excerpt["kind"] == "post":
        try:
            parts = urlsplit(url)
            if (mode not in ("summary", "post") or not url.startswith("https://") or not parts.hostname
                    or parts.username is not None or "\\" in url or source != digest(url)[:32]):
                raise ValueError
        except ValueError:
            raise Problem("Choose a post and its original link") from None
    else:
        raise Problem("Choose a paper or post")
    if mode == "pdf":
        if type(page) is not int or not 1 <= page <= 100_000:
            raise Problem("Select a PDF page")
    elif page is not None:
        raise Problem("Only a PDF passage can have a page number")


def _sources(db, excerpt):
    """Read metadata only, including unsaved results scoped to this Loopomi home."""
    source, mode = excerpt["sourceId"], excerpt["mode"]
    if excerpt["kind"] == "paper":
        row = db and db.execute("SELECT metadata,body IS NOT NULL FROM papers WHERE id=?", (source,)).fetchone()
        if row and (mode == "abstract" or (mode == "text" and row[1]) or (mode == "pdf" and papers.pdf(source).is_file())):
            yield json.loads(row[0])
        if mode == "abstract":
            yield from papers.previews(source)
            yield from (item["paper"] for item in reading._kept().get("papers", []) if item["paper"]["id"] == source)
    elif mode == "summary" or (reading._folder(source) / "page.html").is_file():
        row = db and db.execute("SELECT metadata FROM posts WHERE id=?", (source,)).fetchone()
        if row:
            yield json.loads(row[0])
        yield from (post for post in reading._posts() if post["id"] == source)


def check_passage(db, excerpt):
    """Check the selected source against this home's current copy without making a request."""
    _validate(excerpt)
    # Abstract and summary text can be matched here. Rendered PDF, text and HTML
    # passages are the reader's annotations, not verified quotations for synthesis.
    mode = excerpt["mode"]
    for row in _sources(db, excerpt):
        # The paper URL is canonical for this version (even for a preview
        # without links). A blog URL must match the archived/feed metadata.
        if (row["title"] != excerpt["title"] or row["id"] != excerpt["sourceId"]
                or (excerpt["kind"] == "post" and row["url"] != excerpt["url"])):
            continue
        if mode in ("abstract", "summary") and " ".join(excerpt["quote"].split()) not in " ".join(row[mode].split()):
            continue
        break
    else:
        raise Problem("This source changed or is no longer available. Reopen it before saving a passage.", "changed")


def _capture(db, id, excerpt):
    check_passage(db, excerpt)
    changed = db.execute("INSERT OR IGNORE INTO research_excerpts VALUES(?,?,?,?)",
                         (id, digest(excerpt)[:32], _now(), json.dumps(excerpt)))
    if changed.rowcount:
        _touch(db, id)


def _touch(db, id):
    db.execute("UPDATE research_questions SET updated=? WHERE id=?", (_now(), id))


def _summaries(db, id=None):
    sql = """SELECT id,topic,updated,(SELECT count(*) FROM research_excerpts WHERE question=q.id)
             FROM research_questions q"""
    args = () if id is None else (id,)
    rows = db.execute(sql + ("" if id is None else " WHERE id=?") + " ORDER BY updated DESC", args)
    questions = {key: dict(id=key, topic=topic, updatedAt=updated, excerptCount=count, reportIds=[])
                 for key, topic, updated, count in rows}
    links = "SELECT question,report FROM research_question_reports"
    for key, report in db.execute(links + ("" if id is None else " WHERE question=?") + " ORDER BY rowid DESC", args):
        questions[key]["reportIds"].append(report)
    return list(questions.values())


def _detail(db, id):
    summary = _summaries(db, id)[0]
    rows = db.execute("SELECT id,created,excerpt FROM research_excerpts WHERE question=? ORDER BY rowid DESC", (id,))
    excerpts = []
    for key, created, data in rows:
        try:
            excerpt = json.loads(data)
            _validate(excerpt)
            if digest(excerpt)[:32] != key:
                raise ValueError
        except (ValueError, Problem):
            raise Problem("A saved passage could not be checked.", "changed") from None
        excerpts.append(dict(excerpt, id=key, createdAt=created))
    return dict(summary, excerpts=excerpts)


@call
def research_questions():
    with papers._store() as db:
        return _summaries(db) if papers._has(db, "research_questions") else []


@call
def research_question(id):
    with papers._store() as db:
        _check(db, id)
        return _detail(db, id)


@call
def save_research_question(topic, id=None, excerpt=None):
    """Rename in place, or create a question and its optional first excerpt atomically."""
    if not paper_agent._text(topic, 500):
        raise Problem("Enter a research question of up to 500 characters")
    with papers._store(writing=True) as db:
        if id is None:
            db.execute("""CREATE TABLE IF NOT EXISTS research_questions (
                id TEXT PRIMARY KEY, topic TEXT NOT NULL, updated TEXT NOT NULL)""")
            db.execute("""CREATE TABLE IF NOT EXISTS research_excerpts (
                question TEXT NOT NULL, id TEXT NOT NULL, created TEXT NOT NULL, excerpt TEXT NOT NULL,
                PRIMARY KEY(question,id))""")
            db.execute("""CREATE TABLE IF NOT EXISTS research_question_reports (
                question TEXT NOT NULL, report TEXT NOT NULL, PRIMARY KEY(question,report))""")
            id = secrets.token_hex(16)
            db.execute("INSERT INTO research_questions VALUES(?,?,?)", (id, topic.strip(), _now()))
            if excerpt is not None:
                _capture(db, id, excerpt)
        else:
            _check(db, id)
            if excerpt is not None:
                raise Problem("Add a passage separately when renaming a question")
            db.execute("UPDATE research_questions SET topic=?,updated=? WHERE id=?", (topic.strip(), _now(), id))
        return _detail(db, id)


@call
def remove_research_question(id):
    with papers._store(writing=True) as db:
        _check(db, id)
        if papers._has(db, "reading_feedback"):
            db.execute("DELETE FROM reading_feedback WHERE question=?", (id,))
        db.execute("DELETE FROM research_question_reports WHERE question=?", (id,))
        db.execute("DELETE FROM research_excerpts WHERE question=?", (id,))
        db.execute("DELETE FROM research_questions WHERE id=?", (id,))


@call
def add_research_excerpt(id, excerpt):
    with papers._store(writing=True) as db:
        _check(db, id)
        _capture(db, id, excerpt)
        return _detail(db, id)


@call
def remove_research_excerpt(id, excerpt_id):
    _id(excerpt_id)
    with papers._store(writing=True) as db:
        _check(db, id)
        if not db.execute("DELETE FROM research_excerpts WHERE question=? AND id=?", (id, excerpt_id)).rowcount:
            raise Problem("This passage is no longer in the question", "not_found")
        _touch(db, id)
        return _detail(db, id)


@call
def link_research_report(id, report_id, linked=True):
    """Only keep the report ID. Its experiments are resolved separately in the active project."""
    _id(report_id)
    if type(linked) is not bool:
        raise Problem("Choose whether to link this report")
    with papers._store(writing=True) as db:
        _check(db, id)
        if linked:
            studies._checked(db, report_id)
            changed = db.execute("INSERT OR IGNORE INTO research_question_reports VALUES(?,?)", (id, report_id))
        else:
            changed = db.execute("DELETE FROM research_question_reports WHERE question=? AND report=?", (id, report_id))
        if changed.rowcount:
            _touch(db, id)
        return _detail(db, id)
