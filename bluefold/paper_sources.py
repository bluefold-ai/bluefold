"""Public literature metadata. Only an explicit search or lookup contacts an index."""

import datetime
import http.client
import json
import re
import threading
import time
import urllib.error
import urllib.request
import xml.etree.ElementTree as ET
from urllib.parse import urlencode

from . import __version__
from .engine import Problem

ARXIV = "https://export.arxiv.org/api/query"
HF = "https://huggingface.co/api/papers"
DAILY = "https://huggingface.co/api/daily_papers?limit=100"
CATEGORIES = "(cat:cs.AI OR cat:cs.CL OR cat:cs.LG OR cat:cs.MA OR cat:cs.SE OR cat:stat.ML)"
ATOM = "{http://www.w3.org/2005/Atom}"
LIMIT = 12
MAX_BYTES = 2_000_000
_ID = re.compile(r"([0-9]{4})\.([0-9]{4,5})(v[1-9][0-9]{0,3})?")
_URL = re.compile(r"https?://(?:www\.)?arxiv\.org/(abs|pdf|html)/([^/?#]+)(?:#page=[0-9]+)?", re.I)
_arxiv_lock = threading.Lock()
_next_request = 0.0


def normalize_id(identifier: str) -> str:
    """Accept modern arXiv identifiers. Never use a pasted URL as a request destination."""
    invalid = Problem("Enter an arXiv ID such as 1706.03762 or its arxiv.org abstract or PDF link")
    if not isinstance(identifier, str) or len(identifier) > 180:
        raise invalid
    value = identifier.strip()
    if url := _URL.fullmatch(value):
        kind, value = url.groups()
        if kind.lower() == "pdf":
            value = value.removesuffix(".pdf")
    else:
        value = re.sub(r"^arxiv: *", "", value, flags=re.I)
    match = _ID.fullmatch(value)
    if not match:
        raise invalid
    month, number, _ = match.groups()
    if month < "0704" or not "01" <= month[2:] <= "12" or len(number) != (5 if month >= "1501" else 4) or not int(number):
        raise invalid
    return value


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *args):
        return None


def _read(url):
    headers = {"User-Agent": f"Loopomi/{__version__} (+https://github.com/bluefold-ai/bluefold)"}
    request = urllib.request.Request(url, headers=headers)
    data = bytearray()
    deadline = time.monotonic() + 20
    try:
        with urllib.request.build_opener(_NoRedirect).open(request, timeout=12) as response:
            while chunk := response.read1(min(65536, MAX_BYTES + 1 - len(data))):
                if time.monotonic() > deadline:
                    raise TimeoutError
                if len(data) + len(chunk) > MAX_BYTES:
                    raise ValueError("Oversized metadata response")
                data.extend(chunk)
    except urllib.error.HTTPError as exc:
        exc.close()
        raise
    return data.decode("utf-8")


def _arxiv(**params):
    """Serialize requests from the threaded local server, at least three seconds apart."""
    global _next_request
    if not _arxiv_lock.acquire(timeout=4):
        raise TimeoutError
    try:
        delay = _next_request - time.monotonic()
        if delay > 3:
            raise TimeoutError
        if delay > 0:
            time.sleep(delay)
        _next_request = time.monotonic() + 3
        try:
            text = _read(ARXIV + "?" + urlencode(params))
        except urllib.error.HTTPError as exc:
            if exc.code in (429, 503):
                retry = exc.headers.get("Retry-After", "")
                _next_request = time.monotonic() + max(60, int(retry) if re.fullmatch("[0-9]{1,9}", retry) else 0)
            raise
    finally:
        _arxiv_lock.release()
    if "<!DOCTYPE" in text or "<!ENTITY" in text:
        raise ValueError("Unexpected document type")
    feed = ET.fromstring(text)
    if feed.tag != ATOM + "feed":
        raise ValueError("Expected an Atom feed")
    return [
        dict(id=e.findtext(ATOM + "id"), title=e.findtext(ATOM + "title"), publishedAt=e.findtext(ATOM + "published"),
             authors=[{"name": a.text} for a in e.findall(ATOM + "author/" + ATOM + "name")], summary=e.findtext(ATOM + "summary"))
        for e in feed.findall(ATOM + "entry")
    ]


def _text(value, limit):
    if not isinstance(value, str) or len(value) > limit or not value.strip() or any(not c.isprintable() and not c.isspace() for c in value):
        raise ValueError("Invalid metadata")
    return " ".join(value.split())


def _record(row, source):
    identifier = normalize_id(row.get("id"))
    people = row.get("authors")
    if not isinstance(people, list) or not people:
        raise ValueError("Missing authors")
    authors = [_text(author.get("name"), 180) for author in people[:100] if isinstance(author, dict)]
    if not authors:
        raise ValueError("Missing author names")
    published = datetime.date.fromisoformat(_text(row.get("publishedAt"), 64).split("T", 1)[0])
    return dict(
        id=identifier, title=_text(row.get("title"), 500), authors=authors, published=published.isoformat(),
        abstract=_text(row.get("summary"), 8000), source=source,
        url=f"https://arxiv.org/abs/{identifier}", pdf=f"https://arxiv.org/pdf/{identifier}",
    )


def _records(rows, source):
    if not isinstance(rows, list):
        raise ValueError("Expected a list of papers")
    result = {}
    for row in rows[:LIMIT]:
        if not isinstance(row, dict):
            continue
        if source == "Hugging Face Papers" and "paper" in row:
            row = row["paper"]
        if not isinstance(row, dict):
            continue
        try:
            paper = _record(row, source)
        except (Problem, ValueError):
            continue
        result.setdefault(paper["id"].split("v")[0], paper)
    if rows and not result:
        raise ValueError("No usable metadata")
    return sorted(result.values(), key=lambda p: p["published"], reverse=True)


def _fetch(params, fallback):
    errors = (OSError, http.client.HTTPException, ValueError, ET.ParseError, RecursionError)
    try:
        return _records(_arxiv(**params), "arXiv")
    except errors:
        pass
    if fallback:
        try:
            data = json.loads(_read(fallback))
            return _records([data] if "id_list" in params else data, "Hugging Face Papers")
        except errors:
            pass
    raise Problem("Paper search is unavailable. Check your connection and try again later.", "paper_source")


def search(query: str) -> list[dict]:
    """Search recent submissions by keywords. Search operators are always supplied locally."""
    try:
        query = _text(query, 180)
    except ValueError:
        raise Problem("Enter up to 180 characters of search keywords") from None
    words = list(dict.fromkeys(re.findall(r"\w+(?:[+./@-]\w+)*", query)))
    if not words:
        raise Problem("Enter search keywords such as agent evaluation")
    expression = " AND ".join(f'all:"{word}"' for word in words) + " AND " + CATEGORIES
    params = dict(search_query=expression, sortBy="submittedDate", sortOrder="descending", max_results=LIMIT)
    return _fetch(params, HF + "/search?" + urlencode(dict(q=query, limit=LIMIT)))


def daily() -> list[tuple[dict, int]]:
    """The papers that readers of Hugging Face Papers picked in the last days, each with its votes."""
    found = []
    for row in json.loads(_read(DAILY)):
        try:
            paper = _record(row["paper"], "Hugging Face Papers")
            votes = row["paper"].get("upvotes")
        except (Problem, ValueError, TypeError, KeyError, AttributeError):
            continue
        found.append((paper, votes if type(votes) is int and votes > 0 else 0))
    if not found:
        raise ValueError("No usable metadata")
    return found


def lookup(identifier: str) -> dict:
    """Exact lookup. A versionless fallback record cannot substantiate a specific version."""
    identifier = normalize_id(identifier)
    fallback = None if "v" in identifier else f"{HF}/{identifier}"
    for paper in _fetch(dict(id_list=identifier, max_results=1), fallback):
        if paper["id"] == identifier or paper["id"].split("v")[0] == identifier:
            return paper
    raise Problem("No matching arXiv paper was found. Check the ID and version.", "not_found")
