"""Posts from the public feeds of labs and engineering teams, and the page of one post. Only an explicit request contacts them."""

import datetime
import email.utils
import html
import http.client
import re
import time
import urllib.error
import urllib.request
import xml.etree.ElementTree as ET
import zlib
from concurrent.futures import ThreadPoolExecutor
from urllib.parse import urlsplit

from . import __version__, topics

# These sites offer no feed of their own. The project below reads their public pages (MIT, github.com/Olshansk/rss-feeds).
_MADE = "https://raw.githubusercontent.com/Olshansk/rss-feeds/main/feeds/feed_"
# Name, the site its posts must be on, its feeds, and what it mostly writes about when a title does not say.
SOURCES = (
    ("Anthropic", "anthropic.com", (_MADE + "anthropic_engineering.xml", _MADE + "anthropic_research.xml"), None),
    ("OpenAI", "openai.com", ("https://openai.com/news/rss.xml",), None),
    ("Google DeepMind", "deepmind.google", ("https://deepmind.google/blog/rss.xml",), None),
    ("Google Research", "research.google", ("https://research.google/blog/rss/",), None),
    ("Microsoft Research", "microsoft.com", ("https://www.microsoft.com/en-us/research/feed/",), None),
    ("Meta Engineering", "fb.com", ("https://engineering.fb.com/category/ml-applications/feed/",), None),
    ("Mistral AI", "mistral.ai", ("https://mistral.ai/news/rss",), None),
    ("Ai2", "allenai.org", ("https://allenai.org/rss.xml",), None),
    ("Hugging Face", "huggingface.co", ("https://huggingface.co/blog/feed.xml",), None),
    ("PyTorch", "pytorch.org", ("https://pytorch.org/feed/",), None),
    ("vLLM", "vllm.ai", ("https://vllm.ai/blog/rss.xml",), "inference"),
    ("NVIDIA", "nvidia.com", ("https://developer.nvidia.com/blog/feed",), None),
    ("Together AI", "together.ai", ("https://www.together.ai/blog/rss.xml",), "inference"),
    ("LangChain", "langchain.com", ("https://www.langchain.com/blog/rss.xml",), "agents"),
    ("METR", "metr.org", ("https://metr.org/feed.xml",), "evaluation"),
    ("Epoch AI", "epochai.substack.com", ("https://epochai.substack.com/feed",), None),
    ("EleutherAI", "eleuther.ai", ("https://blog.eleuther.ai/index.xml",), None),
    ("BAIR", "berkeley.edu", ("https://bair.berkeley.edu/blog/feed.xml",), None),
    ("Interconnects", "interconnects.ai", ("https://www.interconnects.ai/feed",), None),
    ("Ahead of AI", "sebastianraschka.com", ("https://magazine.sebastianraschka.com/feed",), None),
    ("Lil’Log", "lilianweng.github.io", ("https://lilianweng.github.io/index.xml",), None),
    ("Hamel Husain", "hamel.dev", ("https://hamel.dev/index.xml",), None),
    ("Eugene Yan", "eugeneyan.com", ("https://eugeneyan.com/rss/",), None),
)
MAX_BYTES = 12_000_000
NEWEST, OLDEST = 20, datetime.timedelta(days=540)
_DOCTYPE = re.compile(rb"\s*(?:<\?.*?\?>|<!--.*?-->|\s)*<!DOCTYPE", re.S | re.I)
FAILURES = (OSError, http.client.HTTPException, ValueError, LookupError, ET.ParseError, zlib.error, RecursionError)
MAX_PICTURE = 25_000_000
PICTURES = {"image/png": ".png", "image/jpeg": ".jpg", "image/jpg": ".jpg", "image/gif": ".gif", "image/webp": ".webp", "image/avif": ".avif", "image/svg+xml": ".svg"}


class _Redirects(urllib.request.HTTPRedirectHandler):
    def __init__(self, allowed):
        self.allowed = allowed

    def redirect_request(self, request, file, code, message, headers, url):
        return super().redirect_request(request, file, code, message, headers, url) if self.allowed(url) else None


def _secure(url):
    return url.startswith("https://")


def _on(url, site):
    """A secure address on this site or one of its subdomains."""
    at = urlsplit(url)
    host = at.hostname or ""
    return at.scheme == "https" and (host == site or host.endswith("." + site))


def _get(url, allowed, limit):
    """One public file and its headers. `allowed` says where a redirect may lead."""
    headers = {"User-Agent": f"Loopomi/{__version__} (+https://github.com/bluefold-ai/bluefold)", "Accept-Encoding": "gzip"}
    data, deadline = bytearray(), time.monotonic() + 20
    with urllib.request.build_opener(_Redirects(allowed)).open(urllib.request.Request(url, headers=headers), timeout=10) as answer:
        while part := answer.read1(65536):
            data += part
            if len(data) > limit or time.monotonic() > deadline:
                raise ValueError("The file is too large or too slow")
        headers = answer.headers
    if headers.get("Content-Encoding", "") != "gzip":
        return bytes(data), headers
    reader = zlib.decompressobj(16 + zlib.MAX_WBITS)
    text = reader.decompress(bytes(data), limit + 1)
    if len(text) > limit or not reader.eof:
        raise ValueError("The file is too large or cut off")
    return text, headers


def _read(url):
    return _get(url, lambda to: False, MAX_BYTES)[0]


def page(url, source):
    """The HTML of one post. It has to come from the site of its blog."""
    site = next((site for name, site, *_ in SOURCES if name == source), urlsplit(url).hostname)
    if not _on(url, site):
        raise ValueError("Not an address of this blog")
    data, headers = _get(url, lambda to: _on(to, site), MAX_BYTES)
    if headers.get_content_type() not in ("text/html", "application/xhtml+xml"):
        raise ValueError("Not a page")
    return data.decode(headers.get_content_charset("utf-8"), errors="replace")


def picture(url):
    """One picture of a post and the ending for its file. Often it lies on another server, so only the address and the type are checked."""
    if not _secure(url):
        raise ValueError("Not a secure address")
    data, headers = _get(url, _secure, MAX_PICTURE)
    return data, PICTURES[headers.get_content_type()]


def _plain(value, limit):
    """The words of a title or summary, without its markup."""
    text = re.sub(r"<(script|style)\b.*?</\1>|<[^>]*>", " ", html.unescape(value or ""), flags=re.S | re.I)
    text = " ".join("".join(c if c.isprintable() else " " for c in html.unescape(text)).split())
    return text if len(text) <= limit else text[:limit].rsplit(" ", 1)[0].rstrip(" ,;:.") + "…"


def _day(value):
    value = (value or "").strip()
    try:
        moment = datetime.datetime.fromisoformat(value)
    except ValueError:
        moment = email.utils.parsedate_to_datetime(value)
    return moment.date()


def _link(entry):
    for name, element in entry:
        if name == "link" and element.get("rel", "alternate") == "alternate":
            if url := (element.get("href") or element.text or "").strip():
                return url
    return ""


def parse(data, name, site, usual=None, today=None):
    """The newest posts of an RSS or Atom feed. An entry without a title, a date or an address on its own site is left out."""
    if _DOCTYPE.match(data):
        raise ValueError("Unexpected document type")
    today = today or datetime.date.today()
    posts = {}
    for item in ET.fromstring(data).iter():
        if item.tag.rpartition("}")[2] not in ("item", "entry"):
            continue
        entry = [(child.tag.rpartition("}")[2], child) for child in item]
        said = {}
        for key, element in entry:
            said.setdefault(key, "".join(element.itertext()).strip())
        url, title = _link(entry), _plain(said.get("title"), 300)
        try:
            urlsplit(url)  # refuses a broken one
            day = _day(said.get("published") or said.get("pubDate") or said.get("updated") or said.get("date"))
        except (ValueError, TypeError):
            continue
        if not _on(url, site) or not title or today - day > OLDEST:
            continue
        summary = _plain(said.get("description") or said.get("summary") or said.get("encoded") or said.get("content"), 320)
        found = topics.of(title, summary, usual)
        if found:
            posts.setdefault(url.rstrip("/"), dict(url=url, title=title, source=name, published=day.isoformat(), summary=summary, topics=found))
    return sorted(posts.values(), key=lambda post: post["published"], reverse=True)[:NEWEST]


def _source(source):
    name, site, feeds, usual = source
    posts, failed = {}, 0
    for feed in feeds:
        try:
            for post in parse(_read(feed), name, site, usual):
                posts.setdefault(post["url"].rstrip("/"), post)
        except FAILURES:
            failed += 1
    return name, list(posts.values()), failed == len(feeds)


def fetch():
    """Ask every blog once, a few at a time. Returns the posts and the names of the blogs that did not answer."""
    with ThreadPoolExecutor(8) as pool:
        answers = list(pool.map(_source, SOURCES))
    return [post for _, posts, _ in answers for post in posts], [name for name, _, failed in answers if failed]
