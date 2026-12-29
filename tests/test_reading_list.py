"""Latest papers and blog posts, sorted by topic. Feeds are written here and nothing asks the network."""

import datetime
import gzip
import io
import json
from collections import OrderedDict
from email.message import Message
from types import SimpleNamespace

import pytest

from bluefold import api, blogs, paper_sources, papers, similar, topics
from bluefold.engine import Problem
from bluefold.engine.files import home, locked

TODAY = datetime.date(2026, 12, 27)
PAPER = dict(id="2612.00001", title="Scaling laws for small models", authors=["A. Researcher"], published="2026-12-24", abstract="We measure.", source="Hugging Face Papers",
             url="https://arxiv.org/abs/2612.00001", pdf="https://arxiv.org/pdf/2612.00001")


def item(title="Agents in production", link="https://lab.example/agents", date="Thu, 24 Dec 2026 10:00:00 GMT", text="How we run them."):
    return f"<item><title>{title}</title><link>{link}</link><pubDate>{date}</pubDate><description>{text}</description></item>"


def rss(*items):
    return f'<?xml version="1.0"?><rss version="2.0"><channel><title>Lab</title>{"".join(items)}</channel></rss>'.encode()


def post(n=1, source="Lab"):
    return dict(url=f"https://lab.example/{n}", title=f"Agents {n}", source=source, published=f"2026-12-{n:02d}", summary="", topics=["agents"])


@pytest.fixture(autouse=True)
def offline(place, monkeypatch):
    monkeypatch.setattr(papers, "_recent", OrderedDict())
    monkeypatch.setattr(blogs, "_read", lambda url: pytest.fail("Unexpected network request"))
    monkeypatch.setattr(paper_sources, "_read", lambda url: pytest.fail("Unexpected network request"))


@pytest.mark.parametrize("title, text, expected", [
    ("Building effective agents", "", ["agents"]),
    ("Scaling laws for neural language models", "", ["pretraining"]),
    ("Direct Preference Optimization", "", ["posttraining"]),
    ("A new leaderboard for coding", "", ["evaluation"]),
    ("Faster speculative decoding in vLLM", "", ["inference"]),
    ("Running a cluster of 10,000 GPUs", "", ["infrastructure"]),
    ("Tool use benchmarks", "", ["agents", "evaluation"]),
    ("A study of names", "We introduce a new benchmark for names.", ["evaluation"]),
    ("Structure-Preserving World Models", "", []),
    ("Unifying Retrieval and Reranking", "We reuse data benchmarks.", []),
    ("Emerging multiagent systems", "", ["agents"]),
    ("How we detect misalignment", "", ["posttraining"]),
    ("Customizing Linux Wheels", "", ["infrastructure"]),
    ("Break the Brake, Not the Wheel", "", []),
    ("Our holiday party", "Many people came.", []),
])
def test_topics(title, text, expected):
    assert topics.of(title, text) == expected
    assert topics.of(title, text, "inference") == (expected or ["inference"])


def test_a_long_summary_needs_more_than_one_mention():
    text = "We study names. " * 30
    assert topics.of("A study", text + "We mention reinforcement learning.") == []
    assert topics.of("A study", text + "We mention reinforcement learning, and GRPO.") == ["posttraining"]


def test_posts_of_rss_and_atom():
    (one,) = blogs.parse(rss(item(title="Agents &amp;amp; &lt;b&gt;tools&lt;/b&gt;", text="&lt;p&gt;Hello&lt;/p&gt;&lt;script&gt;bad()&lt;/script&gt; world")), "Lab", "lab.example", today=TODAY)
    assert one == dict(url="https://lab.example/agents", title="Agents & tools", source="Lab", published="2026-12-24", summary="Hello world", topics=["agents"])
    atom = b"""<feed xmlns="http://www.w3.org/2005/Atom"><entry><title>Evals</title><link rel="self" href="https://lab.example/feed"/>
        <link rel="alternate" href="https://blog.lab.example/evals"/><updated>2026-12-20T08:00:00Z</updated><content type="html">Text</content></entry></feed>"""
    (one,) = blogs.parse(atom, "Lab", "lab.example", today=TODAY)
    assert (one["url"], one["published"], one["topics"]) == ("https://blog.lab.example/evals", "2026-12-20", ["evaluation"])


@pytest.mark.parametrize("bad", [
    dict(link="http://lab.example/agents"), dict(link="https://lab.example.evil/agents"), dict(link="https://notlab.example/agents"), dict(link="javascript:alert(1)"), dict(link="https://[bad"),
    dict(link=""), dict(title=""), dict(date=""), dict(date="soon"), dict(date="Mon, 1 Jan 2024 10:00:00 GMT"), dict(title="Our holiday party", text="Many people came."),
])
def test_entries_that_are_left_out(bad):
    assert [p["title"] for p in blogs.parse(rss(item(**bad), item(title="Agents, part two")), "Lab", "lab.example", today=TODAY)] == ["Agents, part two"]


def test_only_the_newest_posts_and_no_document_type(monkeypatch):
    monkeypatch.setattr(blogs, "NEWEST", 2)
    found = blogs.parse(rss(*[item(title=f"Agents {n}", link=f"https://lab.example/{n}", date=f"2026-12-{n:02d}") for n in (3, 9, 5, 9)]), "Lab", "lab.example", today=TODAY)
    assert [p["title"] for p in found] == ["Agents 9", "Agents 5"]
    with pytest.raises(ValueError):
        blogs.parse(b'<?xml version="1.0"?><!-- x --><!DOCTYPE rss [<!ENTITY a "b">]>' + rss(item())[21:], "Lab", "lab.example", today=TODAY)


@pytest.mark.parametrize("data, packed, fails", [(b"<rss/>", False, False), (gzip.compress(b"<rss/>"), True, False), (b"x" * 99, False, True), (gzip.compress(b"x" * 99), True, True), (gzip.compress(b"<rss/>")[:-9], True, True)],
                         ids=["plain", "packed", "large", "large when unpacked", "cut off"])
def test_a_feed_is_read_within_bounds(monkeypatch, data, packed, fails):
    asked = []

    def open_(request, timeout):
        asked.append(request)
        answer = io.BytesIO(data)
        answer.headers = Message()
        if packed:
            answer.headers["Content-Encoding"] = "gzip"
        return answer

    def build(handler):
        assert handler.redirect_request(None, None, 302, "", {}, "https://other.example") is None
        return SimpleNamespace(open=open_)

    monkeypatch.undo()
    monkeypatch.setattr(blogs, "MAX_BYTES", 64)
    monkeypatch.setattr(blogs.urllib.request, "build_opener", build)
    if fails:
        with pytest.raises((ValueError, blogs.zlib.error)):
            blogs._read("https://lab.example/feed")
    else:
        assert blogs._read("https://lab.example/feed") == b"<rss/>"
    (request,) = asked
    assert not request.has_header("Cookie") and not request.has_header("Authorization") and request.get_header("User-agent").startswith("Loopomi/")


def test_one_silent_source_does_not_stop_the_others(monkeypatch):
    monkeypatch.setattr(blogs, "SOURCES", (("Lab", "lab.example", ("a", "gone"), None), ("Quiet", "quiet.example", ("gone",), None), ("Broken", "broken.example", ("html",), None)))

    def read(url):
        if url == "gone":
            raise TimeoutError
        return rss(item(date=datetime.date.today().isoformat())) if url == "a" else b"<html><p>Not a feed"

    monkeypatch.setattr(blogs, "_read", read)
    posts, failed = blogs.fetch()
    assert [p["source"] for p in posts] == ["Lab"] and failed == ["Quiet", "Broken"]


def test_the_sources_are_public_addresses():
    assert len({name for name, *_ in blogs.SOURCES}) == len(blogs.SOURCES)
    for _, site, feeds, usual in blogs.SOURCES:
        assert "/" not in site and feeds and all(feed.startswith("https://") for feed in feeds) and usual in (None, *(t["id"] for t in topics.NAMES))


def test_daily_papers(monkeypatch):
    row = dict(id="2612.00001", title="Scaling laws", authors=[{"name": "A. Researcher"}], publishedAt="2026-12-24T00:00:00.000Z", summary="We measure.")
    monkeypatch.setattr(paper_sources, "_read", lambda url: json.dumps([{"paper": dict(row, upvotes=12)}, {"paper": {"id": "bad"}}, {}, {"paper": dict(row, id="2612.00002", upvotes="many")}]))
    assert [(paper["id"], votes) for paper, votes in paper_sources.daily()] == [("2612.00001", 12), ("2612.00002", 0)]
    monkeypatch.setattr(paper_sources, "_read", lambda url: "[]")
    with pytest.raises(ValueError):
        paper_sources.daily()


def test_load_save_and_refresh(monkeypatch):
    empty = api.reading_list()
    assert (empty["updatedAt"], empty["papers"], empty["posts"], empty["blogs"]) == (None, [], [], len(blogs.SOURCES)) and [t["id"] for t in empty["topics"]] == list(topics._RULES)
    assert not (home() / "reading-list.json").exists()

    off_topic = dict(PAPER, id="2612.00009", title="A study of names")
    monkeypatch.setattr(blogs, "fetch", lambda: ([post(3), post(8, "Other")], []))
    monkeypatch.setattr(paper_sources, "daily", lambda: [(PAPER, 7), (off_topic, 99)])
    found = api.refresh_reading_list()
    assert found == api.reading_list() and found["updatedAt"] and [p["title"] for p in found["posts"]] == ["Agents 8", "Agents 3"]
    paper, other = found["papers"]
    assert (paper["votes"], paper["topics"], other["topics"]) == (7, ["pretraining"], [])
    assert api.save_papers([paper["ref"]]) == [PAPER["id"]] and api.paper_library()[0]["topics"] == ["pretraining"]

    # A source that does not answer keeps what it had. The others are replaced.
    monkeypatch.setattr(blogs, "fetch", lambda: ([post(9)], ["Other"]))
    monkeypatch.setattr(paper_sources, "daily", lambda: (_ for _ in ()).throw(TimeoutError()))
    found = api.refresh_reading_list()
    assert [p["title"] for p in found["posts"]] == ["Agents 9", "Agents 8"] and [p["id"] for p in found["papers"]] == [PAPER["id"], off_topic["id"]] and found["failed"] == ["Other", "Hugging Face Papers"]

    # Only a copy of public pages: a damaged one is loaded again.
    (home() / "reading-list.json").write_text("{")
    assert api.reading_list()["papers"] == []
    monkeypatch.setattr(blogs, "fetch", lambda: ([], ["Lab"]))
    with pytest.raises(Problem) as nothing:
        api.refresh_reading_list()
    assert nothing.value.code == "paper_source"


def test_what_is_close_to_the_library():
    entries = [("Serving Mixtral on vLLM", "Throughput of a sparse model with paged attention.", ["inference"]), ("Tool use in long tasks", "Agents that plan and call tools.", ["agents"]),
               ("Agents that call tools", "Planning long tasks.", ["agents"]), ("Paged attention explained", "How vLLM serves a model.", ["inference"]), ("Dancing with cats", "A story.", [])]
    assert similar.closest([], entries) == [None] * 5
    found = similar.closest([entries[0]], entries)
    assert found[0]["title"] == "Serving Mixtral on vLLM" and found[0]["score"] == pytest.approx(1) and found[3]["title"] == "Serving Mixtral on vLLM" and found[1] == found[2] == found[4] is None
    # Each entry names the saved one that it is closest to.
    found = similar.closest([entries[0], entries[1]], entries)
    assert [row and row["title"] for row in found] == ["Serving Mixtral on vLLM", "Tool use in long tasks", "Tool use in long tasks", "Serving Mixtral on vLLM", None]


def test_one_refresh_at_a_time():
    with locked(home() / ".reading-list.lock"), pytest.raises(Problem) as busy:
        api.refresh_reading_list()
    assert busy.value.code == "busy"


def test_inbox_filters_and_dismissals_are_local(monkeypatch):
    assert api.reading_view() == {"views": {}, "dismissed": []}
    monkeypatch.setattr(paper_sources, "daily", lambda: [(PAPER, 1)])
    monkeypatch.setattr(blogs, "fetch", lambda: ([post()], []))
    found = api.refresh_reading_list()
    paper, blog = found["papers"][0], found["posts"][0]
    api.save_post(blog["id"])
    api.keep_reading_view("discover", "for-you", "papers", False, paper["id"])
    api.keep_reading_view("library", "agents", "all", True, blog["id"])
    api.dismiss_reading_item(blog["id"], True)
    api.dismiss_reading_item(blog["id"], True)
    api.refresh_reading_list()
    view = api.reading_view()
    assert view["views"]["discover"] == dict(topic="for-you", kind="papers", unread=False, item=paper["id"])
    assert view["views"]["library"]["unread"] and view["dismissed"] == [blog["id"]]
    assert api.saved_posts()[0]["id"] == blog["id"]
    api.dismiss_reading_item(blog["id"], False)
    assert not api.reading_view()["dismissed"]
    with pytest.raises(Problem):
        api.keep_reading_view("library", "agents", "all", True, "my private query")
    with pytest.raises(Problem):
        api.dismiss_reading_item("not in feed", True)
    with pytest.raises(Problem):
        api.dismiss_reading_item(blog["id"], 1)
    assert api.reading_view()["views"] == view["views"]


def test_refresh_one_keeps_other_sources_and_retries_failure(monkeypatch):
    monkeypatch.setattr(blogs, "SOURCES", (("Lab", "lab.example", ("a",), None),))
    monkeypatch.setattr(blogs, "fetch", lambda: ([post(3), post(8, "Other")], ["Other"]))
    monkeypatch.setattr(paper_sources, "daily", lambda: [(PAPER, 1)])
    first = api.refresh_reading_list()
    assert "Lab" in first["sources"]
    monkeypatch.setattr(blogs, "fetch", lambda: pytest.fail("all feeds should stay idle"))
    monkeypatch.setattr(paper_sources, "daily", lambda: pytest.fail("unexpected index request"))
    monkeypatch.setattr(blogs, "_source", lambda _: ("Lab", [], True))
    failed = api.refresh_reading_list("Lab")
    assert failed["failed"] == ["Other", "Lab"] and failed["posts"] == first["posts"]
    monkeypatch.setattr(blogs, "_source", lambda _: ("Lab", [post(9)], False))
    current = api.refresh_reading_list("Lab")
    assert current["updatedAt"] == first["updatedAt"] and current["papers"] == first["papers"]
    assert current["failed"] == ["Other"] and [p["title"] for p in current["posts"]] == ["Agents 9", "Agents 8"]
    monkeypatch.setattr(paper_sources, "daily", lambda: [(PAPER, 9)])
    papers = api.refresh_reading_list("Hugging Face Papers")
    assert papers["papers"][0]["votes"] == 9 and papers["posts"] == current["posts"]
    with pytest.raises(Problem, match="Choose a source"):
        api.refresh_reading_list("https://other.example")
