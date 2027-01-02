"""Local text retrieval, safe passage selection and independence from private evidence."""

import json
from collections import OrderedDict

import pytest

from bluefold import agents, api, blogs, paper_reader, paper_sources, papers, reading
from bluefold.engine import Problem
from bluefold.engine.files import home
from bluefold.research_search import resolve_passages, search_research

from .test_studies import FIRST, POST, SECOND, paper, unexpected


@pytest.fixture(autouse=True)
def offline(place, monkeypatch):
    monkeypatch.setattr(papers, "_recent", OrderedDict())
    monkeypatch.setattr(agents, "ask", unexpected)
    monkeypatch.setattr(paper_reader, "fetch_pdf", unexpected)
    monkeypatch.setattr(paper_reader, "fetch_text", unexpected)
    monkeypatch.setattr(paper_sources, "_read", unexpected)
    monkeypatch.setattr(blogs, "_get", unexpected)
    monkeypatch.setattr(blogs, "page", unexpected)


def save_paper(monkeypatch, id, *paragraphs):
    row = papers._preview(dict(paper(id), guide={"why": "SECRET guide"}))
    api.save_papers([row["ref"]])
    if paragraphs:
        monkeypatch.setattr(paper_reader, "fetch_text", lambda _: [dict(heading="Results", paragraphs=list(paragraphs))])
        api.download_paper(id)


def save_post(monkeypatch):
    monkeypatch.setattr(blogs, "fetch", lambda: ([POST], []))
    monkeypatch.setattr(paper_sources, "daily", lambda: [])
    post = api.refresh_reading_list()["posts"][0]
    api.save_post(post["id"])
    reading._list().unlink()
    return post, reading._folder(post["id"]) / "page.html"


def test_read_only_empty_search_and_limits():
    assert search_research("tokens") == dict(hits=[], total=0, sources=0, fullText=0, skippedPdfs=0)
    assert not (home() / "research.sqlite3").exists()
    for query in (True, None, [], "", "   ", "!!!", "a" * 501, "hi\0"):
        with pytest.raises(Problem):
            search_research(query)
    for limit in (True, 0, 101, None, -1, 2.5):
        with pytest.raises(Problem):
            search_research("test", limit)


def test_retrieves_distinct_sources_and_restores_duplicate_paragraphs(monkeypatch):
    paragraph = "A bounded retry lowered tail latency."
    intro = "📝 Test design."
    save_paper(monkeypatch, FIRST, intro, paragraph, paragraph, "More latency.")
    save_paper(monkeypatch, SECOND, "The effect on tail latency was uncertain.")
    papers.keep(papers.pdf(FIRST), b"unparsed PDF")
    result = search_research("tail LATENCY")
    assert (result["sources"], result["fullText"], result["skippedPdfs"]) == (2, 2, 1)
    hits = result["hits"]
    assert result["total"] == len(hits)
    assert {h["excerpt"]["sourceId"] for h in hits[:2]} == {FIRST, SECOND}
    assert all("tail latency" in h["excerpt"]["quote"] for h in hits[:3])
    first, last = [h for h in hits if h["excerpt"]["quote"] == paragraph]
    assert first["ref"] != last["ref"]
    assert first["excerpt"]["offset"] == len(("Results" + intro).encode("utf-16-le")) // 2
    assert last["excerpt"]["offset"] == first["excerpt"]["offset"] + len(paragraph)
    assert first["excerpt"]["section"] == "Results"
    assert first["excerpt"]["mode"] == "text"
    assert resolve_passages([last["ref"], first["ref"]]) == [last, first]
    assert search_research("tail LATENCY", 2) == dict(result, hits=hits[:2])
    clipped = api.save_research_question("My experiment", excerpt=first["excerpt"])
    assert clipped["excerpts"][0]["quote"] == paragraph


def test_handles_long_blocks_non_latin_and_unsaved_results(monkeypatch):
    text = "π" * 702 + "αβγδεζηθ" * 4 + "λ" * 720
    save_paper(monkeypatch, FIRST, text)
    papers._preview(dict(paper(SECOND), abstract="unsaved"))
    assert search_research("unsaved")["hits"] == []
    hit = search_research("ηθαβ")["hits"][0]
    excerpt = hit["excerpt"]
    assert "ηθαβ" in excerpt["quote"]
    assert 1 <= len(excerpt["quote"]) <= 720
    assert ("Results" + text)[excerpt["offset"]:].startswith(excerpt["quote"])
    assert resolve_passages([hit["ref"]]) == [hit]


def test_post_html_ignores_hidden_text_and_revalidates_cached_page(monkeypatch):
    post, file = save_post(monkeypatch)
    assert search_research("secret")["fullText"] == 0
    summary = search_research("Recovered")["hits"][0]
    assert summary["excerpt"]["mode"] == "summary"
    papers.keep(file, b"""<html><body><p>Secret</p><article><h2>Findings</h2><div>
      <style>.secret{}</style><p>Fast <b>decoding</b> &amp; checks</p>
      <script>secret</script><iframe src='https://example.test'>secret</iframe>
      <aside>secret</aside><span aria-hidden="true">secret</span>
      <section style="display: none">secret</section><p hidden>secret</p>
      <template>secret</template><form>secret</form></div></article><p>Secret</p></body></html>""")
    assert search_research("secret")["hits"] == []
    assert search_research("fast")["fullText"] == 1
    hit = search_research("fast decoding")["hits"][0]
    excerpt = hit["excerpt"]
    assert excerpt == dict(kind="post", mode="post", sourceId=post["id"], url=post["url"], title=post["title"],
                           quote="Fast decoding & checks", section="Findings", context="", page=None)
    assert resolve_passages([hit["ref"], summary["ref"]]) == [hit, summary]
    papers.keep(file, b"<p>The corrected results.</p>")
    with pytest.raises(Problem, match="changed"):
        resolve_passages([summary["ref"], hit["ref"]])
    assert search_research("decoding")["total"] == 0
    assert search_research("corrected")["hits"]
    papers.keep(file, b"\xff")
    assert resolve_passages([summary["ref"]]) == [summary]
    assert search_research("corrected")["fullText"] == 0


def test_cannot_index_outside_post_cache(monkeypatch, tmp_path):
    post, file = save_post(monkeypatch)
    file.parent.mkdir(parents=True)
    other = tmp_path / "private"
    other.write_text("<p>private</p>")
    try:
        file.symlink_to(other)
    except OSError:
        pytest.skip("Symlinks unavailable")
    assert search_research("private")["hits"] == []
    assert search_research("Recovered")["hits"][0]["excerpt"]["sourceId"] == post["id"]


def test_notes_annotations_and_deleted_sources_cannot_be_public_refs(monkeypatch):
    save_paper(monkeypatch, FIRST, "The relevant paragraph.")
    row = api.paper_library()[0]
    api.update_paper(FIRST, row["revision"], "SECRET note", False)
    assert search_research("secret")["total"] == 0
    hit = search_research("relevant")["hits"][0]
    assert "SECRET" not in json.dumps(hit)
    local = dict(hit["excerpt"], quote="Private user annotations")
    question = api.save_research_question("Personal research", excerpt=local)
    match = search_research("personal")["hits"][0]
    assert match == dict(ref=None, excerpt=local, questionId=question["id"], question=question["topic"],
                         excerptId=question["excerpts"][0]["id"])
    assert search_research("private")["hits"] == [match]
    assert resolve_passages([hit["ref"]]) == [hit]
    for refs in ([None], ["a" * 64], [hit["ref"]] * 2, [question["id"]], [match["excerptId"]], [], {}, "bad", 1):
        with pytest.raises(Problem):
            resolve_passages(refs)
    api.remove_paper(FIRST, api.paper_library()[0]["revision"])
    with pytest.raises(Problem, match="changed"):
        resolve_passages([hit["ref"]])
    assert search_research("private")["hits"] == [match]
    api.remove_research_question(question["id"])
    assert search_research("private")["total"] == 0
