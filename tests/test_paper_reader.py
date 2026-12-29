"""The paper reader uses only fixture HTML and an in-memory HTTP response."""

import io
import urllib.error
from email.message import Message
from types import SimpleNamespace

import pytest

from bluefold import paper_reader as reader
from bluefold.engine import Problem

PAPER = rb"""
<head><title>Not article text</title></head>
<nav><p>Report a problem</p></nav>
<article class="ltx_document">
  <p>001</p><h1 class="ltx_title_document">Already visible in the library</h1>
  <div class="ltx_authors"><p>Not a paragraph</p></div>
  <h6>Abstract</h6><p>We measured <em>accuracy</em> &amp; cost.</p>
  <h2><span>1 </span>Approach</h2>
  <h3>1.1 Model</h3>
  <script>doNotRun()</script><style>body {display:none}</style>
  <p>The <a href="https://other.invalid/">baseline</a> scores
    <math alttext="\alpha"><semantics><mi>a</mi><annotation>duplicate</annotation></semantics></math>.
    <span hidden>Secret</span><button>Share</button></p>
  <p>Details<br>follow.</p>
  <table><tr><td>A</td><td>B</td></tr></table>
  <figure><img src="https://other.invalid/no.png"><figcaption>Figure 1</figcaption></figure>
  <ul><li>First</li><li><p>Second</p></li></ul>
</article>
<footer><p>Not part of the article</p></footer>"""


def respond(monkeypatch, data=PAPER, mime="text/html"):
    calls = []

    def open_(request, timeout):
        calls.append((request, timeout))
        if isinstance(data, Exception):
            raise data
        stream = io.BytesIO(data)
        stream.headers = Message()
        stream.headers["Content-Type"] = mime
        return stream

    def opener(handler):
        assert issubclass(handler, reader.urllib.request.HTTPRedirectHandler)
        assert handler().redirect_request(None, None, 302, "Redirect", {}, "https://untrusted.invalid/") is None
        return SimpleNamespace(open=open_)

    monkeypatch.setattr(reader.urllib.request, "build_opener", opener)
    return calls


def test_articles_are_plain_text_and_never_load_resources(monkeypatch):
    calls = respond(monkeypatch)
    assert reader.fetch_text("https://arxiv.org/pdf/2402.03300v2.pdf") == [
        {"heading": "Abstract", "paragraphs": ["We measured accuracy & cost."], "figures": []},
        {"heading": "1 Approach", "paragraphs": []},
        {"heading": "1.1 Model", "paragraphs": [r"The baseline scores \alpha.", "Details follow.", "A | B", "Figure 1", "First", "Second"],
         "formulas": [{"paragraph": 0, "start": 20, "text": r"\alpha"}]},
    ]
    ((request, timeout),) = calls
    assert request.full_url == "https://arxiv.org/html/2402.03300v2"
    assert request.get_method() == "GET"
    assert request.get_header("User-agent").startswith("Loopomi/")
    assert 0 < timeout <= 15


def test_figures_stay_with_their_captions_without_changing_the_text(monkeypatch):
    body = b"""<article><h2>Abstract</h2><p>Summary.</p><h2>Results</h2><p>Before.</p>
        <figure><object type="image/svg+xml" data="2501.12948v1/performance.svg" width="476" height="282">
          <img src="fallback.png"></object>
          <img src="2501.12948v1/figures/plot.png" alt="Refer to caption"/>
          <figcaption><span>Figure 1:</span> Accuracy <math alttext="x"/> <a href="#bib.1">[1]</a></figcaption>
        </figure><p>After.</p><img src="./tail.JPG" alt="  Final &amp;   best. " width="50%" height="-8">
        <h2>References</h2><li id="bib.1">First reference.</li></article>"""
    calls = respond(monkeypatch, body)
    sections = reader.fetch_text("2501.12948")
    assert len(calls) == 1
    assert sections[1].pop("figures") == [
        dict(paragraph=1, path="2501.12948v1/performance.svg", alt="", width=476, height=282, caption=True),
        dict(paragraph=1, path="2501.12948v1/figures/plot.png", alt="", caption=True),
        dict(paragraph=3, path="2501.12948/tail.JPG", alt="Final & best."),
    ]
    assert sections == reader._parse(body)
    assert sections[1]["paragraphs"] == ["Before.", "Figure 1: Accuracy x [1]", "After."]
    assert sections[1]["formulas"] == [dict(paragraph=1, start=19, text="x")]
    assert sections[1]["citations"] == [dict(paragraph=1, start=21, end=24, section=2, reference=0, last=0)]


def test_only_visible_article_images_up_to_the_limit():
    body = b"""<img src="outside.png"><article><img src="before-title.png"><h1 class="ltx_title_document">Title</h1>
        <div class="ltx_authors"><img src="person.png"></div><img hidden src="hidden.png">
        <img aria-hidden="true" src="eye.png"><object data="other.svg"></object>
        <aside><img src="aside.png"></aside><svg><img src="nested.png"></svg>
        <img src="first.png"><h2>Study</h2><p>Body</p>""" + b'<img src="last.svg">' * 120 + b"</article>"
    sections = reader._parse(body, "2501.12948")
    figures = sections[0].pop("figures")
    assert sections == [dict(heading="Study", paragraphs=["Body"])]
    assert len(figures) == 100
    assert figures[0] == dict(paragraph=0, path="2501.12948/first.png", alt="")
    assert all(f == dict(paragraph=1, path="2501.12948/last.svg", alt="") for f in figures[1:])


@pytest.mark.parametrize("prefix", ["", "./", "2501.12948v1/", "/html/2501.12948v1/", "https://arxiv.org/html/2501.12948v1/"])
def test_only_this_papers_figures(prefix):
    assert reader.figure_path("2501.12948v1", prefix + "figures/chart_1-a.webp") == "2501.12948v1/figures/chart_1-a.webp"


@pytest.mark.parametrize("src", [
    "https://arxiv.org.example/html/2501.12948v1/logo.png", "http://arxiv.org/html/2501.12948v1/logo.png",
    "https://arxiv.org/html/2501.12949v1/logo.png", "//arxiv.org/html/2501.12948v1/logo.png",
    "/html/logo.png", "2501.12948v2/plot.png", "2501.12948/plot.png", "2501.12949v1/plot.png",
    "plot.png?key=x.png", "plot.png#x.png", "folder/../plot.png", r"..\plot.png", "./%2e%2e/plot.png",
    "data:image/png;base64,abc.png", "javascript:plot.png", "x\n.png", "secret.html", "png", "a" * 510 + ".png", None,
])
def test_arbitrary_image_sources_are_rejected(src):
    assert reader.figure_path("2501.12948v1", src) is None


def test_figure_download_is_bound_to_the_saved_paper(monkeypatch):
    path = "2501.12948v1/plots/a.SVG"
    calls = respond(monkeypatch, b"<svg/>", "image/svg+xml")
    for invalid in (None, "a.svg", path.replace("v1", "v2"), "https://arxiv.org/html/" + path, path + "/../b.svg"):
        with pytest.raises(Problem):
            reader.fetch_figure("2501.12948v1", invalid)
    assert not calls
    assert reader.fetch_figure("2501.12948v1", path) == b"<svg/>"
    ((request, _),) = calls
    assert request.full_url == "https://arxiv.org/html/" + path
    assert request.get_header("Accept") == "image/svg+xml" and request.get_header("Cookie") is None
    monkeypatch.setattr(reader, "_MAX_FIGURE_BYTES", 3)
    with pytest.raises(Problem, match="too large"):
        reader.fetch_figure("2501.12948v1", path)


@pytest.mark.parametrize("data, mime", [
    (b"bad", "text/html"), (b"bad", "image/svg+xml"), (b"", "image/png"),
    (urllib.error.HTTPError("https://arxiv.org", 302, "", {}, io.BytesIO()), "image/png"),
])
def test_missing_or_wrong_figure_is_not_returned(monkeypatch, data, mime):
    calls = respond(monkeypatch, data, mime)
    with pytest.raises(Problem):
        reader.fetch_figure("2501.12948v1", "2501.12948v1/figure.png")
    assert len(calls) == 1


def test_math_offsets_follow_normalized_text_in_javascript_units():
    body = """<article><h2>Study <math alttext="heading"></math></h2>
        <p>First paragraph</p>
        <p>  😀 <em>α</em>&nbsp; x  <math alttext=" x ">ignored</math>
           <math alttext=" 𝑎   +&#9; β"></math><math alttext="z"/>.</p>
        <h2>Second</h2><math alttext="  y &lt; 2  "></math></article>"""
    sections = reader._parse(body.encode())
    assert sections == [
        dict(heading="Study heading", paragraphs=["First paragraph", "😀 α x x 𝑎 + βz."], formulas=[
            dict(paragraph=1, start=7, text="x"),
            dict(paragraph=1, start=9, text="𝑎 + β"),
            dict(paragraph=1, start=15, text="z"),
        ]),
        dict(heading="Second", paragraphs=["y < 2"], formulas=[dict(paragraph=0, start=0, text="y < 2")]),
    ]
    for section in sections:
        for formula in section["formulas"]:
            encoded = section["paragraphs"][formula["paragraph"]].encode("utf-16-le")
            assert encoded[formula["start"] * 2:].decode("utf-16-le").startswith(formula["text"])


def test_citations_follow_local_bibliography_after_normalization(monkeypatch):
    body = """<article>
        <h2>Study</h2>
        <p>😀  See <cite><a href="#bib.bib1"><span>Smith</span> et al. (2024)</a></cite>
           and <math alttext="x"/> <a href="https://arxiv.org/html/2402.03300v3#ref">[2]</a>.</p>
        <h2>References</h2>
        <ul><li id="bib.bib1" class="ltx_bibitem">[1] First reference.
        <a href="https://arxiv.org/abs/2401.01234v2">arXiv</a></li>
        <li id="ref" role="doc-biblioentry"><p>[2] Second reference.</p><p>Journal.</p></li></ul></article>"""
    calls = respond(monkeypatch, body.encode())
    sections = reader.fetch_text("2402.03300v3")
    assert len(calls) == 1
    assert sections[0] == dict(
        heading="Study", paragraphs=["😀 See Smith et al. (2024) and x [2]."], figures=[],
        formulas=[dict(paragraph=0, start=31, text="x")],
        citations=[
            dict(paragraph=0, start=7, end=26, section=1, reference=0, last=0, arxiv="2401.01234v2"),
            dict(paragraph=0, start=33, end=36, section=1, reference=1, last=2),
        ],
    )
    assert sections[1]["paragraphs"] == ["[1] First reference. arXiv", "[2] Second reference.", "Journal."]


def test_citations_do_not_follow_external_hidden_or_ambiguous_targets():
    body = b"""<article><h2>Study</h2><p><a href="https://example.org/#bib.1">A</a>
      <a href="https://arxiv.org/html/2402.01111#bib.1">B</a> <a href="#bib.2">C</a>
      <a href="#bib.3">D</a> <a href="#fig.1">Figure</a></p>
      <h2>References</h2><li id="bib.1">First</li><li id="bib.2" hidden>Hidden</li>
      <li id="bib.3">Maybe</li><li id="bib.3">Duplicate</li><p id="fig.1">Figure</p></article>"""
    assert reader._parse(body, "2402.03300") == [
        dict(heading="Study", paragraphs=["A B C D Figure"]),
        dict(heading="References", paragraphs=["First", "Maybe", "Duplicate", "Figure"]),
    ]


def test_limits_drop_extra_markers_without_losing_prose(monkeypatch):
    monkeypatch.setattr(reader, "_MAX_CITATIONS", 1)
    body = b"""<article><p><a href="#bib.1">A</a> and <a href="#bib.1">B</a>.</p>
      <h2>References</h2><li id="bib.1">First <a href="https://example.org/abs/2401.01234">paper</a></li></article>"""
    assert reader._parse(body)[0] == dict(heading="Article", paragraphs=["A and B."], citations=[
        dict(paragraph=0, start=0, end=1, section=1, reference=0, last=0)
    ])


def test_versioned_self_link_and_multiple_distinct_papers_in_one_entry():
    body = b"""<article><p><a href="https://arxiv.org/html/2402.03300v3#bib.1">[1]</a></p>
      <h2>References</h2><li id="bib.1">Two papers
      <a href="https://arxiv.org/abs/2401.01234">one</a>
      <a href="https://arxiv.org/abs/2401.03456">two</a></li></article>"""
    assert reader._parse(body, "2402.03300")[0]["citations"] == [
        dict(paragraph=0, start=0, end=3, section=1, reference=0, last=0, arxiv=None)
    ]
    assert "citations" not in reader._parse(body, "2402.03300v2")[0]


def test_only_visible_math_alttext_marks_a_formula():
    body = rb"""<article><h2><math alttext="Heading" /></h2>
        <p>$x$ \(\alpha\) <span alttext="x">x</span><math alttext="   "/>
           <math><mi>y</mi></math><math hidden alttext="secret"/>
           <script><math alttext="secret"/></script></p></article>"""
    assert reader._parse(body) == [dict(heading="Heading", paragraphs=[r"$x$ \(\alpha\) x y"])]


def test_formula_limits_preserve_plain_text(monkeypatch):
    monkeypatch.setattr(reader, "_MAX_FORMULA_LENGTH", 2)
    monkeypatch.setattr(reader, "_MAX_FORMULAS", 2)
    body = b"""<article><p><math alttext="too long"/></p><p>Value: <math alttext="x"/></p>
        <p><math alttext="yy"/><math alttext="z"/></p><h2>End</h2><math alttext="a"/></article>"""
    assert reader._parse(body) == [
        dict(heading="Article", paragraphs=["too long", "Value: x", "yyz"], formulas=[
            dict(paragraph=1, start=7, text="x"), dict(paragraph=2, start=0, text="yy")]),
        dict(heading="End", paragraphs=["a"]),
    ]


@pytest.mark.parametrize("bad", ["2402.03300?send=1", "https://untrusted.invalid/2402.03300", "2402.03300/../1", "cs/0000001", "2402.03300%00"])
def test_even_a_normalized_identifier_cannot_change_the_destination(monkeypatch, bad):
    calls = respond(monkeypatch)
    monkeypatch.setattr(reader, "normalize_id", lambda _: bad)
    with pytest.raises(Problem):
        reader.fetch_text(bad)
    assert not calls


@pytest.mark.parametrize(
    "page",
    [
        b"<p>Not found</p>",
        b"<article><p>Interrupted",
        b"<article><h6>Abstract</h6><p>No body</p></article>",
        b"<article><script>nothing</script></article>",
        b"<article><p>\xff</p></article>",
    ],
)
def test_missing_article_has_a_pdf_fallback(monkeypatch, page):
    respond(monkeypatch, page)
    with pytest.raises(Problem, match="PDF"):
        reader.fetch_text("2402.03300")


@pytest.mark.parametrize("limit", ["_MAX_DEPTH", "_MAX_SECTIONS", "_MAX_TEXT", "_MAX_BYTES", "_MAX_PARAGRAPHS"])
def test_bounded_download_and_extraction(monkeypatch, limit):
    respond(monkeypatch)
    monkeypatch.setattr(reader, limit, 1)
    with pytest.raises(Problem, match="too large"):
        reader.fetch_text("2402.03300")


def test_only_html_is_accepted(monkeypatch):
    respond(monkeypatch, mime="application/pdf")
    with pytest.raises(Problem, match="PDF"):
        reader.fetch_text("2402.03300")


@pytest.mark.parametrize("status", [302, 404, 410, 429, 503])
def test_no_redirects_or_hidden_retries(monkeypatch, status):
    calls = respond(monkeypatch, urllib.error.HTTPError("https://arxiv.org", status, "", {}, io.BytesIO()))
    with pytest.raises(Problem, match="PDF"):
        reader.fetch_text("2402.03300")
    assert len(calls) == 1


def test_total_read_timeout(monkeypatch):
    respond(monkeypatch)
    ticks = iter([0, 31])
    monkeypatch.setattr(reader, "time", SimpleNamespace(monotonic=lambda: next(ticks)))
    with pytest.raises(Problem, match="connection"):
        reader.fetch_text("2402.03300")


PDF = b"%PDF-1.7\n1 0 obj<<>>endobj\n%%EOF\n"


def test_the_pdf_is_kept_as_it_came(monkeypatch):
    calls = respond(monkeypatch, PDF, "application/pdf")
    assert reader.fetch_pdf("2402.03300v2") == PDF
    ((request, _),) = calls
    assert request.full_url == "https://arxiv.org/pdf/2402.03300v2" and not request.has_header("Cookie")


@pytest.mark.parametrize("data, mime, said", [(PDF[:-9], "application/pdf", "incomplete"), (b"<p>Wait", "application/pdf", "incomplete"), (PDF, "text/html", "no PDF")])
def test_only_a_whole_pdf_is_accepted(monkeypatch, data, mime, said):
    respond(monkeypatch, data, mime)
    with pytest.raises(Problem, match=said):
        reader.fetch_pdf("2402.03300")


def test_a_pdf_has_a_limit(monkeypatch):
    respond(monkeypatch, PDF, "application/pdf")
    monkeypatch.setattr(reader, "_MAX_PDF", 8)
    with pytest.raises(Problem, match="larger than"):
        reader.fetch_pdf("2402.03300")
