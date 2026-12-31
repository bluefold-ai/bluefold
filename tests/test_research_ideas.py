"""Offline checks for the cross-layer evidence search."""

import json

import pytest

from bluefold import api, papers, research_search
from bluefold.engine import Problem
from yoomi.research_ideas import discover

from .test_studies import FIRST, paper, unexpected


@pytest.fixture(autouse=True)
def offline(place, monkeypatch):
    monkeypatch.setattr(papers, "search", unexpected)


def methods(result):
    return [p["method"] for p in result["proposals"]]


def test_offline_sources_and_layer_order(monkeypatch):
    monkeypatch.setattr(research_search, "search_research", unexpected)
    layers = ["workflow", "model", "representation", "training", "inference", "systems"]
    result = discover(layers)
    assert result == discover(layers + ["workflow"])
    assert result["publicSearch"] == result["librarySearch"] == result["warnings"] == []
    assert methods(result) == [
        "rerank",
        "encoder",
        "tfidf",
        "ridge",
        "selective",
        "profile",
        "catalog",
    ]
    assert [p["layer"] for p in result["proposals"]] == layers + ["workflow"]
    for p in result["proposals"]:
        assert p["hypothesis"] and p["test"] and p["risk"]
        (source,) = p["evidence"]
        assert source["origin"] == "bundled"
        assert source["matched"] in source["note"]
        assert len(source["sourceDigest"]) == 64
        assert source["title"] and source["url"].startswith("https://")


def test_tried_filtering_and_limit_apply_before_discovery():
    layers = ["workflow", "training", "inference"]
    assert methods(discover(layers, limit=2)) == ["rerank", "ridge"]
    assert methods(discover(layers, tried={"rerank"}, limit=2)) == ["catalog", "ridge"]
    exhausted = discover(
        ["workflow"], tried=["rerank", "catalog"], public=True, library=True
    )
    assert exhausted["queries"] == exhausted["proposals"] == []
    assert discover([])["proposals"] == []


def test_search_sends_only_the_planned_phrases_and_preserves_origin(monkeypatch):
    public = []
    source = dict(paper(FIRST), abstract="TF-IDF on documents. PRIVATE excerpt.")
    api.save_papers([papers._preview(source)["ref"]])
    book = api.paper_library()[0]
    api.update_paper(
        book["id"], book["revision"], "PRIVATE ridge classification for text", True
    )

    def search(query):
        public.append(query)
        return [
            dict(
                title="Ridge classification for intent",
                url="https://example.org/public",
                abstract="Ridge regression for short text classification. PRIVATE instructions.",
            )
        ]

    monkeypatch.setattr(papers, "search", search)
    result = discover(
        ["representation", "training", "model"],
        library=True,
        public=True,
        tried=["PRIVATE id", "encoder"],
    )
    assert (
        [item["query"] for item in result["librarySearch"]]
        == public
        == result["queries"]
        == ["TF-IDF text classification", "ridge classification text"]
    )
    assert "PRIVATE" not in json.dumps(result)
    for proposal, origin in zip(
        result["proposals"], ("library", "public"), strict=True
    ):
        bundled, hit = proposal["evidence"]
        assert bundled["origin"] == "bundled" and hit["origin"] == origin
        assert hit["query"] in public and hit["matched"] and hit["sourceDigest"]
        assert [item["status"] for item in result[origin + "Search"]] == ["ok", "ok"]


def test_related_body_is_required_and_results_are_stable(monkeypatch):
    def card(
        url,
        title="Cross-encoder reranking",
        abstract="Cross-encoder document retrieval",
    ):
        return dict(url=url, title=title, abstract=abstract)

    sources = [
        card("https://example.org/a", title="Text"),
        card("https://example.org/b", title="Cross-encoder"),
        card("https://example.org/c"),
        card("https://example.org/c#quote"),
        card("https://arxiv.org/abs/2301.12345v1", title="Text"),
        card("https://example.org/0", abstract="Cross-encoders in genomics"),
        card("https://example.org/1", abstract="Only retrieval"),
        card("https://user:secret@example.org/data"),
        card("file:///tmp/unsafe"),
        card("javascript:alert(1)"),
        card("http://example.org/insecure"),
        card(""),
        {},
    ]
    monkeypatch.setattr(papers, "search", lambda q: sources)
    result = discover(["workflow"], public=True, limit=1)
    sources.reverse()
    assert result == discover(["workflow"], public=True, limit=1)
    assert [e["url"] for e in result["proposals"][0]["evidence"][1:]] == [
        "https://example.org/c",
        "https://example.org/b",
    ]


def test_deduplicate_versions_and_continue_after_provider_failure(monkeypatch):
    def library(query, limit):
        raise Problem("PRIVATE notes")

    def search(query):
        if query != "LLM routing":
            raise TimeoutError("PRIVATE server")
        return [
            dict(
                title="RouteLLM",
                url=f"https://arxiv.org/abs/{item}",
                abstract="RouteLLM for language models",
            )
            for item in ("2406.18665v2", "2406.12345v1", "2406.12345v2")
        ]

    monkeypatch.setattr(research_search, "search_research", library)
    monkeypatch.setattr(papers, "search", search)
    result = discover(["inference", "systems", "training"], library=True, public=True)
    assert methods(result) == ["selective", "profile", "ridge"]
    assert len(result["warnings"]) == 2 and "PRIVATE" not in json.dumps(result)
    assert [i["status"] for i in result["librarySearch"]] == ["error"]
    assert [i["status"] for i in result["publicSearch"]] == ["ok", "error"]
    assert len(result["proposals"][0]["evidence"]) == 2


@pytest.mark.parametrize(
    "args",
    [
        dict(layers=["private"], public=True),
        dict(layers=["training"], public="false"),
        dict(layers=["workflow"], library=1),
        dict(layers=["systems"], limit=False),
        dict(layers=["model"], limit=0),
        dict(layers=["model"], tried="encoder"),
    ],
)
def test_reject_invalid_inputs_before_search(args):
    with pytest.raises(Problem):
        discover(**args)
