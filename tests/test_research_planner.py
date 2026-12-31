"""Offline checks for blocked-run research and bounded evidence discovery."""

import json
from pathlib import Path

import pytest

from bluefold import api, paper_sources, papers
from bluefold.engine import Problem
from yoomi.research_planner import plan

from .test_studies import FIRST, paper, unexpected


def card(abstract, title="Text classifiers", url="https://example.org/paper"):
    return dict(title=title, abstract=abstract, url=url)


def blocked():
    return dict(
        decision="blocked",
        chosen="PRIVATE chosen method",
        reasons=["PRIVATE analysis"],
        history=[dict(term="PRIVATE word")],
        development=dict(correct=60, total=60),
        validation=dict(before=9, correct=8, total=10, regressed=["PRIVATE task"]),
    )


@pytest.fixture(autouse=True)
def offline(monkeypatch):
    monkeypatch.setattr(paper_sources, "_read", unexpected)


def test_p3_reports_produce_evidence_bound_hypotheses():
    data = (
        Path(__file__).resolve().parents[1]
        / "examples/inference/docs-assistant/generalization"
    )
    report = json.loads((data / "report.json").read_text())
    pilot = json.loads((data / "pilot.json").read_text())
    sources = [
        card("Text classification with word n-grams."),
        card(
            "Fast character n-grams improve unseen text classification.",
            url="https://example.org/char",
        ),
        card("NB-SVM uses log-count ratios.", url="https://example.org/nb"),
        card(
            "An averaged perceptron can improve robustness.",
            url="https://example.org/avg",
        ),
    ]
    p = plan([report["gen"], report["confirm"], pilot["report"]], sources)
    assert p["status"] == "ready"
    assert set(p["signals"]) == {
        "latency",
        "regression",
        "no_gain",
        "stagnation",
        "generalization_gap",
    }
    assert p["publicSearch"] == p["librarySearch"] == []
    methods = {r["method"] for r in p["proposals"]}
    assert methods == {"word_ngrams", "char_ngrams", "nbsvm", "averaged_perceptron"}
    assert all(
        r["hypothesis"] and r["addresses"] and r["evidence"] for r in p["proposals"]
    )
    assert (
        plan([report["confirm"]], sources, tried=methods, public=True)["status"]
        == "stopped"
    )


def test_public_uses_only_fixed_queries_even_with_sufficient_cards(monkeypatch):
    calls = []

    def search(query):
        calls.append(query)
        if len(calls) == 2:
            raise Problem("PRIVATE error")
        return [card("Fast character n-grams.", url="https://example.org/second")]

    monkeypatch.setattr(papers, "search", search)
    p = plan(
        [blocked()],
        [card("Text classification with word bigrams.")],
        public=True,
        max_methods=1,
    )
    assert len(p["proposals"]) == 1 and p["status"] == "ready"
    assert p["publicSearch"] == [
        dict(query=calls[0], status="ok", count=1),
        dict(query=calls[1], status="error", count=0),
    ]
    assert p["warnings"] and "PRIVATE" not in json.dumps(p)
    assert calls == p["queries"][:2]


def test_library_evidence_without_annotations(place):
    source = dict(paper(FIRST), abstract="Efficient text categorization using NB-SVM.")
    api.save_papers([papers._preview(source)["ref"]])
    book = api.paper_library()[0]
    api.update_paper(book["id"], book["revision"], "PRIVATE word n-grams", True)
    p = plan([blocked()], library=True)
    assert p["librarySearch"] and "PRIVATE" not in json.dumps(p)
    (proposal,) = p["proposals"]
    assert proposal["method"] == "nbsvm"
    (item,) = proposal["evidence"]
    assert item["origin"] == "library" and item["url"] == source["url"]


def test_methods_need_valid_body_and_source_and_untried_evidence():
    sources = [
        card("Text classification.", title="Character n-grams"),
        card("Word n-grams", url="file:///private"),
        card("Word n-grams", url="https://user:pass@example.org/secret"),
        card("NB-SVM", url="javascript:alert(1)"),
        card("Test an averaged perceptron."),
    ]
    assert (
        plan([blocked()], sources, tried=["averaged_perceptron"])["status"] == "stopped"
    )
    assert (
        plan([dict(blocked(), decision="review")], sources, public=True)["status"]
        == "stopped"
    )
    assert (
        plan([dict(blocked(), validation=None)], sources, public=True)["status"]
        == "stopped"
    )
    assert plan([], sources, public=True)["status"] == "stopped"


def test_ranking_and_deduplication():
    high = card(
        "Fast character n-grams for unseen text classification.",
        url="https://example.org/a",
    )
    low = card("Character n-grams.")
    result = plan([blocked()], [low, high, high])
    (method,) = result["proposals"]
    assert [e["url"] for e in method["evidence"]] == [high["url"], low["url"]]
    assert method["addresses"] == ["generalization_gap", "no_gain"]


@pytest.mark.parametrize(
    "options",
    [
        dict(max_methods=True),
        dict(max_methods=0),
        dict(max_ms=float("nan")),
        dict(public="no"),
        dict(library=1),
    ],
)
def test_invalid_options(options):
    with pytest.raises(Problem):
        plan([blocked()], [], **options)


def test_unrelated_averaging_cannot_stand_in_for_perceptron_evidence():
    sources = [
        card("Averaging the weights of fine-tuned models improves accuracy."),
        card("Weight averaging and a perceptron baseline were tested separately."),
        card("We calculated log odds ratios in a patient cohort."),
    ]
    assert plan([blocked()], sources)["status"] == "stopped"


def test_completed_search_can_exhaust_budget_before_validation():
    history = [dict(lost=1, p95Ms=1, meanMs=0.01)]
    report = dict(decision="keep_baseline", history=history, validation=None)
    result = plan([report], [card("Text classification uses word n-grams.")])
    assert result["status"] == "ready"
    assert set(result["signals"]) == {
        "stagnation",
        "exhausted",
        "regression",
        "latency",
    }


@pytest.mark.parametrize(
    "bad",
    [
        dict(total=0, correct=0, before=0),
        dict(total=6, correct=7, before=5),
        dict(before=1),
        "broken",
    ],
)
def test_invalid_validation_never_starts_public_search(bad):
    with pytest.raises(Problem):
        plan([dict(blocked(), validation=bad)], public=True)
