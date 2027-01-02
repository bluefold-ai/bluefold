"""Local reverse lookup from a result to an inspectable, relevant passage."""

import json

import pytest

from bluefold import api, blogs, paper_sources
from bluefold.engine import Problem

from .test_benchmarks import config as config
from .test_benchmarks import server as server
from .test_reading_experiments import clip
from .test_reading_inference import baseline as baseline
from .test_reading_list import post
from .test_reading_training import source as source
from .test_research_search import save_paper
from .test_studies import FIRST, unexpected


def inbox(monkeypatch, *quotes):
    rows = [dict(post(n), summary=text) for n, text in enumerate(quotes, 1)]
    monkeypatch.setattr(paper_sources, "daily", lambda: [])
    monkeypatch.setattr(blogs, "fetch", lambda: (rows, []))
    api.refresh_reading_list()
    monkeypatch.setattr(blogs, "fetch", unexpected)
    monkeypatch.setattr(blogs, "page", unexpected)
    monkeypatch.setattr(paper_sources, "daily", unexpected)


def test_project_to_local_research_rechecks_draft_and_case(place, monkeypatch):
    api.example_traces(place)
    inbox(monkeypatch, "Retry once.", "More tool throughput.", "Limit tool retries after timeouts.")
    issue = api.reading_issues(place)[0]
    assert issue["lane"] == "agent" and "RF-018" in issue["name"]
    result = api.reading_suggestions(place, "agent", issue["baseline"])
    first, other = result["hits"]
    assert first["matched"] == ["retries", "tool"] and other["matched"] == ["Retry"]
    option, = api.reading_retry_options(place)
    args = dict(project=place, id=issue["baseline"], revision=option["revision"], excerpt=first["excerpt"], value=1)
    api.save_reading_retry(**args, stamp=api.preview_reading_retry(**args)["stamp"])
    with pytest.raises(Problem, match="no longer eligible"):
        api.reading_suggestions(place, "agent", issue["baseline"])


def test_search_only_relevant_quotes_and_exclude_private_context(place):
    api.example_traces(place)
    api.save_research_question("PRIVATE case", excerpt=clip("Limit tool retries after timeout."))
    issue = api.reading_issues(place)[0]
    result = api.reading_suggestions(place, "agent", issue["baseline"])
    assert len(result["hits"]) == 1
    assert "PRIVATE" not in json.dumps(result)
    assert result["hits"][0]["excerpt"]["context"] == ""


def test_use_measured_inference_deduplicate_saved_full_text(place, baseline, server, monkeypatch):
    # The measured baseline can flag either throughput or latency depending on scheduling.
    # Only the second passage addresses both, so ranking and deduplication stay testable.
    save_paper(monkeypatch, FIRST, "Try concurrent requests.", "Higher concurrency can increase throughput and p95 latency.")
    issue, = api.reading_issues(place, "inference")
    result = api.reading_suggestions(place, "inference", baseline)
    assert issue == result["issue"] and "p95" in issue["evidence"]
    hit, = result["hits"]
    assert "p95" in hit["excerpt"]["quote"] and hit["excerpt"]["mode"] == "text"
    api.preview_reading_inference(place, baseline, 1, hit["excerpt"])
    assert "PRIVATE" not in json.dumps(result) and not server.calls


def test_only_training_passages_and_local_job(place, source, monkeypatch):
    inbox(monkeypatch, "Reduce training steps to save compute.", "Use concurrent requests.")
    issue, = api.reading_issues(place, "training")
    assert "10 training steps" in issue["evidence"]
    hit, = api.reading_suggestions(place, "training", issue["baseline"])["hits"]
    api.preview_reading_training(place, issue["baseline"], 5, hit["excerpt"])
    assert "save compute" in hit["excerpt"]["quote"]
    assert len(source.runs()) == 1


def test_no_results_no_implicit_external_search(place, monkeypatch):
    api.example_traces(place)
    inbox(monkeypatch, "Throughput is important.")
    issue = api.reading_issues(place)[0]
    assert not api.reading_suggestions(place, "agent", issue["baseline"])["hits"]
    with pytest.raises(Problem):
        api.reading_issues(place, [])
    with pytest.raises(Problem):
        api.reading_suggestions(place, "training", issue["baseline"])


def test_unplanned_answer_mismatch_uses_its_own_diagnosis(place, monkeypatch):
    api.example_traces(place)
    inbox(monkeypatch, "Verify the evidence for each answer.", "Tool retries with backoff.")
    failure = next(row for row in api.reading_issues(place, "agent") if "RF-014" in row["name"])
    assert failure["signal"] == "verification"
    hit, = api.reading_suggestions(place, "agent", failure["baseline"])["hits"]
    assert hit["excerpt"]["quote"].startswith("Verify")
    trace = api.trace(place, failure["baseline"])
    draft = api.preview_reading_experiment(place, trace["id"], trace["revision"], hit["excerpt"])
    assert draft["methodMatched"] and draft["kind"] == "prompt"
