"""The live CLI Assistant experiment needs no accelerator for its control path."""

import math

import pytest

from examples.improvement import cli_research as cli
from yoomi import research_text


def test_regular_search_and_cpu_research_round_never_open_reserved_queries(monkeypatch):
    def unexpected(*args):
        pytest.fail("Unplanned reserved check or model call")

    monkeypatch.setattr(cli, "_validate", unexpected)
    monkeypatch.setattr(cli, "_catalog", unexpected)
    result = cli.study()
    report = result["report"]
    assert result["training"] == 228
    assert report["baseline"]["correct"] == 165
    assert report["decision"] == "keep_baseline" and report["validation"] is None
    diagnosis = report["research"]["diagnosis"]
    assert (
        diagnosis["staleTrials"],
        diagnosis["recoverable"],
        diagnosis["uncovered"],
    ) == (5, 32, 19)
    assert [row["name"] for row in report["history"]] == research_text.available()
    for row in report["history"]:
        assert (row["metrics"]["correct"], len(row["regressed"])) == {
            "tfidf": (199, 7),
            "ridge": (200, 6),
        }[row["name"]]
        assert not row["accepted"] and row["metrics"]["calls"] == 0


def test_disagreement_and_catalog_choose_from_live_documents_only():
    docs = {k: "doc " + k for k in "abcd"}
    queries = []

    def base(prompt):
        return dict(response="a")

    def rank(prompt):
        return list("abcd" if prompt == "agree" else "bcda")

    def score(prompt, choices):
        queries.append((prompt, choices))
        return [0.5] * (len(choices) - 1) + [0.9]

    results = cli._route(base, rank, docs, score, selective=True)
    assert results("agree")["response"] == "a" and not queries
    assert results("disagree")["response"] == "c"
    assert queries == [("disagree", ["doc a", "doc b", "doc c"])]
    for extra, expected, count in [("d", "d", 4), ("b", "c", 3), ("", "c", 3)]:
        merged = cli._route(base, rank, docs, score, lookup=lambda _, key=extra: key)
        result = merged("disagree")
        assert result["response"] == expected and result["pairs"] == count
    with pytest.raises(ValueError):
        cli._route(base, rank, docs, lambda *_: [math.nan] * 3)("bad")
    assert cli._catalog()("export metrics to tensorboard") == "curves"
