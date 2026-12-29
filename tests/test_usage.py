"""Usage reports read existing local evidence without running agents or publishing prompts."""

import json

import pytest

from bluefold import agents, api, choices, spent, traces

EMPTY = dict(count=0, tokenCount=0, totalTokens=None, costCount=0, totalCostUsd=None)


def test_cached_programs_without_discovery(place, monkeypatch):
    assert api.usage_overview() == dict(cachedAgents=[], project=None)
    for name in ("codex", "claude", "ollama", "private_server"):
        choices.keep(name, dict(choices.NOTHING, agent=name, program="hidden"))
    monkeypatch.setattr(choices, "look", lambda *_: pytest.fail("Must not refresh providers"))
    monkeypatch.setattr(choices.agents, "listing", lambda: pytest.fail("Must not discover agents"))
    assert api.usage_overview() == dict(cachedAgents=["claude", "codex"], project=None)
    assert api.usage_overview(place)["project"] == dict(traces=EMPTY, inference=EMPTY)
    assert not (place / "eval").exists()


def test_traces_count_only_complete_token_pairs_and_known_prices(place):
    # Example data and calls by Loopomi's own assistant must not inflate trace totals.
    api.example_traces(place)
    spent.note("codex", "Codex", None, None, 200, 50, 5, "review")
    assert api.usage_overview(place)["project"]["traces"] == EMPTY
    raw = dict(prompt="Secret task", expected="Reference", response="Wrong")
    api.import_agent_run(place, "sample", [dict(raw, id="s", simulated=True, inputTokens=100, outputTokens=30, costUsd=9)])
    api.import_agent_run(place, "real", [
        dict(raw, id="a", inputTokens=0, outputTokens=0, costUsd=0),
        dict(raw, id="b", inputTokens=25, outputTokens=3),
        dict(raw, id="c", inputTokens=11, costUsd=0.5),
        dict(raw, id="d", outputTokens=8),
    ])
    with traces.store(place, writing=True) as db:
        source = next(traces.records(db, "regression", "real"))
        traces.save_answer(db, source, "suggestion", dict(raw, costUsd=100), simulation=True)
    usage = api.usage_overview(place)
    assert usage["project"]["traces"] == dict(count=4, tokenCount=2, totalTokens=28, costCount=2, totalCostUsd=0.5)
    assert usage["project"]["inference"] == EMPTY
    assert "Secret" not in json.dumps(usage)
    assert api.agent_questions()["agents"][0]["questions"] == 1
    for row in api.traces(place):
        if row["version"] == "real" and row["name"] != "a":
            api.remove_trace(place, row["id"], row["revision"])
    assert api.usage_overview(place)["project"]["traces"] == dict(count=1, tokenCount=1, totalTokens=0, costCount=1, totalCostUsd=0)


def test_missing_claude_usage_is_not_measured_zero(place):
    _, _, read = agents.claude_ask("claude", place, "Question", agents.HELLO, None)
    for usage in (None, dict(input_tokens=0, output_tokens=0)):
        _, incoming, outgoing, _ = read(json.dumps(dict(structured_output=dict(ready=True), usage=usage)))
        spent.note("claude", "Claude Code", None, None, incoming, outgoing, 1, "test")
    row, = api.agent_questions()["agents"]
    assert (row["questions"], row["uncounted"], row["inputTokens"], row["outputTokens"]) == (2, 1, 0, 0)
