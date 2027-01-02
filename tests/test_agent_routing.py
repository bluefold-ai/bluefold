"""Ranking uses local evidence only, and never confers authority to send a request."""

import json
import sys
from datetime import UTC, datetime, timedelta
from unittest.mock import patch
from uuid import uuid4

import pytest

from bluefold import agent_accounts, agents, api, choices, home_chats, spent
from bluefold.engine import Problem
from bluefold.engine.files import home, now

from .test_home_chats import turn


def target(agent, model=None, profile=None):
    return dict(agent=agent, account=profile or ("default" if agent in agent_accounts.SUPPORTED else None), model=model, effort=None)


A = target("claude", "a")
B = target("codex", "b")
C = target("ollama", "tiny")


def rule(item, cost=None, tasks=(), vision=False):
    return dict(target=item, costUsd=cost, tasks=list(tasks), vision=vision)


def choose(*items, task="analysis", **kwargs):
    return api.recommend_agent(task, list(items), **kwargs)


def cache(item, windows, *, old=False, reasoning=False):
    stamp = (datetime.now(UTC) - timedelta(hours=3)).isoformat() if old else now()
    model = choices.model(item["model"], default=True, levels=["high"] if reasoning else [])
    reading = dict(choices.NOTHING, agent=item["agent"], usage=dict(windows=windows), usageAt=stamp, modelsAt=now(), models=[model])
    # A successful refresh clears a prior sign-out marker. Writing the cache file alone cannot do that.
    with patch.object(choices, "of_program", return_value=reading):
        choices.refreshed(item["agent"], {"program": sys.executable}, "all")


def test_manual_recommendation_is_read_only_and_keeps_ties(place, monkeypatch):
    def forbidden(*args, **kwargs):
        pytest.fail("Recommendation tried to contact a provider")

    for name in ("ask", "look", "served", "text_of"):
        monkeypatch.setattr(agents, name, forbidden)
    monkeypatch.setattr(choices, "look", forbidden)
    assert not api.agent_routing()["automatic"]
    assert choose(A, B, preferred=B)["ranked"][0]["target"] == B
    assert not (home() / "agent-questions.jsonl").exists()
    assert api.agent_preference() is None
    with pytest.raises(Problem, match="off"):
        choose(A, automatic=True)


def test_task_strength_reasoning_and_scope(place):
    cache(B, [], reasoning=True)
    assert choose(A, B)["ranked"][0]["target"] == B
    settings = api.set_agent_routing([rule(A, tasks=["analysis"]), rule(B, tasks=["code"])], automatic=True)
    assert api.agent_routing() == settings
    assert choose(C, B, A, automatic=True)["ranked"][0]["target"] == A
    assert choose(C, A, B, automatic=True, task="code")["ranked"][0]["target"] == B
    assert not choose(C, target("claude", "other"), dict(A, effort="high"), automatic=True)["ranked"]
    assert api.set_agent_routing([], automatic=False)["routes"] == []


def test_cost_screening_and_images_fail_closed(place):
    api.set_agent_routing([rule(A, 0.5), rule(B), rule(C, 0, vision=True)], automatic=True, max_cost_usd=0.01)
    result = choose(A, B, C, automatic=True)
    assert [r["target"] for r in result["ranked"]] == [C]
    assert {r["reason"] for r in result["skipped"]} == {"Above cost limit", "Cost unknown"}
    assert not choose(A, B, automatic=True)["ranked"]
    api.set_agent_routing([rule(A, 0.02), rule(B, 0.001), rule(C, 0.5, vision=True)], automatic=True)
    assert choose(A, B, C)["ranked"][0]["target"] == B
    assert choose(A, B, C, images=True)["ranked"][0]["target"] == C
    assert not choose(A, B, images=True)["ranked"]
    with pytest.raises(Problem, match="image"):
        api.set_agent_routing([rule(A, vision=True)])


def test_quota_is_specific_to_model_time_and_profile(place, monkeypatch):
    monkeypatch.setenv("HOME", str(place))
    future = (datetime.now(UTC) + timedelta(hours=1)).isoformat()
    expired = (datetime.now(UTC) - timedelta(hours=1)).isoformat()
    cache(A, [choices.window("full", 100, resets=future, models=["a"])], old=True)
    assert not choose(A)["ranked"]
    assert choose(target("claude", "different"))["ranked"]
    cache(A, [choices.window("expired", 100, resets=expired)])
    assert choose(A)["ranked"][0]["usedPercent"] is None
    cache(A, [choices.window("short", 30), choices.window("week", 96)])
    assert choose(A, B)["ranked"][0]["target"] == B
    cache(A, [choices.window("old", 30)], old=True)
    assert choose(A)["ranked"][0]["usedPercent"] is None
    account = agent_accounts.add("claude", "Other")["accounts"][-1]["id"]
    api.set_agent_routing([rule(A)], True)
    agent_accounts.select("claude", account)
    assert not choose(A, dict(A, account=account), automatic=True)["ranked"]


@pytest.mark.parametrize("item", [A, B])
def test_new_quota_reading_after_sign_out_blocks_routing(place, item):
    api.set_agent_routing([rule(item)], automatic=True)
    cache(item, [choices.window("Daily", 5)])
    assert choose(item, automatic=True)["ranked"][0]["usedPercent"] == 5
    choices.forget(item["agent"])
    assert choices.cached(item["agent"]) is None
    cache(item, [choices.window("Daily", 100)])
    result = choose(item, automatic=True)
    assert not result["ranked"]
    assert result["skipped"][0]["reason"] == "Plan limit reached"


def test_confirmed_account_cooldown_blocks_even_without_a_quota_reading(place):
    agent_accounts.add("codex", "Backup")
    agent_accounts.set_auto("codex", True)
    agent_accounts.rotate(agent_accounts.current("codex"), lambda profile: False)
    api.set_agent_routing([rule(B)], True)
    result = choose(B, automatic=True)
    assert not result["ranked"]
    assert result["skipped"][0]["reason"] == "Plan limit reached"


def test_replies_use_matching_task_model_and_account_only(place):
    for item, answered in ((A, False), (A, False), (B, True)):
        spent.note(item["agent"], "Agent", item["model"], None, None, None, 1, "analysis", answered=answered, profile=choices.cache_key(item["agent"]))
    spent.note("claude", "Agent", "a", None, None, None, 1, "test")
    spent.note("claude", "Agent", "b", None, None, None, 1, "analysis")
    spent.note("claude", "Agent", "a", None, None, None, 1, "analysis", profile="claude:other")
    with (home() / "agent-questions.jsonl").open("a") as f:
        f.write('{"at": "invalid", "agent":"a", "answered": true, "use":"analysis"}\n{"at":')
    result = choose(A, B)
    assert [(r["target"], r["attempts"], r["answered"]) for r in result["ranked"]] == [(B, 1, 1), (A, 2, 0)]
    assert all(not r["attempts"] for r in choose(A, B, task="review")["ranked"])


def test_project_ratings_are_correctable_private_and_not_multiplied_by_copies(place):
    project = str(place)
    chat = str(uuid4())
    item = dict(turn("private question"), target=B)
    home_chats.append_turn(project, chat, None, item, previous=None)
    api.rate_home_turn(chat, item["id"], True, project)
    result = choose(A, B, home_chat=True, project=project)
    assert result["ranked"][0]["target"] == B
    assert "private question" not in json.dumps(result)
    assert not choose(B, home_chat=True)["ranked"][0]["rated"]
    assert not choose(B, project=project)["ranked"][0]["rated"]
    assert api.home_chat(chat, project)["turns"][0]["helpful"]
    copied = api.copy_home_chat(chat, project)
    assert "helpful" not in copied["turns"][0]
    assert home_chats.routing_feedback(project) == {("codex", "default", "b"): (1, 1)}
    api.rate_home_turn(chat, item["id"], False, project)
    assert choose(B, A, home_chat=True, project=project)["ranked"][0]["target"] == A
    api.rate_home_turn(chat, item["id"], None, project)
    assert not home_chats.routing_feedback(project)
    api.rate_home_turn(chat, item["id"], True, project)
    api.delete_home_chat(chat, project)
    assert not home_chats.routing_feedback(project)


def test_config_change_cannot_redirect_auto(place):
    path = home() / "agents.json"
    path.write_text(json.dumps({"custom": {"command": ["planner", "private"]}}))
    recipient = target("custom")
    policy = api.set_agent_routing([rule(recipient)], True)
    assert "private" not in json.dumps(policy)
    assert choose(recipient, automatic=True)["ranked"]
    path.write_text(json.dumps({"custom": {"command": ["planner", "other"]}}))
    assert not choose(recipient, automatic=True)["ranked"]
    with pytest.raises(Problem, match="changed"):
        api.set_agent_routing(policy["routes"], True)


@pytest.mark.parametrize("rules", [[], [rule(A), rule(A)], [rule(B, True)], [rule(B, -1)], [rule(A, tasks=["unknown"])],
                                   [rule(dict(A, account=None))], [dict(rule(A), token="private")]])
def test_invalid_config_never_enables_auto(place, rules):
    with pytest.raises(Problem):
        api.set_agent_routing(rules, True)
    assert not api.agent_routing()["automatic"]
