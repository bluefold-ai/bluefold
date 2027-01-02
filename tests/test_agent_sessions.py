"""Chat recipients survive a restart and never move another chat's login."""

from concurrent.futures import ThreadPoolExecutor
from threading import Barrier
from uuid import uuid4

import pytest

from bluefold import agent_accounts, agents, api, choices, platforms
from bluefold.engine import Problem


@pytest.fixture
def lab(place, monkeypatch):
    monkeypatch.setattr(platforms, "WINDOWS", False)
    monkeypatch.setenv("HOME", str(place))
    return agent_accounts.add("claude", "Lab")["accounts"][-1]["id"]


def test_scoped_discovery(lab, monkeypatch):
    monkeypatch.setattr(agents, "_look", lambda agent: dict(installed=True, signedIn=True))
    monkeypatch.setattr(choices, "look", lambda agent, refresh: dict(model=agents.active_profile(agent).id))
    state = api.agent_session("claude", lab)
    assert state["agent"]["profile"]["id"] == state["choices"]["model"] == lab
    assert agent_accounts.current("claude").id == "default"


def test_concurrent_pinned_recipients(lab, monkeypatch):
    pair = Barrier(2)

    def send(agent, *args, **kwargs):
        pair.wait(timeout=5)
        return agents.active_profile(agent).id

    monkeypatch.setattr(agents, "_ask", send)
    with ThreadPoolExecutor(max_workers=2) as pool:
        assert list(pool.map(lambda account: agents.ask("claude", "hello", {}, account=account), [lab, "default"])) == [lab, "default"]
    assert agents.active_profile("claude").id == "default"


def test_home_recipient_is_saved_and_copied(lab, monkeypatch):
    sent = []

    def answer(agent, *args, **kwargs):
        sent.append(agents.active_profile(agent).id)
        return dict(answer=dict(answer="Advice", experiment="", verification="", action=dict(name="none")))

    monkeypatch.setattr(agents, "_ask", answer)
    chat = dict(id=str(uuid4()), previous=None, workspace="training", agentLabel="Claude Code", project=None, sourceLabel=None)
    target = dict(agent="claude", account=lab, model="model-a", effort="high")
    packet = api.home_agent_preview("What next?")
    request = dict(question="What next?", preview=packet["message"], stamp=packet["stamp"], approved=True, **target)
    api.ask_home_agent(**request, chat=chat, request_id=str(uuid4()))
    copied = api.copy_home_chat(chat["id"])
    assert api.home_chat(chat["id"])["turns"][0]["target"] == copied["turns"][0]["target"] == target
    assert agent_accounts.current("claude").id == "default"
    agent_accounts.forget("claude", lab)
    with pytest.raises(Problem):
        api.ask_home_agent(**request)
    assert sent == [lab]


def test_explicit_profile_never_rotates_or_retries(lab, monkeypatch):
    sent = []

    def fail(*args, **kwargs):
        sent.append(agents.active_profile("claude").id)
        raise Problem("Limit", "agent_limit")

    monkeypatch.setattr(agents, "_ask", fail)
    monkeypatch.setattr(choices, "rotate", lambda *args, **kwargs: pytest.fail("Unexpected rotation"))
    with pytest.raises(Problem, match="Limit"):
        agents.ask("claude", "hello", {}, account=lab)
    assert sent == [lab]


@pytest.mark.parametrize("agent,account", [("claude", "../secret"), ("ollama", "default"), ("codex", [])])
def test_invalid_target_is_rejected(agent, account):
    with pytest.raises(Problem):
        agents.session_target(agent, account=account)


def test_server_catalog_is_discovered_once(place, monkeypatch):
    monkeypatch.setattr(platforms, "WINDOWS", False)
    calls = []

    def discover(provider, *args):
        calls.append(provider["name"])
        return ["tiny", "small"]

    monkeypatch.setattr(agents, "served", discover)
    session = api.agent_session("ollama")
    assert session["agent"]["models"] == ["tiny", "small"]
    assert [m["id"] for m in session["choices"]["models"]] == ["tiny", "small"]
    assert len(calls) == 1
