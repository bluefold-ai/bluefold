"""Saved Home turns are private to the selected project and never authorize more work."""

import json
import os
import sqlite3
import uuid
from concurrent.futures import ThreadPoolExecutor

import pytest

from bluefold import agents, api, home_chats, platforms
from bluefold.engine import Problem
from bluefold.engine.files import home

SOURCE = dict(source="training", run="example", label="LoRA example")


def fresh():
    return str(uuid.uuid4())


def turn(question="Can this model run faster?"):
    return dict(id=fresh(), question=question, answer="Recheck the same requests.", agent="Local agent",
                workspace="training", experiment="Try 75 steps.", verification="Check accuracy.",
                stamp="snapshot", tool="compare_practice", result=dict(summary="Simulated comparison."),
                data=dict(simulated=True, metrics=[], signals=[], practice={}))


def test_private_history_is_separate_from_projects_and_unsent_requests(place):
    project = str(place / "private-project")
    other = str(place / "other")
    chat = fresh()
    home_chats.validate_target(project, chat, None, SOURCE)
    assert api.list_home_chats(project) == [] and not (home() / "home-chats").exists()
    item = turn("  Compare both versions  \n   Check latency")
    details = dict(approved=True, draft="private draft", preview="private preview", prompt="private prompt")
    summary = home_chats.append_turn(project, chat, SOURCE, dict(item, **details), previous=None)
    assert summary.keys() == {"id", "title", "updatedAt", "count"}
    assert summary["title"] == "Compare both versions Check latency" and summary["count"] == 1
    assert api.list_home_chats(project) == [summary]
    assert api.home_chat(chat.upper(), project) == dict(**summary, source=SOURCE, turns=[item])
    assert not (place / "private-project").exists()
    db, = (home() / "home-chats").glob("*.sqlite3")
    assert "private-project" not in db.name
    assert all(word not in db.read_bytes() for word in (b"private-project", b"private draft", b"private preview", b"private prompt"))
    if os.name == "posix":
        assert db.stat().st_mode & 0o077 == 0 and db.parent.stat().st_mode & 0o077 == 0
    for scope in (None, other):
        assert not api.list_home_chats(scope)
        for read in (api.home_chat, api.delete_home_chat, lambda c, p: api.rename_home_chat(c, "wrong", p)):
            with pytest.raises(Problem) as problem:
                read(chat, scope)
            assert problem.value.code == "not_found"
    assert api.home_chat(chat, project)["title"] == summary["title"]


def test_rename_delete_and_concurrent_continuation_do_not_overwrite_history(place):
    chat, another = fresh(), fresh()
    first = turn("A" * 1200)
    summary = home_chats.append_turn(None, chat, SOURCE, first, previous=None)
    assert len(summary["title"]) == 100
    separate = home_chats.append_turn(None, another, None, turn(), previous=None)
    assert api.list_home_chats() == [separate, summary]
    home_chats.validate_target(None, chat, first["id"], SOURCE)
    renamed = api.rename_home_chat(chat, "  Keep the original answer  ")
    assert renamed["title"] == "Keep the original answer"
    assert api.list_home_chats() == [renamed, separate]
    second = turn()
    latest = home_chats.append_turn(None, chat, dict(SOURCE, label="Renamed source"), second, previous=first["id"])
    assert latest["title"] == renamed["title"]
    assert api.home_chat(chat)["turns"] == [first, second]
    assert api.home_chat(chat)["source"]["label"] == "Renamed source"
    assert api.delete_home_chat(chat) == {"removed": True}
    assert api.list_home_chats() == [separate]
    assert api.home_chat(another)["source"] is None
    with pytest.raises(Problem) as problem:
        home_chats.append_turn(None, chat, SOURCE, turn(), previous=second["id"])
    assert problem.value.code == "not_found"
    assert api.list_home_chats() == [separate]
    db, = (home() / "home-chats").glob("*.sqlite3")
    assert first["id"].encode() not in db.read_bytes()


def test_same_head_allows_only_one_writer(place):
    chat = fresh()
    first = turn()
    home_chats.append_turn(None, chat, SOURCE, first, previous=None)

    def continue_chat(item):
        try:
            home_chats.append_turn(None, chat, SOURCE, item, previous=first["id"])
        except Problem as error:
            assert error.code == "changed"
            return None
        return item

    with ThreadPoolExecutor(max_workers=4) as pool:
        winner, = filter(None, pool.map(continue_chat, [turn(str(i)) for i in range(4)]))
    assert api.home_chat(chat)["turns"] == [first, winner]
    for previous, context in [(None, SOURCE), (first["id"], SOURCE), (winner["id"], None),
                              (winner["id"], dict(SOURCE, run="run-0001")),
                              (winner["id"], dict(SOURCE, source="inference"))]:
        with pytest.raises(Problem) as problem:
            home_chats.validate_target(None, chat, previous, context)
        assert problem.value.code == "changed"
    with pytest.raises(Problem):
        home_chats.append_turn(None, chat, SOURCE, first, previous=winner["id"])
    assert api.home_chat(chat)["turns"] == [first, winner]


def test_retention_is_per_conversation(place):
    chat, other = fresh(), fresh()
    previous = None
    separate = home_chats.append_turn(None, other, None, turn(), previous=None)
    items = [turn(str(i)) for i in range(102)]
    for item in items:
        latest = home_chats.append_turn(None, chat, None, item, previous=previous)
        previous = item["id"]
    assert api.list_home_chats() == [latest, separate]
    assert latest["count"] == 100
    assert api.home_chat(chat)["turns"] == items[-100:]


def test_reject_malformed_inputs_and_oversized_records(place):
    chat = fresh()
    for bad in ("../bad", None, [], "a" * 36):
        with pytest.raises(Problem):
            api.home_chat(bad)
    for bad in ("", "\x00", [], 1):
        with pytest.raises(Problem):
            api.list_home_chats(bad)
    for bad in ("", "x" * 101, "a\nb", None):
        with pytest.raises(Problem):
            api.rename_home_chat(chat, bad)
    for bad in ([], dict(SOURCE, run=""), dict(SOURCE, label="x" * 513), dict(SOURCE, preview="test")):
        with pytest.raises(Problem):
            home_chats.validate_target(None, chat, None, bad)
    with pytest.raises(Problem):
        home_chats.append_turn(None, chat, SOURCE, dict(turn(), data={"large": "✓" * 23000}), previous=None)
    assert api.list_home_chats() == []


@pytest.mark.skipif(os.name != "posix", reason="symbolic links require privileges on Windows")
def test_chat_location_rejects_links(place):
    folder = home() / "home-chats"
    target = place / "other"
    target.mkdir()
    folder.symlink_to(target)
    with pytest.raises(Problem):
        home_chats.append_turn(None, fresh(), None, turn(), previous=None)
    assert not list(target.iterdir())
    folder.unlink()
    folder.mkdir()
    home_chats._path(None).symlink_to(target / "history")
    with pytest.raises(Problem):
        api.list_home_chats()


def test_only_successful_approved_turns_are_saved_and_stale_continuations_never_send(place, monkeypatch):
    monkeypatch.setattr(platforms, "WINDOWS", False)
    scope = str(place)
    chat = dict(id=fresh(), project=scope, previous=None, sourceLabel=SOURCE["label"],
                workspace="training", agentLabel="Local agent")
    args = dict(question="Compare these runs.", source="training", run="example")
    packet = api.home_agent_preview(**args)
    request = dict(**args, chat=chat, agent="local", stamp=packet["stamp"], preview=packet["message"])
    calls = []

    def ask(*args, **kwargs):
        calls.append(args[1])
        return dict(answer=dict(answer="Compare the example.", experiment="", verification="",
                                action=dict(name="compare_practice")))

    monkeypatch.setattr(agents, "ask", ask)
    request_id = fresh()
    with pytest.raises(Problem):
        api.ask_home_agent(**request, request_id=request_id)
    assert not calls and not api.list_home_chats(scope)
    reply = api.ask_home_agent(**request, approved=True, request_id=request_id)
    assert api.list_home_chats(scope) == [reply["chat"]]
    saved = api.home_chat(chat["id"], scope)
    assert saved["source"] == SOURCE
    item, = saved["turns"]
    assert item["id"] == request_id and item["stamp"] == packet["stamp"]
    assert item["result"] == reply["result"] and item["data"] == packet["data"]
    assert item["agent"] == chat["agentLabel"] and item["question"] == args["question"]
    assert not ({"approved", "preview", "history", "project"} & item.keys())
    with pytest.raises(Problem) as stale:
        api.ask_home_agent(**request, approved=True, request_id=fresh())
    assert stale.value.code == "changed" and calls == [packet["message"]]

    def deleted_while_waiting(*args, **kwargs):
        api.delete_home_chat(chat["id"], scope)
        return ask(*args, **kwargs)

    monkeypatch.setattr(agents, "ask", deleted_while_waiting)
    chat["previous"] = request_id
    reply = api.ask_home_agent(**request, approved=True, request_id=fresh())
    assert reply["saveError"] and reply["answer"] == item["answer"]
    assert len(calls) == 2 and not api.list_home_chats(scope)


def test_failed_stopped_and_temporary_questions_stay_off_disk(place, monkeypatch):
    monkeypatch.setattr(platforms, "WINDOWS", False)
    target = dict(id=fresh(), project=None, previous=None, sourceLabel=None, workspace="agent", agentLabel="Local agent")
    packet = api.home_agent_preview("Question")
    request = dict(question="Question", stamp=packet["stamp"], preview=packet["message"], agent="local", approved=True)
    good = dict(answer=dict(answer="Advice", experiment="", verification="", action=dict(name="none")))
    monkeypatch.setattr(agents, "ask", lambda *a, **k: good)
    assert api.ask_home_agent(**request, request_id=fresh())["answer"] == "Advice"
    monkeypatch.setattr(agents, "ask", lambda *a, **k: {"answer": {}})
    with pytest.raises(Problem) as failed:
        api.ask_home_agent(**request, chat=target, request_id=fresh())
    assert failed.value.code == "agent_reply"
    request_id = fresh()

    def cancel(*a, **k):
        assert api.stop_home_agent(request_id)["cancelled"]
        return good

    monkeypatch.setattr(agents, "ask", cancel)
    with pytest.raises(Problem) as stopped:
        api.ask_home_agent(**request, chat=target, request_id=request_id)
    assert stopped.value.code == "cancelled"
    assert not api.list_home_chats() and not (home() / "home-chats").exists()


@pytest.mark.parametrize("change", [
    {"source": dict(SOURCE, run="../outside")},
    {"tool": "start"},
    {"result": dict(summary="Fake", recipe={"model": "../outside"})},
    {"tool": "plan_benchmark", "result": dict(summary="Fake", sweep={"levels": [1, 300], "goal": "latency"})},
    {"tool": "training_recipe", "result": dict(summary="Fake", recipe=dict(model="/path", method="sft", tuning="lora", template="qwen"))},
    {"data": {"metrics": None}},
])
def test_restore_rejects_changed_context_and_invalid_tool_payloads(place, change):
    chat = fresh()
    item = turn()
    home_chats.append_turn(None, chat, SOURCE, item, previous=None)
    db = sqlite3.connect(home_chats._path(None))
    try:
        with db:
            if "source" in change:
                db.execute("UPDATE chats SET source=?", (json.dumps(change["source"]),))
            else:
                db.execute("UPDATE turns SET body=?", (json.dumps(dict(item, **change)),))
    finally:
        db.close()
    with pytest.raises(Problem) as damaged:
        api.home_chat(chat)
    assert damaged.value.code == "not_ready"
    assert api.delete_home_chat(chat) == {"removed": True}


def test_chat_copies_favorites_and_draft_snapshots(place):
    chat = fresh()
    first, second = turn("First"), turn("Second")
    first["execution"] = dict(agentMs=20, toolMs=1, arguments={}, files=["loss.csv"])
    home_chats.append_turn(None, chat, SOURCE, first, previous=None)
    home_chats.append_turn(None, chat, SOURCE, second, previous=first["id"])
    draft = dict(question=" private draft ", queue=["One", "Two"], source=SOURCE)
    key = api.save_home_draft(draft, chat_id=chat)["id"]
    other = str(place)
    assert not api.list_home_drafts(other)
    with pytest.raises(Problem):
        api.delete_home_draft(key, other)
    with pytest.raises(Problem):
        api.copy_home_chat(chat, through=fresh())
    with pytest.raises(Problem):
        api.save_home_draft(dict(draft, attachments=[]))
    copy = api.copy_home_chat(chat)
    branch = api.copy_home_chat(chat, through=first["id"])
    assert branch["turns"] == [first] and copy["turns"] == [first, second]
    assert len({chat, branch["id"], copy["id"]}) == 3
    api.favorite_home_chat(chat, True)
    assert api.list_home_chats()[0]["favorite"]
    api.favorite_home_chat(chat, False)
    assert not any(item.get("favorite") for item in api.list_home_chats())
    saved, = api.list_home_drafts()
    assert saved["question"] == draft["question"] and saved["queue"] == draft["queue"]
    assert "private draft" not in json.dumps(copy)
    api.delete_home_chat(chat)
    assert not api.list_home_drafts()
    assert api.home_chat(branch["id"]) == branch
    standalone = api.save_home_draft(dict(draft, source=None))
    api.delete_home_draft(standalone["id"])
    assert not api.list_home_drafts()


def test_attachment_digest_blocks_replacement_and_raw_contents_are_not_saved(place, monkeypatch):
    monkeypatch.setattr(platforms, "WINDOWS", False)
    text = dict(name="loss.csv", kind="text", content="private-data Qwen/Qwen3-4B")
    image = dict(name="a.png", kind="image/png", content="iVBORw0KGgo=")
    files = [text, image]
    preview = api.home_agent_preview("Compare", attachments=files)
    assert "training_recipe" not in preview["tools"]
    assert text["content"] in preview["message"] and image["content"] not in preview["message"]
    with pytest.raises(Problem):
        api.home_agent_preview("Compare", attachments=[dict(text, name="../loss")])
    with pytest.raises(Problem):
        api.home_agent_preview("Compare", attachments=[text] * 5)
    chat = dict(id=fresh(), project=None, previous=None, sourceLabel=None, workspace="training", agentLabel="Server")
    args = dict(question="Compare", stamp=preview["stamp"], preview=preview["message"], chat=chat, approved=True,
                request_id=fresh(), agent="local")
    calls = []

    def ask(*_, **kwargs):
        calls.append(kwargs["images"])
        return dict(answer=dict(answer="Compare.", experiment="", verification="", action=dict(name="none")))

    monkeypatch.setattr(agents, "ask", ask)
    with pytest.raises(Problem):
        api.ask_home_agent(**args, attachments=[text, dict(image, content="iVBORw0KGgoA")])
    assert not calls
    api.ask_home_agent(**args, attachments=files)
    assert calls == [[image]]
    saved = api.home_chat(chat["id"])
    assert saved["turns"][0]["execution"]["files"] == ["loss.csv", "a.png"]
    assert all(item["content"] not in json.dumps(saved) for item in files)
