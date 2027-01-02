"""Notification state is shared only within a Yoomi home."""

import json
import os
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime, timedelta

import pytest

from bluefold import notifications as notices
from bluefold.engine import Problem, files


@pytest.fixture
def store(tmp_path, monkeypatch):
    monkeypatch.setenv("BLUEFOLD_HOME", str(tmp_path))
    return tmp_path / "notifications.json"


def announcement(key="maintenance", **changes):
    return dict(id=key, title="Maintenance", body="Back online.", level="info",
                createdAt="2024-01-01T10:00:00Z", expiresAt="2099-01-01T11:00:00Z") | changes


def test_shared_inbox_keeps_arrivals_unread_and_isolates_homes(store, monkeypatch):
    assert notices.inbox() == [] and not store.exists()
    item = notices.send(" Example ", "First paragraph\nSecond paragraph")
    assert item["title"] == "Example" and item["body"] == "First paragraph\nSecond paragraph"
    assert (item["source"], item["level"], item["read"]) == ("local", "info", False)
    task = notices.task_notice("Finished", "Open results.", "success")
    assert task["source"] == "task" and notices.inbox() == [task, item]
    for _ in range(2):
        assert notices.mark_read([item["id"]]) == [task, dict(item, read=True)]
    assert notices.dismiss(item["id"]) == notices.dismiss(item["id"]) == [task]
    if os.name != "nt":
        assert store.stat().st_mode & 0o077 == 0
    monkeypatch.setenv("BLUEFOLD_HOME", str(store.parent / "other"))
    assert notices.inbox() == []


def test_feed_changes_preserve_read_dismissal_and_local_messages(store):
    local = notices.send("Project", "Complete.")
    first, second = announcement(), announcement("fix")
    a, b = notices.accept_announcements([first, second])[1:]
    assert a["id"] == "announcement:maintenance" and a["source"] == "announcement"
    notices.mark_read([a["id"]])
    notices.dismiss(b["id"])
    update = dict(first, title="Updated")
    assert notices.accept_announcements([second, update]) == [local, dict(a, read=True, title="Updated")]
    assert notices.accept_announcements([]) == [local]
    assert notices.accept_announcements([second]) == [local]


def test_scheduled_and_expired_offline_and_cheap_polling(store, monkeypatch):
    class Clock(datetime):
        @classmethod
        def now(cls, tz):
            return now

    monkeypatch.setattr(notices, "datetime", Clock)
    now = datetime(2026, 1, 1, 12, 0, tzinfo=UTC)
    item = announcement(createdAt="2026-01-01T12:01:00Z", expiresAt="2026-01-01T12:02:00Z")
    assert notices.accept_announcements([item]) == []
    before = notices.inbox_if_changed()
    with monkeypatch.context() as patch:
        patch.setattr(notices, "read_json", lambda path: pytest.fail("Unchanged poll read the entire inbox."))
        assert notices.inbox_if_changed(before["revision"])["items"] is None
    now += timedelta(minutes=1)
    active = notices.inbox_if_changed(before["revision"])
    assert active["items"][0]["title"] == item["title"]
    now += timedelta(minutes=1)
    expired = notices.inbox_if_changed(active["revision"])
    assert expired["items"] == []
    first = notices.send("Local", "Update")
    second = notices.send("Local", "Update")
    assert notices.inbox_if_changed(expired["revision"])["items"] == [second, first]


def test_bounded_cross_window_updates_and_tombstones(store, monkeypatch):
    monkeypatch.setattr(notices, "_LOCAL_LIMIT", 8)
    monkeypatch.setattr(notices, "_DISMISSED_LIMIT", 2)
    feed = notices.accept_announcements([announcement(str(i)) for i in range(3)])
    with ThreadPoolExecutor(max_workers=4) as pool:
        added = list(pool.map(lambda i: notices.send(str(i), "Ready"), range(8)))
    assert {n["id"] for n in notices.inbox()} == {n["id"] for n in feed + added}
    oldest = notices.inbox()[7]
    notices.task_notice("Another", "Done", "info")
    assert oldest not in notices.inbox() and len(notices.inbox()) == 11
    for row in feed:
        notices.dismiss(row["id"])
    assert json.loads(store.read_text())["dismissed"] == [row["id"] for row in feed[1:]]


def test_invalid_input_is_not_echoed_or_saved(store):
    for title, body, level in [("x" * 101, "ok", "info"), ("x", "x" * 1001, "info"), ("x", "ok", []),
                               ("\nprivate", "ok", "info"), ("x", "private\x00", "info"), ("x", None, "info")]:
        with pytest.raises(Problem) as error:
            notices.send(title, body, level)
        assert "private" not in str(error.value)
    with pytest.raises(Problem):
        notices.mark_read("all")
    with pytest.raises(Problem):
        notices.dismiss([])
    assert not store.exists()


def test_malformed_cache_is_never_sent_to_the_window(store):
    for value in [b"{", b"\xff", b"[]", b'{"items":{},"dismissed":1}']:
        store.write_bytes(value)
        assert notices.inbox() == []
    local = notices.send("Ready", "Saved")
    official = notices.accept_announcements([announcement()])[-1]
    invalid = [None, 0, [], {}, dict(local, id=[]), dict(local, title=True), dict(local, secret="private"),
               dict(local, read=1), dict(local, createdAt="2026-10-02\ud80011:12:13Z"),
               dict(local, createdAt="2026-10-02"), dict(official, expiresAt="2026-10-02T11:12:13")]
    store.write_text(json.dumps({"items": [local, *invalid], "dismissed": [[], None]}))
    assert notices.inbox() == [local]


def test_failed_replace_does_not_leak_details_or_overwrite_inbox(store, monkeypatch):
    first = notices.send("First", "Saved")

    def fail(*args):
        raise OSError(13, "private", "/private")

    monkeypatch.setattr(files.os, "replace", fail)
    with pytest.raises(Problem) as error:
        notices.send("Second", "Failed")
    assert error.value.code == "file_error" and "private" not in str(error.value)
    assert notices.inbox() == [first]
    assert not list(store.parent.glob(".notifications.json.*"))


@pytest.mark.skipif(os.name == "nt", reason="Creating symlinks can require elevated privileges on Windows")
def test_does_not_follow_symlinks(store):
    target = store.parent / "other"
    target.write_text("private")
    store.symlink_to(target)
    with pytest.raises(Problem):
        notices.send("Test", "Body")
    assert store.is_symlink() and target.read_text() == "private"


def test_task_worker_does_not_block_on_inbox(store):
    with files.locked(store.with_name(".notifications.lock")):
        assert notices.task_notice("Done", "Test.", "info") is None
    assert not store.exists()
