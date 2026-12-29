"""Real home and API, with a private bundle and no network access."""

import json
from concurrent.futures import ThreadPoolExecutor
from io import BytesIO
from threading import Event
from unittest.mock import Mock

import pytest

from bluefold import api, cli
from bluefold import notification_center as center
from bluefold.engine.files import home


def feed(*ids):
    return json.dumps({"schema": 1, "announcements": [
        dict(id=key, title=key, body="News", level="info", createdAt="2024-01-01T00:00:00Z", expiresAt="2099-01-01T00:00:00Z")
        for key in ids
    ]}).encode()


class Response(BytesIO):
    def __init__(self, data, status=200, length=None):
        super().__init__(data)
        self.status = status
        self.headers = {"Location": "https://example.invalid/private"}
        self.declared = length

    @property
    def length(self):
        return None if self.declared is None else self.declared - self.tell()


@pytest.fixture
def remote(tmp_path, monkeypatch):
    bundle = tmp_path / "bundle.json"
    bundle.write_bytes(feed("bundled"))
    monkeypatch.setattr(center, "_BUNDLE", bundle)
    factory = Mock()
    monkeypatch.setattr(center.http.client, "HTTPSConnection", factory)
    return factory


def test_offline_bundle_and_local_cli(remote, capsys):
    snapshot = api.notification_inbox()
    [notice] = snapshot["items"]
    assert notice["id"] == "announcement:bundled" and snapshot["checkedAt"] is None
    assert cli.main(["notify", "Done", "Review results", "--level", "success", "--json"]) == 0
    item = json.loads(capsys.readouterr().out)
    assert item["source"] == "local" and item["level"] == "success"
    assert api.notification_inbox(snapshot["revision"])["items"] == [item, notice]
    assert api.mark_notifications_read([item["id"]]) == [dict(item, read=True), notice]
    assert api.dismiss_notification(notice["id"]) == [dict(item, read=True)]
    assert cli.main(["notify", " ", "private", "--json"]) == 1
    assert "private" not in capsys.readouterr().out
    assert api.notification_inbox()["items"] == [dict(item, read=True)]
    remote.assert_not_called()


def test_offline_upgrade_includes_new_posts_without_replaying_withdrawals(remote, monkeypatch):
    remote.return_value.getresponse.return_value = Response(feed("live"))
    api.check_announcements()
    remote.reset_mock()
    path = home() / "announcement-check.json"
    path.write_text(json.dumps({"bundle": "older", "checkedAt": "2025-01-01T00:00:00+00:00"}))
    monkeypatch.setattr(center, "__version__", "newer")
    data = json.loads(feed("withdrawn", "new"))
    data["announcements"][1]["createdAt"] = "2025-02-01T00:00:00Z"
    center._BUNDLE.write_text(json.dumps(data))
    assert [row["title"] for row in api.notification_inbox()["items"]] == ["new", "live"]
    remote.assert_not_called()


def test_corrupt_bundle_cannot_block_local_messages(remote):
    center._BUNDLE.write_bytes(b"invalid")
    item = api.send_notification("Results", "Ready")
    assert api.notification_inbox()["items"] == [item]
    remote.assert_not_called()


@pytest.mark.parametrize("bad", ["redirect", "truncated", "invalid", "network"])
def test_manual_sync_preserves_cached_news_until_explicit_withdrawal(remote, bad):
    connection = remote.return_value
    withdrawn = feed()
    failure = {
        "redirect": Response(withdrawn, 302),
        "truncated": Response(withdrawn, length=len(withdrawn) + 1),
        "invalid": Response(b"not json"),
        "network": OSError("/private"),
    }[bad]
    connection.getresponse.side_effect = [Response(feed("online")), failure, Response(withdrawn, length=len(withdrawn))]
    assert api.check_announcements()
    remote.assert_called_once_with("raw.githubusercontent.com", timeout=8)
    connection.request.assert_called_once_with("GET", "/yoomi-labs/yoomi/main/bluefold/announcements.json")
    cached = api.notification_inbox()
    assert cached["checkedAt"] and [x["id"] for x in cached["items"]] == ["announcement:online"]
    with pytest.raises(api.Problem) as error:
        api.check_announcements()
    assert error.value.code == "unavailable" and "private" not in str(error.value)
    assert remote.call_count == connection.request.call_count == connection.close.call_count == 2
    failed = api.notification_inbox()
    assert failed["failed"] and failed["items"] == cached["items"] and failed["checkedAt"] == cached["checkedAt"]
    assert api.check_announcements()
    status = api.notification_inbox()
    assert not status["failed"] and status["items"] == []


def test_opt_in_and_backoff_for_both_success_and_failure(remote):
    assert api.check_announcements(automatic=True) is False
    remote.assert_not_called()
    api.set_client_preferences({"automaticAnnouncements": True})
    remote.return_value.getresponse.side_effect = [Response(feed()), TimeoutError()]
    assert api.check_announcements(automatic=True)
    assert not api.check_announcements(automatic=True)
    path = home() / "announcement-check.json"
    path.write_text(json.dumps(dict(json.loads(path.read_text()), attemptedAt="2020-01-01T00:00:00+00:00")))
    with pytest.raises(api.Problem):
        api.check_announcements(automatic=True)
    assert not api.check_announcements(automatic=True)
    assert remote.call_count == 2


def test_check_does_not_block_other_windows_or_duplicate_requests(remote):
    started, finish = Event(), Event()

    def slow_check():
        started.set()
        assert finish.wait(5)
        return Response(feed("online"))

    remote.return_value.getresponse.side_effect = slow_check
    api.set_client_preferences({"automaticAnnouncements": True})
    with ThreadPoolExecutor(max_workers=1) as pool:
        pending = pool.submit(api.check_announcements)
        try:
            assert started.wait(5)
            assert not api.check_announcements(automatic=True)
            with pytest.raises(api.Problem) as error:
                api.check_announcements()
            assert error.value.code == "busy"
            item = api.send_notification("Ready", "Done")
            assert api.notification_inbox()["items"] == [item]
        finally:
            finish.set()
        assert pending.result()
    assert [x["id"] for x in api.notification_inbox()["items"]] == [item["id"], "announcement:online"]
    assert remote.call_count == 1


@pytest.mark.parametrize("bad", ["2026-01-01", "2026-01-01\ud80012:30:00+00:00", [], False])
def test_malformed_check_time_cannot_suppress_offline_bundle(remote, bad):
    (home() / "announcement-check.json").write_text(json.dumps(dict(checkedAt=bad)))
    result = api.notification_inbox()
    assert result["checkedAt"] is None and result["items"][0]["title"] == "bundled"
    remote.assert_not_called()
