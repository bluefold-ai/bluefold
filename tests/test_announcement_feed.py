"""Exercise public announcements without contacting a service or changing the live feed."""

import json
from datetime import datetime, timedelta

import pytest

from bluefold.announcement_feed import MAX_BYTES, parse_feed
from checks import announce

ITEM = dict(id="notice-1", title="Yoomi notice", body="Line one\nLine two", level="info",
            createdAt="2000-02-29T12:00:00Z", expiresAt="2000-03-01T12:00:00Z")


def feed(*items):
    return json.dumps({"schema": 1, "announcements": items}, ensure_ascii=False).encode()


def test_checked_in_feed():
    announce.main(["check"])


def test_validates_dates_without_expiring_messages():
    item = dict(ITEM, id="a" * 64, title="a" * 100, body="✓" * 1000)
    assert parse_feed(feed(item).ljust(MAX_BYTES)) == [item]
    rows = [dict(ITEM, id=str(i)) for i in range(50)]
    assert parse_feed(feed(*rows)) == rows
    with pytest.raises(ValueError):
        parse_feed(feed(*rows, ITEM))


@pytest.mark.parametrize("data", [
    b"[]", b"{", b"\xff", b"[" * 3000 + b"]" * 3000,
    b'{"schema":1,"schema":1,"announcements":[]}', b'{"schema":true,"announcements":[]}',
    b'{"schema":1.0,"announcements":[]}', b'{"schema":1,"announcements":{}}',
    b'{"schema":1,"announcements":[],"extra":0}', feed().ljust(MAX_BYTES + 1),
    feed(None), feed({}), feed(ITEM, ITEM), feed(ITEM).replace(b'"id":', b'"id":"other","id":'),
    feed(ITEM).replace(b"Line one", b"\\ud800"),
])
def test_invalid_feed(data):
    with pytest.raises(ValueError):
        parse_feed(data)


@pytest.mark.parametrize("bad", [
    {"id": ""}, {"id": "-x"}, {"id": "Upper"}, {"id": "a" * 65}, {"id": "x\n"}, {"id": []},
    {"title": "\n"}, {"title": "line\nbreak"}, {"title": "a" * 101}, {"title": "Hi\u202e"},
    {"body": "\n "}, {"body": "\u200d"}, {"body": "b" * 1001}, {"body": "a\x00"}, {"body": "a\tb"}, {"body": "\u2067alert"},
    {"level": "demo"}, {"level": {}}, {"createdAt": "2001-02-29T12:00:00Z"},
    {"createdAt": "2000-02-29T12:00:00+00:00"}, {"expiresAt": "2000-04-01T00:00:00.1Z"},
    {"expiresAt": None}, {"expiresAt": ITEM["createdAt"]}, {"expiresAt": "1999-01-01T12:00:00Z"},
    {"url": "https://example.invalid/"},
])
def test_one_bad_record_rejects_whole_feed(bad):
    with pytest.raises(ValueError):
        parse_feed(feed(dict(ITEM, id="ok"), ITEM | bad))


def test_add_preview_prune_and_withdraw(tmp_path, capsys):
    path = tmp_path / "announcements.json"
    path.write_bytes(feed(ITEM))
    add = ["add", "new-id", "--title", "Maintenance notice", "--body", "Save your work", "--level", "warning", "--days", "2"]
    announce.main([*add, "--preview"], path=path)
    assert parse_feed(capsys.readouterr().out.encode())[0]["id"] == "new-id"
    assert path.read_bytes() == feed(ITEM)
    announce.main(add, path=path)
    saved = path.read_bytes()
    [item] = parse_feed(saved)
    assert (item["title"], item["body"], item["level"]) == ("Maintenance notice", "Save your work", "warning")
    assert datetime.fromisoformat(item["expiresAt"]) - datetime.fromisoformat(item["createdAt"]) == timedelta(days=2)
    for bad in (add, ["withdraw", "missing"], ["add", "new-id-2", "--title", "Title", "--body", "Text", "--days", "0"]):
        with pytest.raises(SystemExit, match="2"):
            announce.main(bad, path=path)
        assert path.read_bytes() == saved
    announce.main(["withdraw", "new-id", "--preview"], path=path)
    assert path.read_bytes() == saved
    announce.main(["withdraw", "new-id"], path=path)
    assert parse_feed(path.read_bytes()) == []


def test_size_limit_checked_before_writing(tmp_path):
    path = tmp_path / "announcements.json"
    data = feed(*(dict(ITEM, id=str(i), expiresAt="2099-01-01T00:00:00Z") for i in range(50)))
    path.write_bytes(data)
    with pytest.raises(SystemExit, match="2"):
        announce.main(["add", "overflow", "--title", "Title", "--body", "Text"], path=path)
    assert path.read_bytes() == data
