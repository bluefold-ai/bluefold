"""A project review arrives field by field, can be stopped, and never saves or repeats a request."""

import json
import sys
import threading
from uuid import uuid4

import pytest

from bluefold import platforms, projects, server
from bluefold import project_overview as api

from .test_home_stream import NDJSON
from .test_server import call

pytestmark = pytest.mark.skipif(platforms.WINDOWS, reason="Run the CLI inside WSL on Windows")
SCRIPT = r'''
import sys, time
from pathlib import Path

root = Path(__file__).parent
message = sys.stdin.read()
assert "file-" in message and "ledger" not in message
with (root / "sent").open("a") as log:
    print("once", file=log)
print('{"observation":"- file-2 is the hub. ", ', end="", flush=True)
until = time.monotonic() + 10
while not (root / "release").exists():
    if time.monotonic() >= until:
        sys.exit(1)
    time.sleep(0.02)
print('"experiment":"Change one thing.","verification":"One check fails."}')
'''


@pytest.fixture
def review(place, monkeypatch):
    monkeypatch.setenv("PATH", str(place))
    monkeypatch.setattr(projects, "place", lambda: place / "Yoomi")
    root = place / "Shop"
    root.mkdir()
    (root / "ledger.js").write_text("export const a = 1\n")
    (root / "app.js").write_text("import { a } from './ledger'\n")
    program = place / "responder.py"
    program.write_text(SCRIPT, encoding="utf-8")
    (place / "home/agents.json").write_text(json.dumps({"local-test": {"command": [sys.executable, "-I", str(program)]}}))
    project = api.import_project(dict(kind="local", path=str(root.resolve())))["project"]
    packet = api.project_review_preview(project)
    request = dict(project=project, stamp=packet["stamp"], preview=packet["message"], agent="local-test", approved=True, request_id=str(uuid4()))
    with server.Window(0) as window:
        worker = threading.Thread(target=window.serve_forever, args=(0.02,), daemon=True)
        worker.start()
        try:
            yield window, request
        finally:
            (place / "release").touch()
            window.shutdown()
            worker.join()


def stream(window, request, seen):
    from contextlib import closing
    from http.client import HTTPConnection

    with closing(HTTPConnection("127.0.0.1", window.server_port, timeout=6)) as client:
        client.request("POST", "/api/review_project", json.dumps(request), {
            "Content-Type": "application/json", "Accept": NDJSON, "Origin": window.address,
            "Cookie": f"bluefold_{window.server_port}={window.key}"})
        with client.getresponse() as response:
            assert response.status == 200 and response.headers["Content-Type"].split(";")[0] == NDJSON
            for line in response:
                seen(json.loads(line))


@pytest.mark.parametrize("ending", ["success", "stop"])
def test_first_section_arrives_before_the_agent_has_finished(review, place, ending):
    window, request = review
    key = json.dumps(dict(request_id=request["request_id"]))
    frames = []

    def seen(frame):
        frames.append(frame)
        if frame["type"] == "delta" and not (place / "release").exists():
            assert call(window, "home_agent_status", body=key) == (200, dict(state="agent"))
            if ending == "stop":
                assert call(window, "stop_home_agent", body=key) == (200, dict(cancelled=True))
            else:
                (place / "release").touch()

    stream(window, request, seen)
    assert frames[:2] == [dict(type="phase", state="agent"), dict(type="delta", field="observation", text="- file-2 is the hub. ")]
    if ending == "stop":
        assert frames[-1]["type"] == "error" and frames[-1]["value"]["code"] == "cancelled"
    else:
        assert frames[-1] == dict(type="result", value=dict(
            observation="- file-2 is the hub.", experiment="Change one thing.", verification="One check fails."))
        # The end of a short reply may come with the result alone.
        assert [f["field"] for f in frames[2:-1]] in ([], ["experiment"], ["experiment", "verification"])
    assert call(window, "home_agent_status", body=key) == (200, dict(state="closed"))
    assert (place / "sent").read_text().splitlines() == ["once"]


def test_plain_call_still_returns_one_answer_and_stale_text_is_never_sent(review, place):
    window, request = review
    (place / "release").touch()
    code, error = call(window, "review_project", body=json.dumps(dict(request, stamp="stale")))
    assert code == 400 and error["code"] == "not_ready" and not (place / "sent").exists()
    code, answer = call(window, "review_project", body=json.dumps(dict(request, request_id=None)))
    assert code == 200 and answer["experiment"] == "Change one thing."
