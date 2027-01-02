"""Home reply frames share a single authenticated POST with the final, validated result."""

import json
import sys
import threading
import time
from contextlib import closing, contextmanager
from http.client import HTTPConnection
from uuid import uuid4

import pytest

from bluefold import home_stream, platforms, server

from .test_server import call

NDJSON = "application/x-ndjson"
SCRIPT = r'''
import sys, time
from pathlib import Path

root = Path(__file__).parent
prompt = sys.stdin.read()
assert "PRIVATE question" in prompt and "RF-030" not in prompt
with (root / "sent").open("a") as log:
    print("once", file=log)
print("PRIVATE diagnostic", file=sys.stderr, flush=True)
print('{"answer":"Keep ', end="", flush=True)
# The browser must actually receive a delta before this stand-in can finish.
until = time.monotonic() + 10
while not (root / "release").exists():
    if time.monotonic() >= until:
        sys.exit(1)
    time.sleep(0.02)
if (root / "malformed").exists():
    print("PRIVATE unfinished output")
else:
    print('90 steps.","experiment":"Retest","verification":"Preserve passes","action":{"name":"compare_practice"}}')
'''


@pytest.fixture
def window(place, monkeypatch):
    # Neither a real provider nor an external network connection is needed.
    monkeypatch.setenv("PATH", str(place))
    program = place / "responder.py"
    program.write_text(SCRIPT, encoding="utf-8")
    (place / "home/agents.json").write_text(json.dumps({"local-test": {"command": [sys.executable, "-I", str(program)]}}))
    with server.Window(0) as window:
        worker = threading.Thread(target=window.serve_forever, args=(0.02,), daemon=True)
        worker.start()
        try:
            yield window
        finally:
            (place / "release").touch()
            window.shutdown()
            worker.join()


def reviewed(window):
    args = dict(question="PRIVATE question", source="training", run="example")
    code, packet = call(window, "home_agent_preview", body=json.dumps(args))
    assert code == 200
    chat = dict(id=str(uuid4()), previous=None, project=None, workspace="training",
                agentLabel="Stand-in", sourceLabel="LoRA example")
    return dict(**args, agent="local-test", request_id=str(uuid4()), approved=True,
                stamp=packet["stamp"], preview=packet["message"], chat=chat)


@contextmanager
def frames(window, request):
    with closing(HTTPConnection("127.0.0.1", window.server_port, timeout=6)) as client:
        client.request("POST", "/api/ask_home_agent", json.dumps(request), {
            "Content-Type": "application/json", "Accept": NDJSON, "Origin": window.address,
            "Cookie": f"bluefold_{window.server_port}={window.key}",
        })
        with client.getresponse() as response:
            assert response.status == 200 and response.chunked
            assert response.headers["Content-Type"].split(";")[0] == NDJSON
            assert response.headers["Cache-Control"] == "no-store"
            yield map(json.loads, response)


def test_stream_checks_cookie_origin_account_and_consent_before_sending(window, place):
    request = reviewed(window)
    for options in (dict(key=False), dict(Origin="https://example.com")):
        code, error = call(window, "ask_home_agent", body=json.dumps(request), Accept=NDJSON, **options)
        assert code == 403 and error["code"] == "refused"
    stale = dict(request, agent="codex", _account="no-longer-selected")
    code, error = call(window, "ask_home_agent", body=json.dumps(stale), Accept=NDJSON)
    assert code == 400 and error["code"] == "account_changed"
    with frames(window, dict(request, approved=False)) as events:
        error, = events
        assert error["type"] == "error" and "approve" in error["value"]["error"]
    assert not (place / "sent").exists()
    assert call(window, "list_home_chats") == (200, [])


@pytest.mark.skipif(platforms.WINDOWS, reason="Run the CLI inside WSL on Windows")
@pytest.mark.parametrize("ending", ["success", "cancel", "malformed", "disconnect"])
def test_partial_answer_precedes_completion_and_only_success_is_saved(window, place, ending):
    request = reviewed(window)
    key = json.dumps({"request_id": request["request_id"]})
    with frames(window, request) as events:
        assert next(events) == {"type": "phase", "state": "agent"}
        assert next(events) == {"type": "delta", "text": "Keep "}
        assert call(window, "home_agent_status", body=key) == (200, {"state": "agent"})
        assert call(window, "list_home_chats") == (200, [])
        if ending == "malformed":
            (place / "malformed").touch()
        if ending == "cancel":
            assert call(window, "stop_home_agent", body=key) == (200, {"cancelled": True})
        elif ending != "disconnect":
            (place / "release").touch()
        if ending != "disconnect":
            *more, final = events
            assert "PRIVATE" not in str(more)
            if ending == "success":
                assert more[-1] == {"type": "phase", "state": "tool"}
                assert all(e["type"] == "delta" for e in more[:-1])
                assert final["type"] == "result"
                assert final["value"]["chat"]["id"] == request["chat"]["id"]
                assert "RF-030" in final["value"]["result"]["summary"]
            else:
                assert final["type"] == "error" and "PRIVATE" not in str(final)
                assert final["value"]["code"] == ("cancelled" if ending == "cancel" else "agent_reply")
                assert call(window, "list_home_chats") == (200, [])
                return

    if ending == "disconnect":
        # Navigating away from the request must not replay it or lose a completed reply.
        (place / "release").touch()
        until = time.monotonic() + 5
        while time.monotonic() < until and not call(window, "list_home_chats")[1]:
            time.sleep(0.02)
    assert call(window, "home_agent_status", body=key) == (200, {"state": "closed"})
    code, chat = call(window, "home_chat", body=json.dumps({"chat_id": request["chat"]["id"]}))
    assert code == 200 and chat["count"] == 1
    turn, = chat["turns"]
    assert turn["answer"] == "Keep 90 steps." and turn["id"] == request["request_id"]
    assert turn["tool"] == "compare_practice" and "RF-030" in turn["result"]["summary"]
    assert "preview" not in turn and "PRIVATE diagnostic" not in str(turn)
    assert (place / "sent").read_text().splitlines() == ["once"]


def test_preview_only_decodes_first_answer_field_and_handles_split_escapes_and_resets():
    events = []
    with home_stream.window(events.append):
        stream = home_stream.preview(lambda: None, 2400)
        stream('{"answer":"First wor')
        stream(r'd \ud83d')
        stream(r'\ude80","action":{"name":"PRIVATE"}}')
        stream(None)
        stream('{"answer":"New ✓')
        stream(' reply","experiment":"PRIVATE"}')
    assert events == [
        {"type": "delta", "text": "First "}, {"type": "delta", "text": "word 🚀"},
        {"type": "reset"}, {"type": "delta", "text": "New ✓"}, {"type": "delta", "text": " reply"},
    ]
    assert home_stream.preview(lambda: None, 2400) is None


NAMES = ("observation", "experiment", "verification")


def test_sections_stream_known_fields_in_the_order_they_arrive():
    events = []
    with home_stream.window(events.append):
        stream = home_stream.sections(lambda: None, 400, NAMES)
        for part in ['{"observation":"Largest ser', r'vice. \ud83d', r'\ude80 done","exp', 'eriment"', ' : "Δ', 't ≤ 5 ms","verification":"No fail', 'ure"}']:
            stream(part)
        stream(None)
        stream('{"experiment":"Again"}')
    texts = {}
    for event in events[:-2]:
        assert event["type"] == "delta"
        texts[event["field"]] = texts.get(event["field"], "") + event["text"]
    assert texts == {"observation": "Largest service. 🚀 done", "experiment": "Δt ≤ 5 ms", "verification": "No failure"}
    assert events[0] == {"type": "delta", "field": "observation", "text": "Largest "}
    assert events[-2:] == [{"type": "reset"}, {"type": "delta", "field": "experiment", "text": "Again"}]
    assert home_stream.sections(lambda: None, 400, NAMES) is None


@pytest.mark.parametrize("parts", [
    ['{"note":"PRIVATE","observation":"Later"}'], ['{"observation":{"experiment":"PRIVATE"}}'], ['["observation","PRIVATE"]'],
    ['{"observation":"api_key=PRIVATE","experiment":"PRIVATE"}'], ['{"observation":"PRIVATE' + "a" * 400 + '"}'],
    ['{"observation":"sk', '-PRIVATE token"}'], ['diagnostic {"observation":"PRIVATE"}'],
])
def test_sections_never_show_other_fields_or_credentials(parts):
    events = []
    with home_stream.window(events.append):
        stream = home_stream.sections(lambda: None, 400, NAMES)
        for part in parts:
            stream(part)
        stream('","experiment":"PRIVATE"}')
    assert not events


def test_thinking_forwards_only_a_state_and_a_count():
    events = []
    with home_stream.window(events.append):
        activity = home_stream.thinking(lambda: None)
        activity("analyzing", usage=dict(thinkingTokens=50))
        activity("analyzing", usage=None)
        activity("retry", retry=dict(kind="PRIVATE"))
    assert events == [{"type": "phase", "state": "thinking", "tokens": 50}, {"type": "phase", "state": "thinking"}]
    assert home_stream.thinking(lambda: None) is None


@pytest.mark.parametrize("parts", [
    ['{"action":{"answer":"PRIVATE"}}'], ['{"experiment":"PRIVATE","answer":"Later"}'],
    ['{"answer":"sk', '-PRIVATE token"}'], ['{"answer":"api_key=PRIVATE"}'],
    ['{"answer":"PRIVATE' + "a" * 2400 + '"}'], [r'{"answer":"PRIVATE\u0000"}'],
    ['diagnostic: {"answer":"PRIVATE"}'],
])
def test_preview_never_falls_back_to_raw_provider_data(parts):
    events = []
    with home_stream.window(events.append):
        stream = home_stream.preview(lambda: None, 2400)
        for part in parts:
            stream(part)
    assert not events
