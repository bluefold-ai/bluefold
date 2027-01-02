"""Incremental agent replies from loopback model servers. No models or real accounts."""

import json
import threading
from concurrent.futures import ThreadPoolExecutor
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from uuid import uuid4

import pytest

from bluefold import agents, api, home_stream, model_stream, platforms
from bluefold.engine import Problem

SECRET = "test-token-secret"
FIRST = '{"answer":"Please ✓'
LAST = ' retest."}'
DONE = b"data: [DONE]\n\n"
SCHEMA = dict(type="object", properties=dict(answer=dict(type="string")), required=["answer"], additionalProperties=False)


def sse(content=None, finish=None, **metadata):
    choice = dict(index=0, delta=dict(content=content, **metadata), finish_reason=finish)
    return ("data: " + json.dumps(dict(choices=[choice]), ensure_ascii=False) + "\n\n").encode()


def ndjson(content, done=False, **extra):
    message = dict(role="assistant", content=content, thinking="private chain")
    return (json.dumps(dict(message=message, done=done, **extra), ensure_ascii=False) + "\n").encode()


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def do_POST(self):
        s = self.server
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        s.calls.append((self.path, self.headers.get("Authorization"), self.headers.get("Accept"), body))
        self.send_response(s.status)
        self.send_header("Content-Type", s.mime)
        if s.status == 302:
            self.send_header("Location", "/other")
        self.end_headers()
        try:
            for part in s.parts:
                if part is None:
                    if not s.release.wait(5):
                        return
                else:
                    self.wfile.write(part)
        except OSError:
            pass


@pytest.fixture
def server(place, monkeypatch):
    monkeypatch.setenv("TEST_STREAM_KEY", SECRET)
    with ThreadingHTTPServer(("127.0.0.1", 0), Handler) as host:
        host.mime = "text/event-stream; charset=utf-8"
        host.status = 200
        host.calls = []
        host.release = threading.Event()
        for style in ("ollama", "openai"):
            agent = dict(name="Test model", model="test", style=style, address=f"http://127.0.0.1:{host.server_port}",
                         key="TEST_STREAM_KEY", managed=True)
            monkeypatch.setitem(agents.SERVERS, "test-" + style, agent)
        worker = threading.Thread(target=host.serve_forever, args=(.01,), daemon=True)
        worker.start()
        try:
            yield host
        finally:
            host.release.set()
            host.shutdown()
            worker.join(2)


@pytest.mark.parametrize("style", ["openai", "ollama"])
def test_incremental_text_before_final_response_and_usage(server, style):
    if style == "openai":
        intro = b": keepalive\n\n" + sse(reasoning_content="private chain")
        begin = sse(FIRST)
        end = sse(LAST, "stop") + b'data: {"choices":[], "usage":{"prompt_tokens":23,"completion_tokens":11}}\n\n' + DONE
    else:
        server.mime = "application/x-ndjson; charset=utf-8"
        intro, begin = ndjson(""), ndjson(FIRST)
        end = ndjson(LAST, True, done_reason="stop", prompt_eval_count=23, eval_count=11)
    split = begin.index("✓".encode()) + 1
    server.parts = [intro + begin[:split], begin[split:], None, end]
    received = []
    ready = threading.Event()

    def emit(chunk):
        received.append(chunk)
        ready.set()

    with ThreadPoolExecutor(1) as pool:
        request = pool.submit(agents.ask, "test-" + style, "private question", SCHEMA, stream=emit)
        try:
            assert ready.wait(3) and not request.done()
            assert "".join(received) == FIRST
        finally:
            server.release.set()
        result = request.result(3)
    assert "".join(received) == FIRST + LAST
    assert result["answer"] == {"answer": "Please ✓ retest."}
    assert (result["inputTokens"], result["outputTokens"], result["model"]) == (23, 11, "test")
    (path, auth, accept, body), = server.calls
    assert auth == "Bearer " + SECRET and body["stream"] is True
    if style == "openai":
        assert path == "/chat/completions" and accept == "text/event-stream"
        assert body["stream_options"] == {"include_usage": True}
        assert body["response_format"]["json_schema"]["schema"] == SCHEMA
    else:
        assert path == "/api/chat" and accept == "application/x-ndjson"
        assert body["format"] == SCHEMA and "stream_options" not in body


@pytest.mark.parametrize("style", ["openai", "ollama"])
def test_provider_ignores_stream_without_retry(server, style):
    server.mime = "application/json"
    message = dict(role="assistant", content=FIRST + LAST, reasoning_content="hidden")
    reply = dict(choices=[dict(message=message)]) if style == "openai" else dict(message=message)
    server.parts = [json.dumps(reply, indent=4).encode()]
    chunks = []
    said = agents.ask("test-" + style, "?", SCHEMA, stream=chunks.append)
    assert said["answer"] == {"answer": "Please ✓ retest."}
    assert chunks == [FIRST + LAST] and len(server.calls) == 1


@pytest.mark.parametrize("style", ["openai", "ollama"])
@pytest.mark.parametrize("streaming", [False, True])
def test_unfinished_single_reply_rejected_before_preview(server, style, streaming):
    server.mime = "application/json"
    message = dict(role="assistant", content=FIRST + LAST)
    reply = dict(choices=[dict(message=message, finish_reason="length")]) if style == "openai" else dict(message=message, done=False)
    server.parts = [json.dumps(reply).encode()]
    chunks = []
    with pytest.raises(Problem) as exc:
        agents.ask("test-" + style, "?", SCHEMA, stream=chunks.append if streaming else None)
    assert exc.value.code == "agent_reply" and not exc.value.detail
    assert not chunks and len(server.calls) == 1


@pytest.mark.parametrize("streaming", [False, True])
@pytest.mark.parametrize("invalid", ["index", "refusal", "tool_calls"])
def test_unexpected_single_choice_never_dispatched(server, streaming, invalid):
    server.mime = "application/json"
    message = dict(role="assistant", content=FIRST + LAST)
    choice = dict(message=message, finish_reason="stop")
    if invalid == "index":
        choice["index"] = 1
    elif invalid == "refusal":
        message["refusal"] = "private input"
    else:
        message["tool_calls"] = [dict(name="unexpected")]
    server.parts = [json.dumps(dict(choices=[choice])).encode()]
    chunks = []
    with pytest.raises(Problem) as exc:
        agents.ask("test-openai", "?", SCHEMA, stream=chunks.append if streaming else None)
    assert exc.value.code == "agent_reply" and not exc.value.detail
    assert not chunks and len(server.calls) == 1


def test_complete_fenced_answer_without_retry_or_markup_in_preview(server):
    server.parts = [sse("```json\n" + FIRST), sse(LAST + "\n```", "stop"), DONE]
    events = []
    with home_stream.window(events.append):
        response = agents.ask("test-openai", "?", SCHEMA, stream=home_stream.preview(lambda: None, 2400))
    assert response["answer"] == {"answer": "Please ✓ retest."}
    assert not events and len(server.calls) == 1


def test_home_previews_only_answer_before_local_tool(server, monkeypatch):
    monkeypatch.setattr(platforms, "WINDOWS", False)
    inputs = dict(question="Compare two training runs", source="training", run="example")
    preview = api.home_agent_preview(**inputs)
    last = ' retest.","experiment":"next","verification":"check","action":{"name":"compare_practice"}}'
    server.parts = [sse(reasoning_content="hidden"), sse(FIRST), None, sse(last, "stop"), DONE]
    events = []

    def emit(event):
        events.append(event)
        if event["type"] == "delta" and event["text"] == "Please ✓":
            server.release.set()

    with home_stream.window(emit):
        answer = api.ask_home_agent(**inputs, request_id=str(uuid4()), stamp=preview["stamp"], preview=preview["message"],
                                    approved=True, agent="test-openai")
    assert server.release.is_set() and len(server.calls) == 1
    assert "".join(e["text"] for e in events if e["type"] == "delta") == answer["answer"] == "Please ✓ retest."
    assert [e["state"] for e in events if e["type"] == "phase"] == ["agent", "tool"]
    assert answer["tool"] == "compare_practice" and "RF-030" in answer["result"]["summary"]


def test_stop_while_waiting_for_another_chunk(server):
    server.parts = [sse(FIRST), None, sse(LAST, "stop"), DONE]
    ready, stop = threading.Event(), threading.Event()
    chunks = []

    def check():
        if stop.is_set():
            raise Problem("Stopped", "cancelled")

    def emit(chunk):
        chunks.append(chunk)
        ready.set()

    with ThreadPoolExecutor(1) as pool:
        request = pool.submit(agents.ask, "test-openai", "?", SCHEMA, check=check, stream=emit)
        try:
            assert ready.wait(3)
            stop.set()
            with pytest.raises(Problem) as exc:
                request.result(2)
            assert exc.value.code == "cancelled"
        finally:
            server.release.set()
    assert chunks == [FIRST] and len(server.calls) == 1


@pytest.mark.parametrize("parts", [
    [sse(FIRST + LAST, "stop")],
    [sse(FIRST + LAST), DONE],
    [sse(FIRST + LAST, "length"), DONE],
    [sse(FIRST), b'data: {"error":"private input"}\n\n'],
    [sse(FIRST), sse("hidden", tool_calls=[{"name": "unsafe"}]), DONE],
    [sse(FIRST), sse("hidden", role="tool"), DONE],
    [sse(FIRST), sse("hidden", refusal="reason"), DONE],
    [sse(FIRST), sse("test-to"), sse('ken-secret"}', "stop"), DONE],
    [sse(FIRST), sse("test-to\\"), sse(r'u006ben-secret"}', "stop"), DONE],
    [sse(FIRST), sse("x" * (model_stream._MAX_TEXT + 1), "stop"), DONE],
    [sse(FIRST + LAST, "stop"), b"data: broken\n\n", DONE],
])
def test_reject_malformed_stream_without_repeating_or_exposing_metadata(server, parts):
    server.parts = parts
    chunks = []
    with pytest.raises(Problem) as exc:
        agents.ask("test-openai", "?", SCHEMA, stream=chunks.append)
    assert exc.value.code == "agent_reply" and not exc.value.detail
    assert len(server.calls) == 1
    assert not any(word in "".join(chunks) for word in ("hidden", "test-to", "private input"))


@pytest.mark.parametrize("last", [b"", b"truncated", b'{"error":"private input"}\n', ndjson("", True, done_reason="length")])
def test_incomplete_ollama_reply(server, last):
    server.mime = "application/x-ndjson"
    server.parts = [ndjson(FIRST + LAST), last]
    with pytest.raises(Problem) as exc:
        agents.ask("test-ollama", "?", SCHEMA, stream=lambda text: None)
    assert exc.value.code == "agent_reply" and not exc.value.detail
    assert len(server.calls) == 1


@pytest.mark.parametrize("code", [302, 401, 429, 500])
def test_stream_error_no_redirect_or_credential_echo(server, code):
    server.status = code
    server.parts = [SECRET.encode()]
    with pytest.raises(Problem) as exc:
        agents.ask("test-openai", "?", SCHEMA, stream=lambda text: None)
    assert SECRET not in json.dumps(exc.value.as_dict())
    assert len(server.calls) == 1


@pytest.mark.parametrize("style", ["openai", "ollama"])
def test_image_sent_to_selected_server_once(server, style):
    server.mime = "application/json"
    message = dict(role="assistant", content=FIRST + LAST)
    reply = dict(choices=[dict(message=message)]) if style == "openai" else dict(message=message)
    server.parts = [json.dumps(reply).encode()]
    image = dict(kind="image/png", name="chart.png", content="iVBORw0KGgo=")
    agents.ask("test-" + style, "Compare", SCHEMA, stream=lambda text: None, images=[image])
    (_, _, _, body), = server.calls
    user = body["messages"][-1]
    if style == "openai":
        assert user["content"][1] == dict(type="image_url", image_url=dict(url="data:image/png;base64," + image["content"]))
    else:
        assert user["images"] == [image["content"]]
