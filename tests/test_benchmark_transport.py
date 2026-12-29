"""Exercise benchmark requests with isolated loopback chat servers and a stand-in for OpenSSH."""

import json
import os
import stat
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlsplit

import pytest

from bluefold import benchmark_transport as transport
from bluefold import computers, model_servers, platforms
from bluefold.engine import Problem
from bluefold.engine.files import write_json

TOKEN = "never-display-this-token"
KEY_ENV = "YOOMI_GPU_BENCH"
PROMPT = "private prompt"
MESSAGES = [{"role": "user", "content": PROMPT}]


def completion(text="response", finish="stop"):
    return dict(choices=[dict(message=dict(content=text, role="assistant"), finish_reason=finish)])


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def do_POST(self):
        data = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        s = self.server
        s.calls.append((self.path, self.headers.get("Authorization"), data))
        self.send_response(s.code)
        if s.code == 307:
            self.send_header("Location", "/private")
        raw = json.dumps(s.reply).encode()
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        if s.trickle:
            for byte in raw:
                try:
                    self.wfile.write(bytes([byte]))
                except OSError:
                    break
                time.sleep(.02)
        else:
            self.wfile.write(raw)


@pytest.fixture
def server(place, monkeypatch):
    monkeypatch.setenv(KEY_ENV, TOKEN)
    with ThreadingHTTPServer(("127.0.0.1", 0), Handler) as s:
        s.calls, s.code, s.trickle = [], 200, False
        s.reply = {**completion(), "usage": {"prompt_tokens": 50, "completion_tokens": 4}}
        s.address = f"http://127.0.0.1:{s.server_port}/v1"
        s.key = model_servers.add("Lab", s.address, "lab/model", KEY_ENV, {})
        s.target = {"server": s.key}
        thread = threading.Thread(target=s.serve_forever, args=(.02,), daemon=True)
        thread.start()
        try:
            yield s
        finally:
            s.shutdown()
            thread.join(2)


def test_local_profiles_are_passive_and_concurrent(server, monkeypatch):
    monkeypatch.setenv("HTTP_PROXY", "http://127.0.0.1:1")
    monkeypatch.setenv("NO_PROXY", "")
    target = transport.describe(server.target)
    assert transport.options() == [dict(target, ready=True)]
    assert target["id"] == server.key and target["address"] == server.address and TOKEN not in str(target)
    with transport.open_target(target) as chat, ThreadPoolExecutor(max_workers=4) as pool:
        assert not server.calls
        results = list(pool.map(lambda _: chat(MESSAGES, 20, 0, 5), range(8)))
        assert results == [dict(response="response", inputTokens=50, outputTokens=4, capped=False)] * 8
        assert server.calls == [("/v1/chat/completions", f"Bearer {TOKEN}",
                                 dict(model="lab/model", messages=MESSAGES, stream=False, max_tokens=20, temperature=0))] * 8
        server.reply = completion("cut", "length")
        assert chat(MESSAGES, 8, 0.5, 5) == dict(response="cut", inputTokens=None, outputTokens=None, capped=True)
    with pytest.raises(Problem, match="closed"):
        chat(MESSAGES, 8, 0, 5)
    assert len(server.calls) == 9


def test_missing_key_and_changed_destination(server, monkeypatch):
    target = transport.describe(server.target)
    monkeypatch.delenv(KEY_ENV)
    assert not transport.options()[0]["ready"]
    with pytest.raises(Problem, match=KEY_ENV), transport.open_target(target):
        pass
    monkeypatch.setenv(KEY_ENV, TOKEN)
    with pytest.raises(Problem, match="changed"), transport.open_target(dict(target, address="http://127.0.0.1:1")):
        pass
    model_servers.forget(server.key)
    with pytest.raises(Problem, match="saved"), transport.open_target(target):
        pass
    assert not server.calls


@pytest.mark.parametrize("target", [None, {}, {"server": []}, {"server": "abc", "address": "http://example"},
                                    {"computer": "box", "model": "demo", "port": True},
                                    {"computer": "box", "model": "demo", "port": 65536},
                                    {"computer": "box", "model": "demo", "port": 8000, "keyEnv": "OTHER_ENV"},
                                    {"computer": "box", "model": "demo", "port": 8000, "host": "different"},
                                    {"computer": "box", "model": "demo", "port": 8000, "key": "literal"}])
def test_invalid_targets_stay_offline(place, target):
    write_json(computers.file(), dict(box=dict(host="user@lab")))
    with pytest.raises(Problem):
        transport.describe(target)


@pytest.mark.parametrize("previous", ["BLUEFOLD_GPU_BENCH", "POMI_GPU_BENCH", "LOOPOMI_GPU_BENCH"])
def test_previous_gpu_variable_keeps_saved_servers_usable(server, monkeypatch, previous):
    # One profile with an unrecognized variable would hide all the saved servers.
    key = model_servers.add("Previous", server.address, "lab/model", previous, {})
    monkeypatch.setenv(previous, TOKEN)
    assert {row["server"] for row in transport.options() if row["ready"]} == {key, server.key}
    assert transport.describe({"server": key})["keyEnv"] == previous
    assert not server.calls


def test_no_request_for_invalid_settings(server):
    with transport.open_target(transport.describe(server.target)) as chat:
        for values in (([], 32, 0, 5), ([{"role": "tool", "content": "unreviewed"}], 32, 0, 5),
                       (MESSAGES, False, 0, 5), (MESSAGES, 32, float("nan"), 5), (MESSAGES, 4097, 0, 5),
                       (MESSAGES, 32, 0, 4), (MESSAGES, 32, 0, 121)):
            with pytest.raises(Problem):
                chat(*values)
    assert not server.calls


@pytest.mark.parametrize("code", [307, 401, 429, 500])
def test_no_redirect_retry_or_leaked_error(server, code):
    server.code = code
    server.reply = {"error": PROMPT + TOKEN}
    with transport.open_target(transport.describe(server.target)) as chat, pytest.raises(Problem, match=str(code)) as caught:
        chat(MESSAGES, 40, 0, 5)
    assert PROMPT not in str(caught.value.as_dict()) and TOKEN not in str(caught.value.as_dict())
    assert len(server.calls) == 1


@pytest.mark.parametrize("reply", [None, {}, {"choices": []}, completion(TOKEN), completion("\ud800"), completion(None), completion("refusal", "content_filter"),
                                    {**completion(), "usage": {"completion_tokens": True}},
                                    {**completion(), "usage": {"prompt_tokens": -1}}])
def test_malformed_completion_fails_closed(server, reply):
    server.reply = reply
    with transport.open_target(transport.describe(server.target)) as chat, pytest.raises(Problem) as caught:
        chat(MESSAGES, 32, 0, 5)
    assert caught.value.code == "agent_reply"
    assert TOKEN not in str(caught.value.as_dict())
    assert len(server.calls) == 1


def test_response_limit_and_whole_request_deadline(server, monkeypatch):
    monkeypatch.setattr(transport, "_MAX_BODY", 1024)
    server.reply = completion("x" * 1024)
    with transport.open_target(transport.describe(server.target)) as chat:
        with pytest.raises(Problem, match="oversized"):
            chat(MESSAGES, 20, 0, 5)
        monkeypatch.setattr(transport, "_MAX_ANSWER", 32)
        server.reply = completion("x" * 33)
        with pytest.raises(Problem, match="invalid"):
            chat(MESSAGES, 20, 0, 5)
        server.trickle, server.reply = True, completion()
        begin = time.monotonic()
        with pytest.raises(Problem, match="timed out"):
            transport._post(urlsplit(server.address), None, b"{}", None, .15)
        assert time.monotonic() - begin < 1.5
    assert len(server.calls) == 3


@pytest.mark.skipif(platforms.WINDOWS, reason="OpenSSH forwarding uses a private Unix socket")
def test_private_ssh_forward_revalidated_and_closed_on_error(place, monkeypatch):
    write_json(computers.file(), dict(box=dict(host="user@lab")))
    keys = [KEY_ENV, "BLUEFOLD_GPU_BENCH", "POMI_GPU_BENCH", "LOOPOMI_GPU_BENCH"]
    for key in keys:
        monkeypatch.setenv(key, TOKEN)
    target = transport.describe(dict(computer="box", model="my-model", port=8123, keyEnv=KEY_ENV))
    assert target["host"] == "user@lab" and target["transport"] == "ssh"
    assert TOKEN not in json.dumps(target)
    monkeypatch.setenv("PATH", str(place))
    stub = place / "ssh"
    stub.write_text(f"""#!{sys.executable}
import http.client, json, os, sys, socket
from pathlib import Path
assert not set({keys!r}).intersection(os.environ)
path, destination, port = sys.argv[sys.argv.index('-L') + 1].split(':')
Path('forward.json').write_text(json.dumps(sys.argv[1:]))
listener = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
listener.bind(path)
listener.listen()
client, _ = listener.accept()
# The body may arrive in a separate write. Read it before closing the socket.
with client.makefile("rb") as request:
    assert request.readline().startswith(b'POST /v1/chat/completions ')
    headers = http.client.parse_headers(request)
    payload = json.loads(request.read(int(headers["Content-Length"])))
    assert payload["messages"] == {MESSAGES!r}
body = {json.dumps(completion("forwarded")).encode()!r}
client.sendall(b'HTTP/1.0 200 OK\\r\\nContent-Length: '+str(len(body)).encode()+b'\\r\\n\\r\\n'+body)
client.close()
listener.accept()
""")
    stub.chmod(0o700)
    with pytest.raises(RuntimeError, match="stop"), transport.open_target(target) as chat:
        assert chat(MESSAGES, 20, 0, 5)["response"] == "forwarded"
        argv = json.loads((place / "forward.json").read_text())
        assert argv[-2:] == ["--", "user@lab"]
        assert "-N" in argv and "StrictHostKeyChecking=yes" in argv and "ExitOnForwardFailure=yes" in argv
        assert TOKEN not in str(argv) and PROMPT not in str(argv)
        path, host, port = argv[argv.index("-L") + 1].split(":")
        assert (host, port) == ("127.0.0.1", "8123")
        folder = Path(path).parent
        assert stat.S_IMODE(folder.stat().st_mode) == 0o700
        raise RuntimeError("stop")
    assert not folder.exists()
    write_json(computers.file(), dict(box=dict(host="elsewhere")))
    with pytest.raises(Problem, match="changed"), transport.open_target(target):
        pass
    write_json(computers.file(), dict(box=dict(host="-oInjected")))
    with pytest.raises(Problem, match="host"), transport.open_target(target):
        pass
    assert not os.path.exists(path)
