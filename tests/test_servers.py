"""Models on the user's own computer: stand-ins for Ollama and for a server that speaks OpenAI's chat completions."""

import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from bluefold import agents, api
from bluefold.engine import Problem

from .conftest import propose
from .test_improve import done


class Server(ThreadingHTTPServer):
    daemon_threads = True

    def __init__(self):
        super().__init__(("127.0.0.1", 0), Handler)
        self.asked, self.mood, self.answer = [], "", {"ready": True}
        self.tags = [dict(name="big:120b-cloud", remote_host="https://ollama.com:443", remote_model="big:120b"), dict(name="nomic-embed-text:latest"), dict(name="small:latest"), dict(name="other:4b")]
        threading.Thread(target=self.serve_forever, daemon=True).start()

    @property
    def url(self):
        return f"http://127.0.0.1:{self.server_port}"


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def say(self, value, code=200, **headers):
        body = json.dumps(value).encode()
        self.send_response(code)
        for k, v in {"Content-Length": len(body), **headers}.items():
            self.send_header(k, str(v))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        self.say(dict(models=self.server.tags) if self.path == "/api/tags" else dict(data=[dict(id="text-embedding-x"), dict(id="mine")]) if self.path == "/v1/models" else {}, 200)

    def do_POST(self):
        s = self.server
        s.asked.append(dict(path=self.path, key=self.headers.get("Authorization"), body=json.loads(self.rfile.read(int(self.headers["Content-Length"])))))
        if s.mood == "slow":
            time.sleep(30)
        if s.mood == "away":
            return self.say({}, 302, Location="http://127.0.0.1:1/")
        if s.mood == "refused":
            return self.say(dict(error="bad key"), 401)
        if s.mood == "full":
            return self.say(dict(error="model needs more memory"), 500)
        text = s.answer if isinstance(s.answer, str) else json.dumps(s.answer)
        if self.path == "/api/chat":
            return self.say(dict(message=dict(role="assistant", content=text), prompt_eval_count=11, eval_count=4))
        self.say(dict(choices=[dict(message=dict(content=text))], usage=dict(prompt_tokens=11, completion_tokens=4)))


@pytest.fixture
def server(monkeypatch):
    s = Server()
    monkeypatch.setitem(agents.SERVERS, "ollama", dict(agents.SERVERS["ollama"], address=s.url))
    monkeypatch.setitem(agents.SERVERS, "lmstudio", dict(agents.SERVERS["lmstudio"], address=s.url + "/v1"))
    monkeypatch.setitem(agents.SERVERS, "llamacpp", dict(agents.SERVERS["llamacpp"], address="http://127.0.0.1:1/v1"))
    yield s
    s.shutdown()


@pytest.mark.parametrize("given, address", [
    ("", "http://127.0.0.1:11434"), ("0.0.0.0", "http://127.0.0.1:11434"), (":8080", "http://127.0.0.1:8080"), ("127.0.0.1:11999", "http://127.0.0.1:11999"), ("box.lan", "http://box.lan:11434"),
    ("http://box.lan", "http://box.lan:80"), ("https://box.lan", "https://box.lan:443"), ("[::1]:9", "http://[::1]:9"), ("[::]:9", "http://127.0.0.1:9"), (" 127.0.0.1 ", "http://127.0.0.1:11434"), ("a:b:c", "http://127.0.0.1:11434"),
])  # fmt: skip
def test_where_ollama_listens(given, address):
    assert agents.ollama_address(given) == address


def test_ollama(server):
    found = next(a for a in api.agents() if a["id"] == "ollama")
    # Models that Ollama only passes on to its cloud are not on this computer, so they are not offered.
    assert found["installed"] and found["offline"] and found["kind"] == "server" and found["models"] == ["small:latest", "other:4b"]
    said = agents.ask("ollama", "What next? " + "x" * 30_000, agents.HELLO)
    assert (said["answer"], said["inputTokens"], said["outputTokens"], said["fenced"]) == ({"ready": True}, 11, 4, None)
    body = server.asked[0]["body"]
    assert body["model"] == "small:latest" and body["format"] == agents.HELLO and body["stream"] is False and body["options"]["num_ctx"] >= 18_000 and body["options"]["num_ctx"] % 4096 == 0
    assert body["messages"][0]["role"] == "system" and "What next?" in body["messages"][1]["content"] and "JSON Schema" in body["messages"][1]["content"]
    assert agents.ask("ollama", "?", agents.HELLO, model="small")["answer"] and server.asked[1]["body"]["model"] == "small"
    with pytest.raises(Problem, match="no model big:120b-cloud on this computer"):
        agents.ask("ollama", "secret", agents.HELLO, model="big:120b-cloud")
    assert len(server.asked) == 2


def test_a_server_that_speaks_openai(server):
    assert next(a for a in api.agents() if a["id"] == "lmstudio")["models"] == ["mine"]
    server.answer = 'Sure:\n```json\n{"ready": true}\n```'
    assert agents.test("lmstudio")["answer"] == {"ready": True}
    body = server.asked[0]["body"]
    assert server.asked[0]["path"] == "/v1/chat/completions" and body["model"] == "mine" and body["max_tokens"] > 0
    assert body["response_format"] == dict(type="json_schema", json_schema=dict(name="answer", strict=True, schema=agents.HELLO))
    assert server.asked[0]["key"] is None


def test_nothing_is_running(server):
    found = next(a for a in api.agents() if a["id"] == "llamacpp")
    assert not found["installed"] and found["models"] is None and found["link"]
    with pytest.raises(Problem, match="llama.cpp is not running on this computer") as e:
        agents.ask("llamacpp", "?", agents.HELLO)
    assert e.value.code == "agent_missing"
    server.tags = []
    with pytest.raises(Problem, match="has no model yet"):
        agents.ask("ollama", "?", agents.HELLO)


@pytest.mark.parametrize("mood, code, text", [("full", "agent_failed", "error 500"), ("away", "agent_failed", "error 302"), ("refused", "agent_signed_out", "refused the key")])
def test_what_can_go_wrong(server, mood, code, text):
    server.mood = mood
    with pytest.raises(Problem, match=text) as e:
        agents.ask("ollama", "?", agents.HELLO)
    assert e.value.code == code


def test_waiting_can_be_ended(server):
    server.mood, began = "slow", time.monotonic()

    def check():
        if server.asked:
            raise KeyboardInterrupt

    with pytest.raises(KeyboardInterrupt):
        agents.ask("ollama", "?", agents.HELLO, check=check)
    assert time.monotonic() - began < 5


def test_one_of_your_own(server, place, monkeypatch):
    def own(**more):
        (place / "home").mkdir(exist_ok=True)
        (place / "home/agents.json").write_text(json.dumps({"box": dict(name="My box", address=server.url + "/v1/", model="mine", **more)}))

    own(key="MY_BOX_KEY")
    found = next(a for a in api.agents() if a["id"] == "box")
    assert found["signedIn"] is False and "Put it into MY_BOX_KEY" in found["note"]
    with pytest.raises(Problem, match="MY_BOX_KEY"):
        agents.ask("box", "?", agents.HELLO)
    monkeypatch.setenv("MY_BOX_KEY", "very-secret")
    assert agents.test("box")["answer"] == {"ready": True} and server.asked[-1]["key"] == "Bearer very-secret"
    assert "very-secret" not in json.dumps(api.agents())
    # A key never leaves this computer in plain text.
    (place / "home/agents.json").write_text(json.dumps({"box": dict(address="http://example.com/v1", model="x", key="MY_BOX_KEY")}))
    with pytest.raises(Problem, match="needs an https address"):
        agents.ask("box", "?", agents.HELLO)
    (place / "home/agents.json").write_text(json.dumps({"ollama": dict(address=server.url)}))
    with pytest.raises(Problem, match="a name of its own"):
        api.agents()


def test_it_plans_a_run(server, new, place, monkeypatch):
    new()
    (place / "home/agents.json").write_text(json.dumps({"box": dict(name="My box", address=server.url + "/v1", model="mine")}))
    server.answer = propose("Fewer steps.", maxSteps=4)
    task = done(api.improve(".", "run-0001", "box", runs=1))
    assert task["state"] == "done", task
    assert api.runs(".")[-1]["settings"]["maxSteps"] == 4 and "The numbers:" in server.asked[-1]["body"]["messages"][1]["content"]
    assert api.improvements(".")[0]["rounds"][0]["fenced"] is None


def test_managed_tunnel_uses_the_pinned_model(server, place, monkeypatch):
    home = place / "home"
    custom = home / "agents.json"
    custom.write_text('{"lab": {"name": "Old agent", "command": ["example"]}}')
    profile = api.add_model_server("Team GPU", server.url + "/v1/", "team/model", "BLUEFOLD_GPU_KEY")
    agent = profile["id"]
    assert profile["managed"] and not profile["offline"] and not profile["signedIn"]
    assert profile["address"] == server.url + "/v1"
    assert profile["models"] == ["team/model"]
    with pytest.raises(Problem, match="BLUEFOLD_GPU_KEY"):
        api.test_agent(agent)
    monkeypatch.setenv("BLUEFOLD_GPU_KEY", "very-secret")
    for key in ("YOOMI_GPU_KEY", "POMI_GPU_KEY", "LOOPOMI_GPU_KEY"):
        monkeypatch.setenv(key, "other-secret")
    assert not {"BLUEFOLD_GPU_KEY", "YOOMI_GPU_KEY", "POMI_GPU_KEY", "LOOPOMI_GPU_KEY"}.intersection(agents.environment())
    assert api.model_servers()[0]["signedIn"] is None
    assert "very-secret" not in json.dumps(api.model_servers()) + (home / "model-servers.json").read_text()
    assert api.set_agent_preference(agent)["model"] == "team/model"
    with pytest.raises(Problem, match="configured"):
        api.test_agent(agent, "a-different-model")
    with pytest.raises(Problem, match="Deselect"):
        api.forget_model_server(agent)
    assert not server.asked
    assert api.test_agent(agent)["answer"] == {"ready": True}
    request, = server.asked
    assert request["key"] == "Bearer very-secret"
    assert request["body"]["model"] == "team/model"
    assert request["body"]["max_tokens"] == 256
    assert request["path"] == "/v1/chat/completions"
    assert request["body"]["response_format"]["type"] == "json_schema"
    server.answer = {"ready": False}
    with pytest.raises(Problem, match="readiness"):
        api.test_agent(agent)
    server.answer = "very-secret"
    with pytest.raises(Problem) as exc:
        api.test_agent(agent)
    assert "very-secret" not in json.dumps(exc.value.as_dict())
    api.set_agent_preference(None)
    api.forget_model_server(agent)
    assert not api.model_servers()
    assert agents.known("lab")["name"] == "Old agent"
    assert api.add_model_server("Team GPU", "https://lab.example.org/v1", "other")["id"] != agent
    with pytest.raises(Problem, match="Unknown agent"):
        api.test_agent(agent)


def test_remote_profile_discovery_is_local(place, monkeypatch):
    monkeypatch.setattr(agents, "talk", lambda *a, **kw: pytest.fail("unexpected model request"))
    monkeypatch.setattr(agents, "builtins_and_custom", lambda: {})
    profile = api.add_model_server("Lab", "https://lab.example.org/openai/v1", "lab-model")
    assert api.agents() == [profile]
    assert api.agent_choices(profile["id"], "all")["usual"] == "lab-model"
    with pytest.raises(Problem, match="different server name"):
        api.add_model_server(" LAB ", "https://new.example.org/v1", "other")
    with pytest.raises(Problem, match="saved model server"):
        api.forget_model_server("codex")


@pytest.mark.parametrize("url", [
    "http://gpu.example.org/v1", "http://localhost.example.org/v1", "http://[::1]suffix/v1",
    "https://user:password@gpu.example.org/v1", "https://example.org?key=secret", "not a URL",
    "https://example.org/v1#secret", "https://example.org:65536/v1", "https://example.org/v1/chat/completions",
    "https://example.org/v1\n", "file:///v1", "http://127.0.0.1\\@gpu.example.org",
])
def test_reject_invalid_gpu_address(place, url):
    with pytest.raises(Problem):
        api.add_model_server("Server", url, "model")
    assert not api.model_servers()


@pytest.mark.parametrize("key", ["SECRET", "BLUEFOLD_GPU_", "bad-key", "BLUEFOLD_GPU_\n", "sk-not-a-variable"])
def test_reject_arbitrary_key_names(place, key):
    with pytest.raises(Problem):
        api.add_model_server("Server", "https://lab.example.org/v1", "model", key)
    assert not api.model_servers()


def test_model_server_cli(place, capsys):
    from bluefold.cli import main

    assert main(["servers", "add", "Lab", "--base-url", "http://[::1]:8000/v1", "--model", "lab/v1", "--json"]) == 0
    added = json.loads(capsys.readouterr().out)
    assert main(["servers", "--json"]) == 0
    assert json.loads(capsys.readouterr().out) == [added]
    assert main(["servers", "forget", added["id"]]) == 0
    assert api.model_servers() == []


@pytest.mark.parametrize(("style", "metadata"), [
    ("openai", {"finish_reason": "length"}),
    ("openai", {"finish_reason": "content_filter"}),
    ("ollama", {"done": True, "done_reason": "length"}),
    ("ollama", {"done": False}),
    ("openai", {"error": {"message": "private input"}}),
    ("ollama", {"error": "private input"}),
])
def test_incomplete_reply_cannot_authorize_an_action(monkeypatch, style, metadata):
    # A valid action may be present even when the complete response was interrupted.
    config = dict(style=style, name="Local fixture", address="https://example.invalid/v1")
    action = dict(action="quality", purpose="Check private input", nextStep="")
    message = dict(content=json.dumps(action))
    if style == "ollama":
        reply = dict(message=message, **metadata)
    else:
        reply = dict(choices=[dict(message=message, finish_reason=metadata.get("finish_reason"))], error=metadata.get("error"))
    monkeypatch.setattr(agents, "talk", lambda *args, **kwargs: reply)
    with pytest.raises(Problem) as e:
        agents.ask_server(config, "Check the benchmark", {}, "fixture", lambda: None, 2)
    assert e.value.code == "agent_reply" and e.value.detail is None
    assert "private input" not in json.dumps(e.value.as_dict())


@pytest.mark.parametrize("style", ["openai", "ollama"])
@pytest.mark.parametrize("explicit", [False, True])
def test_single_reply_with_optional_completion_fields(monkeypatch, style, explicit):
    config = dict(style=style, name="Local fixture", address="https://example.invalid/v1")
    message = dict(content='{"ready": true}')
    if style == "ollama":
        reply = dict(message=message, prompt_eval_count=11, eval_count=4)
        if explicit:
            reply.update(done=True, done_reason="stop")
    else:
        reply = dict(choices=[dict(message=message)], usage=dict(prompt_tokens=11, completion_tokens=4))
        if explicit:
            reply["choices"][0]["finish_reason"] = "stop"
    monkeypatch.setattr(agents, "talk", lambda *args, **kwargs: reply)
    assert agents.ask_server(config, "?", agents.HELLO, "fixture", lambda: None, 2) == ({"ready": True}, 11, 4, "fixture")
