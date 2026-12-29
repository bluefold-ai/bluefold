"""Other tools question a run in OpenAI's format. The stand-in for the tool's Python answers with the question in capitals."""

import json
import stat

import pytest

from bluefold import api, endpoint, server
from bluefold.engine import Problem, files

from .engine.test_tools_and_models import base  # noqa: F401 - the stand-in
from .test_server import ask, window  # noqa: F401


@pytest.fixture
def run(base, new, ft):  # noqa: F811
    made = new("--system", "Be brief")["run"]
    ft("run", made)
    api.open_project(".")
    return made


def to(window, body=None, path="/v1/chat/completions", key=None, **headers):  # noqa: F811
    sent = {"Authorization": f"Bearer {key or endpoint.key()}", "Content_Type": "application/json", **headers}
    code, text, headers = ask(window, "GET" if body is None else "POST", path, None if body is None else json.dumps(body), key=False, **sent)
    return code, text if headers["Content-Type"] == "text/event-stream" else json.loads(text)


def question(model, text="hello", **more):
    return dict(model=model, messages=[dict(role="user", content=text)], **more)


def test_a_run_answers_like_an_openai_model(window, run, place):  # noqa: F811
    code, found = to(window, path="/v1/models")
    names = [m["id"] for m in found["data"]]
    assert code == 200 and names == [f"{place.name}/run-0001", f"{place.name}/run-0001/before"]
    code, said = to(window, question(names[0], temperature=0.7, seed=1))
    assert code == 200 and said["choices"][0]["message"] == dict(role="assistant", content="SYSTEM HELLO") and said["choices"][0]["finish_reason"] == "stop"
    assert said["object"] == "chat.completion" and said["usage"] == dict(prompt_tokens=2, completion_tokens=1, total_tokens=3) and said["model"] == names[0]
    text = lambda *a, **k: to(window, question(*a, **k))[1]["choices"][0]["message"]["content"]  # noqa: E731
    assert text(names[1]) == "SYSTEM BASE HELLO"
    assert text(names[0], [dict(type="text", text="in "), dict(type="text", text="parts")]) == "SYSTEM IN PARTS"
    assert text(names[0], stop=["LLO"]) == "SYSTEM HE" and text(names[0], stop="nowhere") == "SYSTEM HELLO"
    # A system message in the question stands instead of the run's own.
    code, said = to(window, dict(model=names[0], messages=[dict(role="developer", content="Shout"), dict(role="user", content="a")]))
    assert code == 200 and said["choices"][0]["message"]["content"] == "SYSTEM A"
    # Nothing of these questions stays in Loopomi's folder.
    assert not list((files.home() / "tasks").glob("ask-*"))


def test_in_pieces(window, run, place):  # noqa: F811
    code, text = to(window, question(f"{place.name}/run-0001", stream=True))
    parts = [json.loads(x.removeprefix("data: ")) for x in text.split("\n\n") if x and x != "data: [DONE]"]
    assert code == 200 and text.endswith("data: [DONE]\n\n") and "".join(p["choices"][0]["delta"].get("content", "") for p in parts) == "SYSTEM HELLO"
    assert parts[-1]["choices"][0]["finish_reason"] == "stop" and {p["object"] for p in parts} == {"chat.completion.chunk"}


def test_who_may_ask(window, run, place):  # noqa: F811
    model = f"{place.name}/run-0001"
    assert to(window, question(model), key="wrong")[0] == 401 and to(window, path="/v1/models", key="wrong")[0] == 401
    assert to(window, question(model), Origin="http://127.0.0.1:1")[0] == 403 and to(window, question(model), Host="example.com")[0] == 403
    assert ask(window, "POST", "/v1/chat/completions", "{}", key=True)[0] == 401  # the window's cookie opens only the window
    assert stat.S_IMODE((files.home() / "key").stat().st_mode) == 0o600 and endpoint.key() == endpoint.key() != window.key


def test_what_it_refuses(window, run, place):  # noqa: F811
    model = f"{place.name}/run-0001"
    says = lambda body: (lambda r: (r[0], r[1]["error"]["message"]))(to(window, body))  # noqa: E731
    assert says(question("nobody/run-0001"))[0] == says(question(f"{place.name}/run-0009"))[0] == says(question(f"{model}/after"))[0] == 404
    for more, word in ((dict(tools=[{}]), "tools"), (dict(logprobs=True), "logprobs"), (dict(n=3), "only one")):
        code, text = says(question(model, **more))
        assert code == 400 and word in text
    assert says(dict(model=model, messages=[]))[0] == says(dict(model=model, messages=[dict(role="tool", content="x")]))[0] == 400
    assert says(question(model, [dict(type="image_url", image_url={})])) == (400, "Only text messages are supported")
    # The test questions stay unused here as well.
    code, text = says(question(model, "test question 3"))
    assert code == 400 and "test questions" in text
    assert to(window, {}, path="/v1/embeddings")[0] == 404


def test_what_each_tool_needs(run, place, monkeypatch):
    made = api.endpoint(".", run)
    assert made["address"] is None and made["model"] == f"{place.name}/run-0001" and {c["tool"] for c in made["commands"] if c["reads"]} == {"lm-eval", "Inspect", "promptfoo", "EvalScope"}
    assert all(made["key"] in c["command"] and made["model"] in c["command"] and "127.0.0.1:4680" in c["command"] for c in made["commands"])
    files.write_json(files.home() / "window.json", dict(port=5123, key="k", pid=1))
    assert api.endpoint(".", run)["address"] == "http://127.0.0.1:5123/v1" and "http://127.0.0.1:5123/v1" in endpoint.told(".")
    assert "lm-eval run --model local-chat-completions" in endpoint.told(".", run)


def test_only_finished_runs_and_projects_with_the_same_name(new, place):
    ready = new()["run"]
    api.open_project(".")
    with pytest.raises(Problem, match="has to be a finished run"):
        api.endpoint(".", ready)
    (place / "a" / place.name).mkdir(parents=True)
    api.open_project(str(place / "a" / place.name))
    names = endpoint.places()
    assert len(names) == 2 and all(n.startswith(place.name + "-") for n in names) and names == endpoint.places()


def test_without_the_window(run, place, monkeypatch, capsys):
    monkeypatch.setattr(server.Window, "serve_forever", lambda self: (_ for _ in ()).throw(KeyboardInterrupt))
    server.serve(".", 0, browser=False, tools=run)
    out = capsys.readouterr().out
    assert "inspect eval" in out and "Answering until Ctrl+C" in out and "?key=" not in out and not (files.home() / "window.json").exists()
