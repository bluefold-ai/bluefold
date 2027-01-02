"""Unsteerable chat turns. Each isolated CLI waits for the first delta before it can finish."""

import json
import sys

import pytest

from bluefold import agents, platforms, steering
from bluefold.diagnosis import TEXT, _object
from bluefold.engine import Problem

pytestmark = pytest.mark.skipif(platforms.WINDOWS, reason="Run the CLI inside WSL on Windows")
SCHEMA = _object(answer=TEXT)
SCRIPT = r'''
import json, os, sys, time
from pathlib import Path

root = Path(sys.argv[0]).parent
mode = os.getenv("CLI_MODE")
name = Path(sys.argv[0]).name
assert "PRIVATE question" not in str(sys.argv)
print("PRIVATE errors", file=sys.stderr, flush=True)

def emit(**frame):
    print(json.dumps(frame), flush=True)

def read():
    return json.loads(sys.stdin.readline())

def wait_for(marker):
    while not (root / marker).exists():
        time.sleep(0.01)

def asked(text):
    assert "PRIVATE question" in text
    with (root / "sent").open("a") as log:
        print(name, file=log)

first, second = '{"answer":"First ', '✓"}'
reply = json.loads(first + second)
if name == "codex":
    if "exec" in sys.argv:
        assert mode == "old" and "--ignore-user-config" in sys.argv
        asked(sys.stdin.read())
        Path("answer.json").write_text(first + second)
        emit(type="turn.completed", usage=dict(input_tokens=8,output_tokens=4))
        sys.exit()
    assert "app-server" in sys.argv and "shell_tool" in sys.argv
    assert read()["method"] == "initialize"
    emit(id=1, result={})
    assert read()["method"] == "initialized"
    options = read()["params"]
    assert options["isolatedDynamicTools"] and options["sandbox"] == "read-only" and not options["dynamicTools"]
    emit(id=2, result=dict(isolatedDynamicTools=mode!="old", modelProvider="openai", thread=dict(id="one"), model="chosen"))
    if mode == "old":
        assert not sys.stdin.read()
        sys.exit()
    turn = read()["params"]
    asked(turn["input"][0]["text"])
    assert turn["outputSchema"]["required"] == ["answer"]
    emit(id=3, result=dict(turn=dict(id="turn")))
    def rpc(method, **params):
        emit(method=method, params=dict(threadId="one", turnId="turn", **params))
    if mode == "failed":
        emit(id=2, error=dict(code=-32602, message="PRIVATE after send"))
        sys.exit()
    rpc("item/started", item=dict(type="agentMessage",id="work",phase="commentary"))
    rpc("item/agentMessage/delta", itemId="work", delta="PRIVATE")
    rpc("item/started", item=dict(type="agentMessage",id="reply"))
    rpc("item/reasoning/textDelta", itemId="reply", delta="PRIVATE")
    rpc("item/agentMessage/delta", itemId="reply", delta=first)
    wait_for("received")
    rpc("item/agentMessage/delta", itemId="reply", delta=second)
    rpc("item/completed", item=dict(type="agentMessage", text=first + second))
    rpc("thread/tokenUsage/updated", tokenUsage=dict(total=dict(inputTokens=8,outputTokens=4)))
    rpc("turn/completed", turn=dict(id="turn",status="completed"))
elif name == "claude":
    assert "--include-partial-messages" in sys.argv and "--restricted" in sys.argv and "--replay-user-messages" not in sys.argv
    assert sys.argv[sys.argv.index("--tools")+1] == ""
    asked(read()["message"]["content"][0]["text"])
    emit(type="system", subtype="init", session_id="session", apiKeySource="PRIVATE")
    def part(kind, **event):
        emit(type="stream_event", event=dict(type=kind, index=0, **event))
    part("content_block_start", content_block=dict(type="tool_use",name="PrivateTool"))
    part("content_block_delta", delta=dict(type="input_json_delta",partial_json="PRIVATE"))
    part("content_block_start", content_block=dict(type="tool_use",name="StructuredOutput"))
    part("content_block_delta", delta=dict(type="thinking_delta",thinking="PRIVATE"))
    part("content_block_delta", delta=dict(type="input_json_delta",partial_json=first))
    wait_for("received")
    part("content_block_delta", delta=dict(type="input_json_delta",partial_json=second))
    emit(type="result",subtype="success",structured_output=reply,usage=dict(input_tokens=5,cache_read_input_tokens=3,output_tokens=4))
    assert not sys.stdin.read()
else:
    asked(sys.stdin.read())
    if mode == "failed":
        print(json.dumps(reply))
        sys.exit(1)
    # The first read ends inside a UTF-8 character.
    sys.stdout.buffer.write(first.encode() + second.encode()[:1])
    sys.stdout.flush()
    wait_for("received")
    sys.stdout.buffer.write(second.encode()[1:])
    sys.stdout.flush()
    wait_for("complete")
'''


@pytest.fixture
def standins(place, monkeypatch):
    monkeypatch.setenv("PATH", str(place))
    monkeypatch.delenv("CLI_MODE", raising=False)
    monkeypatch.setattr(agents, "text_of", lambda *args: (0, "shell_tool"))
    for name in ("claude", "codex", "custom"):
        program = place / name
        program.write_text(f"#!{sys.executable}\n" + SCRIPT, encoding="utf-8")
        program.chmod(0o700)
    (place / "home/agents.json").write_text(json.dumps(dict(custom=dict(command=["custom"]))))
    return place


@pytest.mark.parametrize("agent", ["codex", "claude", "custom"])
def test_deltas_before_completion_without_steering(standins, agent):
    chunks = []

    def stream(chunk):
        assert not steering._active
        if chunk is not None:
            chunks.append(chunk)
            (standins / ("received" if len(chunks) == 1 else "complete")).touch()

    result = agents.ask(agent, "PRIVATE question", SCHEMA, model="chosen", seconds=5, stream=stream)
    assert chunks == ['{"answer":"First ', '✓"}']
    assert result["answer"] == dict(answer="First ✓") and "steers" not in result
    if agent != "custom":
        assert (result["inputTokens"], result["outputTokens"], result["model"]) == (8, 4, "chosen")
    assert (standins / "sent").read_text().splitlines() == [agent]
    usage = (standins / "home/agent-questions.jsonl").read_text().splitlines()
    assert len(usage) == 1 and "PRIVATE" not in usage[0] and "First" not in usage[0]


@pytest.mark.parametrize("agent", ["codex", "claude", "custom"])
def test_cancellation_interrupts_unregistered_turn(standins, agent):
    chunks = []

    def check():
        if any(chunks):
            raise Problem("Request stopped.", "cancelled")

    with pytest.raises(Problem) as error:
        agents.ask(agent, "PRIVATE question", SCHEMA, seconds=5, stream=chunks.append, check=check)
    assert error.value.code == "cancelled"
    assert [part for part in chunks if part] == ['{"answer":"First ']
    assert (standins / "sent").read_text().splitlines() == [agent]


def test_only_pre_prompt_fallback_for_old_codex(standins, monkeypatch):
    monkeypatch.setenv("CLI_MODE", "old")
    chunks = []
    result = agents.ask("codex", "PRIVATE question", SCHEMA, seconds=5, stream=chunks.append)
    assert result["answer"] == dict(answer="First ✓") and not chunks
    assert (standins / "sent").read_text().splitlines() == ["codex"]


def test_callback_error_after_sending_is_not_a_cli_capability_probe(standins):
    def stream(chunk):
        if chunk:
            raise Problem("The view cannot display this stream.", "not_supported")

    with pytest.raises(Problem, match="cannot display"):
        agents.ask("codex", "PRIVATE question", SCHEMA, seconds=5, stream=stream)
    assert (standins / "sent").read_text().splitlines() == ["codex"]


@pytest.mark.parametrize("agent", ["codex", "custom"])
def test_failed_stream_does_not_replay_or_return_diagnostics(standins, agent, monkeypatch):
    monkeypatch.setenv("CLI_MODE", "failed")
    with pytest.raises(Problem) as error:
        agents.ask(agent, "PRIVATE question", SCHEMA, seconds=5, stream=lambda chunk: None)
    assert "PRIVATE" not in str(error.value.as_dict())
    assert (standins / "sent").read_text().splitlines() == [agent]
