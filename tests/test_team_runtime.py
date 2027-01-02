"""Team turns share the desktop's provider protocols, never the active login."""

import json
import os
import sys
from concurrent.futures import CancelledError, ThreadPoolExecutor
from pathlib import Path

import pytest

from bluefold import (
    agent_accounts,
    agents,
    platforms,
    team_qualification,
    team_runtime,
    team_tools,
)
from bluefold.diagnosis import TEXT, _object
from bluefold.engine import Problem

pytestmark = pytest.mark.skipif(platforms.WINDOWS, reason="Run the CLI inside WSL on Windows")
SCHEMA = _object(message=TEXT, edits=dict(type="array", items=_object(path=TEXT, old=TEXT, new=TEXT)))
SCRIPT = r'''
import json, os, sys, time
from pathlib import Path

def receive():
    return json.loads(sys.stdin.readline())

def emit(**frame):
    print(json.dumps(frame), flush=True)

def rpc(method, **params):
    emit(method=method, params=dict(threadId="thread", turnId="turn", **params))

def part(type, **event):
    emit(type="stream_event", event=dict(type=type, index=0, **event))

mode = os.environ.get("TEST_MODE")
codex = "app-server" in sys.argv
profile = Path(os.environ["CODEX_HOME" if codex else "CLAUDE_CONFIG_DIR"]).name
default = profile == "default"
key = "OPENAI_API_KEY" if codex else "ANTHROPIC_API_KEY"
assert (key in os.environ) == default
assert "PRIVATE" not in str(sys.argv)
if codex:
    assert ('cli_auth_credentials_store="file"' in sys.argv) != default
    assert receive()["method"] == "initialize"
    emit(id=1, result={})
    assert receive()["method"] == "initialized"
    start = receive()["params"]
    assert start["isolatedDynamicTools"] and not start["dynamicTools"]
    assert start["model"] == "custom" and start["sandbox"] == "read-only"
    if mode == "old":
        emit(id=2, result=dict(isolatedDynamicTools=False))
        sys.exit()
    emit(id=2, result=dict(isolatedDynamicTools=True, model="custom", modelProvider="openai", thread=dict(id="thread")))
    begin = receive()["params"]
    schema = begin["outputSchema"]
    assert begin["effort"] == "low"
    content = begin["input"][0]["text"]
    emit(id=3, result=dict(turn=dict(id="turn")))
else:
    schema = json.loads(sys.argv[sys.argv.index("--json-schema")+1])
    assert "--include-partial-messages" in sys.argv and sys.argv[sys.argv.index("--tools")+1] == ""
    assert sys.argv[sys.argv.index("--model")+1] == "custom" and sys.argv[sys.argv.index("--effort")+1] == "low"
    content = receive()["message"]["content"][0]["text"]
    emit(type="system", subtype="init", session_id="session", apiKeySource="PRIVATE")
assert schema["additionalProperties"] is False
if mode == "exercise":
    assert "PRIVATE" not in content and '"roleCheck"' in content
    assert schema["required"] == ["first", "second", "third", "accept", "nextAction"]
    assert schema["properties"]["nextAction"]["enum"] == ["A", "B", "C"]
    answer = dict(first=True, second=False, third=True, accept=False, nextAction="B")
    if codex:
        rpc("item/completed", item=dict(type="agentMessage", text=json.dumps(answer)))
        rpc("turn/completed", turn=dict(id="turn", status="completed"))
    else:
        emit(type="result", subtype="success", structured_output=answer)
    sys.exit()
if codex:
    assert content.endswith("PRIVATE "+profile)
else:
    assert content == "PRIVATE "+profile
assert schema["required"] == (["message", "edits", "tool"] if mode == "tool" else ["message", "edits"])
edit = schema["properties"]["edits"]["items"]
assert edit["required"] == ["path", "old", "new"] and edit["additionalProperties"] is False
if mode in ("instant", "tool"):
    answer = dict(message="Ready", edits=[])
    if mode == "tool":
        tool = schema["properties"]["tool"]
        assert tool["required"] == ["name", "argument"] and tool["additionalProperties"] is False
        assert tool["properties"]["name"]["enum"] == ["finish", "read_file", "search", "list_files", "find_symbol", "dependencies"]
        answer.update(tool=dict(name="search", argument="PRIVATE ARGUMENT"))
    if codex:
        rpc("item/completed", item=dict(type="agentMessage", text=json.dumps(answer)))
        rpc("turn/completed", turn=dict(id="turn", status="completed"))
    else:
        emit(type="result", subtype="success", structured_output=answer)
    sys.exit()
if mode == "quota":
    if codex:
        rpc("turn/completed", turn=dict(id="turn", status="failed", error=dict(codexErrorInfo="usageLimitExceeded", message="PRIVATE")))
    else:
        emit(type="result", subtype="success", is_error=True, result="PRIVATE usage limit")
    sys.exit()

change = receive()
if mode == "cancel":
    time.sleep(30)
if codex:
    assert change["method"] == "turn/steer" and change["params"]["input"][0]["text"] == "adjust "+profile
    emit(id=change["id"], result=dict(turnId="turn" if mode != "reject" else "old"))
    rpc("item/started", item=dict(type="contextCompaction"))
    rpc("item/completed", item=dict(type="contextCompaction"))
    rpc("error", willRetry=True, error=dict(message="Reconnecting... 2/5", additionalDetails="PRIVATE",
        codexErrorInfo=dict(responseStreamDisconnected=dict(httpStatusCode=503))))
    rpc("item/started", item=dict(id="draft", type="agentMessage", phase="commentary"))
    rpc("item/agentMessage/delta", itemId="draft", delta='{"message":"PRIVATE comment"}')
    rpc("item/started", item=dict(id="answer", type="agentMessage"))
    rpc("item/reasoning/textDelta", itemId="answer", delta='{"message":"PRIVATE thoughts"}')
    rpc("item/agentMessage/delta", itemId="other", delta='{"message":"PRIVATE other"}')
    rpc("item/agentMessage/delta", itemId="answer", delta='{"message":"First wor')
else:
    assert change["message"]["content"][0]["text"] == "adjust "+profile
    part("content_block_start", content_block=dict(type="tool_use", name="StructuredOutput"))
    part("content_block_delta", delta=dict(type="input_json_delta", partial_json='{"message":"superseded"}'))
    emit(type="user", isReplay=True, uuid=change["uuid"])
    emit(type="system", subtype="status", status="compacting")
    emit(type="system", subtype="api_retry", attempt=2, max_retries=4, retry_delay_ms=8000,
         error_status=429, error_message="PRIVATE")
    part("message_start", message=dict(usage=dict(input_tokens=6,cache_read_input_tokens=2,output_tokens=1,other="PRIVATE")))
    part("message_delta", usage=dict(output_tokens=2,signature="PRIVATE"))
    part("message_delta", usage=dict(output_tokens=2))
    part("content_block_start", content_block=dict(type="tool_use", name="PrivateTool"))
    part("content_block_delta", delta=dict(type="input_json_delta", partial_json='{"message":"PRIVATE input"}'))
    part("content_block_start", content_block=dict(type="tool_use", name="StructuredOutput"))
    part("content_block_delta", delta=dict(type="thinking_delta", thinking="PRIVATE thoughts"))
    part("content_block_delta", delta=dict(type="input_json_delta", partial_json='{"message":"First wor'))
time.sleep(0.12)
answer = dict(message="First word "+profile, edits=[dict(path="a.py", old="PRIVATE code", new="new code")])
tail = json.dumps(answer).split("First wor", 1)[1]
if codex:
    rpc("item/agentMessage/delta", itemId="answer", delta=tail)
    rpc("item/completed", item=dict(type="agentMessage", text=json.dumps(answer)))
    rpc("thread/tokenUsage/updated", tokenUsage=None)
    rpc("thread/tokenUsage/updated", tokenUsage=dict(total=dict(inputTokens="PRIVATE",outputTokens=-1)))
    rpc("thread/tokenUsage/updated", tokenUsage=dict(total=dict(inputTokens=11,outputTokens=3)))
    rpc("thread/tokenUsage/updated", tokenUsage=dict(total=dict(inputTokens=True,outputTokens=2**53)))
    rpc("turn/completed", turn=dict(id="turn", status="completed"))
else:
    part("content_block_delta", delta=dict(type="input_json_delta", partial_json=tail))
    emit(type="result", subtype="success", structured_output=answer, usage=dict(input_tokens=11,output_tokens=3))
    assert not sys.stdin.read()
'''


@pytest.fixture
def providers(place, monkeypatch):
    monkeypatch.setenv("PATH", str(place) + os.pathsep + os.environ["PATH"])
    monkeypatch.setenv("OPENAI_API_KEY", "PRIVATE")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "PRIVATE")
    monkeypatch.setattr(agents, "text_of", lambda *args: (0, "shell_tool"))
    default = place / "default"
    default.mkdir()
    profiles = []
    for agent, env in (("codex", "CODEX_HOME"), ("claude", "CLAUDE_CONFIG_DIR")):
        monkeypatch.setenv(env, str(default))
        program = place / agent
        program.write_text(f"#!{sys.executable}\n" + SCRIPT)
        program.chmod(0o700)
        second = agent_accounts.add(agent, "Work")["accounts"][-1]["id"]
        profiles.extend(agent_accounts.get(agent, key) for key in ("default", second))
        agent_accounts.select(agent, second)
    return profiles


def run(profile, events, **kwargs):
    label = Path(profile.directory).name
    return team_runtime.invoke(profile, "PRIVATE " + label, SCHEMA, "Reply in JSON", "custom", "low",
                               emit=events.append, pending=lambda: dict(id="one", text="adjust " + label), seconds=5, **kwargs)


def test_parallel_profile_pinning_stream_and_receipts(providers):
    def invoke(profile):
        events = []
        result = run(profile, events)
        label = Path(profile.directory).name
        assert result["steers"] == ["adjust " + label]
        assert result["answer"] == dict(message="First word " + label, edits=[dict(path="a.py", old="PRIVATE code", new="new code")])
        assert result["inputTokens"] == 11 and result["outputTokens"] == 3 and result["model"] == "custom"
        assert [item for item in events if item["type"] == "steer"] == [dict(type="steer", id="one", accepted=True)]
        assert any(item.get("canSteer") for item in events)
        chunks = [item["text"] for item in events if item["type"] == "delta"]
        assert chunks == ["First ", "word " + label]
        kinds = [event["type"] for event in events]
        assert kinds.index("sent") < kinds.index("steer") < kinds.index("delta")
        states = [e["text"] for e in events if e["type"] == "status"]
        assert "Waiting for a response" in states and "Waiting for updated response" in states
        assert "Analyzing request" in states and "Compacting context" in states
        if profile.agent == "codex":
            assert "Provider error · Retrying · Attempt 2 of 5" in states
        else:
            assert "Rate limited · Retrying · Attempt 2 of 4" in states
            assert len([e for e in events if e.get("retryAtMs")]) == 1
        expected = "Receiving response" if profile.agent == "codex" else "Receiving structured reply"
        assert expected in states and "Delivering instruction" not in states
        counts = [event["usage"] for event in events if event["type"] == "usage"]
        if profile.agent == "codex":
            assert counts == [dict(scope="turn", inputTokens=11, outputTokens=3)]
        else:
            assert counts == [dict(scope="message", inputTokens=8, outputTokens=n) for n in (1, 2)]
        assert "PRIVATE" not in json.dumps(events)
        assert agents.active_profile(profile.agent).name == "Work"

    with ThreadPoolExecutor(4) as pool:
        list(pool.map(invoke, providers))
    assert os.environ["OPENAI_API_KEY"] == os.environ["ANTHROPIC_API_KEY"] == "PRIVATE"


def test_binding_survives_unrelated_selection_but_not_removal_or_changed_environment(providers, monkeypatch):
    default, work = providers[:2]
    assert team_runtime.binding(work) == team_runtime.binding(agent_accounts.current("codex"))
    agent_accounts.select("codex", "default")
    agent_accounts.forget("codex", work.id)
    monkeypatch.delenv("CODEX_HOME")
    for profile in (default, work):
        with pytest.raises(Problem) as error:
            run(profile, [])
        assert error.value.code == "account_changed"


@pytest.mark.parametrize("index", [1, 3])
def test_no_automatic_rotation_or_private_errors(providers, monkeypatch, index):
    profile = providers[index]
    agent_accounts.set_auto(profile.agent, True)
    monkeypatch.setenv("TEST_MODE", "quota")
    events = []
    with pytest.raises(Problem) as error:
        run(profile, events)
    assert error.value.code == "agent_limit"
    assert "PRIVATE" not in str(error.value) + str(events)
    assert agent_accounts.current(profile.agent).id == profile.id


def test_rejected_input_not_in_transcript(providers, monkeypatch):
    monkeypatch.setenv("TEST_MODE", "reject")
    events = []
    assert run(providers[0], events)["steers"] == []
    assert [event for event in events if event["type"] == "steer"] == [dict(type="steer", id="one", accepted=False)]


def test_no_fallback_to_nonisolated_codex(providers, monkeypatch):
    monkeypatch.setenv("TEST_MODE", "old")
    with pytest.raises(Problem, match="Update Codex") as error:
        run(providers[0], [])
    assert error.value.code == "not_supported"


@pytest.mark.parametrize("index", [0, 2])
def test_complete_answer_without_partials_or_inbox(providers, monkeypatch, index):
    monkeypatch.setenv("TEST_MODE", "instant")
    events = []
    response = team_runtime.invoke(providers[index], "PRIVATE default", SCHEMA, "JSON", "custom", "low", emit=events.append, seconds=5)
    assert response["steers"] == []
    assert response["answer"] == dict(message="Ready", edits=[])
    assert [item["text"] for item in events if item["type"] == "delta"] == ["Ready"]


@pytest.mark.parametrize("index", [0, 2])
def test_tool_schema_keeps_native_tools_disabled_and_arguments_out_of_draft(providers, monkeypatch, index):
    monkeypatch.setenv("TEST_MODE", "tool")
    events = []
    turn = team_tools.ToolTurn(None, dict(project="", id=""), dict(edit=False), {"main.py": ""}, None, None)
    schema, instruction = turn.prepare({}, SCHEMA, team_tools.LIMIT)
    response = team_runtime.invoke(providers[index], "PRIVATE default", schema, instruction, "custom", "low", emit=events.append, seconds=5)
    assert response["answer"]["tool"] == dict(name="search", argument="PRIVATE ARGUMENT")
    assert [item["text"] for item in events if item["type"] == "delta"] == ["Ready"]
    assert "PRIVATE" not in json.dumps(events)


@pytest.mark.parametrize("index", [0, 2])
def test_role_exercise_on_native_tool_free_protocols(providers, monkeypatch, index):
    monkeypatch.setenv("TEST_MODE", "exercise")
    prompt = json.dumps(dict(roleCheck=team_qualification.exercise("agent", "engineer")))
    result = team_runtime.invoke(providers[index], prompt, team_qualification._SCHEMA, team_qualification._EXAMINER,
                                 "custom", "low", seconds=5)
    assert team_qualification.grade("agent", "engineer", result["answer"]) == 5


@pytest.mark.parametrize("index", [0, 2])
def test_cancel_settles_pending_delivery(providers, monkeypatch, index):
    monkeypatch.setenv("TEST_MODE", "cancel")
    events = []

    def check():
        if any(item["type"] == "sent" for item in events):
            raise CancelledError

    with pytest.raises(CancelledError):
        run(providers[index], events, check=check)
    assert events[-1] == dict(type="steer", id="one", accepted=False)


def test_preview_handles_unicode_escapes_and_filters_private_fields():
    events = []
    live = team_runtime._Live(events.append, None)
    live.stream(r'{"message":"hi \"world\" \u03c0✓')
    assert events == [dict(type="delta", text='hi "world" π✓')]
    live.preview('hi "world" π✓ sk-live-token')
    assert len(events) == 1
    assert not team_runtime._preview('{"edits":[{"message":"PRIVATE nested"}]}')
    assert not team_runtime._preview('{"message":"unfinished\\')


def test_progress_uses_provider_signals_and_keeps_delivery_independent(monkeypatch):
    at, events = [0], []
    monkeypatch.setattr(team_runtime.time, "monotonic", lambda: at[0])
    live = team_runtime._Live(events.append, None)
    live.status("Starting Claude Code")
    live.activity("connected")
    live.availability(True)
    live.activity("analyzing")
    live.availability(False)
    for _ in range(200):
        live.activity("analyzing")
    assert live.reason == "Analyzing request" and not live.ready
    assert sum(event["type"] == "status" for event in events) == 3
    at[0] = 120
    live.poll()
    assert len(events) == 5  # A silent request cannot produce activity.
    live.activity("analyzing")
    live.activity("retry")
    assert [e["text"] for e in events[-2:]] == ["Analyzing request", "Provider retrying request"]
