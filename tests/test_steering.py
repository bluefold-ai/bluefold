"""Exercise both stream protocols with isolated stand-ins, including late and rejected input."""

import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import pytest

from bluefold import agent_accounts, agents, api, platforms, steering
from bluefold.engine import Problem

REQUEST = "opaque-client-request-123"
pytestmark = pytest.mark.skipif(platforms.WINDOWS, reason="Run the CLI inside WSL on Windows")
PROMPT = "PRIVATE SOURCE"
UPDATE = "Follow up with this PRIVATE correction."
SCRIPT = r'''
import json, os, sys, time
from pathlib import Path
mode = os.environ["SCENARIO"]
with Path("launches").open("a") as log:
    print(sys.argv, file=log)

def emit(**message):
    print(json.dumps(message), flush=True)

def receive():
    data = json.loads(sys.stdin.readline())
    with Path("requests").open("a") as log:
        print(json.dumps(data), file=log)
    return data

if mode == "hang":
    time.sleep(60)
if mode == "invalid":
    print("PRIVATE diagnostic", flush=True)
    sys.exit(1)
if "app-server" in sys.argv:
    init = receive()
    assert init["method"] == "initialize" and init["params"]["capabilities"]["experimentalApi"]
    emit(id=init["id"], result={})
    assert receive()["method"] == "initialized"
    start = receive()
    assert start["method"] == "thread/start" and start["params"]["modelProvider"] == "openai"
    assert 'openai_base_url=""' in sys.argv
    assert os.environ["CODEX_HOME"] == os.getcwd()
    if mode == "unsupported":
        emit(id=start["id"], error=dict(code=-32602,message="PRIVATE unsupported"))
        sys.exit()
    provider = {} if mode == "missing-provider" else dict(modelProvider="PRIVATE provider" if mode == "foreign" else "openai")
    emit(id=start["id"], result=dict(thread=dict(id="thread"), model="chosen", isolatedDynamicTools=mode!="old", **provider))
    if mode in ("old", "missing-provider", "foreign"):
        assert not sys.stdin.read()
        sys.exit()
    begin = receive()
    assert begin["method"] == "turn/start"
    emit(id=begin["id"], result=dict(turn=dict(id="turn",status="inProgress")))
    if mode in ("quota","auth"):
        error = dict(message="PRIVATE",codexErrorInfo="usageLimitExceeded" if mode=="quota" else "unauthorized")
        emit(method="turn/completed", params=dict(threadId="thread", turn=dict(id="turn",status="failed",error=error)))
        sys.exit()
    emit(method="turn/completed", params=dict(threadId="thread",turn=dict(id="earlier",status="completed")))
    change = receive()
    assert change["method"] == "turn/steer"
    if mode == "cancel":
        time.sleep(60)
    if mode == "reject":
        emit(id=change["id"],error=dict(message="PRIVATE late steer"))
    else:
        emit(id=change["id"],result=dict(turnId="turn"))
    if mode == "twice":
        second = receive()
        assert change["id"] != second["id"] and second["method"] == "turn/steer"
        emit(id=second["id"],result=dict(turnId="turn"))
    if mode == "latequota":
        emit(method="turn/completed",params=dict(threadId="thread",turn=dict(id="turn",status="failed",error=dict(message="usage limit"))))
        sys.exit()
    emit(method="thread/tokenUsage/updated", params=dict(threadId="thread",turnId="turn",tokenUsage=dict(total=dict(inputTokens=4,outputTokens=8))))
    emit(method="item/completed",params=dict(threadId="thread",turnId="turn",item=dict(type="agentMessage",text=json.dumps({"ready":mode!="reject"}))))
    emit(method="item/completed",params=dict(threadId="foreign",turnId="turn",item=dict(type="agentMessage",text="bad")))
    emit(method="turn/completed",params=dict(threadId="thread",turn=dict(id="turn",status="completed")))
else:
    if mode != "code":
        assert os.environ["CLAUDE_CONFIG_DIR"] == os.getcwd()
    first = receive()
    assert first["type"] == "user"
    emit(type="system",subtype="init",session_id="session")
    if mode == "quota":
        emit(type="result",subtype="success",is_error=True,result="PRIVATE usage limit")
        sys.exit()
    if mode == "assistant-auth":
        emit(type="assistant",error="authentication_failed",message=dict(content="PRIVATE"))
        sys.exit()
    if mode.startswith("errors-"):
        reason = {"errors-auth":"authentication_error","errors-limit":"usage limit","errors-other":"too many requests"}[mode]
        emit(type="result",subtype="error_during_execution",is_error=True,errors=["PRIVATE "+reason, "PRIVATE cancelled"])
        sys.exit()
    change = receive()
    if mode == "wrong":
        emit(type="user",isReplay=True,uuid=first["uuid"])
        sys.exit()
    if mode in ("late", "missing"):
        emit(type="result",subtype="success",is_error=False,usage=dict(input_tokens=1,output_tokens=2),structured_output=dict(ready=False))
        if mode == "missing":
            time.sleep(60)
    emit(type="user",isReplay=True,uuid=change["uuid"])
    if mode == "twice":
        second = receive()
        assert change["uuid"] != second["uuid"] and second["type"] == "user"
        emit(type="user",isReplay=True,uuid=second["uuid"])
    answer = dict(ready=True)
    if mode == "code":
        assert change["message"]["content"][0]["text"].startswith("Follow up")
        answer = dict(summary="Adjust the constant",edits=[dict(path="agent.py",old="VALUE = 1",new="VALUE = 2")])
    emit(type="result",subtype="success",is_error=False,usage=dict(input_tokens=4,output_tokens=8),structured_output=answer)
    assert not sys.stdin.read()
'''


def launch(tmp_path, agent, mode="normal", *, seconds=6, text=PROMPT, accepted=None):
    program = tmp_path / agent
    program.write_text(f"#!{sys.executable}\n" + SCRIPT)
    program.chmod(0o700)
    profile = agent_accounts.Profile(agent, "other", "Other", str(tmp_path), 0)
    with agents.account_scope(agent, profile=profile):
        if agent == "codex":
            command, read = [str(program), "exec", "--disable", "shell_tool"], None
        else:
            command, text, read = agents.claude_ask(str(program), tmp_path, text, agents.HELLO, "chosen")
        env = profile.environment(dict(SCENARIO=mode, PATH="/usr/bin:/bin", HOME=str(tmp_path)))
        return steering.run(REQUEST, agent, command, text, read, agents.HELLO, "chosen", "high", tmp_path, [], env, lambda: None, seconds, accepted=accepted)


def test_thinking_estimates_reach_the_caller_without_reasoning(tmp_path):
    seen, text = [], []
    command, prompt, read = agents.claude_ask("claude", tmp_path, PROMPT, agents.HELLO, "chosen")
    turn = steering._Claude(command, prompt, read)
    turn.stream, turn.activity = text.append, lambda phase, **fields: seen.append((phase, fields))
    for count in (50, 192, None, True, -1, "PRIVATE"):
        assert turn.receive(dict(type="system", subtype="thinking_tokens", estimated_tokens=count, thinking="PRIVATE"), None) is None
    turn.receive(dict(type="system", subtype="thinking_tokens", estimated_tokens=7, parent_tool_use_id="nested"), None)
    assert seen[:2] == [("analyzing", dict(usage=dict(thinkingTokens=50))), ("analyzing", dict(usage=dict(thinkingTokens=192)))]
    assert seen[2:] == [("analyzing", dict(usage=None))] * 4 and not text
    turn.activity = None
    turn.receive(dict(type="system", subtype="thinking_tokens", estimated_tokens=9), None)
    assert len(seen) == 6


def ready(work):
    end = time.monotonic() + 4
    while not work.done() and time.monotonic() < end:
        if steering.status(REQUEST) == dict(state="running", canSteer=True, mode="steer"):
            return
        time.sleep(0.01)
    pytest.fail(f"Agent did not become ready: {work.exception() if work.done() else 'timeout'}")


@pytest.mark.parametrize("agent, mode", [("codex", "normal"), ("claude", "normal"), ("claude", "late")])
def test_live_steer_uses_one_process_and_receipt(tmp_path, agent, mode):
    assert steering.status(REQUEST)["state"] == "closed"
    accepted = []
    with ThreadPoolExecutor(1) as pool:
        job = pool.submit(launch, tmp_path, agent, mode, accepted=accepted)
        ready(job)
        with pytest.raises(Problem, match="already running"):
            launch(tmp_path, agent)
        for invalid in (" ", None, "X" * 4001):
            with pytest.raises(Problem):
                steering.steer(REQUEST, invalid)
        assert steering.steer(REQUEST, UPDATE) == dict(mode="steer")
        answer, inputs, outputs, model = job.result()
    assert answer == {"ready": True}
    assert accepted == [UPDATE]
    assert (inputs, outputs) == ((5, 10) if mode == "late" else (4, 8))
    assert steering.status(REQUEST) == dict(state="closed", canSteer=False, mode=None)
    with pytest.raises(Problem, match="ended"):
        steering.steer(REQUEST, UPDATE)
    launches = (tmp_path / "launches").read_text().splitlines()
    assert len(launches) == 1 and "PRIVATE" not in launches[0]
    requests = [json.loads(line) for line in (tmp_path / "requests").read_text().splitlines()]
    if agent == "codex":
        assert model == "chosen" and "cli_auth_credentials_store" in launches[0] and "shell_tool" in launches[0]
        _, _, start, first, change = requests
        opts = start["params"]
        assert opts["ephemeral"] and opts["sandbox"] == "read-only" and opts["approvalPolicy"] == "never"
        assert opts["isolatedDynamicTools"] and opts["dynamicTools"] == opts["environments"] == []
        assert opts["model"] == "chosen" and first["params"]["effort"] == "high"
        assert first["params"]["outputSchema"] == agents.HELLO and first["params"]["input"][0]["text"] == PROMPT
        assert change["params"]["expectedTurnId"] == "turn" and change["params"]["threadId"] == "thread"
        assert change["params"]["input"][0]["text"] == UPDATE
    else:
        assert all(flag in launches[0] for flag in ("--restricted", "--no-session-persistence", "--replay-user-messages", "--strict-mcp-config", "--disable-slash-commands"))
        first, change = requests
        assert first["message"]["content"][0]["text"] == PROMPT
        assert change["uuid"] != first["uuid"] and change["priority"] == "next"
        assert change["session_id"] == "session" and change["message"]["content"][0]["text"] == UPDATE


@pytest.mark.parametrize("agent", ["codex", "claude"])
def test_two_instructions_are_recorded_in_delivery_order(tmp_path, agent):
    accepted = []
    with ThreadPoolExecutor(1) as pool:
        job = pool.submit(launch, tmp_path, agent, "twice", accepted=accepted)
        ready(job)
        for text in (UPDATE, "Please include tests."):
            assert steering.steer(REQUEST, text) == dict(mode="steer")
        assert job.result()[0] == dict(ready=True)
    assert accepted == [UPDATE, "Please include tests."]


def test_result_without_delivery_receipt_is_bounded(tmp_path, monkeypatch):
    monkeypatch.setattr(steering, "_ACK_TIMEOUT", 0.25)
    accepted = []
    with ThreadPoolExecutor(1) as pool:
        job = pool.submit(launch, tmp_path, "claude", "missing", accepted=accepted)
        ready(job)
        with pytest.raises(Problem, match="confirm"):
            steering.steer(REQUEST, UPDATE)
        with pytest.raises(Problem, match="without confirming"):
            job.result(timeout=3)
    assert not accepted


@pytest.mark.parametrize("agent, mode", [("codex", "reject"), ("claude", "wrong")])
def test_unconfirmed_or_rejected_steer_is_not_accepted(tmp_path, agent, mode):
    accepted = []
    with ThreadPoolExecutor(1) as pool:
        job = pool.submit(launch, tmp_path, agent, mode, accepted=accepted)
        ready(job)
        with pytest.raises(Problem, match="did not confirm"):
            steering.steer(REQUEST, UPDATE)
        if agent == "codex":
            assert job.result()[0] == dict(ready=False)
        else:
            with pytest.raises(Problem):
                job.result()
    assert not accepted and len((tmp_path / "launches").read_text().splitlines()) == 1


@pytest.mark.parametrize("agent, mode, code", [
    ("codex", "quota", "agent_limit"), ("claude", "quota", "agent_limit"), ("codex", "auth", "agent_auth_error"),
    ("claude", "errors-auth", "agent_auth_error"), ("claude", "assistant-auth", "agent_auth_error"),
    ("claude", "errors-limit", "agent_limit"), ("claude", "errors-other", "agent_failed"),
    ("codex", "old", "not_supported"), ("codex", "unsupported", "not_supported"), ("claude", "invalid", "agent_failed"),
])
def test_sanitized_provider_errors(tmp_path, agent, mode, code):
    with pytest.raises(Problem) as error:
        launch(tmp_path, agent, mode)
    assert error.value.code == code and "PRIVATE" not in str(error.value.as_dict())
    assert not steering.status(REQUEST)["canSteer"]
    if mode in ("old", "unsupported"):
        assert PROMPT not in (tmp_path / "requests").read_text()


@pytest.mark.parametrize("mode", ["foreign", "missing-provider"])
def test_codex_requires_confirmed_openai_provider_before_sending(tmp_path, mode):
    with pytest.raises(Problem, match="could not confirm the OpenAI provider") as error:
        launch(tmp_path, "codex", mode)
    assert error.value.code == "agent_failed"
    assert "PRIVATE" not in str(error.value.as_dict())
    requests = [json.loads(line) for line in (tmp_path / "requests").read_text().splitlines()]
    assert [request["method"] for request in requests] == ["initialize", "initialized", "thread/start"]
    assert PROMPT not in str(requests)


def test_quota_after_steering_cannot_replay_the_original_prompt(tmp_path):
    with ThreadPoolExecutor(1) as pool:
        job = pool.submit(launch, tmp_path, "codex", "latequota")
        ready(job)
        steering.steer(REQUEST, UPDATE)
        with pytest.raises(Problem) as error:
            job.result()
    assert error.value.code == "agent_limit" and len((tmp_path / "launches").read_text().splitlines()) == 1


def test_cancel_wakes_an_unanswered_steer(tmp_path):
    with ThreadPoolExecutor(2) as pool:
        job = pool.submit(launch, tmp_path, "codex", "cancel")
        ready(job)
        waiting = pool.submit(steering.steer, REQUEST, UPDATE)
        end = time.monotonic() + 2
        while steering.status(REQUEST)["canSteer"] and time.monotonic() < end:
            time.sleep(0.01)
        with pytest.raises(Problem, match="Wait"):
            steering.steer(REQUEST, "again")
        assert steering.cancel(REQUEST)["cancelled"]
        with pytest.raises(Problem, match="did not confirm"):
            waiting.result(timeout=2)
        with pytest.raises(Problem) as error:
            job.result(timeout=3)
    assert error.value.code == "cancelled" and not steering.cancel(REQUEST)["cancelled"]


def test_timeout_during_blocked_write_cleans_up(tmp_path):
    began = time.monotonic()
    with pytest.raises(Problem, match="in time"):
        launch(tmp_path, "claude", "hang", seconds=0.2, text="x" * 500_000)
    assert time.monotonic() - began < 3 and steering.status(REQUEST)["state"] == "closed"


def test_code_steer_is_in_next_preview_and_still_requires_apply(tmp_path, monkeypatch):
    home, project = tmp_path / "home", tmp_path / "project"
    home.mkdir(exist_ok=True)
    project.mkdir()
    monkeypatch.setenv("BLUEFOLD_HOME", str(home))
    monkeypatch.setenv("PATH", str(tmp_path))
    monkeypatch.setenv("SCENARIO", "code")
    monkeypatch.delenv("CLAUDE_CONFIG_DIR", raising=False)
    program = tmp_path / "claude"
    program.write_text(f"#!{sys.executable}\n" + SCRIPT)
    program.chmod(0o700)
    source = project / "agent.py"
    source.write_text("VALUE = 1\n")
    packet = api.code_preview(str(project.resolve()), ["agent.py"], PROMPT)
    with ThreadPoolExecutor(1) as pool:
        job = pool.submit(api.draft_code, packet["id"], "claude", approved=True, request_id=REQUEST)
        ready(job)
        assert api.steering_status(REQUEST)["canSteer"]
        assert api.steer_agent(REQUEST, UPDATE) == dict(mode="steer")
        draft = job.result(timeout=5)
    assert draft["steers"] == [UPDATE] and draft["changes"]
    assert source.read_text() == "VALUE = 1\n"
    next_request = api.code_preview(str(project.resolve()), ["agent.py"], "Proceed.", revision=draft["id"])
    assert json.loads(next_request["prompt"])["requests"] == [PROMPT, UPDATE, "Proceed."]
    assert "PRIVATE" not in (home / "agent-questions.jsonl").read_text()
    for entry in (draft, next_request):
        api.discard_code(entry["id"])
