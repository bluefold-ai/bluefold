"""Stand-ins for the five programs. They check how they are called and answer in each program's own format."""

import json
import os
import stat
import sys
import time

import pytest

from bluefold import agents, api
from bluefold.engine import Problem

ANSWER = {"ready": True}
FAKE = """#!{python}
import json, os, pathlib, sys
here, name, argv = pathlib.Path({folder!r}), pathlib.Path(sys.argv[0]).name, sys.argv[1:]
mood = (here / "mood").read_text() if (here / "mood").exists() else ""
joined = " ".join(argv)
if argv == ["--version"]:
    print(dict(claude="2.1.300 (Claude Code)", codex="codex-cli 0.170.1").get(name, "1.2.3")); sys.exit()
if joined in ("auth status", "auth status --json"):
    out = mood in ("out", "signed-out")
    print(json.dumps(dict(loggedIn=not out, authMethod="none" if out else "claude.ai", subscriptionType="max", email="somebody@example.com"))); sys.exit(int(out))
if joined in ("login status", "status"):
    print("Not logged in" if mood == "out" else dict(codex="Logged in using ChatGPT").get(name, "Logged in as somebody@example.com")); sys.exit()
if joined == "login --status":
    sys.exit(1 if mood == "out" else 0)
if joined == "features list":
    print("shell_tool stable true\\nview_image stable true\\nnew_thing stable true"); sys.exit()
if joined == "exec --help":
    print("" if mood == "old" else "  --effort <LEVEL>"); sys.exit()
if name == "gemini" and joined == "--help":
    assert not sys.stdin.read()
    if mood == "legacy":
        print("-p, --prompt"); sys.exit()
    print("-o, --output-format json\\n  --approval-mode\\n  --allowed-mcp-server-names\\n  --extensions")
    if mood == "modern": print("  --skip-trust")
    sys.exit()
said = json.loads((here / "said.json").read_text()) if (here / "said.json").exists() else {{}}
if joined in ("models", "about --format json", "usage --output-format json"):
    print(said.get(argv[0], "")); sys.exit()
if name == "claude" and "--input-format" in argv or joined == "app-server":
    # Both read one message a line, and codex is gone as soon as nobody can write to it any more.
    (here / "talk.json").write_text(json.dumps(dict(argv=argv, env=dict(os.environ))))
    for line in iter(sys.stdin.readline, ""):
        m = json.loads(line); key = str(m.get("request_id", m.get("id")))
        with (here / "asked.txt").open("a") as f: f.write(name + " " + (m.get("method") or m["request"]["subtype"]) + "\\n")
        # The real ones answer everything, also what they do not know. Only a note without an id gets no answer.
        unknown = dict(type="control_response", response=dict(subtype="error", request_id=key, error="Unsupported")) if name == "claude" else dict(id=m.get("id"), error=dict(message="Unsupported"))
        if mood != "silent" and key != "None":
            print(json.dumps(said.get(key, unknown)), flush=True)
    (here / "finished").touch()
    sys.exit()
text = sys.stdin.read()
if name == "gemini":
    settings = json.loads(pathlib.Path(".gemini/settings.json").read_text())
    assert settings["tools"]["core"] == [] and settings["experimental"]["codebaseInvestigatorSettings"]["enabled"] is False
    with (here / "gemini-calls").open("a") as f: print("asked", file=f)
    if mood == "unsupported":
        print("Unknown arguments: skip-trust, skipTrust\\nUsage: gemini [options]\\n" + "  --resume PRIVATE\\n" * 30, file=sys.stderr)
        sys.exit(1)
    if mood in ("noauth", "network", "invalid", "plan"):
        error = dict(noauth="Please set an Auth method in your /home/PRIVATE/.gemini/settings.json",
                     network="fetch failed PRIVATE", invalid="unknown: PRIVATE", plan="IneligibleTierError UNSUPPORTED_CLIENT")[mood]
        print("Warning: PRIVATE\\n" + json.dumps(dict(error=dict(message=error))), file=sys.stderr)
        sys.exit(1)
    if mood == "malformed":
        print("PRIVATE invalid answer"); sys.exit()
    if mood == "json-error":
        print(json.dumps(dict(error=dict(message="RESOURCE_EXHAUSTED PRIVATE")))); sys.exit()
(here / f"{{name}}.json").write_text(json.dumps(dict(argv=argv, text=text, cwd=os.getcwd(), files=sorted(str(p.relative_to(".")) for p in pathlib.Path(".").rglob("*") if p.is_file()), env=dict(os.environ))))
if mood == "slow": import time; time.sleep(60)
if mood == "limit": print("You've hit your usage limit. Contact somebody@example.com", file=sys.stderr); sys.exit(1)
if mood in ("expired", "signed-out"): print("Error: 401 Unauthorized", file=sys.stderr); sys.exit(1)
if mood == "timeout": print("Authentication service timed out, request id 14012", file=sys.stderr); sys.exit(1)
if mood == "crash": print("Segmentation fault in " + os.path.expanduser("~") + "/x", file=sys.stderr); sys.exit(139)
answer = {answer!r}
if name == "claude":
    print(json.dumps(dict(type="result", is_error=False, structured_output=answer, usage=dict(input_tokens=5, cache_read_input_tokens=7, output_tokens=3), modelUsage={{"claude-helper-1": dict(outputTokens=1), "claude-main-2": dict(outputTokens=3)}})))
elif name == "codex":
    pathlib.Path(argv[argv.index("--output-last-message") + 1]).write_text(json.dumps(answer))
    # JSON allows these characters unescaped.
    print(json.dumps(dict(type="item.completed", item=dict(type="agent_message", text="one \\u2028 two \\u0085 three")), ensure_ascii=False))
    print(json.dumps(dict(type="turn.completed", usage=dict(input_tokens=12, output_tokens=3))))
elif name == "cursor-agent":
    print(json.dumps(dict(type="result", is_error=False, result="Here it is:\\n```json\\n" + json.dumps(answer) + "\\n```", usage=dict(inputTokens=12, outputTokens=3))))
elif name == "agy":
    print(json.dumps(dict(event="message", text="one \\u2028 two \\u0085 three"), ensure_ascii=False)); print(json.dumps(dict(event="result", result=dict(status="SUCCESS", structured_output=answer, usage=dict(input_tokens=12, output_tokens=3)))))
else:
    print(json.dumps(dict(response=json.dumps(answer))))
"""


@pytest.fixture
def programs(tmp_path, monkeypatch):
    monkeypatch.setenv("BLUEFOLD_HOME", str(tmp_path / "home"))
    folder = tmp_path / "bin"
    folder.mkdir()
    for a in agents.AGENTS.values():
        p = folder / a["program"]
        p.write_text(FAKE.format(python=sys.executable, folder=str(folder), answer=ANSWER))
        p.chmod(p.stat().st_mode | stat.S_IXUSR)
    monkeypatch.setenv("PATH", str(folder) + os.pathsep + os.environ["PATH"])
    monkeypatch.setenv("CLAUDECODE", "1")
    monkeypatch.setenv("CLAUDE_CODE_ENTRYPOINT", "cli")
    monkeypatch.setenv("CODEX_THREAD_ID", "x")
    monkeypatch.setenv("CODEX_HOME", "/somewhere")
    return folder


def called(programs, name):
    return json.loads((programs / f"{name}.json").read_text())


@pytest.mark.parametrize("id", agents.AGENTS)
def test_one_question(programs, id):
    program = agents.AGENTS[id]["program"]
    said = agents.ask(id, "What next? Do not tell the others", agents.HELLO, model="some-model")
    assert said["answer"] == ANSWER and said["seconds"] >= 0
    if id != "gemini":
        assert (said["inputTokens"], said["outputTokens"]) == (12, 3)
    seen = called(programs, program)
    # The question goes in where no other user of the computer can see it, in an empty folder that is gone afterwards.
    assert "Do not tell the others" in seen["text"] and "Do not tell the others" not in " ".join(seen["argv"]) and "some-model" in seen["argv"]
    assert os.path.basename(seen["cwd"]) == "empty" and not os.path.exists(seen["cwd"])
    assert seen["files"] in ([], ["schema.json"], [".cursor/cli.json"], [".gemini/settings.json"])
    # Yoomi takes out the marks of a session it was started from, and leaves the user's own settings alone.
    assert not {"CLAUDECODE", "CLAUDE_CODE_ENTRYPOINT", "CODEX_THREAD_ID"} & set(seen["env"]) and seen["env"]["CODEX_HOME"] == "/somewhere"


def test_their_own_tools_are_switched_off(programs):
    for id in agents.AGENTS:
        agents.ask(id, "?", agents.HELLO)
    argv = called(programs, "claude")["argv"]
    assert argv[argv.index("--tools") + 1] == "" and "--bare" not in argv and "--dangerously-skip-permissions" not in argv
    argv = called(programs, "codex")["argv"]
    assert argv[argv.index("--sandbox") + 1] == "read-only" and [argv[i + 1] for i, x in enumerate(argv) if x == "--disable"] == ["shell_tool", "view_image"]
    argv = called(programs, "cursor-agent")["argv"]
    assert argv[argv.index("--mode") + 1] == "ask" and "--force" not in argv
    assert "read_file(*)" in called(programs, "agy")["argv"][called(programs, "agy")["argv"].index("--settings") + 1]


def test_who_is_signed_in(programs):
    found = {a["id"]: a for a in api.agents()}
    assert found["claude"]["account"] == "Claude Max plan" and found["claude"]["version"] == "2.1.300" and found["codex"]["account"] == "ChatGPT plan"
    assert all(found[a]["signedIn"] for a in ("claude", "codex", "cursor", "antigravity")) and found["gemini"]["signedIn"] is None
    assert "somebody" not in json.dumps(found)
    (programs / "mood").write_text("out")
    found = {a["id"]: a for a in api.agents()}
    assert not any(found[a]["signedIn"] for a in ("claude", "codex", "cursor", "antigravity"))


def test_check_only_claude_without_revealing_the_profile(programs, monkeypatch):
    monkeypatch.setenv("CLAUDE_CONFIG_DIR", "/private/account-42")
    found, = api.agents(agent="claude")
    assert found["id"] == "claude" and found["signedIn"] is True and found["customConfig"]
    assert "account-42" not in json.dumps(found) and "somebody" not in json.dumps(found)
    monkeypatch.delenv("CLAUDE_CONFIG_DIR")
    assert not api.agents(agent="claude")[0]["customConfig"]


@pytest.mark.parametrize("code, result, expected", [
    (None, b'{"loggedIn":false}', None),
    (-9, b'{"loggedIn":false}', None),
    (0, b'{"loggedIn":false}', None),
    (1, b'{"loggedIn":true}', None),
    (1, b'{"loggedIn":"false"}', None),
    (1, b'{"loggedIn":', None),
    (1, b'{"loggedIn":false,"error":"unavailable"}', None),
    (1, b'{"loggedIn":false}', False),
    (0, b'{"loggedIn":true,"authMethod":"claude.ai"}', True),
])
def test_claude_confirms_a_negative_with_a_complete_status(monkeypatch, code, result, expected):
    # The first check missed the login. Never parse diagnostics on stderr as an account.
    responses = iter([(1, b'{"loggedIn":false}', b''), (code, result, b'{"loggedIn":false}')])
    monkeypatch.setattr(agents.programs, "run", lambda *a, **kw: next(responses))
    assert agents.claude_account("claude")[0] is expected
    assert not list(responses)


@pytest.mark.parametrize("retry, expected", [(True, True), (False, None), (None, None)])
def test_claude_retries_an_inconclusive_status_without_forcing_login(monkeypatch, retry, expected):
    responses = iter([(None, None), (retry, "Claude Max plan" if retry else None)])
    monkeypatch.setattr(agents, "_claude_status", lambda _: next(responses))
    assert agents.claude_account("claude")[0] is expected
    assert not list(responses)


def test_not_installed(monkeypatch):
    monkeypatch.setenv("PATH", "/usr/bin:/bin")
    assert [a["id"] for a in api.agents() if a["installed"] and a["kind"] == "program"] == []
    with pytest.raises(Problem, match="not installed") as e:
        agents.ask("claude", "?", agents.HELLO)
    assert e.value.code == "agent_missing" and e.value.link


@pytest.mark.parametrize("mood, code, text", [("limit", "agent_limit", "reached its limit"), ("expired", "agent_signed_out", "Sign in with: codex login"), ("crash", "agent_failed", "exit code 139")])
def test_what_can_go_wrong(programs, mood, code, text):
    (programs / "mood").write_text(mood)
    with pytest.raises(Problem, match=text) as e:
        agents.ask("codex", "?", agents.HELLO)
    assert e.value.code == code and "somebody@" not in (e.value.detail or "") and os.path.expanduser("~") not in (e.value.detail or "")


def test_it_can_be_ended(programs):
    (programs / "mood").write_text("slow")
    began = time.monotonic()
    with pytest.raises(Problem, match="did not answer"):
        agents.ask("claude", "?", agents.HELLO, seconds=0.5)

    def check():
        if time.monotonic() - began > 1.5:
            raise KeyboardInterrupt

    with pytest.raises(KeyboardInterrupt):
        agents.ask("claude", "?", agents.HELLO, check=check)
    assert time.monotonic() - began < 10


def test_a_helper_that_stays_behind_keeps_nobody_waiting(tmp_path):
    """Some programs start an updater that keeps their output open. Waiting for its end once took more than half an hour."""
    helper = tmp_path / "helper.pid"
    program = f"import subprocess, sys; p = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(30)'], start_new_session=True); open({str(helper)!r}, 'w').write(str(p.pid)); print('1.2.3')"
    began = time.monotonic()
    assert agents.text_of(sys.executable, "-c", program) == (0, "1.2.3\n") and time.monotonic() - began < 5
    os.kill(int(helper.read_text()), 9)
    assert agents.text_of(sys.executable, "-c", "import time; time.sleep(30)", timeout=0.3)[0] is None


def test_agents_of_your_own(tmp_path, monkeypatch):
    home = tmp_path / "home"
    home.mkdir(exist_ok=True)
    monkeypatch.setenv("BLUEFOLD_HOME", str(home))
    (home / "agents.json").write_text(json.dumps({"mine": {"name": "Mine", "command": [sys.executable, "-c", "import sys; assert 'JSON Schema' in sys.stdin.read(); print('Sure! {\"ready\": true} Bye')"]}}))
    assert api.test_agent("mine")["answer"] == ANSWER and [a["name"] for a in api.agents()][-1] == "Mine"
    assert api.test_agent("mine", "some-model")["model"] is None  # its command never hears of a model, so nobody may say that one answered
    (home / "agents.json").write_text(json.dumps({"claude": {"command": ["x"]}}))
    with pytest.raises(Problem, match="needs a name of its own"):
        api.agents()
    (home / "agents.json").write_text("{")
    with pytest.raises(Problem, match="is not JSON"):
        api.agents()


@pytest.mark.skipif(sys.platform != "darwin", reason="only macOS has the command that closes folders")
def test_closed_folders(tmp_path):
    words, complete = agents.fence([tmp_path])
    assert complete and f'(subpath "{os.path.realpath(tmp_path)}")' in words[2]
    words, complete = agents.fence([tmp_path, os.path.expanduser("~")])  # its own sign-in is in there
    assert not complete and len(words) == 3
    assert agents.fence([os.path.expanduser("~")]) == ([], False)


@pytest.mark.parametrize("version", ["0.16", "modern"])
def test_gemini_probes_before_sending_and_only_passes_supported_options(programs, version):
    (programs / "mood").write_text(version)
    assert agents.ask("gemini", "PRIVATE", agents.HELLO, model="some-model")["answer"] == ANSWER
    args = called(programs, "gemini")["argv"]
    assert ("--skip-trust" in args) == (version == "modern")
    assert args[args.index("--output-format") + 1] == "json"
    assert args[args.index("--approval-mode") + 1] == "default"
    assert args[args.index("--extensions") + 1] == "none"
    assert args[args.index("--allowed-mcp-server-names") + 1].startswith("bluefold-none-")
    assert (programs / "gemini-calls").read_text().splitlines() == ["asked"]


@pytest.mark.parametrize("mood,code,message", [
    ("legacy", "agent_incompatible", "Update Gemini CLI"),
    ("unsupported", "agent_incompatible", "Update Gemini CLI"),
    ("noauth", "agent_signed_out", "Terminal"),
    ("network", "agent_network", "connection"),
    ("json-error", "agent_limit", "usage limit"),
    ("malformed", "agent_reply", "unreadable"),
    ("invalid", "agent_failed", "Test the connection"),
    ("plan", "agent_plan", "Google account"),
])
def test_gemini_failures_explain_recovery_without_help_or_private_text(programs, mood, code, message):
    (programs / "mood").write_text(mood)
    with pytest.raises(Problem, match=message) as error:
        agents.ask("gemini", "PRIVATE", agents.HELLO)
    assert error.value.code == code
    if mood == "unsupported":
        assert error.value.detail == "Unsupported option: --skip-trust"
    public = json.dumps(error.value.as_dict())
    assert not any(s in public for s in ("PRIVATE", "substring not found", "Usage: gemini", "--resume"))
    calls = programs / "gemini-calls"
    if mood == "legacy":
        assert not calls.exists()
    else:
        assert calls.read_text().splitlines() == ["asked"]
