"""Models, plan usage and the count of our own questions. The stand-ins answer in the words of the real programs, with made-up accounts."""

import contextlib
import datetime
import json
import os
import stat
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import pytest

from bluefold import agents, api, choices, cli, platforms, programs, spent
from bluefold.engine import Problem, tasks
from bluefold.engine.files import home

from .test_agents import called
from .test_agents import programs as programs_  # noqa: F401 - the five stand-ins

SECRET = ("somebody@example.com", "acct-123", "Some Company", "my-own-skill")
CLAUDE = {
    "models": dict(type="control_response", response=dict(subtype="success", request_id="models", response=dict(
        account=dict(email="somebody@example.com", organization="Some Company", subscriptionType="Claude Max"),
        models=[
            dict(value="default", resolvedModel="claude-big-2", displayName="Default (recommended)", description="Big 2"),
            dict(value="big", resolvedModel="claude-big-2", displayName="Big 2", description="For complex work", supportedEffortLevels=["low", "medium", "high", "xhigh", "max"]),
            dict(value="claude-small-1", resolvedModel="claude-small-1", displayName="Small 1", description="Fast", overflow=True),
        ]))),
    "usage": dict(type="control_response", response=dict(subtype="success", request_id="usage", response=dict(
        subscription_type="max", rate_limits_available=True, behaviors=dict(skills=[dict(name="my-own-skill")]),
        rate_limits=dict(five_hour=dict(utilization=99), limits=[
            dict(kind="session", percent=16, resets_at="2026-12-26T23:50:00+00:00"), dict(kind="weekly_all", percent=41.26, resets_at="2026-12-29T12:00:00+00:00"),
            dict(kind="weekly_scoped", percent=100, resets_at=None, scope=dict(model=dict(display_name="Big"))), dict(kind="something_new", percent=5)])))),
}  # fmt: skip
CODEX = {
    "0": dict(id=0, result=dict(codexHome="/Users/someone")),
    "1": dict(id=1, result=dict(data=[
        dict(id="x", model="gpt-9-sun", displayName="GPT-9-Sun", description="The large one", isDefault=True, hidden=False, defaultReasoningEffort="medium",
             supportedReasoningEfforts=[dict(reasoningEffort=e) for e in ("high", "low", "medium", "ultra", "persistent")]),
        dict(id="y", model="gpt-8", displayName="GPT-8", hidden=True)])),
    # On some plans the first window is the week, and there is no second one.
    "2": dict(id=2, result=dict(accountId="acct-123", rateLimits=dict(limitId="codex", planType="pro", primary=dict(usedPercent=17, windowDurationMins=10079, resetsAt=1798848088), secondary=None),
                                rateLimitsByLimitId=dict(codex=dict(limitId="codex", primary=dict(usedPercent=17, windowDurationMins=10079)), other=dict(limitId="other", limitName="Small one", primary=dict(usedPercent=3, windowDurationMins=300))))),
}  # fmt: skip
CURSOR = """Available models

auto - Auto (default)
sun-5-low - Sun 5 Low
sun-5-high - Sun 5
sun-5-low-fast - Sun 5 Low Fast\u200b\u200b
sun-5-extra-high-fast - Sun 5 Extra High Fast
moon-1-medium - Moon 1 Medium
star-2 - Star 2
star-2-xhigh - Star 2 Extra High

Tip: use --model <id> to switch.
"""


def say(folder, **said):
    (folder / "said.json").write_text(json.dumps(said))


def asked(folder):
    """What the stand-ins were asked since the last look, without the greeting."""
    path = folder / "asked.txt"
    found = path.read_text().splitlines() if path.exists() else []
    path.unlink(missing_ok=True)
    return [x for x in found if x not in ("codex initialize", "codex initialized")]


def later(id, part, seconds):
    """As if what an agent said about one part was that much older."""
    id = choices.cache_key(id)
    path = home() / "agent-choices.json"
    kept = json.loads(path.read_text())
    kept[id][f"{part}At"] = (datetime.datetime.fromisoformat(kept[id][f"{part}At"]) - datetime.timedelta(seconds=seconds)).isoformat(timespec="seconds")
    path.write_text(json.dumps(kept))


def clean(found):
    text = json.dumps(found) + "".join(p.read_text() for p in home().glob("agent-choices.json"))
    assert not any(x in text for x in SECRET) and "/Users/" not in text
    return found


def test_claude(programs_):  # noqa: F811
    say(programs_, **CLAUDE)
    found = clean(api.agent_choices("claude", refresh="all"))
    big, small = found["models"]
    assert (big["id"], big["name"], big["default"], big["older"], [e["level"] for e in big["efforts"]]) == ("claude-big-2", "Big 2", True, False, ["low", "medium", "high", "xhigh", "max"])
    assert (small["id"], small["older"], small["efforts"], found["usual"]) == ("claude-small-1", True, [], "Big 2")
    assert found["usage"]["plan"] == "Claude Max" and [(w["name"], w["usedPercent"], w["resetsAt"]) for w in found["usage"]["windows"]] == [
        ("5 hours", 16, "2026-12-26T23:50:00+00:00"), ("Week", 41.3, "2026-12-29T12:00:00+00:00"), ("Week, Big", 100, None)]  # fmt: skip
    assert [w["models"] for w in found["usage"]["windows"]] == [None, None, ["claude-big-2"]]
    seen = json.loads((programs_ / "talk.json").read_text())
    assert "CLAUDECODE" not in seen["env"] and "--restricted" in seen["argv"] and "--no-session-persistence" in seen["argv"]


def test_claude_with_a_key_or_an_older_version(programs_):  # noqa: F811
    usage = lambda **more: dict(type="control_response", response=dict(subtype="success", request_id="usage", response=more))  # noqa: E731
    say(programs_, models=CLAUDE["models"], usage=usage(subscription_type=None, rate_limits_available=False, rate_limits=None))
    found = api.agent_choices("claude", refresh="all")
    assert found["usage"] is None and "billed by use" in found["usageNote"] and found["models"]
    say(programs_, models=CLAUDE["models"], usage=usage(subscription_type="pro", rate_limits=dict(five_hour=dict(utilization=20, resets_at="2026-12-26T23:50:00Z"), seven_day=None)))
    assert [(w["name"], w["usedPercent"]) for w in api.agent_choices("claude", refresh="all")["usage"]["windows"]] == [("5 hours", 20)]
    # A version that does not know the second message still tells its models.
    say(programs_, models=CLAUDE["models"], usage=dict(type="control_response", response=dict(subtype="error", request_id="usage", error="Unsupported")))
    found = api.agent_choices("claude", refresh="all")
    assert found["models"] and found["usage"] is None and "did not report how much" in found["usageNote"]


def test_codex(programs_):  # noqa: F811
    say(programs_, **CODEX)
    found = clean(api.agent_choices("codex", refresh="all"))
    assert [(m["id"], m["default"], m["effort"], [e["level"] for e in m["efforts"]]) for m in found["models"]] == [("gpt-9-sun", True, "medium", ["low", "medium", "high"])]
    assert [(w["name"], w["usedPercent"]) for w in found["usage"]["windows"]] == [("Week", 17), ("5 hours, Small one", 3)]
    assert found["usage"]["windows"][0]["resetsAt"] == "2027-01-02T00:01:28+00:00" and found["usage"]["plan"] == "ChatGPT"
    say(programs_, **{**CODEX, "2": dict(id=2, error=dict(code=-32600, message="chatgpt authentication required to read rate limits, not an API key"))})
    found = api.agent_choices("codex", refresh="all")
    assert found["models"] and found["usage"] is None and "billed by use" in found["usageNote"]


def test_cursor(programs_):  # noqa: F811
    say(programs_, models=CURSOR, about=json.dumps(dict(model="Sun 5 Max", subscriptionTier="Pro", userEmail="somebody@example.com")))
    found = clean(api.agent_choices("cursor", refresh="all"))
    # One row for each model. The one that Cursor names without a level is what it takes by itself.
    assert [(m["id"], m["name"], m["effort"], [(e["level"], e["model"]) for e in m["efforts"]]) for m in found["models"]] == [
        ("auto", "Auto", None, []), ("sun-5-high", "Sun 5", "high", [("low", "sun-5-low"), ("high", "sun-5-high")]),
        ("sun-5-low-fast", "Sun 5 Fast", "low", [("low", "sun-5-low-fast"), ("xhigh", "sun-5-extra-high-fast")]), ("moon-1-medium", "Moon 1", None, []), ("star-2", "Star 2", None, [("xhigh", "star-2-xhigh")])]  # fmt: skip
    assert found["usual"] == "Sun 5 Max" and found["usage"] == dict(plan="Cursor Pro", windows=[]) and found["usageLink"]


def test_antigravity(programs_, monkeypatch):  # noqa: F811
    usage = dict(status="SUCCESS", command=dict(name="usage", data=dict(groups=[dict(name="Gemini", buckets=[
        dict(window="5h", remaining_fraction=0.75, reset_time="2026-12-26T23:50:00Z"), dict(window="weekly", remaining_fraction=0, reset_time="1970-01-01T00:00:00Z"), dict(window="5h", remaining_fraction=1, disabled=True)])])))  # fmt: skip
    say(programs_, models="gemini-1\tGem 1 (High)\nother-2\tGem 2\n", usage=json.dumps(usage))
    found = api.agent_choices("antigravity", refresh="all")  # the stand-in is 1.2.3, and that one would spend a question on it
    assert [m["name"] for m in found["models"]] == ["Gem 1 (High)", "Gem 2"] and found["usage"] is None and "1.5.22" in found["usageNote"]
    program = programs_ / "agy"
    program.write_text(program.read_text().replace('"1.2.3"', '"1.5.30"'))
    assert [(w["name"], w["usedPercent"], w["resetsAt"], w["models"]) for w in api.agent_choices("antigravity", refresh="all")["usage"]["windows"]] == [
        ("5 hours, Gemini", 25, "2026-12-26T23:50:00+00:00", ["gemini-1"]), ("Week, Gemini", 100, None, ["gemini-1"])]  # fmt: skip


def test_nothing_is_asked_unless_it_is_wanted(programs_, monkeypatch):  # noqa: F811
    say(programs_, **CLAUDE)
    started = []
    with monkeypatch.context() as m:
        m.setattr(agents, "text_of", lambda *a, **kw: started.append(a))
        m.setattr(programs, "converse", lambda *a, **kw: started.append(a))
        assert api.agent_choices("claude") is None
    first = api.agent_choices("claude", refresh="all")
    with monkeypatch.context() as m:  # neither for what was said last, nor when that is still new
        m.setattr(agents, "text_of", lambda *a, **kw: started.append(a))
        m.setattr(programs, "converse", lambda *a, **kw: started.append(a))
        assert api.agent_choices("claude") == api.agent_choices("claude", refresh="old") == first and api.agent_choices("codex") is None
    assert not started and stat.S_IMODE((home() / "agent-choices.json").stat().st_mode) == 0o600
    for damaged in ("{ damaged", "[]", json.dumps(dict(claude=dict(models=[])))):  # it is only a copy
        (home() / "agent-choices.json").write_text(damaged)
        assert api.agent_choices("claude") is None and api.agent_choices("claude", refresh="old")["models"]
    with pytest.raises(Problem, match="must be one of"):
        api.agent_choices("claude", refresh="now")


def test_models_and_usage_have_their_own_age(programs_):  # noqa: F811
    say(programs_, **CLAUDE, **CODEX)
    both = dict(claude=["claude initialize", "claude get_usage"], codex=["codex model/list", "codex account/rateLimits/read"])
    for id, (models, usage) in both.items():
        assert api.agent_choices(id, refresh="old")["models"] and asked(programs_) == [models, usage]
        later(id, "usage", 200)
        api.agent_choices(id, refresh="old")
        assert asked(programs_) == []
        first = api.agent_choices(id, refresh="usage")  # after a question of ours, whatever its age
        assert asked(programs_) == [usage] and first["models"] and [w["models"] for w in first["usage"]["windows"]][0] is None
        later(id, "usage", 400)
        found = api.agent_choices(id, refresh="old")
        assert asked(programs_) == [usage] and found["usageAt"] >= first["usageAt"] and found["modelsAt"] == first["modelsAt"]
        later(id, "models", 25 * 3600)
        assert api.agent_choices(id, refresh="old")["modelsAt"] >= first["modelsAt"] and asked(programs_) == [models, usage]
        later(id, "models", -3600)  # a clock that was set back
        api.agent_choices(id, refresh="old")
        assert asked(programs_) == [models, usage]
        program = programs_ / agents.AGENTS[id]["program"]
        program.write_text(program.read_text() + "\n")  # another version can have other models
        api.agent_choices(id, refresh="old")
        assert asked(programs_) == [models, usage]


def test_cursor_is_not_asked_again_after_every_question(programs_, monkeypatch):  # noqa: F811
    say(programs_, models=CURSOR, about=json.dumps(dict(subscriptionTier="Pro")))
    first = api.agent_choices("cursor", refresh="old")
    later("cursor", "usage", 3600)
    with monkeypatch.context() as m:
        m.setattr(agents, "text_of", lambda *a, **kw: pytest.fail("It says nothing about usage, so there is nothing to ask"))
        assert api.agent_choices("cursor", refresh="usage")["usage"] == api.agent_choices("cursor", refresh="old")["usage"] == first["usage"]
    later("cursor", "models", 25 * 3600)
    say(programs_, models=CURSOR.replace("Moon 1", "Moon 2"))
    found = api.agent_choices("cursor", refresh="old")
    assert "Moon 2" in [m["name"] for m in found["models"]] and found["usage"] is None and found["usageLink"]


def test_two_parts_of_the_window_ask_once(programs_, monkeypatch):  # noqa: F811
    say(programs_, **CODEX)
    real = choices.ASK["codex"]
    monkeypatch.setitem(choices.ASK, "codex", lambda *a: time.sleep(0.5) or real(*a))
    with ThreadPoolExecutor(3) as pool:
        first, *others = pool.map(lambda _: api.agent_choices("codex", refresh="all"), range(3))
    assert first["models"] and others == [first, first] and asked(programs_) == ["codex model/list", "codex account/rateLimits/read"]


def test_concurrent_claude_login_checks_share_only_the_pending_result(monkeypatch):
    started = threading.Event()
    waiting = threading.Event()
    calls = []

    class Pending(agents.Future):
        def result(self):
            waiting.set()
            return super().result()

    def probe(path):
        calls.append(path)
        started.set()
        assert waiting.wait(5)
        return True, "Claude Max plan"

    monkeypatch.setattr(agents, "Future", Pending)
    monkeypatch.setattr(agents, "_claude_status", probe)
    with ThreadPoolExecutor(2) as pool:
        first = pool.submit(agents.claude_account, "claude")
        assert started.wait(5)
        assert agents.claude_account("claude") == first.result() == (True, "Claude Max plan")
    assert calls == ["claude"]
    assert agents.claude_account("claude")[0] is True and len(calls) == 2


def test_claude_browser_authorization_supersedes_an_older_status_check(monkeypatch):
    started, finished = threading.Event(), threading.Event()

    def probe(_):
        if threading.current_thread() is threading.main_thread():
            return True, "Claude Max plan"
        started.set()
        assert finished.wait(5)
        return False, None

    monkeypatch.setattr(agents, "_claude_status", probe)
    with ThreadPoolExecutor(1) as pool:
        old = pool.submit(agents.claude_account, "claude")
        assert started.wait(5)
        try:
            assert agents.claude_account("claude", fresh=True) == (True, "Claude Max plan")
        finally:
            finished.set()
        assert old.result() == (None, None)


def test_an_agent_that_says_nothing(programs_, monkeypatch):  # noqa: F811
    monkeypatch.setattr(choices, "SECONDS", 0.5)
    (programs_ / "mood").write_text("silent")
    say(programs_, **CODEX)
    began = time.monotonic()
    for id in ("claude", "codex"):
        found = api.agent_choices(id, refresh="all")
        assert (found["models"], found["usage"], found["usual"]) == ([], None, None) and "You can type the ID" in found["modelsNote"] and "did not report how much" in found["usageNote"]
    assert time.monotonic() - began < 10
    (programs_ / "mood").write_text("")
    monkeypatch.setattr(choices, "SECONDS", 30)
    for broken, name in (("1", "models"), ("2", "usage")):  # one half that is written in a new way leaves the other half alone
        say(programs_, **{**CODEX, broken: dict(id=int(broken), result=dict(data="nonsense", rateLimits="nonsense"))})
        keep = {k: v for k, v in api.agent_choices("codex", refresh="all").items() if k in ("models", "usage")}
        assert (bool(keep["models"]), bool(keep["usage"])) == (name == "usage", name == "models")
        (home() / "agent-choices.json").unlink()
    say(programs_, **CODEX)
    first = api.agent_choices("codex", refresh="all")
    say(programs_)  # an earlier list is better than none, but an earlier percentage is not
    monkeypatch.setattr(choices, "SECONDS", 0.5)
    found = api.agent_choices("codex", refresh="all")
    assert found["models"] == first["models"] and found["modelsNote"] is None and found["usage"] is None and "did not report how much" in found["usageNote"]


def test_discovery_forgets_only_a_signed_out_program(programs_, monkeypatch):  # noqa: F811
    say(programs_, **CLAUDE, **CODEX)
    first = api.agent_choices("claude", refresh="all")
    other = api.agent_choices("codex", refresh="all")
    preference = api.set_agent_preference("claude", "big")
    asked(programs_)
    with monkeypatch.context() as m:
        m.setattr(agents.programs, "run", lambda *a, **kw: (None, b'{"loggedIn":false}', b''))
        assert agents.look("claude")["signedIn"] is None
        with pytest.raises(Problem) as error:
            api.agent_choices("claude", refresh="usage")
        assert error.value.code == "agent_auth_unknown"
        assert api.agent_choices("claude") == first
    (programs_ / "mood").write_text("out")
    assert agents.look("claude")["signedIn"] is False
    assert "claude" not in choices.kept() and api.agent_choices("claude") is None
    assert api.agent_choices("codex") == other and api.agent_preference() == preference
    assert not asked(programs_)
    (programs_ / "mood").write_text("")
    assert api.agent_choices("claude", refresh="old")["models"] and asked(programs_) == ["claude initialize", "claude get_usage"]


@pytest.mark.parametrize("via", ["discovery", "choices", "question"])
def test_missing_program_forgets_its_choices(programs_, monkeypatch, via):  # noqa: F811
    say(programs_, **CODEX)
    api.agent_choices("codex", refresh="all")
    monkeypatch.setenv("PATH", str(programs_))
    (programs_ / "codex").unlink()
    if via == "discovery":
        assert not agents.look("codex")["installed"]
    else:
        with pytest.raises(Problem) as error:
            if via == "choices":
                api.agent_choices("codex", refresh="old")
            else:
                agents.ask("codex", "?", agents.HELLO)
        assert error.value.code == "agent_missing"
    assert "codex" not in choices.kept() and api.agent_choices("codex") is None


def test_rejected_question_forgets_choices_but_ordinary_errors_do_not(programs_):  # noqa: F811
    say(programs_, **CODEX)
    first = api.agent_choices("codex", refresh="all")
    for mood, code in (("crash", "agent_failed"), ("expired", "agent_signed_out")):
        (programs_ / "mood").write_text(mood)
        with pytest.raises(Problem) as error:
            agents.ask("codex", "?", agents.HELLO)
        assert error.value.code == code
        assert api.agent_choices("codex") == (first if mood == "crash" else None)
    assert "codex" not in choices.kept()


def test_claude_request_errors_are_not_proof_of_sign_out(programs_):  # noqa: F811
    say(programs_, **CLAUDE)
    first = api.agent_choices("claude", refresh="all")
    for mood in ("timeout", "expired", "signed-out"):
        (programs_ / "mood").write_text(mood)
        with pytest.raises(Problem) as error:
            agents.ask("claude", "?", agents.HELLO)
        signed_out = mood == "signed-out"
        assert error.value.code == ("agent_signed_out" if signed_out else "agent_failed")
        assert api.agent_choices("claude") == (None if signed_out else first)


def test_a_late_refresh_cannot_restore_the_signed_out_plan(programs_, monkeypatch):  # noqa: F811
    say(programs_, **CODEX)
    api.agent_choices("codex", refresh="all")
    original = choices.ASK["codex"]

    def during_refresh(*args):
        answer = original(*args)
        (programs_ / "mood").write_text("out")
        assert agents.look("codex")["signedIn"] is False
        return answer

    monkeypatch.setitem(choices.ASK, "codex", during_refresh)
    assert api.agent_choices("codex", refresh="all") is None
    assert "codex" not in choices.kept()


@pytest.mark.parametrize("busy", [False, True])
def test_a_locked_cache_cannot_hide_sign_out(programs_, monkeypatch, busy):  # noqa: F811
    say(programs_, **CLAUDE)
    api.agent_choices("claude", refresh="all")
    (programs_ / "mood").write_text("out")

    def unavailable(path, wait=None):
        assert wait == 0
        if busy:
            return contextlib.nullcontext(None)
        raise OSError("read only")

    monkeypatch.setattr(choices, "locked", unavailable)
    with pytest.raises(Problem) as error:
        api.agent_choices("claude", refresh="all")
    assert error.value.code == "agent_signed_out" and api.agent_choices("claude") is None


def test_who_cannot_be_asked(programs_, monkeypatch):  # noqa: F811
    say(programs_, **CLAUDE)
    api.agent_choices("claude", refresh="all")
    (programs_ / "mood").write_text("out")
    with pytest.raises(Problem, match="not signed in"):
        api.agent_choices("claude", refresh="all")
    assert api.agent_choices("claude") is None  # the next one to sign in can have another plan
    for id in ("fixed", "nobody"):
        with pytest.raises(Problem):
            api.agent_choices(id)
    found = api.agent_choices("gemini")
    assert found["models"] == [] and "type the ID" in found["modelsNote"] and found["usage"] is None and found["takesModel"]
    (home() / "agents.json").write_text(json.dumps(dict(mine=dict(name="My own", command=["my-program"]))))
    found = api.agent_choices("mine", refresh="old")
    assert not found["takesModel"] and "chooses its model itself" in found["modelsNote"]
    with monkeypatch.context() as m:
        m.setattr(platforms, "WINDOWS", True)
        assert api.agent_choices("gemini") and api.agent_choices("claude") is None
        with pytest.raises(Problem, match="WSL2"):
            api.agent_choices("claude", refresh="old")
    monkeypatch.setenv("PATH", "/usr/bin:/bin")
    with pytest.raises(Problem, match="not installed"):
        api.agent_choices("codex", refresh="old")


def test_a_server(monkeypatch, tmp_path):
    monkeypatch.setenv("BLUEFOLD_HOME", str(tmp_path))
    monkeypatch.delenv("OLLAMA_HOST", raising=False)
    monkeypatch.setattr(agents, "served", lambda a, seconds: ["qwen3:4b", "gemma3:1b"])
    assert api.agent_choices("ollama") is None
    found = api.agent_choices("ollama", refresh="old")
    assert [m["id"] for m in found["models"]] == ["qwen3:4b", "gemma3:1b"] and found["usual"] == "qwen3:4b" and "no plan to use up" in found["usageNote"]
    with monkeypatch.context() as m:
        m.setattr(agents, "ask_server", lambda *a, **kw: (_ for _ in ()).throw(Problem("Bad key", "agent_signed_out")))
        with pytest.raises(Problem, match="Bad key"):
            agents.ask("ollama", "?", agents.HELLO)
        assert api.agent_choices("ollama") == found
    monkeypatch.setattr(agents, "served", lambda a, seconds: [])  # what it has can change at any time
    found = api.agent_choices("ollama", refresh="old")
    assert found["models"] == [] and "no model yet" in found["modelsNote"]
    monkeypatch.setattr(agents, "served", lambda a, seconds: (_ for _ in ()).throw(OSError("refused")))
    with pytest.raises(Problem, match="Ollama is not running"):
        api.agent_choices("ollama", refresh="old")


def test_a_program_that_leaves_at_once_or_stays(tmp_path):
    talk = lambda code, enough, seconds=20: programs.converse([sys.executable, "-c", code], [dict(a=1), dict(b=2)], enough, seconds, cwd=tmp_path)  # noqa: E731
    assert talk("print('gone')", lambda out: False).strip() == "gone"
    began = time.monotonic()
    code = "import subprocess, sys, time; p = subprocess.Popen(['sleep', '30']); print(p.pid); print(sys.stdin.readline(), end='', flush=True); time.sleep(30)"
    pid, line = talk(code, lambda out: '"a"' in out).split("\n")[:2]
    assert json.loads(line) == dict(a=1) and time.monotonic() - began < 10
    time.sleep(0.2)
    assert subprocess.run(["ps", "-o", "stat=", "-p", pid], capture_output=True, text=True).stdout.strip()[:1] in ("", "Z")  # what it started is gone as well


def test_claude_usage_check_allows_cleanup_after_eof(programs_):  # noqa: F811
    say(programs_, **CLAUDE)
    assert api.agent_choices("claude", refresh="all")["models"]
    assert (programs_ / "finished").exists()


def test_effort(programs_):  # noqa: F811
    said = agents.ask("claude", "?", agents.HELLO, effort="low")
    argv = called(programs_, "claude")["argv"]
    assert argv[argv.index("--effort") + 1] == "low" and "--model" not in argv and said["model"] == "claude-main-2"
    assert agents.ask("codex", "?", agents.HELLO, model="gpt-9", effort="high")["model"] == "gpt-9"
    argv = called(programs_, "codex")["argv"]
    assert argv[argv.index("--effort") + 1] == "high" and argv[-1] == "-"
    (programs_ / "mood").write_text("old")
    agents.ask("codex", "?", agents.HELLO, effort="high")
    argv = called(programs_, "codex")["argv"]
    assert "--effort" not in argv and argv[argv.index("--config") + 1] == 'model_reasoning_effort="high"'
    for id, options, text in (("claude", dict(effort="ultra"), "must be one of"), ("cursor", dict(effort="low"), "effort in its name"), ("gemini", dict(effort="low"), "takes no effort"), ("claude", dict(model="--tools"), "Choose a model by name")):
        with pytest.raises(Problem, match=text):
            agents.ask(id, "?", agents.HELLO, **options)


def test_cursor_does_not_keep_our_model_as_the_users_own(programs_):  # noqa: F811
    agents.ask("cursor", "?", agents.HELLO, model="sun-5-low")
    seen = called(programs_, "cursor-agent")
    assert os.path.realpath(os.path.dirname(seen["env"]["CURSOR_CONFIG_DIR"])) == os.path.realpath(os.path.dirname(seen["cwd"])) and seen["argv"][-2:] == ["--model", "sun-5-low"]
    agents.ask("cursor", "?", agents.HELLO)
    assert "CURSOR_CONFIG_DIR" not in called(programs_, "cursor-agent")["env"]  # without one, the user's own choice counts


def test_in_the_terminal(programs_, capsys):  # noqa: F811
    def said(*words):
        assert cli.main(["agents", *words]) == 0
        return capsys.readouterr().out

    say(programs_, **CLAUDE)
    assert "No requests from Loopomi" in said("usage")
    agents.ask("claude", "?", agents.HELLO, use="review")
    out = said("models", "claude")
    assert "Big 2 (default)" in out and "low, medium, high, xhigh, max" in out and "--agent claude --model ID --effort LEVEL" in out
    out = said("usage", "claude")
    assert "Claude Max plan" in out and f"16% used, resets at {choices.at('2026-12-26T23:50:00+00:00')}" in out and "100% used\n" in out
    assert "claude-main-2" in out and "12 in, 3 out" in out
    found = json.loads(said("usage", "claude", "--json"))
    assert found["plan"]["usage"]["plan"] == "Claude Max" and found["bluefold"]["agents"][0]["uses"][0]["use"] == "review"
    say(programs_, models=CURSOR, about=json.dumps(dict(model="Sun 5 Max", subscriptionTier="Pro")))
    assert "Each effort has an id of its own" in said("models", "cursor") and "https://cursor.com/dashboard" in said("usage", "cursor")
    assert "type the ID" in said("models", "gemini") and "does not report" in said("usage", "gemini")
    assert cli.main(["agents", "models"]) == 1 and "Which agent" in capsys.readouterr().err


def test_a_limit_for_one_model():
    models = [dict(id="claude-big-2", default=True), dict(id="claude-small-1", default=False)]
    whole, big = (choices.window("Week", 100, models=m) for m in (None, ["claude-big-2"]))
    assert all(choices.counts(whole, model, models) for model in (None, "claude-small-1", "other"))
    assert [choices.counts(big, model, models) for model in (None, "claude-big-2", "big", "claude-small-1", "other")] == [True, True, True, False, False]
    assert not choices.counts(big, None, [])


def test_when_a_limit_ends(programs_):  # noqa: F811
    full = json.loads(json.dumps(CODEX))
    full["1"]["result"]["data"][1].update(displayName="Small one", hidden=False)  # it has a limit of its own, and that one ends later
    full["2"]["result"]["rateLimits"]["primary"]["usedPercent"] = 100
    full["2"]["result"]["rateLimitsByLimitId"]["other"]["primary"].update(usedPercent=100, resetsAt=1798948088)
    (programs_ / "mood").write_text("limit")
    say(programs_, **full)
    with pytest.raises(Problem, match="reached its limit for now. It resets at ") as e:
        agents.ask("codex", "?", agents.HELLO)
    assert e.value.code == "agent_limit" and choices.at("2027-01-02T00:01:28+00:00") in str(e.value)
    with pytest.raises(Problem, match="It resets at ") as e:
        agents.ask("codex", "?", agents.HELLO, model="gpt-8")
    assert choices.at("2027-01-03T03:48:08+00:00") in str(e.value)
    say(programs_, **CODEX)
    with pytest.raises(Problem, match="limit for now$"):  # no window is full, so nobody knows
        agents.ask("codex", "?", agents.HELLO)


def test_our_own_questions_are_counted(programs_):  # noqa: F811
    assert api.agent_questions() == dict(days=30, agents=[])
    for id, model in (("claude", None), ("claude", None), ("codex", "gpt-9"), ("codex", None), ("gemini", None)):
        agents.ask(id, "What next?", agents.HELLO, model=model)
    found = {a["agent"]: a for a in api.agent_questions()["agents"]}
    assert (found["claude"]["questions"], found["claude"]["inputTokens"], found["claude"]["outputTokens"], found["claude"]["models"][0]["model"]) == (2, 24, 6, "claude-main-2")
    assert {m["model"]: m["questions"] for m in found["codex"]["models"]} == {"gpt-9": 1, None: 1} and (found["gemini"]["questions"], found["gemini"]["uncounted"]) == (1, 1)
    (programs_ / "mood").write_text("crash")
    with pytest.raises(Problem):
        agents.ask("claude", "?", agents.HELLO)
    assert next(a for a in api.agent_questions()["agents"] if a["agent"] == "claude")["uncounted"] == 1
    (programs_ / "mood").write_text("slow")
    asked_at = time.monotonic()
    with pytest.raises(tasks.Cancelled):  # one that was stopped may have cost something as well
        agents.ask("claude", "?", agents.HELLO, use="improve", check=lambda: (_ for _ in ()).throw(tasks.Cancelled) if time.monotonic() - asked_at > 0.5 else None)
    claude = next(a for a in api.agent_questions()["agents"] if a["agent"] == "claude")
    assert (claude["questions"], claude["uncounted"]) == (4, 2) and {u["use"]: u["questions"] for u in claude["uses"]} == {None: 3, "improve": 1}
    rows = (home() / "agent-questions.jsonl").read_text()
    assert "What next?" not in rows
    (home() / "agent-questions.jsonl").write_text(rows + '{"at": "2')  # the computer went off in the middle of a line
    assert len(api.agent_questions()["agents"]) == 3
    (home() / "agent-questions.jsonl").write_text(rows.replace(rows[8:12], "2020"))  # older than the days that are asked for
    assert api.agent_questions()["agents"] == [] and len(api.agent_questions(days=36500)["agents"]) == 3
    with pytest.MonkeyPatch.context() as m:  # a count that cannot be written costs no answer
        m.setattr(spent, "locked", lambda *a: (_ for _ in ()).throw(OSError("full")))
        (programs_ / "mood").write_text("")
        assert agents.ask("claude", "?", agents.HELLO)["answer"] == {"ready": True}
