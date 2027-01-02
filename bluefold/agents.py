"""Ask a coding agent or a model server to plan a run or review a trace.

A coding agent: Yoomi starts the program you installed, exactly as its maker ships it, and it uses the sign-in you
made there. Yoomi never reads, stores or passes on a login. Each question is one short run of that program: text in,
one JSON answer out. The agent works in an empty folder, its own tools are switched off as far as its program allows,
and on a Mac the system also keeps it out of the project folder.

A model on this computer: Yoomi asks the program that serves it, such as Ollama. No text leaves the computer.

The fixed plan is in plan.py. It needs no model, no sign-in and no internet.
"""

import codecs
import contextlib
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import types
import urllib.error
import urllib.request
from concurrent.futures import Future, ThreadPoolExecutor
from contextvars import ContextVar
from functools import lru_cache
from pathlib import Path
from urllib.parse import urlsplit

from . import agent_accounts, chatgpt, model_servers, programs, spent
from .engine import Problem, models
from .engine.files import digest, home, locked, read_json, write_json

# These mark a session that Yoomi itself may have been started from. With them, some agents refuse to start.
# Settings such as CLAUDE_CONFIG_DIR, CODEX_HOME or an API key are the user's own and stay.
SESSION = re.compile(r"CLAUDECODE|CLAUDE_CODE_(ENTRYPOINT|EXECPATH|SESSION|CHILD|MESSAGING|SSE|EMIT|ARTIFACT|STARTER|ENABLE_BG)\w*|CLAUDE_AGENT_SDK_VERSION|CLAUDE_(PID|EFFORT)|CODEX_(THREAD_ID|SANDBOX\w*)|CURSOR_AGENT")
EMAIL = re.compile(r"[\w.+-]+@[\w-]+(\.[\w-]+)+")
# How hard a model thinks before it answers. Agents have more words, such as Codex's ultra, which hands work to other agents. Those are left out.
LEVELS = ("none", "minimal", "low", "medium", "high", "xhigh", "max")
ROLE = "You plan training runs for a language model. You only see what is in the message, and you answer only with the requested JSON."


_PROFILE = ContextVar("agent_profile", default=None)


def active_profile(id):
    if id not in agent_accounts.SUPPORTED:
        return None
    pinned = _PROFILE.get()
    return pinned if pinned and pinned.agent == id else agent_accounts.current(id)


@contextlib.contextmanager
def account_scope(id, *, profile=None, expected=None):
    """Pin the login for this operation, including child probes. Never change the app's environment."""
    profile = profile or active_profile(id)
    if expected is not None and (not profile or expected != profile.id):
        raise Problem("The active account changed. Check the recipient before sending again.", "account_changed")
    token = _PROFILE.set(profile)
    try:
        yield profile
    finally:
        _PROFILE.reset(token)


def profile_command(command):
    profile = _PROFILE.get()
    return profile.command(list(command)) if profile else command


def text_of(*command, timeout=20):
    """(exit code, everything it printed). None when it did not answer in time."""
    try:
        code, out, errors = programs.run(profile_command(command), seconds=timeout, env=environment(), cwd=tempfile.gettempdir())
    except OSError:
        return None, ""
    return code, (out + errors).decode(errors="replace")


def environment():
    env = {k: v for k, v in os.environ.items() if not SESSION.fullmatch(k) and not k.startswith(model_servers.GPU_ENV_PREFIXES)}
    profile = _PROFILE.get()
    return profile.environment(env) if profile else env


# Who is signed in: (yes, no or None for unknown; which plan or account pays). Never an address or a name.


def _claude_status(path):
    """https://code.claude.com/docs/en/cli-reference (claude auth status)"""
    try:
        code, out, _ = programs.run([path, "auth", "status", "--json"], seconds=8, env=environment(), cwd=tempfile.gettempdir())
        found = json.loads(out)
    except (OSError, ValueError):
        return None, None
    # A timeout can still leave a full JSON object on stdout. Require both signals.
    if not isinstance(found, dict) or found.get("error") or found.get("errors"):
        return None, None
    if code == 1 and found.get("loggedIn") is False:
        return False, None
    if code != 0 or found.get("loggedIn") is not True:
        return None, None
    if found.get("authMethod") == "claude.ai":
        return True, f"Claude {str(found.get('subscriptionType') or '').title()} plan".replace("  ", " ")
    return True, "another cloud account" if found.get("apiProvider") not in (None, "firstParty") else "an API key, billed by use"


_CLAUDE_CHECKS = {}
_CLAUDE_LOCK = threading.Lock()


def claude_account(path, *, fresh=False):
    """Share in-flight checks only. A post-login check supersedes any older probe."""
    env = environment()
    key = (path, env.get("HOME"), env.get("CLAUDE_CONFIG_DIR"))
    with _CLAUDE_LOCK:
        pending = None if fresh else _CLAUDE_CHECKS.get(key)
        if pending is None:
            _CLAUDE_CHECKS[key] = check = Future()
    if pending is not None:
        return pending.result()
    try:
        result = _claude_status(path)
        if result[0] is not True:
            # Retry a missed Keychain read or inconclusive CLI response. Only
            # two definite negatives can clear a plan or trigger a switch.
            time.sleep(0.15)
            retry = _claude_status(path)
            if retry[0] is True or result[0] is False:
                result = retry
        with _CLAUDE_LOCK:
            if _CLAUDE_CHECKS.get(key) is not check:
                result = None, None
        check.set_result(result)
        return result
    except BaseException as exc:
        check.set_exception(exc)
        raise
    finally:
        with _CLAUDE_LOCK:
            if _CLAUDE_CHECKS.get(key) is check:
                del _CLAUDE_CHECKS[key]


def codex_account(path):
    """https://learn.chatgpt.com/docs/developer-commands (codex login status)"""
    _, text = text_of(path, "login", "status")
    if "Not logged in" in text:
        return False, None
    if "Logged in" in text:
        return True, "ChatGPT plan" if "ChatGPT" in text else "an API key, billed by use"
    return None, None


def cursor_account(path):
    _, text = text_of(path, "status")
    if "Not logged in" in text:
        return False, None
    return (True, "an API key" if os.environ.get("CURSOR_API_KEY") else "Cursor account") if "Logged in" in text else (None, None)


def antigravity_account(path):
    """https://antigravity.google/docs/cli/reference (agy login --status): exit code 0 when signed in, 1 when not"""
    code, _ = text_of(path, "login", "--status")
    return {0: (True, "Google account"), 1: (False, None)}.get(code, (None, None))


def unknown_account(path):
    return None, None


# How to ask: a function that gets (program, folder, question, schema, model, effort) and gives (command, what to write to it, how to read the answer).
# Reading gives (answer, tokens in, tokens out, the model that answered if the program names it).
# The question itself always goes in through standard input, because other users of a computer can see a command line.


def claude_ask(path, folder, prompt, schema, model, effort=None, *, role=ROLE):
    """https://code.claude.com/docs/en/headless. Not --bare, which would ignore the user's plan."""
    command = [
        path, "-p", "--output-format", "json", "--json-schema", json.dumps(schema), "--system-prompt", role,
        "--tools", "", "--restricted", "--strict-mcp-config", "--no-session-persistence", *(["--model", model] if model else []), *(["--effort", effort] if effort else []),
    ]  # fmt: skip

    def read(out):
        said = json.loads(out[out.index("{") : out.rindex("}") + 1])
        if said.get("is_error"):
            raise Problem(str(said.get("result") or said.get("subtype")), "agent_failed")
        used = said.get("usage") or {}
        inputs = [used[k] for k in ("input_tokens", "cache_creation_input_tokens", "cache_read_input_tokens") if used.get(k) is not None]
        tokens = sum(inputs) if inputs else None
        models = said.get("modelUsage") or {}  # a small model may have helped, so the one that wrote most is the one that answered
        by = max(models, key=lambda name: models[name].get("outputTokens") or 0, default=None)
        return said.get("structured_output") or found_json(said.get("result")), tokens, used.get("output_tokens"), by

    return command, prompt, read


CODEX_TOOLS = ("shell_tool", "unified_exec", "view_image", "apps", "plugins", "remote_plugin", "browser_use", "browser_use_external", "in_app_browser", "computer_use",
               "image_generation", "multi_agent", "multi_agent_v2", "goals", "hooks", "memories", "sleep_tool", "skill_mcp_dependency_install")  # fmt: skip


def codex_ask(path, folder, prompt, schema, model, effort=None, *, role=ROLE):
    """https://learn.chatgpt.com/docs/non-interactive-mode. Only switches that this version knows are used."""
    known = {line.split()[0] for line in text_of(path, "features", "list")[1].splitlines() if line.strip()}
    (folder / "schema.json").write_text(json.dumps(schema))
    harder = []
    if effort:  # older versions only have the setting
        harder = ["--effort", effort] if "--effort" in text_of(path, "exec", "--help")[1] else ["--config", f'model_reasoning_effort="{effort}"']
    command = [
        path, "exec", "--json", "--ephemeral", "--skip-git-repo-check", "--ignore-user-config", "--ignore-rules", "--sandbox", "read-only", "--web-search", "disabled",
        *(x for name in CODEX_TOOLS if name in known for x in ("--disable", name)),
        "--output-schema", str(folder / "schema.json"), "--output-last-message", str(folder / "answer.json"), *(["--model", model] if model else []), *harder, "-",
    ]  # fmt: skip

    def read(out):
        events = [json.loads(line) for line in out.split("\n") if line.startswith("{")]
        for e in events:
            if e.get("type") in ("turn.failed", "error"):
                raise Problem(str((e.get("error") or e).get("message")), "agent_failed")
        used = next((e.get("usage") or {} for e in reversed(events) if e.get("type") == "turn.completed"), {})
        return found_json((folder / "answer.json").read_text(encoding="utf-8")), used.get("input_tokens"), used.get("output_tokens"), None

    return command, f"{role}\n\n{prompt}", read


def cursor_ask(path, folder, prompt, schema, model, effort=None, *, role=ROLE):
    """`cursor-agent --help`. Its question mode can still read any file, so these rules forbid that as well."""
    (folder / ".cursor").mkdir()
    (folder / ".cursor/cli.json").write_text(json.dumps({"permissions": {"allow": [], "deny": ["Shell(**)", "Read(**)", "Read(/**)", "Write(**)", "WebFetch(*)", "Mcp(*:*)"]}}))
    command = [path, "-p", "--mode", "ask", "--output-format", "json", "--trust", "--workspace", str(folder)]
    if model:  # Cursor keeps a model it is asked for as the user's new default. With a settings folder for this question only, it cannot. The sign-in is elsewhere
        command = ["/usr/bin/env", f"CURSOR_CONFIG_DIR={folder.parent / 'cursor'}", *command, "--model", model]

    def read(out):
        said = json.loads(out[out.index("{") : out.rindex("}") + 1])
        if said.get("is_error"):
            raise Problem(str(said.get("result")), "agent_failed")
        used = said.get("usage") or {}
        return found_json(said.get("result")), used.get("inputTokens"), used.get("outputTokens"), None

    return command, with_schema(prompt, schema, role=role), read


def antigravity_ask(path, folder, prompt, schema, model, effort=None, *, role=ROLE):
    """https://antigravity.google/docs/cli/headless and https://antigravity.google/docs/permissions. `--settings` holds for this run only."""
    deny = [f"{action}(*)" for action in ("read_file", "write_file", "command", "read_url", "execute_url", "download_url", "mcp")]
    command = [
        path, "--input-format", "stream-json", "--output-format", "stream-json", "--mode", "default", "--disable-slash-commands",
        "--json-schema", json.dumps(schema), "--settings", json.dumps({"permissions": {"deny": deny}}), *(["--model", model] if model else []),
    ]  # fmt: skip

    def read(out):
        said = next((e["result"] for e in map(json.loads, (x for x in out.split("\n") if x.startswith("{"))) if e.get("event") == "result"), None)
        if said is None or said.get("status") != "SUCCESS":
            raise Problem(str((said or {}).get("error") or "It ended without an answer"), "agent_failed")
        used = said.get("usage") or {}
        return said.get("structured_output") or found_json(said.get("response")), used.get("input_tokens"), used.get("output_tokens"), None

    return command, json.dumps({"event": "user", "message": {"content": f"{role}\n\n{prompt}"}}) + "\n", read


def _gemini_incompatible(detail):
    return Problem("Yoomi can’t use this version of Gemini CLI. Update Gemini CLI or choose another agent.",
                   "agent_incompatible", detail=detail, link="https://geminicli.com/docs/faq/#how-do-i-update-gemini-cli-to-the-latest-version")


@lru_cache(maxsize=8)
def _gemini_options(path, modified_ns):
    """Probe once per installation/update, before passing the CLI any user text."""
    code, help_text = text_of(path, "--help")
    if code != 0:
        raise Problem("Gemini CLI could not start. Check its installation in Agents.", "agent_failed")
    flags = frozenset(re.findall(r"(?<!\S)--[\w-]+", help_text))
    required = {"--output-format", "--approval-mode"}
    if not required <= flags:
        raise _gemini_incompatible("Missing " + ", ".join(sorted(required - flags)))
    return flags


def gemini_ask(path, folder, prompt, schema, model, effort=None, *, role=ROLE):
    """https://github.com/google-gemini/gemini-cli/blob/main/docs/cli/headless.md and docs/reference/configuration.md (tools.core)"""
    flags = _gemini_options(path, os.stat(path).st_mtime_ns)
    (folder / ".gemini").mkdir()
    (folder / ".gemini/settings.json").write_text(json.dumps({
        "tools": {"core": [], "enableHooks": False, "discoveryCommand": "", "callCommand": ""},
        "experimental": {"codebaseInvestigatorSettings": {"enabled": False}},
        "mcp": {"serverCommand": ""},
    }))
    command = [path, "--output-format", "json", "--approval-mode", "default"]
    # Newer CLIs need trust for our empty temporary directory. 0.16 rejects this flag.
    if "--skip-trust" in flags:
        command.append("--skip-trust")
    if "--extensions" in flags:
        command.extend(["--extensions", "none"])
    if "--allowed-mcp-server-names" in flags:
        # An empty allowlist means all servers in some versions.
        command.extend(["--allowed-mcp-server-names", "bluefold-none-" + os.urandom(12).hex()])
    if model:
        command.extend(["--model", model])
    command.extend(["-p", "Follow the message above."])

    def read(out):
        said = found_json(out)
        if said.get("error") or not isinstance(said.get("response"), str):
            raise Problem("Gemini CLI did not return an answer.", "agent_reply")
        return found_json(said.get("response")), None, None, None

    return command, with_schema(prompt, schema, role=role), read


def _gemini_problem(stdout, stderr, code):
    """Gemini writes flag errors followed by help, or a JSON error on either stream.

    Only expose recognized causes. CLI output can include private passages and paths.
    """
    messages = []
    for stream in (stderr, stdout):
        if not stream.strip():
            continue
        with contextlib.suppress(Problem):
            error = found_json(stream).get("error")
            if error:
                messages.append(str(error))
                continue
        if code:
            messages.append(re.split(r"(?im)^\s*usage:\s*gemini\b", stream, maxsplit=1)[0][:2000])
    reason = "\n".join(messages)
    flag = re.search(r"""(?:unknown|unrecognized|unexpected) (?:arguments?|options?|flags?)[: ]+\s*['"]*(?:--)?([\w-]+)""", reason, re.I)
    if flag:
        option = "--" + flag[1].lstrip("-")
        detail = f"Unsupported option: {option}" if option in {"--skip-trust", "--output-format", "--approval-mode", "--model", "--extensions", "--allowed-mcp-server-names"} else None
        return _gemini_incompatible(detail)
    if re.search(r"UNSUPPORTED_CLIENT|IneligibleTierError", reason, re.I):
        return Problem("This Google account can’t use Gemini CLI. Choose another agent or check your plan in Agents.", "agent_plan")
    if re.search(r"set an auth method|not logged in|please (?:log|sign) in|unauthenticated|invalid api key|api_key_invalid|\b401\b", reason, re.I):
        return Problem("Gemini CLI needs a valid sign-in. Run gemini in Terminal to sign in, then refresh Agents.", "agent_signed_out")
    if ACCOUNT_LIMIT.search(reason) or re.search(r"\b429\b|RESOURCE_EXHAUSTED|too many requests|rate.limit exceeded", reason, re.I):
        return Problem("Gemini CLI reached a usage limit. Wait for it to reset or choose another agent.", "agent_limit")
    if re.search(r"fetch failed|network error|timed? ?out|ENOTFOUND|ECONNRESET|ECONNREFUSED|EAI_AGAIN", reason, re.I):
        return Problem("Gemini CLI couldn’t connect. Check your connection and try again.", "agent_network")
    if not code and not reason:
        return Problem("Gemini CLI returned an unreadable answer. Try again or choose another agent.", "agent_reply")
    return Problem("Gemini CLI stopped before returning an answer. Test the connection in Agents.", "agent_failed",
                   detail=f"Gemini CLI exited with code {code}." if code else None)


AGENTS = {
    "claude": dict(
        name="Claude Code", maker="Anthropic", program="claude", effort=True, account=claude_account, ask=claude_ask, tested="2.1.358",
        plans="Claude Pro, Max or Team plan, or an API key", sign_in="claude auth login", link="https://code.claude.com/docs/en/setup",
    ),
    "codex": dict(
        name="Codex", maker="OpenAI", program="codex", effort=True, account=codex_account, ask=codex_ask, tested="0.180.0",
        plans="ChatGPT plan, or an API key", sign_in="codex login", link="https://learn.chatgpt.com/docs/codex-cli",
    ),
    "cursor": dict(
        name="Cursor", maker="Cursor", program="cursor-agent", account=cursor_account, ask=cursor_ask, tested="2026.12.23",
        plans="Cursor plan", sign_in="cursor-agent login", link="https://cursor.com/cli",
    ),
    "antigravity": dict(
        name="Antigravity", maker="Google", program="agy", account=antigravity_account, ask=antigravity_ask, tested=None,
        plans="Gemini with a free Google account, Google AI Pro or Ultra", sign_in="agy login", link="https://antigravity.google/download",
    ),
    "gemini": dict(
        name="Gemini CLI", maker="Google", program="gemini", account=unknown_account, ask=gemini_ask, tested=None,
        plans="Gemini Code Assist Standard or Enterprise, or an API key", sign_in="gemini", link="https://github.com/google-gemini/gemini-cli",
        note="Since June 2026 it no longer works with Google AI Pro or Ultra. Use Antigravity for those.",
    ),
}  # fmt: skip


# Programs that serve models on this computer. Yoomi never starts them and never downloads a model with them.
FIXED = "fixed"
SERVERS = {
    # https://docs.ollama.com/api/chat (format, num_ctx) and https://docs.ollama.com/api/tags (remote_host)
    "ollama": dict(name="Ollama", maker="Ollama", address="http://127.0.0.1:11434", style="ollama", link="https://ollama.com/download", tested="0.40.26 with qwen3:1.7b"),
    # https://lmstudio.ai/docs/developer/openai-compat/structured-output
    "lmstudio": dict(name="LM Studio", maker="Element Labs", address="http://127.0.0.1:1234/v1", style="openai", link="https://lmstudio.ai/docs/developer/core/server"),
    # https://github.com/ggml-org/llama.cpp/blob/master/tools/server/README.md
    "llamacpp": dict(name="llama.cpp", maker="ggml", address="http://127.0.0.1:9931/v1", style="openai", link="https://github.com/ggml-org/llama.cpp/tree/master/tools/server", tested="1.2.0 with Qwen3 1.7B"),
}


def ollama_address(given):
    """Where Ollama listens when OLLAMA_HOST says so: https://github.com/ollama/ollama/blob/v0.40.26/envconfig/config.go (Host)"""
    with contextlib.suppress(ValueError):
        at = urlsplit(given.strip() if "://" in given else f"http://{given.strip()}")
        if at.hostname or at.port:
            host = "127.0.0.1" if at.hostname in (None, "0.0.0.0", "::") else f"[{at.hostname}]" if ":" in at.hostname else at.hostname
            return f"{at.scheme}://{host}:{at.port or ({'http': 80, 'https': 443}.get(at.scheme) if '://' in given else 11434)}"
    return "http://127.0.0.1:11434"


LONGEST_ANSWER = 8000  # tokens, thinking included, so a small model cannot go on for ever


def local(address):
    return urlsplit(address).hostname in ("127.0.0.1", "localhost", "::1")


class Stay(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *args):
        return None


def _connect(address, body, key, seconds):
    """One request to a model server. A key only goes to this computer or over https, and a redirect is not followed."""
    asked = urllib.request.Request(address, None if body is None else json.dumps(body).encode(), {"Content-Type": "application/json"})
    if body and body.get("stream"):
        asked.add_header("Accept", "application/x-ndjson" if "format" in body else "text/event-stream")
    if key:
        asked.add_unredirected_header("Authorization", f"Bearer {key}")
    direct = [urllib.request.ProxyHandler({})] if local(address) else []
    return urllib.request.build_opener(Stay, *direct).open(asked, timeout=seconds)


def talk(address, body=None, key=None, seconds=2):
    with _connect(address, body, key, seconds) as answer:
        return json.loads(answer.read(20_000_000))


def key_of(a):
    if not a.get("key"):
        return None
    if not local(a["address"]) and urlsplit(a["address"]).scheme != "https":
        raise Problem(f"{a['name']} needs an https address, because a key goes along")
    if not (key := os.environ.get(a["key"], "").strip()):
        raise Problem(f"{a['name']} needs a key. Put it into {a['key']} before you start Yoomi", "agent_signed_out")
    if a.get("managed") and (not key.isascii() or not key.isprintable() or " " in key):
        raise Problem(f"Check the API key in {a['key']} before starting Yoomi", "agent_signed_out")
    return key


def served(a, seconds=2):
    """The names of the models a server has on this computer. Raises OSError or ValueError when it is not there."""
    if a.get("managed"):
        return [a["model"]]  # The user supplied an exact model. No discovery or /models permission needed.
    if a["style"] == "ollama":
        found = [m["name"] for m in talk(a["address"] + "/api/tags", seconds=seconds)["models"] if not m.get("remote_host") and not m.get("remote_model")]
    else:
        found = [m["id"] for m in talk(a["address"] + "/models", key=key_of(a), seconds=seconds)["data"]]
    return [name for name in found if "embed" not in name.lower()]


def ask_server(a, prompt, schema, model, check, seconds, *, role=ROLE, stream=None, images=None):
    """(answer, tokens in, tokens out, model)"""
    from . import model_stream

    name, address = a["name"], a["address"]
    model = model or a.get("model")
    if (local(address) and not a.get("managed")) or not model:
        try:
            have = served(a, 5)
        except (OSError, ValueError, KeyError, TypeError) as e:
            raise Problem(f"{name} is not running" + (" on this computer" if local(address) else ""), "agent_missing", detail=scrub(str(e)), link=a.get("link")) from None
        if not have:
            raise Problem(f"{name} has no model yet. Download one with {name} first", "agent_missing", link=a.get("link"))
        model = model or have[0]
        if model not in have and f"{model}:latest" not in have:
            # Ollama also passes on models that run in its cloud. The text would then leave this computer.
            raise Problem(f"{name} has no model {model} on this computer. It has: {', '.join(have[:20])}", "agent_missing")
    said = [{"role": "system", "content": role}, {"role": "user", "content": with_schema(prompt, schema, role=False)}]
    if a["style"] == "ollama":
        # Its usual limit can be 4,096 tokens, and it cuts longer text without a word: https://docs.ollama.com/context-length
        room = -(-(sum(len(m["content"]) for m in said) // 3 + LONGEST_ANSWER) // 4096) * 4096
        address, body = address + "/api/chat", dict(model=model, messages=said, stream=False, format=schema, options=dict(num_ctx=room, num_predict=LONGEST_ANSWER))
    else:
        form = dict(type="json_schema", json_schema=dict(name="answer", strict=True, schema=schema))
        limit = 256 if a.get("managed") and schema is HELLO else LONGEST_ANSWER
        address, body = address + "/chat/completions", dict(model=model, messages=said, stream=False, max_tokens=limit, response_format=form)
    if images:
        user = said[-1]
        if a["style"] == "ollama":
            user["images"] = [image["content"] for image in images]
        else:
            user["content"] = [dict(type="text", text=user["content"]), *[
                dict(type="image_url", image_url=dict(url=f"data:{image['kind']};base64,{image['content']}")) for image in images
            ]]
    key = key_of(a)
    check()  # A stop may have arrived during model discovery.
    try:
        if stream is not None:
            body["stream"] = True
            if a["style"] != "ollama":
                body["stream_options"] = {"include_usage": True}
            answer, tokens_in, tokens_out = model_stream.receive(
                lambda: _connect(address, body, key, seconds), a["style"], key, stream, check, seconds)
            return answer, tokens_in, tokens_out, model
        found = next(models.aside(types.SimpleNamespace(check=check), lambda: iter([talk(address, body, key, seconds)])))
    except urllib.error.HTTPError as e:
        text = ""
        if not a.get("managed") and stream is None:
            with contextlib.suppress(OSError):
                text = e.read(5000).decode(errors="replace")
        e.close()
        if e.code in (401, 403):
            raise Problem(f"{name} refused the key", "agent_signed_out", detail=scrub(text)) from None
        raise Problem(f"{name} answered with error {e.code}", "agent_limit" if e.code == 429 else "agent_failed", detail=scrub(text)) from None
    except TimeoutError:
        raise Problem(f"{name} did not answer within {round(seconds / 60)} minutes", "agent_failed") from None
    except (OSError, ValueError) as e:
        if a.get("managed") or stream is not None:
            raise Problem(f"Could not reach {name}. Check the base URL, TLS certificate or SSH tunnel.", "agent_failed") from None
        raise Problem(f"{name} could not answer", "agent_failed", detail=scrub(str(e))) from None
    try:
        answer = found_json(model_stream.single_content(found, a["style"]))
        if a["style"] == "ollama":
            return answer, found.get("prompt_eval_count"), found.get("eval_count"), model
        used = found.get("usage") or {}
        tokens_in, tokens_out = used.get("prompt_tokens"), used.get("completion_tokens")
    except (KeyError, TypeError, AttributeError, ValueError, Problem):
        # Provider responses can contain prompts, partial actions or credentials.
        if a.get("managed"):
            raise Problem(f"{name} must return a JSON object in the chat completion. Check structured output support.", "agent_reply") from None
        raise Problem(f"{name} returned an invalid or incomplete reply.", "agent_reply") from None
    if a.get("managed") and schema is HELLO and answer.get("ready") is not True:
        raise Problem("The server answered but did not confirm readiness. Check structured output support.", "agent_reply")
    return answer, tokens_in, tokens_out, model


def own():
    """agents.json in Yoomi's folder can name more of them:

    {"id": {"name": …, "command": [program, …]}} gets the question on standard input and has to print one JSON object.
    {"id": {"name": …, "address": "http://…/v1", "model": …, "key": "NAME_OF_A_VARIABLE"}} is any server that speaks OpenAI's
    chat completions. The key itself is only read from that environment variable, when it is needed.
    """
    try:
        found = read_json(home() / "agents.json", {}) or {}
    except ValueError:
        raise Problem(f"{home() / 'agents.json'} is not JSON") from None
    result = {}
    for id, a in found.items():
        if id not in AGENTS and id not in SERVERS and id != FIXED and isinstance(a, dict) and re.match(r"https?://[^/]", str(a.get("address"))):
            result[id] = dict(name=a.get("name") or id, maker=a.get("maker") or "its maker", address=a["address"].rstrip("/"), style="openai", model=a.get("model"), key=a.get("key"), link=None, own=True)
            continue
        if id in AGENTS or id in SERVERS or id == FIXED or not isinstance(a, dict) or not a.get("command") or not all(isinstance(x, str) for x in a["command"]):
            raise Problem(f"{home() / 'agents.json'}: {id} needs a name of its own, and a command (a list of texts) or an address")

        def ask(path, folder, prompt, schema, model, effort=None, *, role=ROLE, rest=tuple(a["command"][1:])):
            return [path, *rest], with_schema(prompt, schema, role=role), lambda out: (found_json(out), None, None, None)

        result[id] = dict(name=a.get("name") or id, maker=a.get("maker") or "its maker", program=a["command"][0], commandStamp=digest(a["command"]),
                          account=unknown_account, ask=ask, tested=None,
                          plans="set up by you", sign_in=None, link=None, own=True)
    return result


def builtins_and_custom():
    ollama = {**SERVERS["ollama"], "address": ollama_address(os.environ["OLLAMA_HOST"])} if os.environ.get("OLLAMA_HOST", "").strip() else SERVERS["ollama"]
    return {FIXED: dict(name="Fixed plan", maker="Yoomi"), **AGENTS, **SERVERS, "ollama": ollama, **own()}


def every():
    existing, remote = builtins_and_custom(), model_servers.agents()
    if existing.keys() & remote.keys():
        raise Problem("A custom agent ID conflicts with a remote server. Rename it in agents.json.")
    profiles = chatgpt.providers()
    if profiles.keys() & (existing.keys() | remote.keys()):
        raise Problem("A custom agent ID conflicts with a ChatGPT connection.")
    return {**existing, **remote, **profiles}


def add_server(name, address, model, key_env):
    return look(model_servers.add(name, address, model, key_env, builtins_and_custom()))


def forget_server(agent):
    with locked(home() / ".agent-preference.lock"):
        if (preference() or {}).get("agent") == agent:
            raise Problem("Deselect the server before forgetting it")
        model_servers.forget(agent)


def _preference(agent, model, effort):
    def valid(value, limit):
        return isinstance(value, str) and 0 < len(value) <= limit and value.isprintable() and value == value.strip() and not value.startswith("-")

    if not valid(agent, 128) or agent == FIXED:
        raise Problem("Choose an agent or clear the selection")
    if model is not None and not valid(model, 256):
        raise Problem("Choose a model by name")
    if effort is not None and effort not in LEVELS:
        raise Problem(f"The effort must be one of: {', '.join(LEVELS)}")
    return {"agent": agent, "model": model, "effort": effort}


def preference():
    """`earlier` holds what was last chosen for each agent, so that switching back brings its model back.
    Opening the window must never run a program or contact a provider."""
    path = home() / "agent-preference.json"
    if path.is_symlink():
        return None
    try:
        saved = read_json(path)
        if isinstance(saved, dict):
            # Preserve an unavailable selection so the UI can display it without silently falling back.
            choice, earlier = _preference(saved.get("agent"), saved.get("model"), saved.get("effort")), {}
            for id, x in saved["earlier"].items() if isinstance(saved.get("earlier"), dict) else ():
                with contextlib.suppress(Problem, AttributeError, TypeError):
                    old = _preference(id, x.get("model"), x.get("effort"))
                    earlier[id] = {"model": old["model"], "effort": old["effort"]}
            return {**choice, "earlier": earlier}
    except (ValueError, TypeError, Problem):
        return None
    return None


def set_preference(agent, model=None, effort=None):
    """A suggestion for future interactions only. Running jobs keep their original settings."""
    choice = None
    if agent is not None:
        choice = _preference(agent, model, effort)
    elif model is not None or effort is not None:
        raise Problem("Choose an agent before choosing a model")
    path = home() / "agent-preference.json"
    with locked(home() / ".agent-preference.lock"):
        if choice is None:
            path.unlink(missing_ok=True)
        else:
            a = wanted(agent, model, effort)
            if a.get("managed"):
                choice["model"] = model = a["model"]
            choice["earlier"] = {**(preference() or {"earlier": {}})["earlier"], agent: {"model": model, "effort": effort}}
            write_json(path, choice)
            path.chmod(0o600)
    return choice


def known(id):
    every = globals()["every"]()
    if id not in every:
        raise Problem(f"Unknown agent. Choose from: {', '.join(every)}", "not_found")
    return every[id]


def shown(id, a, kind, **more):
    return dict(dict(id=id, name=a["name"], maker=a["maker"], kind=kind, program=None, installed=True, version=None, signedIn=True, account=None, tested=None, plans=None, signIn=None,
                     link=a.get("link"), note=None, offline=True, models=None), **more)  # fmt: skip


def show_server(id, a):
    # Even a loopback SSH tunnel can send prompts off this device.
    try:
        key_of(a)
        note = None
    except Problem as e:
        note = str(e)
    return shown(id, a, "server", managed=True, address=a["address"], models=[a["model"]],
                 offline=False, keyEnv=a["key"], signedIn=False if note else None,
                 note=note, account="your server", plans="a model server")


def look(id):
    """What is on this computer, without asking the agent anything."""
    pinned = _PROFILE.get()
    with account_scope(id) as profile:
        result = _look(id)
        if profile:
            # Discovery may choose a replacement. A job checking the profile
            # it was approved to use must never see another login's status.
            if id == "claude" and not pinned and result["signedIn"] is False:
                from . import choices

                checks = {}
                replacement = choices.rotate(profile, signed_out=True, checks=checks)
                if replacement:
                    result.update(switchedFrom=profile.name, signedIn=True, account=checks[replacement.id][1], customConfig=bool(replacement.directory))
                    profile = replacement
            state = agent_accounts.listing(id)
            if id == "claude" and not pinned and state["active"] != profile.id:
                # Another window or a manual selection won the race.
                with account_scope(id, profile=agent_accounts.current(id)):
                    return look(id)
            result["profile"] = dict(id=profile.id, name=profile.name, count=len(state["accounts"]),
                                     autoSwitch=state["autoSwitch"], signIn=profile.sign_in)
            result["signIn"] = profile.sign_in
        return result


def _look(id):
    a = known(id)
    if id == FIXED:
        return shown(id, a, "plan", account="nobody, it is part of Yoomi", tested="yes", plans="every computer, also without internet",
                     note="No AI. It changes one setting at a time, starting from the best run so far.")  # fmt: skip
    if a.get("chatgpt"):
        return shown(id, a, "server", chatgpt=True, account=a["account"], address=a["address"], offline=False,
                     signedIn=a["connected"], models=list(a["models"]), modelNames=a["models"], plans="ChatGPT plan",
                     note=("Sign in to ChatGPT again." if not a["connected"] else None if a["models"] else "No eligible ChatGPT models. Refresh models to check again."))
    if a.get("managed"):
        return show_server(id, a)
    if "address" in a:
        here = local(a["address"])
        try:
            have, trouble = served(a), None
        except Problem as e:
            have, trouble = None, str(e)
        except (OSError, ValueError, KeyError, TypeError):
            have, trouble = None, None
        return shown(id, a, "server", installed=have is not None, signedIn=False if trouble else True if have is not None else None, models=have, offline=here, address=a["address"], tested=a.get("tested"),
                     account="nobody, the model runs on this computer" if here else "set up by you", plans="a model you downloaded with it" if here else "set up by you",
                     note=trouble or ("It has no model yet" if have == [] else None))  # fmt: skip
    path = shutil.which(a["program"])
    version = signed_in = account = None
    if path:
        try:
            if m := re.search(r"\d+(\.\d+)+[\w.-]*", text_of(path, "--version")[1]) if not a.get("own") else None:
                version = m[0]
            signed_in, account = a["account"](path)
        except Problem as error:
            if error.code != "agent_auth_unknown":
                raise
    if not path or signed_in is False:
        from . import choices

        choices.forget(id)
    result = shown(id, a, "program", program=a["program"], installed=bool(path), version=version, signedIn=signed_in, account=account, tested=a["tested"],
                   plans=a["plans"], signIn=a["sign_in"], note=a.get("note"), offline=False)  # fmt: skip
    if id == "claude":
        result["customConfig"] = bool(active_profile(id).directory)
    return result


def accounts(state, refresh=False):
    """Only an explicit refresh runs CLI checks, with no question or account identifiers."""
    id = state["agent"]
    provider = known(id)
    path = shutil.which(provider["program"]) if refresh else None
    profile = agent_accounts.current(id) if path and id == "claude" and state["autoSwitch"] else None

    def summary(item):
        signed, plan = None, None
        if path:
            with contextlib.suppress(Problem), account_scope(id, profile=agent_accounts.get(id, item["id"])):
                signed, plan = provider["account"](path)
                if signed is False:
                    from . import choices

                    choices.forget(id)
        return item["id"], (signed, plan)

    with ThreadPoolExecutor(3) as pool:
        checks = dict(pool.map(summary, state["accounts"]))
    if profile and profile.id == state["active"] and checks[profile.id][0] is False:
        from . import choices

        replacement = choices.rotate(profile, signed_out=True, checks=checks)
        # Account settings can change while CLI processes are running.
        state = agent_accounts.listing(id)
        if replacement and state["active"] == replacement.id:
            state["switchedFrom"] = profile.name
    rows = []
    for item in state["accounts"]:
        signed, plan = checks.get(item["id"], (None, None))
        rows.append(dict(item, signedIn=signed, account=plan))
    return {**state, "accounts": rows}


def listing():
    with ThreadPoolExecutor(8) as pool:
        return list(pool.map(look, every()))


def with_schema(prompt, schema, role=ROLE):
    return (f"{role}\n\n" if role else "") + f"{prompt}\n\nReply with one JSON object and nothing else. It has to follow this JSON Schema:\n{json.dumps(schema)}"


def found_json(text):
    """The one JSON object in an answer, also when there is other text around it."""
    text = text or ""
    for start in (m.start() for m in re.finditer(r"\{", text)):
        with contextlib.suppress(ValueError):
            value, _ = json.JSONDecoder().raw_decode(text[start:])
            if isinstance(value, dict):
                return value
    raise Problem("The agent did not answer with JSON", "agent_reply", detail=scrub(text[:1500]))


def scrub(text):
    text = text.replace(str(Path.home()), "~")
    return EMAIL.sub("…", text) if "@" in text else text


def fence(folders):
    """(command words that make macOS keep the agent out of these folders, whether that worked for all of them).

    The home folder cannot be closed, because the agent's own sign-in is there. Other systems have no such command.
    """
    every = {os.path.realpath(f) for f in folders}
    closed = sorted(f for f in every if not Path(os.path.realpath(Path.home())).is_relative_to(f))
    if sys.platform != "darwin" or not closed or not Path("/usr/bin/sandbox-exec").exists():
        return [], False
    quoted = " ".join('(subpath "' + f.replace("\\", "\\\\").replace('"', '\\"') + '")' for f in closed)
    return ["/usr/bin/sandbox-exec", "-p", f"(version 1)(allow default)(deny file-read* file-write* {quoted})"], len(closed) == len(every)


LIMITS = re.compile(r"usage limit|rate.?limit|hit your .*limit|quota|out of credits|too many requests", re.I)
# A failed quota lookup or a generic 429 is not proof that another login is needed.
ACCOUNT_LIMIT = re.compile(
    r"\b(?:hit|reached|exceeded) (?:your |the )?(?:usage limit|session limit|weekly limit|quota|limit)\b"
    r"|\b(?:usage limit|quota|session limit|weekly limit) (?:reached|exceeded|exhausted)\b"
    r"|\b(?:out of credits|insufficient_quota|usage_limit_reached)\b|\busage limit[.!]?$",
    re.I,
)
SIGNED_OUT = re.compile(r"not logged in|log ?in to|please (log|sign) ?in|unauthori[sz]ed|authentication|invalid api key|401", re.I)
CLAUDE_AUTH_ERROR = re.compile(r"\b(not logged in|please (?:log|sign) ?in|run /login|login expired|authentication_error|invalid api key|unauthori[sz]ed|401)\b", re.I)


def wanted(id, model=None, effort=None):
    """Whether this agent can be asked for this model and effort. Which ids there are only the agent knows."""
    a = known(id)
    if id == FIXED and (model or effort):
        raise Problem("The fixed plan has no model", "not_supported")
    if model is not None and (not isinstance(model, str) or not model.strip() or model.startswith("-") or not model.isprintable()):
        raise Problem("Choose a model by name")
    if a.get("chatgpt"):
        if not a["connected"]:
            raise Problem("Sign in to ChatGPT in Agents.", "agent_signed_out")
        if model is not None and model not in a["models"]:
            raise Problem("Select an available ChatGPT model.")
    if a.get("managed") and model is not None and model != a["model"]:
        raise Problem("Choose the model configured for this server")
    if effort is not None and effort not in LEVELS:
        raise Problem(f"The effort must be one of: {', '.join(LEVELS)}")
    if effort and not a.get("effort"):
        raise Problem(f"{a['name']} takes no effort" + (". Choose a model with the effort in its name" if id == "cursor" else ""), "not_supported")
    return a


def session_target(agent, model=None, effort=None, account=None):
    """A portable recipient for one turn. Never persist login commands, paths or secrets."""
    choice = _preference(agent, model, effort)
    if account is not None and (agent not in agent_accounts.SUPPORTED or not isinstance(account, str)
                                or not re.fullmatch(r"default|[a-f0-9]{16}", account)):
        raise Problem("Choose a saved account for this agent.")
    return dict(choice, account=account)


def ask(id, prompt, schema, model=None, keep_out=(), check=lambda: None, seconds=600, *, effort=None, role=ROLE, use=None, request_id=None,
        stream=None, images=None, activity=None, account=None, before_send=None):
    """Record usage in spent.py. Call before_send with the resolved target inside the pinned account."""
    # Explicit recipients belong to this request. Their failures must not rotate
    # a different session's default, nor cause a resend to a replacement account.
    if account is not None:
        session_target(id, model, effort, account)
        selected = agent_accounts.get(id, account)
    else:
        selected = None
    with account_scope(id, profile=selected) as profile:
        try:
            return _ask(id, prompt, schema, model, keep_out, check, seconds, effort, role, use, request_id,
                        stream=stream, before_send=before_send,
                        **({"images": images} if images else {}), **({"activity": activity} if activity else {}))
        except Problem as error:
            if selected:
                raise
            if id == "claude" and error.code == "agent_signed_out":
                from . import choices

                choices.switch_after_sign_out(profile)
                raise Problem("Claude Code is not signed in. Open Agents and choose Sign in.", "agent_signed_out", link=error.link) from None
            if profile and error.code == "agent_limit":
                from . import choices

                reset = choices.resets(id, model)
                replacement = choices.rotate(profile, reset)
                message = f"{profile.name} reached its usage limit" if profile.id != "default" else f"Your {known(id)['name']} plan has reached its limit for now"
                if reset:
                    message += f". It resets at {choices.at(reset)}"
                if replacement:
                    message += f". Switched to {replacement.name} for new requests. This request was not repeated."
                raise Problem(message, "agent_limit") from None
            raise


def _ask(id, prompt, schema, model, keep_out, check, seconds, effort, role, use, request_id, *,
         stream=None, images=None, activity=None, before_send=None):
    a = wanted(id, model, effort)
    if before_send:
        # Authorize this exact resolved target. A later settings change cannot redirect the call.
        before_send(a)
    began = time.monotonic()
    profile = active_profile(id)
    tracking = dict(profile=profile.cache_key if profile else None, requested_model=model)
    if images and "address" not in a:
        raise Problem("Choose a vision model on an OpenAI-compatible or Ollama server to send images.", "not_supported")
    if a.get("own") and "address" not in a:
        model = None  # a command of the user's own never hears of it, so nothing here may say that it was used
    try:
        said = question(id, a, prompt, schema, model, keep_out, check, seconds, effort, role, request_id, stream=stream,
                        **({"images": images} if images else {}), **({"activity": activity} if activity else {}))
    except BaseException as e:
        if "address" not in a and isinstance(e, Problem) and e.code in ("agent_missing", "agent_signed_out"):
            from . import choices

            choices.forget(id)
        if getattr(e, "code", "agent_failed") in ("agent_reply", "agent_failed", "agent_network"):  # it may have cost something, also when it was stopped, and nobody said how much
            spent.note(id, a["name"], model, effort, None, None, round(time.monotonic() - began, 1), use, answered=False, **tracking)
        raise
    spent.note(id, a["name"], said["model"], effort, said["inputTokens"], said["outputTokens"], said["seconds"], use, **tracking)
    return said


def question(id, a, prompt, schema, model, keep_out, check, seconds, effort, role, request_id=None, *, stream=None, images=None, activity=None):
    """{answer, inputTokens, outputTokens, seconds, fenced, model}. `check` is called while waiting and may raise to give up.
    `fenced` says whether the system kept the agent out of the folders. It is None for a server, which only gets the text."""
    if id == FIXED:
        raise Problem("The fixed plan answers no questions", "not_supported")
    began = time.monotonic()
    if a.get("chatgpt"):
        answer, tokens_in, tokens_out, by = chatgpt.ask(id, prompt, schema, model, check, seconds, role, stream, images)
        return dict(answer=answer, inputTokens=tokens_in, outputTokens=tokens_out, seconds=round(time.monotonic() - began, 1), fenced=None, model=by)
    if "address" in a:
        answer, tokens_in, tokens_out, by = ask_server(a, prompt, schema, model, check, seconds, role=role, stream=stream, **({"images": images} if images else {}))
        return dict(answer=answer, inputTokens=tokens_in, outputTokens=tokens_out, seconds=round(time.monotonic() - began, 1), fenced=None, model=by)
    path = shutil.which(a["program"])
    if not path:
        raise Problem(f"{a['name']} is not installed on this computer", "agent_missing", link=a["link"])
    with tempfile.TemporaryDirectory(prefix="bluefold-agent-") as place:
        folder = Path(place) / "empty"
        folder.mkdir()
        command, text, read = a["ask"](path, folder, prompt, schema, model, effort, role=role)
        wall, complete = fence(keep_out)
        profile = active_profile(id)
        if wall and profile and profile.directory and any(Path(profile.directory).resolve().is_relative_to(Path(root).resolve()) for root in keep_out):
            raise Problem("Choose a CLI account folder outside the protected project folders in Agents.", "agent_auth_unknown")
        if profile and (request_id is not None or stream is not None):
            from . import steering

            accepted = []
            try:
                answer, tokens_in, tokens_out, by = steering.run(
                    request_id, id, command, text, read, schema, model, effort, folder, wall, environment(), check, seconds, accepted=accepted,
                    stream=stream, activity=activity)
            except Problem as error:
                if error.code == "agent_auth_error" and a["account"](path)[0] is False:
                    raise Problem(f"{a['name']} is not signed in. Check the login in Agents.", "agent_signed_out", link=a["link"]) from None
                # Older Codex cannot isolate dynamic tools. Fall back only before sending any prompt.
                if not isinstance(error, steering.UnsupportedIsolation):
                    raise
                if stream is not None and request_id is not None:
                    raise Problem("Update Codex to use live team instructions. Your request was not sent.", "not_supported") from None
            else:
                return dict(answer=answer, inputTokens=tokens_in, outputTokens=tokens_out, seconds=round(time.monotonic() - began, 1),
                            fenced=complete, model=by or model, **({"steers": accepted} if request_id is not None else {}))
        command = profile_command(command)
        given, out, err = (Path(place) / n for n in ("in.txt", "out.txt", "err.txt"))
        given.write_text(text, encoding="utf-8")
        check()  # Building the command can involve CLI probes.
        with given.open() as i, out.open("w") as o, err.open("w") as e:
            child = subprocess.Popen([*wall, *command], cwd=folder, env=environment(), stdin=i, stdout=o, stderr=e, **programs.SESSION)
        # A custom command writes one JSON object directly to stdout. Read
        # flushed bytes from its existing temporary file so helpers inheriting
        # stdout cannot hold a pipe open, and never preview stderr or event logs.
        custom_stream = stream is not None and a.get("own")
        try:
            with out.open("rb") if custom_stream else contextlib.nullcontext() as source:
                if source:
                    decode = codecs.getincrementaldecoder("utf-8")(errors="replace")
                while child.poll() is None:
                    check()
                    if time.monotonic() - began > seconds:
                        raise Problem(f"{a['name']} did not answer within {round(seconds / 60)} minutes", "agent_failed")
                    if source and (chunk := source.read(65536)) and (piece := decode.decode(chunk)):
                        stream(piece)
                    time.sleep(0.1)
        finally:
            if child.poll() is None:
                programs.end(child)
        said, complaint = (f.read_text(encoding="utf-8", errors="replace") for f in (out, err))
        if custom_stream and child.returncode:
            raise Problem("The command stopped before completing the answer.", "agent_failed")
        if id == "gemini" and child.returncode:
            raise _gemini_problem(said, complaint, child.returncode)
        try:
            answer, tokens_in, tokens_out, by = read(said)
        except (ValueError, KeyError, TypeError, AttributeError, OSError, Problem) as e:
            if id == "gemini":
                raise _gemini_problem(said, complaint, child.returncode) from None
            if custom_stream:
                raise Problem("The command did not return the requested JSON.", "agent_reply") from None
            text = f"{e} {complaint} {said if child.returncode else ''}"
            detail = scrub("\n".join((complaint or said).splitlines()[-8:]))
            if profile and ACCOUNT_LIMIT.search(f"{e} {complaint}".strip()):
                raise Problem("The agent reached its usage limit.", "agent_limit") from None
            if not profile and LIMITS.search(text):
                from . import choices

                again = choices.resets(id, model)
                raise Problem(f"Your {a['name']} plan has reached its limit for now" + (f". It resets at {choices.at(again)}" if again else ""), "agent_limit", detail=scrub(str(e))) from None
            if id == "claude":
                # A rejected request (including a gateway 401) does not tell us
                # whether the CLI still has a login. Never replay the request.
                message = said if child.returncode and not said.lstrip().startswith("{") else ""
                rejected = CLAUDE_AUTH_ERROR.search(f"{e} {complaint} {message}")
                if rejected and claude_account(path)[0] is not False:
                    raise Problem("Claude Code could not authenticate this request. Check the CLI sign-in in Agents.", "agent_failed", detail=detail) from None
            else:
                rejected = SIGNED_OUT.search(text)
            if rejected:
                if profile and profile.id != "default":
                    raise Problem(f"{a['name']} is not signed in. Check the login in Agents.", "agent_signed_out", link=a["link"]) from None
                raise Problem(f"{a['name']} is not signed in" + (f". Sign in with: {a['sign_in']}" if a["sign_in"] else ""), "agent_signed_out", detail=detail, link=a["link"]) from None
            if isinstance(e, Problem) and e.code == "agent_reply":
                raise
            raise Problem(f"{a['name']} could not answer" + (f" (exit code {child.returncode})" if child.returncode else ""), "agent_failed", detail=scrub(str(e)) + "\n" + detail) from None
        if a.get("own") and child.returncode:
            raise Problem("The command stopped before completing the answer.", "agent_failed")
    return dict(answer=answer, inputTokens=tokens_in, outputTokens=tokens_out, seconds=round(time.monotonic() - began, 1), fenced=complete, model=by or model)


HELLO = {"type": "object", "additionalProperties": False, "required": ["ready"], "properties": {"ready": {"type": "boolean"}}}


def test(id, model=None, effort=None):
    """One very small question, to see that the program, the sign-in and the plan work."""
    if id == FIXED:
        return dict(answer=dict(ready=True), inputTokens=None, outputTokens=None, seconds=0.0, fenced=None, model=None)
    return ask(id, "This is a connection test. Answer with ready set to true.", HELLO, model, keep_out=[home()], seconds=120, effort=effort, use="test")
