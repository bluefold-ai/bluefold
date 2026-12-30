"""Send one reviewed benchmark request. No discovery calls, redirects, proxies or retries."""

import contextlib
import http.client
import json
import os
import queue
import re
import socket
import subprocess
import tempfile
import threading
import time
from pathlib import Path
from urllib.parse import urlsplit

from . import computers, model_servers, platforms, programs
from .benchmark_metrics import _nonnegative
from .engine import Problem

_MAX_BODY = 2_000_000
_MAX_ANSWER = 64 * 1024  # bytes of UTF-8 per saved answer, independent of the server token counter
_SSH_WAIT = 20
_TIMEOUT = "The model server timed out. A request already sent may still finish on the server."
_UNAVAILABLE = "The model server did not respond correctly. Check the connection, endpoint and TLS settings."


def _credential(variable):
    if not variable:
        return None
    value = os.environ.get(variable, "").strip()
    if not value or not value.isascii() or not value.isprintable() or " " in value:
        raise Problem(f"Set a valid {variable} before starting Yoomi.", "agent_signed_out")
    return value


def _server(key, profile):
    return dict(id=key, transport="server", server=key, computer=None, host=None, port=None,
                address=profile["address"], model=profile["model"], name=profile["name"], keyEnv=profile["key_env"])


def options():
    """Return only saved OpenAI-compatible server profiles. Readiness is a local check."""
    profiles = []
    for key, profile in model_servers.profiles().items():
        try:
            _credential(profile["key_env"])
            ready = True
        except Problem:
            ready = False
        profiles.append(dict(_server(key, profile), ready=ready))
    return profiles


def describe(target, *, require_key=True):
    """Resolve an exact saved destination without probing it. Include identity in the approval."""
    if not isinstance(target, dict):
        raise Problem("Choose a model server or SSH computer.")
    if set(target) == {"server"} and isinstance(target["server"], str):
        key = target["server"]
        profile = model_servers.profiles().get(key)
        if not profile:
            raise Problem("Choose a saved model server.", "not_found")
        result = _server(key, profile)
    elif set(target) - {"keyEnv"} == {"computer", "model", "port"}:
        if platforms.WINDOWS:
            raise Problem("Use WSL 2 for automatic SSH forwarding or choose a saved model server.", "not_supported")
        name, port = target["computer"], target["port"]
        if not isinstance(name, str) or not re.fullmatch(r"[A-Za-z0-9][\w.-]{0,40}", name):
            raise Problem("Choose a saved SSH computer.")
        if type(port) is not int or not 1 <= port <= 65535:
            raise Problem("Enter a model server port from 1 to 65535.")
        saved = computers.known(name)
        host = saved.get("host") if isinstance(saved, dict) else None
        if not isinstance(host, str) or not computers.HOST.fullmatch(host):
            raise Problem("Check the saved SSH host before running a benchmark.")
        address = f"http://127.0.0.1:{port}/v1"
        profile = model_servers._profile(name, address, target["model"], target.get("keyEnv"))
        result = dict(id=f"ssh:{name}:{port}", transport="ssh", server=None, computer=name, host=host, port=port,
                      address=address, model=profile["model"], name=name, keyEnv=profile["key_env"],
                      cards=[dict(name=c["name"], memory=c.get("memory"), driver=c.get("driver"))
                             for c in saved.get("cards", [])])
    else:
        raise Problem("Choose a saved server or a computer, port and model.")
    if require_key:
        _credential(result["keyEnv"])
    return result


@contextlib.contextmanager
def _forward(target):
    # A private Unix socket avoids publishing a local TCP port or racing for a free port.
    # Do not reuse an existing SSH master. This process owns the lifetime of the forward.
    with tempfile.TemporaryDirectory(prefix="bluefold-", dir="/tmp") as folder:
        path = Path(folder) / "model.sock"
        command = ["ssh", *computers.SSH, "-N", "-n", "-S", "none", "-o", "ControlMaster=no",
                   "-o", "ForkAfterAuthentication=no", "-o", "PermitLocalCommand=no", "-o", "ForwardAgent=no",
                   "-o", "ExitOnForwardFailure=yes", "-o", "StrictHostKeyChecking=yes", "-o", "UpdateHostKeys=no",
                   "-L", f"{path}:127.0.0.1:{target['port']}", "--", target["host"]]
        env = {k: v for k, v in os.environ.items() if not k.startswith(model_servers.GPU_ENV_PREFIXES)}
        try:
            child = subprocess.Popen(command, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                                     stderr=subprocess.DEVNULL, env=env, **programs.SESSION)
        except OSError:
            raise Problem("Could not start OpenSSH. Check the SSH installation.", "not_installed") from None
        try:
            end = time.monotonic() + _SSH_WAIT
            while not path.is_socket():
                if child.poll() is not None or time.monotonic() >= end:
                    raise Problem("Could not open the SSH tunnel. Check the saved host, known host key and SSH access.",
                                  "no_internet")
                time.sleep(.04)
            yield str(path), child
        finally:
            if child.poll() is None:
                programs.end(child)


class _Forwarded(http.client.HTTPConnection):
    def __init__(self, path, port, timeout):
        super().__init__("127.0.0.1", port, timeout=timeout)
        self.path = path

    def connect(self):
        self.sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        self.sock.settimeout(self.timeout)
        self.sock.connect(self.path)


def _content(message):
    if (message.get("role", "assistant") != "assistant" or message.get("tool_calls")
            or message.get("function_call") or message.get("refusal")):
        raise ValueError
    return message.get("content")


def _usage(used):
    if used is None:
        return None, None, None
    counts = used.get("prompt_tokens"), used.get("completion_tokens")
    if any(n is not None and (type(n) is not int or n < 0 or n > 10**9) for n in counts):
        raise ValueError
    details = used.get("prompt_tokens_details")
    cached = details.get("cached_tokens") if isinstance(details, dict) else None
    valid = type(cached) is int and counts[0] is not None and 0 <= cached <= counts[0]
    return *counts, cached if valid else None


def _server_timings(metrics):
    """Keep explicitly named measurements only. TTFT cannot isolate prefill or decode."""
    if not isinstance(metrics, dict):
        return {}
    fields = {
        "serverQueueMs": "queue_time_ms",
        "serverTtftMs": "time_to_first_token_ms",
        "prefillMs": "prefill_time_ms",
        "decodeMs": "decode_time_ms",
        "serverMeanItlMs": "mean_itl_ms",
        "serverTokensPerSecond": "tokens_per_second",
    }
    readings = {name: value for name, key in fields.items() if _nonnegative(value := metrics.get(key))}
    # vLLM's per-request metrics call the first-to-last output interval generation_time_ms.
    if "decodeMs" not in readings and _nonnegative(value := metrics.get("generation_time_ms")):
        readings["decodeMs"] = value
    return readings


def _answer(answer, finish, key, counts):
    if not isinstance(answer, str) or finish not in ("stop", "length") or len(answer.encode("utf-8")) > _MAX_ANSWER:
        raise ValueError
    if key and (f"Bearer {key}" in answer or len(key) >= 8 and key in answer):
        raise ValueError
    result = dict(response=answer, inputTokens=counts[0], outputTokens=counts[1], capped=finish == "length")
    if counts[2] is not None:
        result["cachedTokens"] = counts[2]
    return result


def _reply(raw, key):
    try:
        result = json.loads(raw.decode("utf-8"))
        choices = result["choices"]
        if not isinstance(choices, list) or len(choices) != 1 or result.get("error"):
            raise ValueError
        choice = choices[0]
        answer = _answer(_content(choice["message"]), choice["finish_reason"], key, _usage(result.get("usage")))
        return answer | _server_timings(result.get("metrics"))
    except (ValueError, AttributeError, KeyError, TypeError, RecursionError):
        raise Problem("The server returned an invalid chat completion. Check support for non-streaming text replies.",
                      "agent_reply") from None


def _events(response):
    """Read complete SSE events without waiting for the whole response or buffering an unbounded line."""
    if response.headers.get_content_type() != "text/event-stream":
        raise ValueError
    remaining = _MAX_BODY
    data = []
    while True:
        raw = response.readline(remaining + 1)
        remaining -= len(raw)
        if remaining < 0 or not raw.endswith(b"\n"):
            raise ValueError
        line = raw.decode("utf-8").rstrip("\r\n")
        if not line:
            if data:
                yield "\n".join(data)
                data.clear()
            continue
        field, _, value = line.partition(":")
        if field == "data":
            data.append(value.removeprefix(" "))
        elif field == "event" and value.strip() == "error":
            raise ValueError
        elif field not in ("", "event", "id", "retry"):
            raise ValueError


def _stream_reply(response, key, started):
    """Time nonempty visible text deltas only. A delta can contain multiple tokens."""
    fragments = []
    size = 0
    first = last = longest = finish = None
    final_metrics = None
    counts = _usage(None)
    try:
        for payload in _events(response):
            if payload == "[DONE]":
                return dict(_answer("".join(fragments), finish, key, counts), ttftMs=first,
                            textChunks=len(fragments), lastTextMs=last, maxTextGapMs=longest,
                            **_server_timings(final_metrics))
            event = json.loads(payload)
            choices = event["choices"]
            if not isinstance(choices, list) or event.get("error"):
                raise ValueError
            # Only the last usage chunk before [DONE] can report timings for the whole request.
            final_metrics = None
            if event.get("usage") is not None:
                counts = _usage(event["usage"])
                final_metrics = event.get("metrics")
                if not choices:  # The final usage event has no delta.
                    if finish is None:
                        raise ValueError
                    continue
            if len(choices) != 1 or finish is not None:
                raise ValueError
            choice = choices[0]
            finish = choice.get("finish_reason")
            if choice.get("index", 0) != 0 or finish not in (None, "stop", "length"):
                raise ValueError
            text = _content(choice["delta"])
            if text is None or text == "":
                continue
            if not isinstance(text, str):
                raise ValueError
            now = (time.monotonic() - started) * 1000
            if last is None:
                first = now
            else:
                longest = max(longest or 0.0, now - last)
            last = now
            size += len(text.encode("utf-8"))
            if size > _MAX_ANSWER:
                raise ValueError
            fragments.append(text)
    except (ValueError, AttributeError, KeyError, TypeError, RecursionError):
        raise Problem("Invalid or incomplete streaming reply. Check support for streaming text and usage, "
                      "or disable streaming and review the requests again.", "agent_reply") from None


def _post(url, path, body, key, timeout, stream=False):
    """A fresh direct connection for each request. Bound total time even on a slow trickle."""
    started = time.monotonic()
    deadline = started + timeout
    headers = {"Content-Type": "application/json"}
    if stream:
        headers["Accept"] = "text/event-stream"
    if key:
        headers["Authorization"] = f"Bearer {key}"
    result = queue.Queue()
    expired = threading.Event()
    connected = []

    def send():
        try:
            cls = http.client.HTTPSConnection if url.scheme == "https" else http.client.HTTPConnection
            conn = _Forwarded(path, url.port, timeout) if path else cls(url.hostname, url.port, timeout=timeout)
            with contextlib.closing(conn):
                conn.connect()
                connected.append(conn.sock)
                if expired.is_set() or time.monotonic() >= deadline:
                    return
                conn.request("POST", url.path + "/chat/completions", body, headers)
                with conn.getresponse() as response:
                    if response.status != 200:
                        code = {401: "agent_signed_out", 403: "agent_signed_out", 429: "agent_limit"}.get(response.status, "agent_failed")
                        raise Problem(f"The model server returned HTTP {response.status}.", code)
                    if stream:
                        result.put(_stream_reply(response, key, started))
                        return
                    raw = response.read(_MAX_BODY + 1)
                    if len(raw) > _MAX_BODY or response.length:
                        raise Problem("The server returned an oversized or incomplete response.", "agent_reply")
                    result.put(_reply(raw, key))
        except Problem as problem:
            result.put(problem)
        except TimeoutError:
            result.put(Problem(_TIMEOUT, "agent_failed"))
        except (http.client.HTTPException, OSError, ValueError, OverflowError):
            result.put(Problem(_UNAVAILABLE, "agent_failed"))

    threading.Thread(target=send, daemon=True).start()
    try:
        reply = result.get(timeout=max(0, deadline - time.monotonic()))
    except queue.Empty:
        expired.set()
        if connected:
            with contextlib.suppress(OSError):
                connected[0].shutdown(socket.SHUT_RDWR)
        raise Problem(_TIMEOUT, "agent_failed") from None
    if isinstance(reply, Problem):
        raise reply from None
    return reply


@contextlib.contextmanager
def open_target(frozen):
    """Open one destination for a batch, checking the reviewed address again before any I/O."""
    if not isinstance(frozen, dict):
        raise Problem("Review the target before starting the benchmark.")
    requested = ({"server": frozen.get("server")} if frozen.get("transport") == "server" else
                 {k: frozen.get(k) for k in ("computer", "port", "model", "keyEnv")})
    target = describe(requested)
    if target != frozen:
        raise Problem("The benchmark target changed. Review the connection again.", "not_ready")
    url = urlsplit(target["address"])
    key = _credential(target["keyEnv"])
    active = True
    with _forward(target) if target["transport"] == "ssh" else contextlib.nullcontext((None, None)) as (path, process):
        def chat(messages, max_tokens, temperature, timeout, stream=False):
            if not active or process and process.poll() is not None:
                raise Problem("The benchmark connection is closed.", "no_internet")
            if (not isinstance(messages, list) or not messages or any(
                not isinstance(m, dict) or set(m) != {"role", "content"} or m["role"] not in ("system", "user", "assistant")
                or not isinstance(m["content"], str) for m in messages
            )):
                raise Problem("Use text chat messages for this benchmark.")
            if (type(max_tokens) is not int or not 1 <= max_tokens <= 4096 or type(temperature) not in (int, float)
                    or not 0 <= temperature <= 2 or type(timeout) is not int or not 5 <= timeout <= 120):
                raise Problem("Check the benchmark token, temperature and timeout limits.")
            if type(stream) is not bool:
                raise Problem("Choose whether to measure streaming responses.")
            request = dict(model=target["model"], messages=messages, stream=stream, max_tokens=max_tokens,
                           temperature=temperature)
            if stream:
                request["stream_options"] = {"include_usage": True}
            body = json.dumps(request).encode()
            if len(body) > _MAX_BODY:
                raise Problem("The benchmark input is too large.")
            return _post(url, path, body, key, timeout, stream)

        try:
            yield chat
        finally:
            active = False
