"""Validate model server responses. Only assistant content can reach a streaming preview."""

import json
import time
from http.client import HTTPException
from types import SimpleNamespace

from .benchmark_transport import _content, _events, _usage
from .engine import Problem, models

_MAX_BODY = 2_000_000
_MAX_TEXT = 128 * 1024


def _openai(response):
    """One assistant choice, its optional usage event, then a complete SSE terminator."""
    finished = False
    usage = None
    for payload in _events(response):
        if payload == "[DONE]":
            if not finished:
                raise ValueError
            yield _usage(usage)[:2]
            return
        event = json.loads(payload)
        choices = event["choices"]
        if event.get("error") or not isinstance(choices, list):
            raise ValueError
        if event.get("usage") is not None:
            usage = event["usage"]
            if not choices and finished:
                continue
        if finished or len(choices) != 1:
            raise ValueError
        choice = choices[0]
        if choice.get("index", 0) != 0 or choice.get("finish_reason") not in (None, "stop"):
            raise ValueError
        finished = choice.get("finish_reason") == "stop"
        yield _content(choice["delta"])


def _responses(response):
    for payload in _events(response):
        event = json.loads(payload)
        kind = event["type"]
        if kind == "response.output_text.delta":
            yield event["delta"]
        elif kind == "response.completed":
            result = event["response"]
            if result.get("status") != "completed" or result.get("error"):
                raise ValueError
            usage = result.get("usage") or {}
            yield _usage(dict(prompt_tokens=usage.get("input_tokens"), completion_tokens=usage.get("output_tokens")))[:2]
            return
        elif kind in ("error", "response.failed", "response.incomplete", "response.refusal.delta"):
            raise ValueError


def _ollama(response):
    remaining = _MAX_BODY
    while remaining:
        raw = response.readline(remaining + 1)
        remaining -= len(raw)
        if not raw or remaining < 0:
            raise ValueError
        if not raw.strip():
            continue
        event = json.loads(raw)
        if event.get("error") or type(event["done"]) is not bool or event.get("done_reason") not in (None, "stop"):
            raise ValueError
        yield _content(event.get("message", {}))
        if event["done"]:
            yield _ollama_usage(event)
            return
    raise ValueError


def _ollama_usage(event):
    return _usage(dict(prompt_tokens=event.get("prompt_eval_count"), completion_tokens=event.get("eval_count")))[:2]


def single_content(reply, style):
    """Validate one complete assistant response before reading any action from it.

    Some compatible servers omit completion fields. An explicit truncation or
    refusal invalidates the whole response even when the content is valid JSON.
    """
    if reply.get("error"):
        raise ValueError
    if style == "ollama":
        if reply.get("done", True) is not True or reply.get("done_reason") not in (None, "stop"):
            raise ValueError
        message = reply["message"]
    else:
        choice, = reply["choices"]
        if choice.get("index", 0) != 0 or choice.get("finish_reason") not in (None, "stop"):
            raise ValueError
        message = choice["message"]
    text = _content(message)
    if not isinstance(text, str):
        raise ValueError
    return text


def _single(response, style):
    """Some local providers ignore stream=True. Accept their one response without a retry."""
    raw = response.read(_MAX_BODY + 1)
    if len(raw) > _MAX_BODY:
        raise ValueError
    reply = json.loads(raw)
    yield single_content(reply, style)
    yield _ollama_usage(reply) if style == "ollama" else _usage(reply.get("usage"))[:2]


def _reply(response, style, key):
    mime = response.headers.get_content_type()
    if style == "responses":
        frames = _responses(response)
    elif mime == "text/event-stream" and style == "openai":
        frames = _openai(response)
    elif mime in ("application/x-ndjson", "application/ndjson") and style == "ollama":
        frames = _ollama(response)
    else:
        frames = _single(response, style)
    pieces = []
    size = 0
    pending = ""
    # Short local placeholders such as "a" also occur in ordinary JSON.
    secret = key if not key or len(key) >= 8 else "Bearer " + key
    # Match the key as it would be written inside a JSON string.
    protected = json.dumps(secret, ensure_ascii=False)[1:-1] if secret else ""
    withheld = False
    for frame in frames:
        if isinstance(frame, tuple):
            text = "".join(pieces).strip()
            # A few compatible servers wrap a structured answer in one code
            # block. Accept that complete object, without previewing wrappers.
            if text.startswith(("```json\n", "```\n")) and text.endswith("```"):
                text = text.split("\n", 1)[1][:-3]
            answer = json.loads(text)
            if not isinstance(answer, dict) or protected and protected in json.dumps(answer, ensure_ascii=False):
                raise ValueError
            if pending:
                yield pending
            yield (answer, *frame)
            return
        if frame is None or frame == "":
            continue
        if not isinstance(frame, str):
            raise ValueError
        size += len(frame.encode())
        if size > _MAX_TEXT:
            raise ValueError
        pieces.append(frame)
        # A server can echo its authorization value even across delta boundaries.
        if withheld:
            continue
        pending += frame
        if protected:
            # A noncanonical escape can disguise any character of a key. Keep a
            # trailing backslash until we know the escape, even across frames.
            # For ambiguous encodings show only the checked final result.
            if "\\u" in pending or "\\/" in pending:
                withheld = True
                pending = ""
                continue
            if pending.endswith("\\"):
                continue
            if protected in pending:
                raise ValueError
            cut = pending.find(protected[0], max(0, len(pending) - len(protected) + 1))
            while cut >= 0 and not protected.startswith(pending[cut:]):
                cut = pending.find(protected[0], cut + 1)
            if cut >= 0:
                if cut:
                    yield pending[:cut]
                pending = pending[cut:]
                continue
        yield pending
        pending = ""
    raise ValueError


def receive(connect, style, key, stream, check, seconds):
    """Keep all callbacks on the waiting thread, including when a silent peer outlives cancellation."""
    deadline = time.monotonic() + seconds

    def poll():
        check()
        if time.monotonic() >= deadline:
            raise TimeoutError

    def work():
        try:
            with connect() as response:
                yield from _reply(response, style, key)
        except (HTTPException, ValueError, AttributeError, KeyError, TypeError, RecursionError):
            # Malformed provider messages can contain private prompts or credentials.
            raise Problem("The model server returned an invalid or incomplete streaming reply.", "agent_reply") from None

    for frame in models.aside(SimpleNamespace(check=poll), work):
        poll()
        if isinstance(frame, tuple):
            return frame
        stream(frame)
