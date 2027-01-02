"""Send transient answer previews to this window only. No partial reply is a tool input."""

import re
from contextlib import contextmanager
from contextvars import ContextVar

from . import agents
from .agent_preview import CREDENTIAL, first_string, string_fields

_sink = ContextVar("home_stream", default=None)
_ANSWER = re.compile(r'^\s*\{\s*"answer"\s*:\s*(?=")')


@contextmanager
def window(emit):
    # A Python callback belongs to the authenticated HTTP handler. It is never an API argument.
    token = _sink.set(emit)
    try:
        yield
    finally:
        _sink.reset(token)


def preview(check, limit):
    emit = _sink.get()
    if emit is None:
        return None
    raw = sent = ""
    finished = False

    def stream(chunk):
        nonlocal raw, sent, finished
        check()
        if chunk is None:
            if sent:
                emit({"type": "reset"})
            raw = sent = ""
            finished = False
            return
        # Bound work on untrusted output, including escaped Unicode. Never
        # show a fallback dump of the JSON or raw CLI output.
        if finished or len(raw) >= 32768:
            return
        raw += chunk[:32768 - len(raw)]
        text = first_string(raw, _ANSWER)
        if not text or text == sent or re.search(r"[\ud800-\udfff]", text):
            return
        if len(text) > limit or CREDENTIAL.search(text) or not all(c.isprintable() or c in "\t\r\n" for c in text):
            finished = True
            return
        text = agents.scrub(text)
        if text.startswith(sent) and len(text) > len(sent):
            emit({"type": "delta", "text": text[len(sent):]})
            sent = text

    return stream


def sections(check, limit, names):
    """Preview several text fields of one answer, each under its own name."""
    emit = _sink.get()
    if emit is None:
        return None
    raw = ""
    sent = {}
    finished = False

    def stream(chunk):
        nonlocal raw, finished
        check()
        if chunk is None:
            if sent:
                emit({"type": "reset"})
            raw, finished = "", False
            sent.clear()
            return
        if finished or len(raw) >= 32768:
            return
        raw += chunk[:32768 - len(raw)]
        for name, text in string_fields(raw, names).items():
            shown = sent.get(name, "")
            if not text or text == shown or re.search(r"[\ud800-\udfff]", text):
                continue
            if len(text) > limit or CREDENTIAL.search(text) or not all(c.isprintable() or c in "\t\r\n" for c in text):
                finished = True
                return
            text = agents.scrub(text)
            if text.startswith(shown) and len(text) > len(shown):
                emit({"type": "delta", "field": name, "text": text[len(shown):]})
                sent[name] = text

    return stream


def thinking(check):
    """Show that a provider is reasoning, with its own token estimate. No reasoning text arrives here."""
    emit = _sink.get()
    if emit is None:
        return None

    def activity(state, *, usage=None, **_):
        check()
        if state == "analyzing":
            tokens = (usage or {}).get("thinkingTokens")
            emit({"type": "phase", "state": "thinking", **({"tokens": tokens} if tokens else {})})

    return activity


def phase(state):
    if emit := _sink.get():
        emit({"type": "phase", "state": state})


def progress(text):
    """Send a local training milestone without prompts or answers."""
    if emit := _sink.get():
        emit({"type": "delta", "text": text})
