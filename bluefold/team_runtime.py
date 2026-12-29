"""One independently addressed provider turn for a Bluefold team worker.

The worker owns the event log and the inbox. Only the CLI can acknowledge a
steer. Never send a task to a different account, even after a quota failure.
"""

import json
import re
import time
from pathlib import Path
from uuid import uuid4

from . import agent_accounts, agents, steering
from .engine import Problem
from .engine.files import digest


def binding(profile):
    """Identify a saved profile without reading its credentials.

    Revision belongs to the whole provider. Selecting a new default or adding
    another login must not redirect or invalidate an existing team.
    """
    folder = Path(profile.directory) if profile.directory else Path.home() / f".{profile.agent}"
    return digest([profile.agent, profile.id, profile.name, str(folder.resolve()), profile.managed])


_MESSAGE = re.compile(r'^\s*\{\s*"message"\s*:\s*(?=")')
_PREVIEW_LIMIT = 16_384
_CREDENTIAL = re.compile(
    r"(?i)\b(?:sk-|gh[pousr]_|github_pat_|xox[baprs]-|AKIA[A-Z0-9]{16}|bearer\s|eyJ[\w-]+\.)"
    r"|(?:api[ _-]?key|secret|password|token|authorization)\s*['\"]?\s*[:=]|-----BEGIN .*PRIVATE KEY"
)


def _preview(raw):
    """Decode just the first JSON string field, never partial edits or tool data."""
    prefix = _MESSAGE.match(raw)
    if not prefix:
        return ""
    try:
        text, _ = json.JSONDecoder().raw_decode(raw, prefix.end())
    except ValueError:
        # A chunk may end half way through an escape, a surrogate pair, or
        # a credential. Wait until we have a complete word before displaying.
        try:
            text = json.loads(raw[prefix.end():] + '"')
        except ValueError:
            return ""
        # An unfinished Latin word can be an API key. East Asian text
        # generally has no spaces and can safely stream between characters.
        text = re.sub(r"(?<![\x21-\x7e])[\x21-\x7e]+$", "", text)
    return text


class _Live:
    def __init__(self, emit, pending):
        self.request = uuid4().hex
        self.emit = emit or (lambda event: None)
        self.pending = pending
        self.receipt = self.inflight = self.ready = None
        self.seen = set()
        self.raw = self.sent = ""
        self.next_frame = self.next_poll = 0
        self.dirty = False

    def status(self, text, ready=False):
        self.ready = ready
        self.emit(dict(type="status", text=text, canSteer=ready))

    def confirm(self):
        if self.receipt and self.receipt.done():
            accepted = self.receipt.result()
            self.receipt = None
            if accepted:
                self.raw = self.sent = ""
                self.dirty = False
            self.emit(dict(type="steer", id=self.inflight, accepted=accepted))

    def poll(self):
        self.confirm()
        self.flush()
        state = steering.status(self.request)
        if state["state"] != "running":
            return
        if state["canSteer"] != self.ready:
            self.status("Working" if state["canSteer"] else "Delivering instruction", state["canSteer"])
        if not self.ready or not self.pending or time.monotonic() < self.next_poll:
            return
        self.next_poll = time.monotonic() + 0.12
        if (item := self.pending()) and item["id"] not in self.seen:
            self.inflight = item["id"]
            self.seen.add(self.inflight)
            self.dirty = False
            self.receipt = steering.submit(self.request, item["text"])
            self.status("Delivering instruction")

    def stream(self, chunk):
        self.confirm()  # An acknowledgement and a new draft can arrive in one read.
        if chunk is None:
            self.raw = ""
            self.dirty = False
            return
        if self.receipt and not self.receipt.done():
            return  # Claude may still be completing a superseded answer.
        # Keep preview costs bounded even for large generated patches.
        if len(self.raw) >= _PREVIEW_LIMIT:
            return
        self.raw += chunk[:_PREVIEW_LIMIT - len(self.raw)]
        self.dirty = True
        self.flush()

    def flush(self):
        if self.dirty and time.monotonic() >= self.next_frame:
            self.next_frame = time.monotonic() + 0.08
            self.dirty = False
            self.preview(_preview(self.raw))

    def preview(self, text):
        # A provider may restart its answer after a steer. A divergent draft
        # cannot safely be appended. The worker replaces it with the final answer.
        if not isinstance(text, str) or len(text) > _PREVIEW_LIMIT or _CREDENTIAL.search(text) or re.search(r"[\ud800-\udfff]", text):
            return
        text = agents.scrub(text)
        if text.startswith(self.sent) and len(text) > len(self.sent):
            self.emit(dict(type="delta", text=text[len(self.sent):]))
            self.sent = text


def invoke(profile, prompt, schema, role, model=None, effort=None, check=lambda: None, emit=None, pending=None, keep_out=(), seconds=600):
    """Run a pinned, tool-free turn. Poll a nonblocking inbox for {id, text}."""
    check()
    agent = profile.agent
    try:
        selected = agent_accounts.get(agent, profile.id)
    except Problem as error:
        if error.code != "not_found":
            raise
        selected = None
    if not selected or binding(selected) != binding(profile):
        raise Problem("The selected account changed. Check it in Agents before sending again.", "account_changed")
    agents._preference(agent, model, effort)
    live = _Live(emit, pending)

    def poll():
        check()
        live.poll()

    live.status(f"Starting {agents.known(agent)['name']}")
    try:
        with agents.account_scope(agent, profile=selected):
            # Use the normal sandbox, accounting and provider protocols, but
            # bypass ask's global account rotation for this explicit recipient.
            result = agents._ask(agent, prompt, schema, model, keep_out, poll, seconds, effort, role, "code", live.request, stream=live.stream)
        if not isinstance(result["answer"], dict):
            raise Problem("The agent did not return the requested JSON.", "agent_reply")
        live.confirm()
        live.preview(result["answer"].get("message"))
        return result
    finally:
        live.confirm()
        if live.ready:
            live.status("Finishing")
