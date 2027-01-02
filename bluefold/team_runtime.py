"""One independently addressed provider turn for a Yoomi team worker.

The worker owns the event log and the inbox. Only the CLI can acknowledge a
steer. Never send a task to a different account, even after a quota failure.
"""

import re
import time
from pathlib import Path
from uuid import uuid4

from . import agent_accounts, agents, steering
from .agent_preview import CREDENTIAL, first_string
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


def _preview(raw):
    return first_string(raw, _MESSAGE)


_PHASES = {
    "connected": "Waiting for a response",
    "retry": "Provider retrying request",
    "compacting": "Compacting context",
    "analyzing": "Analyzing request",
    "responding": "Receiving response",
    "structured": "Receiving structured reply",
    "awaiting_receipt": "Previous reply finished",
}


def _retry_label(retry):
    reason = {"rate_limit": "Rate limited", "overloaded": "Provider overloaded",
              "server": "Provider error", "connection": "Connection interrupted"}.get(retry.get("kind"))
    text = reason + " · Retrying" if reason else _PHASES["retry"]
    if "attempt" in retry:
        text += f" · Attempt {retry['attempt']}"
        if "limit" in retry:
            text += f" of {retry['limit']}"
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
        self.reason, self.next_signal = "Starting agent", 0

    def activity(self, phase, *, usage=None, scope=None, retry=None):
        self.confirm()
        if phase == "usage":
            self.emit(dict(type="usage", usage=dict(usage, scope=scope)))
            return
        if retry is not None:
            self.status(_retry_label(retry), self.ready, retry.get("delayMs"))
            return
        if phase == "sent":
            self.emit(dict(type="sent", id=self.inflight))
            return
        # A quiet CLI produces no heartbeat. Throttle genuine deltas so long
        # answers do not lock and rewrite the team session for every token.
        text = _PHASES[phase]
        if self.reason != text or time.monotonic() >= self.next_signal:
            self.next_signal = time.monotonic() + 2
            self.status(text, self.ready)

    def status(self, text, ready=False, delay=None):
        self.ready, self.reason = ready, text
        event = dict(type="status", text=text, canSteer=ready)
        if delay:
            event["retryAtMs"] = round(time.time() * 1000) + delay
        self.emit(event)

    def confirm(self):
        if self.receipt and self.receipt.done():
            accepted = self.receipt.result()
            self.receipt = None
            if accepted:
                self.raw = self.sent = ""
                self.dirty = False
            self.emit(dict(type="steer", id=self.inflight, accepted=accepted))
            if accepted:
                self.status("Waiting for updated response")

    def poll(self):
        self.confirm()
        self.flush()
        state = steering.status(self.request)
        if state["state"] != "running":
            return
        if state["canSteer"] != self.ready:
            self.availability(state["canSteer"])
        if not self.ready or not self.pending or time.monotonic() < self.next_poll:
            return
        self.next_poll = time.monotonic() + 0.12
        if (item := self.pending()) and item["id"] not in self.seen:
            self.inflight = item["id"]
            self.seen.add(self.inflight)
            self.dirty = False
            self.receipt = steering.submit(self.request, item["text"])
            self.availability(False)

    def availability(self, ready):
        # Delivery and turn activity have independent clocks.
        self.ready = ready
        self.emit(dict(type="availability", canSteer=ready))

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
        if not isinstance(text, str) or len(text) > _PREVIEW_LIMIT or CREDENTIAL.search(text) or re.search(r"[\ud800-\udfff]", text):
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
            result = agents._ask(agent, prompt, schema, model, keep_out, poll, seconds, effort, role, "code", live.request,
                                 stream=live.stream, activity=live.activity)
        if not isinstance(result["answer"], dict):
            raise Problem("The agent did not return the requested JSON.", "agent_reply")
        live.confirm()
        live.preview(result["answer"].get("message"))
        return result
    finally:
        live.confirm()
