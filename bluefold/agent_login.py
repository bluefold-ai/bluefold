"""Launch Claude Code's own browser flow. Keep only the current operation in memory.

The CLI opens the browser and owns the callback, credential storage and refresh.
Neither the authorization URL nor CLI output goes into the API, logs or task files.
"""

import shutil
import subprocess
import tempfile
import threading
import time
import uuid

from . import agent_accounts, agents, choices, programs
from .engine import Problem

_TIMEOUT = 300
_VERIFY_DELAYS = (0, 1, 3)
_ACTIVE = {"waiting", "verifying"}
_LOCK = threading.Lock()


class _Login:
    def __init__(self, profile, path):
        self.profile = profile
        self.path = path
        self.id = uuid.uuid4().hex
        self.cancelled = threading.Event()
        self.worker = threading.Thread(target=self.run, name="claude-login", daemon=True)
        self.state = "waiting"
        self.message = "Finish signing in to Claude Code in your browser. Loopomi will check automatically."

    def view(self):
        return dict(id=self.id, account=self.profile.id, state=self.state, message=self.message)

    def update(self, state, message):
        with _LOCK:
            if not self.cancelled.is_set():
                self.state, self.message = state, message

    def run(self):
        try:
            with agents.account_scope("claude", profile=self.profile):
                self.authorize()
        except Exception:
            # Subprocess exceptions can include commands, filenames or provider output.
            self.update("failed", "Could not complete Claude Code sign-in. Check the account folder and try again.")
        finally:
            with _LOCK:
                if self.cancelled.is_set():
                    self.state, self.message = "cancelled", "Sign-in cancelled."

    def authorize(self):
        if self.cancelled.is_set():
            return
        with tempfile.TemporaryDirectory(prefix="bluefold-login-") as folder:
            # Keep stdin open for the browser callback. Never accept an authorization code in Loopomi.
            with subprocess.Popen(
                [self.path, "auth", "login"], env=agents.environment(), cwd=folder,
                stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, **programs.SESSION,
            ) as child:
                until = time.monotonic() + _TIMEOUT
                timed_out = False
                try:
                    while child.poll() is None:
                        if self.cancelled.wait(0.15):
                            return
                        if time.monotonic() >= until:
                            timed_out = True
                            break
                finally:
                    if child.poll() is None:
                        programs.end(child)
                if timed_out:
                    self.update("failed", "Claude Code sign-in timed out. Start again and finish in your browser within five minutes.")
                    return
                if child.returncode:
                    self.update("failed", "Claude Code did not complete sign-in. Try again or use the terminal option.")
                    return

        self.update("verifying", "Checking your Claude Code sign-in…")
        choices.forget("claude")
        for delay in _VERIFY_DELAYS:
            if self.cancelled.wait(delay):
                return
            if agents.claude_account(self.path, fresh=True)[0] is True:
                self.update("done", "Claude Code is signed in.")
                return
        self.update("failed", "Claude Code finished but sign-in is still unconfirmed. Check the account in Agents before trying again.")


_current = None


def pending(profile):
    with _LOCK:
        return bool(_current and _current.state in _ACTIVE and profile.agent == "claude" and _current.profile.id == profile.id)


def start(agent, account):
    global _current
    if agent != "claude":
        raise Problem("Browser sign-in is available for Claude Code.", "not_supported")
    profile = agent_accounts.get(agent, account)
    path = shutil.which("claude")
    if not path:
        raise Problem("Install Claude Code before signing in.", "agent_missing", link=agents.known(agent)["link"])
    profile.environment({})  # Reject unavailable or replaced profile directories before launching.
    with _LOCK:
        if _current and _current.state in _ACTIVE:
            if _current.profile.id == profile.id:
                return _current.view()
            raise Problem("Finish or cancel the current Claude Code sign-in before starting another.", "busy")
        login = _Login(profile, path)
        login.worker.start()
        _current = login
        return login.view()


def status(id, *, cancel=False):
    with _LOCK:
        if not _current or _current.id != id:
            raise Problem("This sign-in is no longer available. Check the account in Agents.", "not_found")
        if cancel and _current.state in _ACTIVE:
            _current.cancelled.set()
            _current.message = "Cancelling sign-in…"
        return _current.view()


def shutdown():
    with _LOCK:
        if not _current or _current.state not in _ACTIVE:
            return
        _current.cancelled.set()
        login = _current
    # Let the worker stop its process group before the desktop backend exits.
    login.worker.join(timeout=4)
