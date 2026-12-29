"""Local CLI profiles for Claude Code and Codex. The CLI owns its sign-in.

One snapshot pins a request to a profile. Only the agent, directory, display
name and rotation settings are saved. We never open or copy credential files.
"""

import math
import os
import re
import shlex
import time
import uuid
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

from .engine import Problem
from .engine.files import digest, home, locked, read_json, write_json

_DIR = {"claude": "CLAUDE_CONFIG_DIR", "codex": "CODEX_HOME"}
SUPPORTED = frozenset(_DIR)
_LOGIN = {"claude": ["claude", "auth", "login"], "codex": ["codex", "login"]}
_CODEX_STORE = 'cli_auth_credentials_store="file"'
# An inherited API key, gateway or cloud provider can silently take precedence
# over the chosen account. Only strip overrides for an explicitly added profile.
_OVERRIDES = {
    "claude": ("ANTHROPIC_", "CLAUDE_CODE_OAUTH_TOKEN", "CLAUDE_CODE_API_KEY", "CLAUDE_CODE_USE_BEDROCK",
               "CLAUDE_CODE_USE_VERTEX", "CLAUDE_CODE_USE_FOUNDRY", "CLAUDE_CODE_SESSION_ACCESS_TOKEN"),
    "codex": ("OPENAI_", "CODEX_API_KEY", "CODEX_AUTH_", "CODEX_ACCESS_TOKEN", "CODEX_REFRESH_TOKEN", "CODEX_CHATGPT_", "CHATGPT_ACCESS_TOKEN"),
}


@dataclass(frozen=True)
class Profile:
    agent: str
    id: str
    name: str
    directory: str | None
    revision: int
    managed: bool = False

    @property
    def cache_key(self):
        if self.id != "default":
            return f"{self.agent}:{self.id}"
        return self.agent if not self.directory else f"{self.agent}:default-{digest(self.directory)[:16]}"

    def environment(self, env):
        """The caller's child environment, scoped to this snapshot. Never mutate the parent."""
        if self.id == "default":
            return dict(env)
        directory = Path(self.directory)
        if not directory.is_dir() or directory.is_symlink() or (self.managed and directory.parent.is_symlink()):
            raise Problem("The selected CLI profile directory is unavailable. Check the account in Agents.", "agent_auth_unknown")
        return {**{k: v for k, v in env.items() if not k.startswith(_OVERRIDES[self.agent])}, _DIR[self.agent]: self.directory}

    def command(self, command):
        # Apply to login, app-server and exec, including exec --ignore-user-config.
        if self.agent == "codex" and self.id != "default":
            return [command[0], "--config", _CODEX_STORE, *command[1:]]
        return command

    @property
    def sign_in(self):
        command = self.command(_LOGIN[self.agent])
        if self.id != "default":
            command = ["env", f"{_DIR[self.agent]}={self.directory}", *command]
        return shlex.join(command)


def _name(name):
    if not isinstance(name, str) or not name.strip() or not name.isprintable() or len(name) > 60:
        raise Problem("Enter an account name of up to 60 characters")
    return name.strip()


def _path(agent):
    if not isinstance(agent, str) or agent not in SUPPORTED:
        raise Problem("Choose Claude Code or Codex to manage accounts", "not_supported")
    return home() / f"{agent}-accounts.json"


def _root():
    # Loopomi's own data folder is fenced off from CLI requests on macOS.
    return home().parent / (home().name + "-accounts")


def _load(agent):
    path = _path(agent)
    try:
        if path.is_symlink():
            raise ValueError
        state = read_json(path, dict(active="default", autoSwitch=False, revision=0, accounts={}, limits={}))
        if type(state["revision"]) is not int or type(state["autoSwitch"]) is not bool:
            raise ValueError
        names = {"default"}
        for key, row in state["accounts"].items():
            if not re.fullmatch(r"[0-9a-f]{16}", key) or type(row["managed"]) is not bool:
                raise ValueError
            name = _name(row["name"]).casefold()
            directory = row["directory"]
            if name in names or not directory.isprintable() or not Path(directory).is_absolute():
                raise ValueError
            if row["managed"] and Path(directory) != _root() / f"{agent}-{key}":
                raise ValueError
            names.add(name)
        ids = {"default", *state["accounts"]}
        if state["active"] not in ids or any(k not in ids or type(v) is not int or not 0 <= v < 253402300800 for k, v in state["limits"].items()):
            raise ValueError
        return state
    except (ValueError, TypeError, LookupError, AttributeError, Problem):
        raise Problem(f"Could not read {path.name}. Check the file before changing accounts.") from None


def _save(agent, state):
    state["revision"] += 1
    path = _path(agent)
    write_json(path, state)
    path.chmod(0o600)


def _profile(agent, state, account):
    if account == "default":
        return Profile(agent, account, "Default", os.environ.get(_DIR[agent]) or None, state["revision"])
    if not isinstance(account, str) or account not in state["accounts"]:
        raise Problem("Choose a saved account", "not_found")
    row = state["accounts"][account]
    return Profile(agent, account, row["name"], row["directory"], state["revision"], row["managed"])


def current(agent):
    state = _load(agent)
    return _profile(agent, state, state["active"])


def get(agent, account):
    return _profile(agent, _load(agent), account)


def _view(agent, state):
    rows = []
    for key in ("default", *state["accounts"]):
        profile = _profile(agent, state, key)
        until = state["limits"].get(key, 0)
        cooldown = datetime.fromtimestamp(until, UTC).isoformat() if until > time.time() else None
        rows.append(dict(id=key, name=profile.name, managed=profile.managed, signIn=profile.sign_in, cooldownUntil=cooldown))
    return dict(agent=agent, active=state["active"], autoSwitch=state["autoSwitch"], accounts=rows)


def listing(agent):
    return _view(agent, _load(agent))


def _existing(directory):
    if not isinstance(directory, str) or len(directory) > 4096 or not directory.isprintable():
        raise Problem("Enter the path to an existing CLI directory")
    path = Path.home() / directory[2:] if directory.startswith("~/") else Path(directory)
    try:
        valid = path.is_absolute() and ".." not in path.parts and not path.is_symlink() and path.is_dir()
    except OSError:
        valid = False
    if not valid:
        raise Problem("Choose an existing CLI directory using its absolute or ~/ path")
    if path.resolve().is_relative_to(home().resolve()):
        raise Problem("Choose a CLI directory outside Loopomi’s private data folder")
    return path


def _new(agent, key):
    root = _root()
    if root.is_symlink():
        raise Problem("Choose a regular folder for CLI profiles")
    root.mkdir(mode=0o700, exist_ok=True)
    path = root / f"{agent}-{key}"
    path.mkdir(mode=0o700)
    if agent == "codex":
        (path / "config.toml").write_text(_CODEX_STORE + "\n", encoding="utf-8")
    return path


def add(agent, name, directory=None):
    """Record an existing profile or create a fresh directory. Never switch on add."""
    name = _name(name)
    with locked(_path(agent).with_suffix(".lock")):
        state = _load(agent)
        profiles = [_profile(agent, state, key) for key in ("default", *state["accounts"])]
        if any(profile.name.casefold() == name.casefold() for profile in profiles):
            raise Problem("Choose a different name. This agent already has an account with that name.")
        key = uuid.uuid4().hex[:16]
        managed = directory is None or directory == ""
        if managed:
            path = _new(agent, key)
        else:
            path = _existing(directory)
            for profile in profiles:
                other = Path(profile.directory) if profile.directory else Path.home() / f".{agent}"
                if path.resolve() == other.resolve() or (other.is_dir() and path.samefile(other)):
                    raise Problem("This agent already uses this directory")
        state["accounts"][key] = dict(name=name, directory=str(path), managed=managed)
        _save(agent, state)
        return _view(agent, state)


def select(agent, account):
    with locked(_path(agent).with_suffix(".lock")):
        state = _load(agent)
        _profile(agent, state, account).environment({})
        state["active"] = account
        _save(agent, state)
        return _view(agent, state)


def forget(agent, account):
    with locked(_path(agent).with_suffix(".lock")):
        state = _load(agent)
        _profile(agent, state, account)
        if account == "default" or account == state["active"]:
            raise Problem("Keep the default profile and switch away from an account before forgetting it")
        del state["accounts"][account]
        state["limits"].pop(account, None)
        if not state["accounts"]:
            state["autoSwitch"] = False
        _save(agent, state)
        return _view(agent, state)


def set_auto(agent, enabled):
    if type(enabled) is not bool:
        raise Problem("Choose whether to switch accounts automatically")
    with locked(_path(agent).with_suffix(".lock")):
        state = _load(agent)
        if enabled and not state["accounts"]:
            raise Problem("Add another account before enabling automatic switching")
        state["autoSwitch"] = enabled
        _save(agent, state)
        return _view(agent, state)


def _cooldown(reset):
    now = time.time()
    if isinstance(reset, str):
        try:
            parsed = datetime.fromisoformat(reset)
            reset = parsed.timestamp() if parsed.tzinfo else None
        except (ValueError, OSError, OverflowError):
            reset = None
    if type(reset) not in (int, float) or not now < reset < float("inf"):
        reset = now + 300
    return math.ceil(min(reset, now + 7 * 86400))


def rotate(profile, eligible, reset=None, exclude=(), *, signed_out=False):
    """After a confirmed limit or sign-out. Never hold the settings lock while probing a CLI.

    A late request must not override a manual switch, a settings change or a
    concurrent rotation. Only the winning caller can return the new profile.
    """
    agent = profile.agent
    state = _load(agent)
    if not state["autoSwitch"] or _profile(agent, state, state["active"]) != profile:
        return None

    def signing_in(account):
        if agent != "claude":
            return False
        from . import agent_login

        return agent_login.pending(account)

    if signing_in(profile):
        return None
    ids = ["default", *state["accounts"]]
    start = ids.index(profile.id)
    next_id = None
    for key in ids[start + 1:] + ids[:start]:
        if key in exclude or state["limits"].get(key, 0) > time.time():
            continue
        candidate = _profile(agent, state, key)
        if candidate.directory and profile.directory and Path(candidate.directory).resolve() == Path(profile.directory).resolve():
            continue
        if candidate.id != "default" and (not Path(candidate.directory).is_dir() or Path(candidate.directory).is_symlink()):
            continue
        if not signing_in(candidate) and eligible(candidate) is True:
            next_id = key
            break
    if signed_out and not next_id:
        return None
    with locked(_path(agent).with_suffix(".lock")):
        state = _load(agent)
        if not state["autoSwitch"] or _profile(agent, state, state["active"]) != profile:
            return None
        if signing_in(profile) or (next_id and signing_in(_profile(agent, state, next_id))):
            return None
        if not signed_out:  # A reauthorized account is immediately eligible again.
            state["limits"][profile.id] = _cooldown(reset)
        if next_id:
            state["active"] = next_id
        _save(agent, state)
        return _profile(agent, state, next_id) if next_id else None
