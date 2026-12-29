"""Remote inference profiles. Never probe a server or copy an API key into a profile."""

import re
import uuid
from urllib.parse import urlsplit

from .engine import Problem
from .engine.files import home, locked, read_json, write_json

# Every supported key prefix must also be stripped before launching agents and SSH.
GPU_ENV_PREFIXES = ("YOOMI_GPU_", "BLUEFOLD_GPU_", "POMI_GPU_", "LOOPOMI_GPU_")
_GPU_VARIABLE = re.compile("(?:" + "|".join(GPU_ENV_PREFIXES) + r")[A-Z0-9_]{1,115}")


def _profile(name, address, model, key_env=None):
    if not isinstance(name, str) or not name.strip() or len(name) > 80 or not name.isprintable():
        raise Problem("Give the model server a name of up to 80 characters")
    if not isinstance(model, str) or not model.strip() or model.strip().startswith("-") or len(model) > 256 or not model.isprintable():
        raise Problem("Enter the model ID served by this endpoint")
    if key_env is not None and (not isinstance(key_env, str) or not _GPU_VARIABLE.fullmatch(key_env)):
        raise Problem("Use an environment variable name such as YOOMI_GPU_KEY or leave it blank")
    if not isinstance(address, str) or len(address) > 2048 or not address.isascii() or re.search(r"[\s\x00-\x1f\x7f?#\\]", address):
        raise Problem("Enter a base URL without credentials, a query or a fragment")
    try:
        url = urlsplit(address)
        if not url.hostname or url.username is not None or url.port == 0 or url.netloc.endswith(":") or "%" in url.netloc:
            raise ValueError
    except ValueError:
        raise Problem("Enter a valid server base URL without credentials") from None
    loopback = re.fullmatch(r"(localhost|127\.0\.0\.1|\[::1\])(?::[0-9]+)?", url.netloc, re.I)
    if url.scheme != "https" and not (url.scheme == "http" and loopback):
        raise Problem("Use HTTPS or a loopback URL for an SSH tunnel")
    base = address.rstrip("/")
    if base.endswith(("/chat/completions", "/completions", "/models")):
        raise Problem("Enter the API base URL, for example https://gpu.example.org/v1")
    return dict(name=name.strip(), address=base, model=model.strip(), key_env=key_env)


def profiles():
    path = home() / "model-servers.json"
    if path.is_symlink():
        raise Problem("Use a regular file for model-servers.json")
    try:
        saved = read_json(path, {})
        if not isinstance(saved, dict) or any(not re.fullmatch(r"gpu-[a-f0-9]{12}", k) for k in saved):
            raise ValueError
        return {key: _profile(**profile) for key, profile in saved.items()}
    except (ValueError, TypeError, Problem):
        raise Problem("Could not read model-servers.json. Check the file before changing any servers.") from None


def agents():
    return {key: dict(name=p["name"], address=p["address"], model=p["model"], key=p["key_env"],
                      maker="Remote GPU", style="openai", own=True, managed=True)
            for key, p in profiles().items()}


def _save(saved):
    path = home() / "model-servers.json"
    write_json(path, saved)
    path.chmod(0o600)


def add(name, address, model, key_env, reserved):
    profile = _profile(name, address, model, key_env)
    with locked(home() / ".model-servers.lock"):
        saved = profiles()
        if any(p["name"].casefold() == profile["name"].casefold() for p in (*reserved.values(), *saved.values())):
            raise Problem("Choose a different server name. An agent already uses this name.")
        # Re-adding a name must never redirect an old run to a new endpoint.
        agent = "gpu-" + uuid.uuid4().hex[:12]
        if agent in reserved or agent in saved:
            raise Problem("Could not allocate a server ID. Try again.")
        _save({**saved, agent: profile})
        return agent


def forget(agent):
    with locked(home() / ".model-servers.lock"):
        saved = profiles()
        if not isinstance(agent, str) or agent not in saved:
            raise Problem("Choose a saved model server", "not_found")
        del saved[agent]
        _save(saved)
