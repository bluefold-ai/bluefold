"""Local agent selection. Ranking never starts a program, probes an endpoint or sends a prompt."""

from collections import defaultdict, deque
from datetime import UTC, datetime, timedelta

from . import agent_accounts, agents, choices, home_chats, spent
from .engine import Problem
from .engine.api import call
from .engine.files import digest, home, locked, read_json, write_json

TASKS = frozenset(spent.USES) - {"test"}
_LIMIT = 64


def _price(value):
    if value is not None and (type(value) not in (float, int) or not 0 <= value <= 1_000_000):
        raise Problem("Enter a nonnegative estimated cost in USD or leave it blank.")
    return value


def _target(value):
    if not isinstance(value, dict) or value.keys() != {"agent", "account", "model", "effort"}:
        raise Problem("Choose an agent, account and model.")
    target = agents.session_target(**value)
    if target["agent"] in agent_accounts.SUPPORTED and not target["account"]:
        raise Problem("Choose an account for this agent.")
    return target


def _key(target):
    return target["agent"], target["account"], target["model"]


def _binding(provider, target):
    """Detect a repurposed local connection without saving commands, paths, credentials or endpoints."""
    agent, account, model = _key(target)
    profile = agent_accounts.get(agent, account) if account else None
    if "address" in provider and not model:
        raise Problem("Choose a model for this connection.")
    if provider.get("managed") and provider["model"] != model:
        raise Problem("Choose the configured server model.")
    custom = read_json(home() / "agents.json", {}).get(agent) if provider.get("own") and not provider.get("managed") else None
    return digest([agent, profile.cache_key if profile else None, provider.get("address"), provider.get("program"), custom])


def _settings(routes, automatic, max_cost_usd, *, saving):
    if not isinstance(routes, list) or len(routes) > _LIMIT or type(automatic) is not bool:
        raise Problem("Choose up to 64 models for smart routing.")
    if automatic and not routes:
        raise Problem("Add at least one model before enabling automatic selection.")
    providers = agents.every() if saving else {}
    saved, seen = [], set()
    for row in routes:
        if not isinstance(row, dict) or row.keys() - {"target", "tasks", "costUsd", "vision", "binding"}:
            raise Problem("Check the model settings for smart routing.")
        target = _target(row.get("target"))
        tasks, vision = row.get("tasks", []), row.get("vision", False)
        if (type(vision) is not bool or not isinstance(tasks, list) or len(tasks) > len(TASKS)
                or any(not isinstance(t, str) or t not in TASKS for t in tasks)):
            raise Problem("Choose supported tasks for the model.")
        key = _key(target)
        if key in seen:
            raise Problem("This model is already in the routing list.")
        seen.add(key)
        binding = row.get("binding")
        if saving:
            provider = providers.get(key[0])
            if not provider:
                raise Problem("Remove the unavailable agent before saving.")
            if vision and "address" not in provider:
                raise Problem("Choose an image-capable model server or ChatGPT for image inputs.")
            updated = _binding(provider, target)
            if binding is not None and updated != binding:
                raise Problem("This connection changed. Remove it and add it again before saving.")
            binding = updated
        if not isinstance(binding, str) or len(binding) != 64:
            raise Problem("Check the saved routing settings.")
        saved.append(dict(target=target, tasks=list(dict.fromkeys(tasks)), costUsd=_price(row.get("costUsd")), vision=vision, binding=binding))
    return dict(automatic=automatic, routes=saved, maxCostUsd=_price(max_cost_usd))


@call
def agent_routing():
    """Read the local allowlist. Missing settings mean manual selection."""
    path = home() / "agent-routing.json"
    try:
        if path.is_symlink():
            raise ValueError
        saved = read_json(path, {"routes": [], "automatic": False, "maxCostUsd": None})
        return _settings(saved["routes"], saved["automatic"], saved["maxCostUsd"], saving=False)
    except (KeyError, ValueError, TypeError, Problem, RecursionError):
        raise Problem("Cannot read smart routing settings. Choose an agent manually or reset routing in Agents.") from None


@call
def set_agent_routing(routes, automatic=False, max_cost_usd=None):
    """Replace the local policy. Authorizing selection never authorizes sending a request."""
    settings = _settings(routes, automatic, max_cost_usd, saving=True)
    path = home() / "agent-routing.json"
    with locked(path.with_suffix(".lock")):
        write_json(path, settings)
        path.chmod(0o600)
    return settings


def _history(task):
    """Count replies, not correctness. Avoid pooling profiles or using connection tests."""
    recent = defaultdict(lambda: deque(maxlen=50))
    now = datetime.now(UTC)
    since = (now - timedelta(days=30)).isoformat(timespec="seconds")
    for row in spent.noted(since):
        if row.get("routingTask", row.get("use")) != task or type(row.get("answered")) is not bool:
            continue
        if not isinstance(row["agent"], str) or row.get("use") == "test":
            continue
        # Old CLI rows cannot be attributed to a particular login.
        if row["agent"] in agent_accounts.SUPPORTED and not row.get("profile"):
            continue
        key = row.get("profile", row["agent"]), row.get("requestedModel", row.get("model"))
        if not isinstance(key[0], str) or not (key[1] is None or isinstance(key[1], str)):
            continue
        try:
            if datetime.fromisoformat(row["at"]) <= now:
                recent[key].append(row["answered"])
        except (TypeError, ValueError):
            continue
    return recent


def _signals(cache, model):
    """A fresh reading or a known, still-active limit. Never treat a reset as zero usage."""
    if not cache:
        return None, False
    try:
        models = cache["models"]
        selected = next((m for m in models if m["id"] == model or model is None and m["default"]), {})
        fresh = choices.new(cache, "usage")
        now = datetime.now(UTC)
        used = []
        for window in (cache.get("usage") or {}).get("windows", []):
            if not choices.counts(window, model, models):
                continue
            reset = window.get("resetsAt")
            if reset and datetime.fromisoformat(reset) <= now:
                continue
            value = window["usedPercent"]
            if type(value) in (float, int) and 0 <= value <= 100 and (fresh or reset and value >= 80):
                used.append(value)
        return max(used, default=None), bool(selected.get("efforts"))
    except (AttributeError, KeyError, TypeError, ValueError, OverflowError):
        return None, False


def _score(item):
    # A prior of two successes and two failures keeps a single observation from dominating.
    reliability = (item["answered"] + 2) / (item["attempts"] + 4)
    quality = (item["helpful"] + 2) / (item["rated"] + 4)
    used, cost = item["usedPercent"], item["costUsd"]
    quota = 0 if used is None else min(3, (65 - used) * 0.5)
    price = 0 if cost is None else 6 - 12 * cost / (cost + 0.01)
    return (30 * (reliability - 0.5) + 50 * (quality - 0.5) + 14 * item["specialist"]
            + 4 * item["reasoning"] + quota + price)


def verify_selection(given, task):
    """Recheck this exact approved target, never substitute another eligible model."""
    account = given.get("_account")
    if given.get("account", account) != account:
        raise Problem("The selected account changed. Review the request again.", "account_changed")
    target = dict(agent=given.get("agent"), account=account, model=given.get("model"), effort=given.get("effort"))
    images = any(isinstance(f, dict) and f.get("kind") != "text" for f in given.get("attachments") or [])
    if not recommend_agent(task, [target], automatic=True, images=images)["ranked"]:
        raise Problem("The selected model is no longer eligible. Refresh routing or choose an agent manually.", "changed")


@call
def recommend_agent(task, available, images=False, preferred=None, automatic=False, home_chat=False, project=None):
    """Rank exact targets from the window's ready list, without accepting a prompt."""
    if not isinstance(task, str) or task not in TASKS or any(type(v) is not bool for v in (images, automatic, home_chat)):
        raise Problem("Choose a supported agent task and routing mode.")
    if not isinstance(available, list) or len(available) > 512:
        raise Problem("Choose up to 512 available agent models.")
    preferred = _key(_target(preferred)) if preferred is not None else None
    policy = agent_routing()
    if automatic and not policy["automatic"]:
        raise Problem("Automatic selection is off. Choose an agent manually.", "changed")
    rules = {_key(row["target"]): row for row in policy["routes"]}
    limit = policy["maxCostUsd"]
    providers = agents.every()
    history = _history(task)
    votes = home_chats.routing_feedback(project, task) if home_chat else {}
    ranked, skipped, seen = [], [], set()
    for item in available:
        target = _target(item)
        key = _key(target)
        if key in seen:
            continue
        seen.add(key)
        agent, account, model = key
        rule = rules.get(key, {})
        if automatic and (not rule or rule["target"] != target):
            continue
        provider = providers.get(agent)
        try:
            if not provider or (provider.get("chatgpt") and (not provider["connected"] or model not in provider["models"])):
                raise Problem("Connection unavailable")
            if account:
                profiles = agent_accounts.listing(agent)
                if profiles["active"] != account:
                    raise Problem("Active account changed")
                if any(p["id"] == account and p["cooldownUntil"] for p in profiles["accounts"]):
                    raise Problem("Plan limit reached")
            binding = _binding(provider, target)
            if rule and rule["binding"] != binding:
                raise Problem("Connection changed")
            if images and not (rule.get("vision") and "address" in provider):
                raise Problem("Image support unconfirmed")
            cost = rule.get("costUsd")
            if limit is not None and (cost is None or cost > limit):
                raise Problem("Cost unknown" if cost is None else "Above cost limit")
            with agents.account_scope(agent, expected=account):
                cache_key = choices.cache_key(agent)
                used, reasoning = _signals(choices.cached(agent), model)
            if used is not None and used >= choices.FULL:
                raise Problem("Plan limit reached")
        except Problem as error:
            skipped.append(dict(target=target, reason=str(error)))
            continue
        replies = history.get((cache_key, model), ())
        helpful, rated = votes.get(key, (0, 0))
        ranked.append(dict(target=target, specialist=task in rule.get("tasks", []),
                           reasoning=reasoning and task in ("analysis", "code", "review", "improve", "research"),
                           usedPercent=used, costUsd=cost, answered=sum(replies), attempts=len(replies), helpful=helpful, rated=rated))
    ranked.sort(key=lambda row: (-_score(row), _key(row["target"]) != preferred))
    return dict(task=task, ranked=ranked, skipped=skipped)
