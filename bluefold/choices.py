"""Which models an agent offers, and how much of the user's plan is used.

Yoomi asks the program the user installed, with the same sign-in, and never reads that sign-in itself. No question goes
to a model for this. A program that does not say something leaves it out here, with a sentence that says so.

Only the fields below are kept. What the programs answer also holds addresses, account numbers and names of the user's own
skills, and none of that goes any further. The last answer of each agent is in agent-choices.json, so the window can show
it at once. A list of models is good for a day and a percentage for some minutes, so the models are not asked for every time.
"""

import contextlib
import datetime
import hashlib
import json
import os
import re
import shutil
import tempfile
import threading

from . import agent_accounts, agents, programs
from .engine import Problem
from .engine.files import home, locked, now, read_json, write_json

SECONDS = 30
FRESH = dict(models=24 * 60 * 60, usage=5 * 60)  # seconds for which an answer is good enough when nobody asks for a new one
FULL = 99.5  # percent, from which a limit counts as reached
BY_USE = "An API key is billed by use, so there is no plan with limits"
WINDOWS = {300: "5 hours", 1440: "Day", 10080: "Week", 43200: "Month"}


def text(value, most=200):
    """One line of a program's own words, without marks that nobody can see."""
    return re.sub(r"\s+", " ", re.sub(r"[\u200b-\u200f\u2060\ufeff]", "", value)).strip()[:most] or None if isinstance(value, str) else None


def model(id, name=None, note=None, default=False, older=False, levels=(), level=None):
    """`efforts` is how hard it can think: `{level, model}`. `model` is the id to ask for when a level has one of its own."""
    efforts = [x if isinstance(x, dict) else dict(level=x, model=None) for x in levels]
    efforts = sorted((x for x in efforts if x["level"] in agents.LEVELS), key=lambda x: agents.LEVELS.index(x["level"]))
    return dict(id=id, name=text(name) or id, note=text(note), default=bool(default), older=bool(older), efforts=efforts, effort=level if any(x["level"] == level for x in efforts) else None)


def number(value):
    return value if isinstance(value, int | float) and not isinstance(value, bool) and value == value and abs(value) != float("inf") else None


def moment(value):
    """A time as the programs write it, in seconds since 1970 or as text, as ISO text in UTC."""
    with contextlib.suppress(ValueError, OverflowError, OSError, TypeError):
        at = datetime.datetime.fromtimestamp(value, datetime.UTC) if number(value) else datetime.datetime.fromisoformat(value)
        if at.tzinfo and at.year > 2000:
            return at.astimezone(datetime.UTC).isoformat(timespec="seconds")
    return None


def window(name, used, minutes=None, resets=None, models=None):
    """`models` are the ids of the only models this limit is for, or None when it is for all of them."""
    if number(used) is None:
        return None
    percent = 100 if used >= 100 else min(99.9, round(max(0, used), 1))
    return dict(name=name, usedPercent=percent, minutes=minutes, resetsAt=moment(resets), models=models)


def about(only, listed):
    """The ids of the models that the name of a limit means, such as Fable."""
    return [m["id"] for m in listed if only.lower() in f"{m['name']} {m['id']}".lower()]


def lasting(minutes):
    """The name of a window. Some versions are one minute off."""
    if near := next((name for m, name in WINDOWS.items() if number(minutes) and abs(m - minutes) <= 1), None):
        return near
    return "Limit" if not number(minutes) else f"{round(minutes / 1440)} days" if minutes >= 2880 else f"{round(minutes / 60)} hours" if minutes >= 120 else f"{round(minutes)} minutes"


def parsed(out):
    """Every line that is a JSON object."""
    for line in out.splitlines():
        with contextlib.suppress(ValueError):
            if isinstance(value := json.loads(line), dict):
                yield value


# How to ask: a function that gets (program, folder, whether to ask for the models as well) and gives two functions that read
# the answer. They are apart, so that a version that writes one of the two in another way still gives the other one.
# models() gives (the models, the name of the one it takes by itself if the list does not say). usage(models) gives used(…).


def used(windows=(), plan=None, note=None, link=None):
    windows = [w for w in windows if w]
    return dict(usage=dict(plan=plan, windows=windows) if windows or plan else None, usageNote=None if windows else note, usageLink=None if windows else link)


def claude(path, folder, listing):
    """The messages of the Agent SDK: https://code.claude.com/docs/en/agent-sdk/typescript (supportedModels). They start no conversation."""
    asked = [dict(type="control_request", request_id=id, request=dict(subtype=what)) for id, what in (("models", "initialize"), ("usage", "get_usage")) if listing or id == "usage"]
    command = [path, "-p", "--input-format", "stream-json", "--output-format", "stream-json", "--verbose", "--tools", "", "--restricted", "--strict-mcp-config", "--no-session-persistence"]

    def answers(out):
        found = [e.get("response") for e in parsed(out) if e.get("type") == "control_response"]
        return {r.get("request_id"): r.get("response") if r.get("subtype") == "success" else None for r in found if isinstance(r, dict)}

    # The CLI may still be saving a renewed login when it answers get_usage.
    said = answers(programs.converse(command, asked, lambda out: len(answers(out)) == len(asked), SECONDS, exit_grace=3, cwd=folder, env=agents.environment()))

    def models():
        rows = said["models"]["models"]
        usual = next((m for m in rows if m.get("value") == "default"), {})
        listed = {}
        for m in rows:
            if m is not usual and (id := m.get("resolvedModel") or m.get("value")):
                listed.setdefault(id, model(id, m.get("displayName"), m.get("description"), id == usual.get("resolvedModel"), m.get("overflow"), m.get("supportedEffortLevels") or ()))
        return list(listed.values()), None

    def usage(listed):
        limits, windows = said["usage"].get("rate_limits") or {}, []
        for x in limits.get("limits") or []:
            if x.get("kind") == "session":
                windows.append(window("5 hours", x.get("percent"), 300, x.get("resets_at")))
            elif x.get("kind") == "weekly_all":
                windows.append(window("Week", x.get("percent"), 10080, x.get("resets_at")))
            elif x.get("kind") == "weekly_scoped" and (only := text(((x.get("scope") or {}).get("model") or {}).get("display_name"), 40)):
                windows.append(window(f"Week, {only}", x.get("percent"), 10080, x.get("resets_at"), about(only, listed)))
        if not windows:
            windows = [window(name, (limits.get(key) or {}).get("utilization"), minutes, (limits.get(key) or {}).get("resets_at")) for key, name, minutes in (("five_hour", "5 hours", 300), ("seven_day", "Week", 10080))]
        plan = text(said["usage"].get("subscription_type"), 40)
        return used(windows, f"Claude {plan.title()}" if plan else None, BY_USE if not plan and said["usage"].get("rate_limits_available") is False else None)

    return models, usage


def codex(path, folder, listing):
    """https://learn.chatgpt.com/docs/app-server (model/list, account/rateLimits/read). No thread is started."""
    asked = [dict(id=0, method="initialize", params=dict(clientInfo=dict(name="yoomi", title="Yoomi", version="1"))), dict(method="initialized"),
             *([dict(id=1, method="model/list", params={})] if listing else []), dict(id=2, method="account/rateLimits/read")]  # fmt: skip

    def answers(out):
        return {e["id"]: e for e in parsed(out) if e.get("id") in (1, 2) and ("result" in e or "error" in e)}

    said = answers(programs.converse(agents.profile_command([path, "app-server"]), asked, lambda out: len(answers(out)) == len(asked) - 2, SECONDS, cwd=folder, env=agents.environment()))

    def models():
        return [model(m.get("model") or m["id"], m.get("displayName"), m.get("description"), m.get("isDefault"), False, [x.get("reasoningEffort") for x in m.get("supportedReasoningEfforts") or []], m.get("defaultReasoningEffort"))
                for m in said[1]["result"]["data"] if not m.get("hidden")], None  # fmt: skip

    def usage(listed):
        if "error" in said[2]:
            return used(note=BY_USE if "api key" in str(said[2]["error"].get("message")).lower() else None)
        found = said[2]["result"]
        main = found.get("rateLimits") or {}
        windows = []
        for x in (main, *(x for id, x in (found.get("rateLimitsByLimitId") or {}).items() if x and id != main.get("limitId"))):
            only = None if x is main else text(x.get("limitName"), 40) or text(x.get("limitId"), 40) or "other"
            windows += [window(lasting(w.get("windowDurationMins")) + (f", {only}" if only else ""), w.get("usedPercent"), w.get("windowDurationMins"), w.get("resetsAt"), about(only, listed) if only else None)
                        for w in (x.get("primary"), x.get("secondary")) if w]  # fmt: skip
        if (own := main.get("individualLimit")) and number(own.get("remainingPercent")) is not None:
            windows.append(window("Your monthly limit", 100 - own["remainingPercent"], 43200, own.get("resetsAt")))
        return used(windows, "ChatGPT" if main.get("planType") else None)

    return models, usage


# Cursor writes the level into the id, such as gpt-6.1-sol-high-fast. One row for each model, and its levels next to it.
LEVEL = re.compile(r"(.+?)-(extra-high|none|minimal|low|medium|high|xhigh|max)((?:-thinking)?(?:-fast)?)")
WORDS = dict(none="None", minimal="Minimal", low="Low", medium="Medium", high="High", xhigh="Extra High", max="Max")


def cursor(path, folder, listing):
    """`cursor-agent models` and `cursor-agent about --format json`, which names the plan and the user's own choice of a model."""
    _, out = agents.text_of(path, "models", timeout=SECONDS)
    about = {}
    with contextlib.suppress(ValueError):
        said = agents.text_of(path, "about", "--format", "json")[1]
        about = json.loads(said[said.index("{") : said.rindex("}") + 1])

    def models():
        groups = {}
        for id, name in re.findall(r"^(\S+) - (.+)$", out, re.M):
            name = text(name.replace("(default)", ""))
            found = LEVEL.fullmatch(id)
            level = found[2].replace("extra-high", "xhigh") if found else None
            # A name without the word for its level is the one Cursor itself takes for this model.
            usual = not level or not re.search(rf"\b{WORDS[level]}\b", name)
            bare = name if usual else text(re.sub(rf"\b{WORDS[level]}\b", "", name, count=1))
            groups.setdefault(found[1] + found[3] if found else id, []).append(dict(id=id, name=bare, level=level, usual=usual))
        listed = []
        for rows in groups.values():
            levels = [dict(level=r["level"], model=r["id"]) for r in rows if r["level"]]
            first = next((r for r in rows if r["usual"]), None) or next((r for want in ("medium", "high") for r in rows if r["level"] == want), rows[0])
            listed.append(model(first["id"], first["name"], levels=levels if len(rows) > 1 else (), level=first["level"]))
        return listed, text(about.get("model"), 80)

    def usage(listed):
        plan = text(about.get("subscriptionTier"), 40)
        return used(plan=f"Cursor {plan}" if plan else None, note="Cursor's CLI does not report how much of your plan is used", link="https://cursor.com/dashboard")

    return models, usage


def antigravity(path, folder, listing):
    """`agy models` prints an id, a tab and a name. `agy usage` is there since 1.5.22. Older versions can spend a question on it, so they are not asked."""
    quiet = {**agents.environment(), "AGY_CLI_DISABLE_AUTO_UPDATE": "true"}
    ask = lambda *words: programs.run([path, *words], seconds=SECONDS, env=quiet, cwd=folder)[1].decode(errors="replace")  # noqa: E731

    def models():
        return [model(id, name) for id, name in re.findall(r"^([^\t\n]+)\t([^\t\n]+)$", ask("models"), re.M)], None

    def usage(listed):
        version = re.search(r"(\d+)\.(\d+)\.(\d+)", ask("--version"))
        if not version or tuple(map(int, version.groups())) < (1, 5, 22):
            return used(note="Antigravity reports how much of your plan is used from version 1.5.22 on")
        windows = []
        for said in parsed(ask("usage", "--output-format", "json")):
            for group in (((said.get("command") or {}).get("data") or {}).get("groups") or []) if said.get("status") == "SUCCESS" else []:
                gemini = (text(group.get("name")) or "").lower().startswith("gemini")  # one group is Google's own models, the other one is the rest
                only = [m["id"] for m in listed if ("gemini" in f"{m['name']} {m['id']}".lower()) == gemini] if group.get("name") else None
                for b in group.get("buckets") or []:
                    if not b.get("disabled") and number(b.get("remaining_fraction")) is not None:
                        minutes = {"5h": 300, "weekly": 10080}.get(b.get("window"))
                        name = lasting(minutes) if minutes else text(b.get("name"), 40) or "Limit"
                        windows.append(window(", ".join(filter(None, (name, text(group.get("name"), 40)))), 100 * (1 - b["remaining_fraction"]), minutes, b.get("reset_time"), only))
        return used(windows)

    return models, usage


ASK = {"claude": claude, "codex": codex, "cursor": cursor, "antigravity": antigravity}
QUIET = {"cursor"}  # these never say how much is used, so they are only asked when their models are wanted
NOTHING = dict(agent=None, takesModel=True, models=[], usual=None, modelsNote=None, modelsAt=None, usage=None, usageNote=None, usageLink=None, usageAt=None, program=None)


def understood(read, otherwise):
    """What a program said, or `otherwise` when it said nothing or wrote it in a way that is new."""
    try:
        return read()
    except (OSError, ValueError, LookupError, TypeError, AttributeError):
        return otherwise


def of_program(id, a, path, listing, last):
    """What its program says now about the usage, and about its models if they are wanted, over what it said last."""
    signed_in, _ = a["account"](path)
    if id == "claude" and signed_in is None:
        raise Problem("Could not confirm the Claude Code sign-in. Check again in Agents.", "agent_auth_unknown")
    if signed_in is False:
        forget(id)  # who signs in next can have another plan
        raise Problem(f"{a['name']} is not signed in. Check the login in Agents.", "agent_signed_out", link=a["link"])
    found = {**last, "agent": id, "program": stamp(path)}
    with tempfile.TemporaryDirectory(prefix="bluefold-agent-") as folder:
        try:
            models, usage = ASK[id](path, folder, listing)
        except OSError as e:
            raise Problem(f"{a['name']} could not be started", "agent_failed", detail=agents.scrub(str(e)), link=a["link"]) from None
        rows, usual = understood(models, ([], None)) if listing else ([], None)
        if rows:
            found.update(models=rows, usual=usual or usual_one(rows), modelsNote=None, modelsAt=now())
        elif not found["models"]:  # an earlier list is better than none
            found.update(modelsNote=f"{a['name']} did not list its models. You can type the ID of one", modelsAt=now())
        found.update(understood(lambda: usage(found["models"]), used()), usageAt=now())
        if not found["usageNote"] and not (found["usage"] and found["usage"]["windows"]):
            found["usageNote"] = f"{a['name']} did not report how much of your plan is used"
    return found


def of_server(id, a):
    """A list that can change at any time, and is there at once."""
    try:
        names = agents.served(a, 5)
    except (OSError, ValueError, LookupError, TypeError) as e:
        raise Problem(f"{a['name']} is not running", "agent_missing", detail=agents.scrub(str(e)), link=a.get("link")) from None
    listed = [model(n, default=n == (a.get("model") or names[0])) for n in names]
    return dict(NOTHING, agent=id, models=listed, usual=usual_one(listed), modelsNote=None if listed else f"{a['name']} has no model yet", modelsAt=now(), usageAt=now(),
                usageNote="It runs on this computer, so there is no plan to use up" if agents.local(a["address"]) and not a.get("managed") else "Yoomi cannot see what this server counts")  # fmt: skip


def usual_one(listed):
    return next((m["name"] for m in listed if m["default"]), None)


def stamp(path):
    """Changes with every new version of a program. The path itself is not kept, because it can hold the user's name."""
    real = os.path.realpath(path)
    found = os.stat(real)
    return hashlib.sha256(f"{real} {found.st_size} {found.st_mtime_ns}".encode()).hexdigest()[:16]


def _stored():
    try:
        found = read_json(home() / "agent-choices.json", {})
    except ValueError:
        found = None  # damaged. It is only a copy, and the next answer writes it again
    return {id: x for id, x in found.items() if isinstance(x, dict) and x.keys() == NOTHING.keys()} if isinstance(found, dict) else {}


def cache_key(id):
    profile = agents.active_profile(id)
    return profile.cache_key if profile else id


def kept():
    """Only the active account's readings can appear in Usage."""
    stored = _stored()
    return {id: row for id in ASK if (row := stored.get(cache_key(id)))}


# Serialize only the short cache writes. Sign-out must not wait for a CLI
# refresh, and an older response must not put a previous account's data back.
WRITING = threading.Lock()
INVALIDATED = {}


def forget(id):
    if id in ASK:
        with agents.account_scope(id), WRITING, contextlib.suppress(OSError, ValueError):
            key = cache_key(id)
            INVALIDATED[key] = object()
            if (home() / "agent-choices.json").is_file():
                with locked(home() / "agent-choices.lock", wait=0) as mine:
                    if mine:
                        keep(id, None)


def cached(id):
    key = cache_key(id)
    found = _stored().get(key)
    return None if key in INVALIDATED else found


def keep(id, found):
    id = cache_key(id)
    path = home() / "agent-choices.json"
    every = _stored()
    if found or id in every:
        write_json(path, {**{k: v for k, v in every.items() if k != id}, **({id: found} if found else {})})
        path.chmod(0o600)


def new(last, part):
    """Whether what it said last is good enough. A list that did not come is asked for again as soon as the usage is."""
    if not last[f"{part}At"]:
        return False
    age = datetime.datetime.now(datetime.UTC) - datetime.datetime.fromisoformat(last[f"{part}At"])
    return 0 <= age.total_seconds() <= FRESH[part if last[part] else "usage"]


ASKING = {}  # one lock for each agent, so that two parts of the window do not ask it the same at the same time


def look(id, refresh=None):
    """What the agent said last, or null. That starts nothing. `refresh` asks its program, which takes some seconds:
    "old" for what is no longer new, "usage" for the usage in any case, "all" for the models as well."""
    with agents.account_scope(id):
        return _look(id, refresh)


def _look(id, refresh):
    a = agents.known(id)
    if id == agents.FIXED:
        raise Problem("The fixed plan has no model", "not_supported")
    if refresh not in (None, "old", "usage", "all"):
        raise Problem("What to refresh must be one of: old, usage, all")
    if a.get("chatgpt"):
        from . import chatgpt

        catalog = chatgpt.access(id, True)[1] if refresh else a["models"]
        items = [model(slug, label, default=i == 0) for i, (slug, label) in enumerate(catalog.items())]
        return dict(NOTHING, agent=id, models=items, usual=items[0]["id"] if items else None,
                    usageLink=chatgpt.USAGE, usageNote="Using ChatGPT plan")
    if "address" not in a and id not in ASK:
        own = bool(a.get("own"))
        found = dict(NOTHING, agent=id, takesModel=not own, usageNote=f"{a['name']} does not report how much of your plan is used",
                     modelsNote=f"{a['name']} is a command of your own, and it chooses its model itself" if own else f"{a['name']} does not list its models. You can type the ID of one")  # fmt: skip
    elif not refresh:
        found = cached(id)
    else:
        lock = ASKING.setdefault(cache_key(id), threading.Lock())
        waited = not lock.acquire(blocking=False)
        if waited:
            lock.acquire()
        try:
            found = refreshed(id, a, "old" if waited else refresh)  # what somebody else asked for meanwhile is new enough
        finally:
            lock.release()
    return found and {k: v for k, v in found.items() if k != "program"}


def refreshed(id, a, refresh):
    key = cache_key(id)
    previous = INVALIDATED.get(key)
    if "address" in a:
        found = of_server(id, a)
    else:
        path = shutil.which(a["program"])
        if not path:
            forget(id)
            raise Problem(f"{a['name']} is not installed on this computer", "agent_missing", link=a["link"])
        last = cached(id) or NOTHING
        listing = refresh == "all" or not new(last, "models") or last["program"] != stamp(path)
        if not listing and (id in QUIET or refresh == "old" and new(last, "usage")):
            return last
        found = of_program(id, a, path, listing, last)
    with locked(home() / "agent-choices.lock"), WRITING:
        if previous is not INVALIDATED.get(key):
            return None
        keep(id, found)
        INVALIDATED.pop(key, None)
    return found


def counts(window, model, models):
    """Whether a limit is for this model. None is the one the agent uses by itself. People also type a part of an id, such as haiku."""
    model = model or next((m["id"] for m in models if m["default"]), None)
    return window["models"] is None or bool(model) and any(model in id for id in window["models"])


def resets(id, model=None):
    """When a plan that has reached a limit for this model goes on, as the agent says it. None when it does not."""
    if id not in ASK:
        return None
    with contextlib.suppress(Problem, OSError):
        found = look(id, "usage")
        if not found:
            return None
        full = [w["resetsAt"] for w in (found["usage"] or {}).get("windows", []) if w["usedPercent"] >= FULL and counts(w, model, found["models"])]
        return max(full) if full and all(full) else None
    return None


def at(moment):
    """A time as a person here reads it: 15:50 on 26 December."""
    local = datetime.datetime.fromisoformat(moment).astimezone()
    return f"{local:%H:%M} on {local.day} {local:%B}"


def exhausted(found):
    """Only an account-wide, fully used window with a future reset can trigger a proactive switch."""
    with contextlib.suppress(ValueError, KeyError, TypeError):
        windows = ((found or {}).get("usage") or {}).get("windows", [])
        now = datetime.datetime.now(datetime.UTC)
        return max((w["resetsAt"] for w in windows if w.get("models") is None and w["usedPercent"] >= 100
                    and w["resetsAt"] and datetime.datetime.fromisoformat(w["resetsAt"]) > now), default=None)
    return None


def rotate(profile, reset=None, *, signed_out=False, checks=None):
    """Select a signed-in replacement for future requests only. Never resubmit the prompt.

    Discovery and account refresh can share their per-call sign-in results via
    checks, so a selected backup's plan comes from the same check that chose it.
    """
    id = profile.agent
    provider = agents.known(id)
    path = shutil.which(provider["program"])
    if not path:
        return None
    if checks is None:
        checks = {}

    def eligible(candidate):
        with contextlib.suppress(Problem), agents.account_scope(id, profile=candidate):
            if exhausted(cached(id)):
                return False
            if candidate.id not in checks:
                checks[candidate.id] = provider["account"](path)
            return checks[candidate.id][0] is True
        return False

    return agent_accounts.rotate(profile, eligible, reset=reset, signed_out=signed_out)


def switch_after_sign_out(profile):
    """Notify the caller to refresh the recipient before sending again."""
    if profile and profile.agent == "claude" and (replacement := rotate(profile, signed_out=True)):
        raise Problem(f"{profile.name} is signed out. Switched to {replacement.name} for new requests. No request was repeated.", "account_changed") from None


def for_window(id, refresh=None):
    with agents.account_scope(id) as profile:
        try:
            result = look(id, refresh)
        except Problem as error:
            if error.code == "agent_signed_out":
                switch_after_sign_out(profile)
            raise
        if profile and refresh and (reset := exhausted(result)):
            if replacement := rotate(profile, reset):
                raise Problem(f"{profile.name} reached its limit. Switched to {replacement.name}.", "account_changed")
        if profile and profile.id != agent_accounts.current(id).id:
            raise Problem("The active account changed. Refresh to see its usage.", "account_changed")
        return result
