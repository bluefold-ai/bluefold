"""Remember paired checks independently of team worktrees. Sharing only exposes fixed templates."""

import contextlib
import json
import math
import re
import sqlite3
import uuid

from . import team_trials, traces
from .engine import Problem
from .engine.api import call
from .engine.files import digest, home
from .team_plan import approved_only, project_path

_METRICS = {
    "pass_rate": "pass rate", "p95_ms": "P95 latency (ms)", "cost": "cost", "throughput": "throughput",
    "loss": "loss", "accuracy": "accuracy", "memory_mb": "memory use (MB)", "score": "score",
}
_CHECKS = {
    "agent": "Replay the same failures and passing cases. Reject a change that causes new failures or repeats side effects.",
    "inference": "Keep the model, requests and warmup fixed. Check correctness and tail latency at the same load.",
    "training": "Hold the data split and seed fixed. Compare practice results and protect the held-out test set.",
}
_SETTINGS = {
    "max_retries": "retry limit", "retries": "retry count", "retry_limit": "retry limit",
    "timeout": "timeout", "timeout_ms": "timeout", "max_tokens": "token limit", "temperature": "temperature",
    "max_concurrency": "concurrency limit", "num_workers": "worker count", "workers": "worker count",
    "top_k": "top-k", "top_p": "top-p", "max_new_tokens": "output token limit", "retry_count": "retry count",
    "num_epochs": "training epochs", "warmup_steps": "warmup steps", "weight_decay": "weight decay",
    "concurrency": "concurrency", "batch": "batch size", "batch_size": "batch size", "prefill_batch": "prefill batch size",
    "max_batch_size": "maximum batch size", "cache_size": "cache size", "max_steps": "training step count",
    "learning_rate": "learning rate", "lr": "learning rate", "gradient_accumulation_steps": "gradient accumulation steps",
}
_CHANGED = "This lesson changed or is no longer available. Review project memory again."


@contextlib.contextmanager
def _store(*, writing=False):
    folder = home() / "team-memory"
    path = folder / "lessons.sqlite3"
    if folder.is_symlink() or path.is_symlink():
        raise Problem("Choose a local folder for team memory.")
    if not writing and not path.is_file():
        yield None
        return
    folder.mkdir(mode=0o700, parents=True, exist_ok=True)
    try:
        with contextlib.closing(sqlite3.connect(path, timeout=5)) as db, db:
            db.execute("PRAGMA trusted_schema=OFF")
            db.execute("PRAGMA secure_delete=ON")
            if writing:
                path.chmod(0o600)
                db.execute("""CREATE TABLE IF NOT EXISTS lessons (
                    owner TEXT, area TEXT, id TEXT PRIMARY KEY, record TEXT, note TEXT DEFAULT '', publication TEXT UNIQUE)""")
                db.execute("CREATE INDEX IF NOT EXISTS by_project ON lessons(owner,area)")
                db.execute("BEGIN IMMEDIATE")
            else:
                db.execute("BEGIN")
            yield db
    except (sqlite3.Error, json.JSONDecodeError) as error:
        raise Problem("Could not read or update project memory. Check the Yoomi data folder.", "not_ready") from error


def _number(value):
    return value if type(value) in (int, float) and abs(value) < 1e100 and math.isfinite(value) else None


def _measurement(comparison):
    """An exit code alone says nothing about quality, cost or speed."""
    source, change = comparison["baseline"], comparison["candidate"]
    current = dict(baseline=source.get("code"), candidate=change.get("code"))
    metric = comparison.get("metric")
    if metric is None and (pair := comparison.get("evidence")):
        verdict = pair["verdict"]
        # Paired command evidence never creates a shareable tuning template.
        paired = {k: pair[k] for k in ("total", "passed", "candidatePassed", "lost", "workloadMatched") if k in pair}
        if paired:
            paired["metrics"] = {m["name"]: [m["before"], m["after"]] for m in pair.get("metrics", [])
                                 if m["name"] in _METRICS or m["name"] == "ttft_ms"}
        return dict(current, result=verdict if verdict in ("regression", "inconclusive") else "passed", paired=paired)
    if metric not in _METRICS:
        return dict(current, result="passed" if current["candidate"] == 0 else "failed")
    old, new = _number(comparison.get("before")), _number(comparison.get("after"))
    a, b = _number(source.get("value")), _number(change.get("value"))
    verdict = comparison.get("verdict")
    left, right = source.get("cases"), change.get("cases")
    matched = (isinstance(left, dict) and isinstance(right, dict) and left and left.keys() == right.keys()
               and all(type(ok) is bool for ok in (*left.values(), *right.values())))
    if verdict == "failed" or not all(type(value) is int and value == 0 for value in current.values()):
        verdict = "failed"
    elif not matched or None in (a, b, old, new) or old == new:
        verdict = "inconclusive"
    elif metric == "pass_rate" and (a != sum(left.values()) / len(left) or b != sum(right.values()) / len(right)):
        verdict = "inconclusive"
    else:
        current.update(total=len(left), passed=sum(left.values()), candidatePassed=sum(right.values()),
                       lost=sum(ok and not right[key] for key, ok in left.items()))
        measured = team_trials.verdict(metric, source, change)
        if measured == "regression":
            verdict = "regression"
        elif verdict == "improved" and (measured != verdict or comparison.get("confirmed") is not True):
            verdict = "inconclusive"
        elif verdict not in ("improved", "regression", "worse", "unchanged"):
            verdict = "inconclusive"
    return dict(current, result=verdict, metric=metric, setting=comparison["setting"],
                before=old, after=new, baselineValue=a, candidateValue=b)


def record(session, row, comparison):
    """Internal callback after a real comparison. Never save a command, patch, agent response or terminal output."""
    owner = digest(project_path(session["project"]))
    identity = [owner, session["id"], row["id"], row.get("job") or row.get("terminalJob"), comparison["stamp"],
                comparison["at"], comparison.get("after"), comparison.get("metric")]
    key = digest(identity)
    entry = dict(goal=session["goal"], head=session["head"], at=comparison["at"], **_measurement(comparison))
    if session.get("root"):
        entry["repository"] = digest(session["root"])
    with _store(writing=True) as db:
        db.execute("INSERT OR IGNORE INTO lessons (owner, area, id, record) VALUES(?,?,?,?)",
                   (owner, session["area"], key, json.dumps(entry, allow_nan=False)))
    return key


def _template(area, record):
    """Always use allowlisted words for settings. Never expose source identifiers."""
    if record["result"] != "improved" or not record.get("total") or record["lost"]:
        return None
    setting = _SETTINGS.get(record["setting"].lower(), "one relevant setting")
    direction = "Increase" if record["after"] > record["before"] else "Decrease"
    metric = record["metric"]
    objective = "lower" if metric in team_trials.LOWER else "raise"
    title = f"{direction} {setting} to {objective} {_METRICS[metric]}"
    context = f"Hypothesis for this project. {title}. Establish a fresh baseline and repeat the comparison here. {_CHECKS[area]}"
    return dict(title=title, context=context)


def _fmt(value):
    return str(value) if value is not None else "unknown"


def _detail(area, entry):
    code = f"Baseline exit {_fmt(entry['baseline'])} · Candidate exit {_fmt(entry['candidate'])}."
    check = _CHECKS[area]
    if "paired" in entry:
        pair = entry["paired"]
        if not pair or entry["result"] == "inconclusive":
            return f"{code} Inconclusive case comparison. {check}"
        labels = dict(_METRICS, ttft_ms="TTFT (ms)")
        readings = "".join(f"{labels[k]} {_fmt(a)} → {_fmt(b)}. " for k, (a, b) in pair.get("metrics", {}).items())
        scope = "Matching workload ID." if pair.get("workloadMatched") else "Workload ID unreported."
        return (f"{code} {scope} {pair['passed']} → {pair['candidatePassed']} passed out of {pair['total']} matched cases. "
                f"Lost {pair['lost']} previous passes. {readings}{check}")
    if "metric" not in entry:
        if entry["candidate"] != 0:
            return f"{code} Reproduce the failure before trying this change again. {check}"
        return f"{code} A successful check alone cannot establish an improvement. {check}"
    change = f"{entry['setting']} {_fmt(entry['before'])} → {_fmt(entry['after'])}"
    def score(value):
        if value is not None and entry["metric"] in ("accuracy", "pass_rate"):
            return f"{value:.4%}".rstrip("%").rstrip("0").rstrip(".") + "%"
        return _fmt(value)
    measure = f"{_METRICS[entry['metric']]} {score(entry['baselineValue'])} → {score(entry['candidateValue'])}"
    lesson = {
        "improved": "Confirmed improvement in that trial. Repeat the comparison before adopting it.",
        "regression": "This change regressed. Protect this case and try a different value.",
        "worse": "The metric got worse. Try the opposite direction and check the same cases.",
        "unchanged": "No gain. Try a different setting before increasing the budget.",
        "failed": f"{code} Investigate the failure before rerunning.",
        "inconclusive": "The result was inconclusive. Verify again under matching conditions.",
    }
    summary = ""
    if entry.get("total"):
        cases = "case" if entry["total"] == 1 else "cases"
        summary = f" {entry['passed']} → {entry['candidatePassed']} passed out of {entry['total']} matched {cases}."
        if entry["lost"]:
            summary += f" Lost {entry['lost']} previous pass" + ("." if entry["lost"] == 1 else "es.")
    return f"{change} · {measure}.{summary} {lesson[entry['result']]} {check}"


def _local(owner, area, key, raw, note, publication):
    entry = json.loads(raw)
    detail = _detail(area, entry)
    title = entry["goal"]
    context = f"Earlier goal at {entry['head'][:12]} · {title}\n{detail}"
    if note:
        context += "\nProject note · " + note
    item = dict(id=key, title=title, context=context, detail=detail, note=note, area=area,
                head=entry["head"], at=entry["at"], result=entry["result"], shared=bool(publication),
                template=_template(area, entry), external=False)
    return dict(item, stamp=digest([owner, item, publication]))


def _cards(db, owner, area, key=None):
    if db is None:
        return
    where = " AND id=?" if key else ""
    params = (owner, area, key) if key else (owner, area)
    for row in db.execute("SELECT id,record,note,publication FROM lessons WHERE owner=? AND area=?" + where + " ORDER BY rowid DESC", params):
        yield _local(owner, area, *row)
    where = " AND publication=?" if key else ""
    for token, raw in db.execute("SELECT publication,record FROM lessons WHERE owner<>? AND area=? AND publication IS NOT NULL"
                                 + where + " ORDER BY rowid DESC", params):
        method = _template(area, json.loads(raw))
        if method:
            yield dict(id=token, stamp=digest([owner, token, area, method]), area=area,
                       external=True, result="hypothesis", **method)


@call
def team_memory(project, area, query=""):
    """Only lessons from this project and deliberately published templates on this device."""
    owner = digest(project_path(project))
    if not isinstance(area, str) or area not in _CHECKS:
        raise Problem("Choose Agent, Inference or Model.")
    terms = traces.field(query, 256, "a search", optional=True).casefold().split()
    local, methods = [], {}
    with _store() as db:
        for item in _cards(db, owner, area):
            labels = "shared" if item["external"] or item.get("shared") else ""
            text = " ".join((item["title"], item["context"], item["result"], item.get("at", ""), labels)).casefold()
            if any(term not in text for term in terms):
                continue
            if item["external"]:
                methods.setdefault(item["context"], item)
            elif len(local) < 100 or item["shared"]:
                local.append(item)
    return local + list(methods.values())


def resolve(project, area, memory):
    """Recheck references for a plan. Only the reviewed title and context belong in an agent prompt."""
    if memory is None:
        return []
    if not isinstance(memory, list) or len(memory) > 3 or not isinstance(area, str) or area not in _CHECKS:
        raise Problem("Select up to three lessons for this goal.")
    owner = digest(project_path(project))
    result = []
    seen = set()
    with _store() as db:
        for ref in memory:
            if (not isinstance(ref, dict) or ref.keys() != {"id", "stamp"} or not isinstance(ref["id"], str)
                    or not re.fullmatch("[0-9a-f]{32}|[0-9a-f]{64}", ref["id"]) or ref["id"] in seen):
                raise Problem("Choose distinct lessons from project memory.")
            item = next(_cards(db, owner, area, ref["id"]), None)
            if not item or item["stamp"] != ref["stamp"]:
                raise Problem(_CHANGED, "changed")
            result.append({key: item[key] for key in ("id", "stamp", "title", "context")})
            seen.add(ref["id"])
    return result


@call
def team_memory_action(project, id, stamp, action, approved=False, note=None):
    """Only the owning project can change, publish or withdraw a lesson."""
    approved_only(approved)
    owner = digest(project_path(project))
    if not isinstance(id, str) or not isinstance(stamp, str):
        raise Problem(_CHANGED, "changed")
    with _store(writing=True) as db:
        row = db.execute("SELECT area,id,record,note,publication FROM lessons WHERE owner=? AND id=?", (owner, id)).fetchone()
        if not row or (lesson := _local(owner, *row))["stamp"] != stamp:
            raise Problem(_CHANGED, "changed")
        if action == "note":
            text = traces.field(note, 1000, "a project note", multiline=True, optional=True)
            db.execute("UPDATE lessons SET note=? WHERE id=?", (text, id))
        elif action == "forget":
            db.execute("DELETE FROM lessons WHERE id=?", (id,))
        elif action == "share" and lesson["template"] and not lesson["shared"]:
            db.execute("UPDATE lessons SET publication=? WHERE id=?", (uuid.uuid4().hex, id))
        elif action == "revoke" and lesson["shared"]:
            db.execute("UPDATE lessons SET publication=NULL WHERE id=?", (id,))
        else:
            raise Problem("Choose an available action. Only confirmed improvements can be shared.")
    return dict(updated=True)


def _observations(entry):
    """Only fixed labels and measurements can travel without selecting a lesson explicitly."""
    result = entry.get("result")
    if result not in ("improved", "regression", "worse", "unchanged", "failed", "inconclusive", "passed"):
        return None
    if isinstance(entry.get("metric"), str) and entry["metric"] in _METRICS:
        setting = _SETTINGS.get(str(entry.get("setting", "")).lower(), "one setting")
        values = [_number(entry.get(k)) for k in ("before", "after", "baselineValue", "candidateValue")]
        if result == "failed" and None not in values[:2]:
            return dict(outcome="Failed", detail=f"{setting} {values[0]} → {values[1]} · trial did not complete")
        if None in values:
            return None
        detail = f"{setting} {values[0]} → {values[1]} · {_METRICS[entry['metric']]} {values[2]} → {values[3]}"
        pair = entry
    elif isinstance(pair := entry.get("paired"), dict) and pair.get("workloadMatched") is True:
        parts = []
        if not isinstance(metrics := pair.get("metrics", {}), dict):
            return None
        for metric, values in metrics.items():
            if (metric in (*_METRICS, "ttft_ms") and isinstance(values, list) and len(values) == 2
                    and all(_number(v) is not None for v in values)):
                parts.append(f"{_METRICS.get(metric, 'TTFT (ms)')} {values[0]} → {values[1]}")
        if all(type(pair.get(k)) is int for k in ("passed", "candidatePassed")):
            parts.insert(0, f"passes {pair['passed']} → {pair['candidatePassed']}")
        detail = " · ".join(parts) or "Paired check"
    else:
        return None
    total, lost = pair.get("total"), pair.get("lost")
    if type(total) is not int or type(lost) is not int or not 0 <= lost <= total or total == 0:
        return None
    label = {"improved": "Confirmed in that trial", "worse": "Worse", "unchanged": "No gain",
             "regression": "Regression", "passed": "Single observation", "inconclusive": "Inconclusive",
             "failed": "Failed"}[result]
    return dict(outcome=label, detail=f"{detail} · {total} matched cases · {lost} lost passes")


def observations(project, root, area):
    """Read a fresh bounded window. Forgetting a lesson also removes it from future plans."""
    owner = digest(project_path(project))
    repository = digest(root)
    rows = []
    with _store() as db:
        if db is not None:
            for raw, in db.execute("SELECT record FROM lessons WHERE owner=? AND area=? ORDER BY rowid DESC LIMIT 100",
                                   (owner, area)):
                entry = json.loads(raw)
                if not isinstance(entry, dict) or entry.get("repository") != repository:
                    continue
                if sample := _observations(entry):
                    rows.append(sample)
    return rows
