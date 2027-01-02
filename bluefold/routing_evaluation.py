"""Paired comparisons of Yoomi's agent selector against each fixed recipient."""

import math
import secrets
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from statistics import median

from . import agent_metrics, agent_routing, agents, projects, traces
from .engine import Problem
from .engine.api import call
from .engine.files import home, read_json

_ROLE = ("Answer the text task without tools. Return one JSON object with the exact short answer in the answer field. "
         "Put no explanation or formatting around the answer.")
_SCHEMA = {"type": "object", "additionalProperties": False, "required": ["answer"], "properties": {"answer": {"type": "string"}}}


@dataclass
class _Run:
    total: int
    done: int = 0
    stop: threading.Event = field(default_factory=threading.Event)


_lock = threading.Lock()
_pending: dict[str, tuple[float, dict, dict]] = {}
_running: dict[str, _Run] = {}


def _fields(value, required, optional=()):
    if not isinstance(value, dict) or not set(required) <= value.keys() or value.keys() - set(required) - set(optional):
        raise Problem("Check the routing evaluation fields. Required fields are " + ", ".join(required) + ".")
    return value


def _number(value, key, *, optional=False):
    if value is None and optional:
        return None
    if type(value) not in (int, float) or not 0 <= value < 2**53 or key.endswith("Tokens") and type(value) is not int:
        raise Problem(f"Check {key}. Use a nonnegative number and whole token counts.")
    return value


def _identity(row, seen):
    key = traces.field(row["id"], 120, "a case ID")
    if key in seen:
        raise Problem("Give each task a different case ID.")
    seen.add(key)
    if not isinstance(row["task"], str) or row["task"] not in agent_routing.TASKS:
        raise Problem("Choose a supported routing task for each case.")
    return key, row["task"], traces.field(row["expected"], 2000, "an expected answer", multiline=True)


def _targets(items):
    if not isinstance(items, list) or not 2 <= len(items) <= 4:
        raise Problem("Choose two to four different routing targets.")
    targets = [agent_routing._target(t) for t in items]
    if len({agent_routing._key(t) for t in targets}) != len(targets):
        raise Problem("Use a different agent, account or model for each target.")
    return targets


def _result(item, expected, estimate):
    _fields(item, ("response", "durationMs"), ("inputTokens", "outputTokens", "costUsd"))
    # Null records an attempted request with no usable answer. Never drop it or treat it as a free call.
    answer = item["response"]
    if answer is not None:
        answer = traces.field(answer, 4000, "an answer", multiline=True, optional=True)
    return dict(outcome="pass" if answer == expected else "fail", error=not answer, estimate=estimate,
                durationMs=_number(item["durationMs"], "durationMs"),
                **{k: _number(item.get(k), k, optional=True) for k in ("costUsd", "inputTokens", "outputTokens")})


def _total(values):
    return None if None in values else math.fsum(values)


def _metrics(rows):
    stats = agent_metrics.measurements(rows)
    times = [r["durationMs"] for r in rows]
    return dict(passed=stats["pass"], errors=sum(r["error"] for r in rows), totalMs=math.fsum(times), meanMs=math.fsum(times) / len(rows),
                medianMs=median(times), p95Ms=stats["p95Ms"], tokens=stats["totalTokens"],
                costUsd=stats["totalCostUsd"], estimatedCostUsd=_total([r["estimate"] for r in rows]))


def _paired(fixes, losses):
    """Exact two-sided sign test on discordant pairs. Do not declare a winner from a point estimate."""
    n = fixes + losses
    return min(1.0, 2 * sum(math.comb(n, k) for k in range(min(fixes, losses) + 1)) / (1 << n))


def _random_mix(controls, passed, rows):
    """Uniformly shuffle assignments across the same cases, retaining every model's call count."""
    n = len(rows)
    expected = sum(c["passed"] * c["selected"] for c in controls) / n
    tail = None
    if len(controls) == 2:
        # Start with agent 1 on all cases, then assign k cases to agent 0.
        # Swapping one case gains a pass, loses a pass, or has no effect.
        first, second = controls
        gains = sum(row["passed"] == [True, False] for row in rows)
        losses = sum(row["passed"] == [False, True] for row in rows)
        same = n - gains - losses
        k = first["selected"]
        favorable = 0
        for g in range(min(k, gains) + 1):
            for lost in range(max(0, k - g - same), min(losses, k - g, second["passed"] + g - passed) + 1):
                favorable += math.comb(gains, g) * math.comb(losses, lost) * math.comb(same, k - g - lost)
        tail = favorable / math.comb(n, k)
    return dict(expectedPasses=expected, extraPasses=passed - expected, atLeastAsGood=tail)


@call
def evaluate_agent_routing(record):
    """Rescore frozen choices without reading current settings, launching agents or learning from these answers."""
    _fields(record, ("agents", "cases"))
    items, cases = record["agents"], record["cases"]
    if not isinstance(items, list):
        raise Problem("Provide the recipients for this comparison.")
    targets = _targets([_fields(a, ("target",), ("estimatedCostUsd",))["target"] for a in items])
    prices = [_number(a.get("estimatedCostUsd"), "estimatedCostUsd", optional=True) for a in items]
    if not isinstance(cases, list) or not 1 <= len(cases) <= 500:
        raise Problem("Provide one to 500 complete case records.")
    fixed, routed, seen, rows = [[] for _ in targets], [], set(), []
    for row in cases:
        _fields(row, ("id", "task", "expected", "selected", "routeMs", "results"))
        key, task, expected = _identity(row, seen)
        index, results = row["selected"], row["results"]
        if type(index) is not int or not 0 <= index < len(items):
            raise Problem("Choose a valid recorded agent index for every case.")
        if not isinstance(results, list) or len(results) != len(items):
            raise Problem("Every case needs one result per agent. Include failed requests.")
        measured = [_result(r, expected, price) for r, price in zip(results, prices, strict=True)]
        for group, result in zip(fixed, measured, strict=True):
            group.append(result)
        chosen = measured[index]
        overhead = _number(row["routeMs"], "routeMs")
        routed.append(dict(chosen, durationMs=chosen["durationMs"] + overhead))
        rows.append(dict(id=key, task=task, selected=index, passed=[r["outcome"] == "pass" for r in measured],
                         routed=chosen["outcome"] == "pass"))
    controls = []
    for i, results in enumerate(fixed):
        fixes = [r["id"] for r in rows if r["routed"] and not r["passed"][i]]
        losses = [r["id"] for r in rows if not r["routed"] and r["passed"][i]]
        controls.append(dict(**_metrics(results), fixed=fixes, regressed=losses, pairedP=_paired(len(fixes), len(losses)),
                             selected=sum(r["selected"] == i for r in rows)))
    smart = _metrics(routed)
    by_task = []
    for task in sorted({row["task"] for row in rows}):
        group = [row for row in rows if row["task"] == task]
        by_task.append(dict(task=task, count=len(group), routed=sum(r["routed"] for r in group),
                            fixed=[sum(r["passed"][i] for r in group) for i in range(len(targets))],
                            missed=sum(not r["routed"] and any(r["passed"]) for r in group)))
    return dict(count=len(rows), calls=len(rows) * len(items), fixed=controls, routed=smart,
                byTask=by_task, randomMix=_random_mix(controls, smart["passed"], rows),
                missed=[r["id"] for r in rows if not r["routed"] and any(r["passed"])],
                unsolved=[r["id"] for r in rows if not any(r["passed"])],
                routeMs=math.fsum(r["routeMs"] for r in cases), rows=rows,
                experimentCostUsd=_total([c["costUsd"] for c in controls]),
                experimentEstimateUsd=_total([c["estimatedCostUsd"] for c in controls]))


@call
def agent_routing_example():
    """A recorded local CLI Assistant comparison. No active connection is required."""
    return read_json(Path(__file__).with_name("routing_study.json"))


def _eligible(policy, targets, task, preferred=None, project=None):
    # An explicitly approved benchmark works with Auto off, but only on saved, still eligible recipients.
    if agent_routing.agent_routing() != policy:
        raise Problem("Routing settings changed. Review the comparison again.", "changed")
    ranking = agent_routing.recommend_agent(task, targets, preferred=preferred, automatic=policy["automatic"],
                                            home_chat=True, project=project)
    if len(ranking["ranked"]) != len(targets):
        reason = ranking["skipped"][0]["reason"] if ranking["skipped"] else "Unavailable agent"
        raise Problem(f"{reason}. Review the comparison and choose eligible targets.", "changed")
    return ranking["ranked"][0]["target"]


@call
def agent_routing_preview(cases, available, preferred=None, project=None):
    """Freeze the entire selection before requesting any answers. No provider receives a preview."""
    if not isinstance(cases, list) or not 1 <= len(cases) <= 50:
        raise Problem("Provide one to 50 short-answer cases.")
    policy = agent_routing.agent_routing()
    chosen = _targets(available)
    rules = [r for r in policy["routes"] if r["target"] in chosen]
    targets = [r["target"] for r in rules]
    if len(rules) != len(chosen):
        raise Problem("Only choose saved targets from Smart routing.")
    if len(cases) * len(targets) > 100:
        raise Problem("Use at most 100 agent requests in one comparison.")
    if preferred is not None and preferred not in targets:
        raise Problem("Choose a listed model for ties.")
    seen, prompts, rows = set(), set(), []
    for row in cases:
        _fields(row, ("id", "task", "prompt", "expected"))
        key, task, expected = _identity(row, seen)
        prompt = traces.field(row["prompt"], 8000, "a text task", multiline=True)
        if prompt in prompts:
            raise Problem("Give each case a different prompt.")
        prompts.add(prompt)
        start = time.perf_counter()
        selection = _eligible(policy, targets, task, preferred, project)
        elapsed = (time.perf_counter() - start) * 1000
        rows.append(dict(id=key, task=task, prompt=prompt, expected=expected, selected=targets.index(selection), routeMs=elapsed))
    items = [dict(target=r["target"], estimatedCostUsd=r["costUsd"]) for r in rules]
    token, now = secrets.token_urlsafe(24), time.monotonic()
    estimate = _total([r["costUsd"] for r in rules])
    preview = dict(id=token, agents=items, cases=rows, instructions=_ROLE, calls=len(rows) * len(items),
                   estimatedCostUsd=estimate * len(rows) if estimate is not None else None)
    with _lock:
        while _pending and (len(_pending) >= 16 or next(iter(_pending.values()))[0] <= now):
            del _pending[next(iter(_pending))]
        _pending[token] = now + 900, policy, preview
    return preview


@call
def routing_evaluation_status(id):
    """Only show progress to the owner of this preview."""
    if not isinstance(id, str):
        raise Problem("Choose a routing evaluation.")
    with _lock:
        run = _running.get(id)
        return dict(done=run.done, total=run.total) if run else None


@call
def stop_routing_evaluation(id):
    """Withdraw a preview or stop the current comparison before sending more requests."""
    if not isinstance(id, str):
        raise Problem("Choose a routing evaluation.")
    with _lock:
        dropped = _pending.pop(id, None)
        run = _running.get(id)
        if run:
            run.stop.set()
        return dict(stopped=bool(run or dropped))


def _measure(target, prompt, check):
    start = time.perf_counter()
    try:
        # Test usage is recorded for accounting and explicitly excluded from routing history.
        with agents.account_scope(target["agent"], expected=target["account"]):
            reply = agents.ask(target["agent"], prompt, _SCHEMA, target["model"], effort=target["effort"],
                               account=target["account"], role=_ROLE, use="test", check=check, seconds=90,
                               keep_out=[home(), projects.place(), *projects.known()])
        answer = reply["answer"].get("answer")
        if not isinstance(answer, str) or len(answer) > 4000 or not all(c.isprintable() or c in "\r\n\t" for c in answer):
            answer = None
    except Problem as exc:
        if exc.code not in ("agent_failed", "agent_reply", "agent_network"):
            raise
        reply, answer = {}, None
    return dict(response=answer, durationMs=(time.perf_counter() - start) * 1000,
                inputTokens=reply.get("inputTokens"), outputTokens=reply.get("outputTokens"))


@call
def run_routing_evaluation(id, approved=False):
    """Consume one reviewed comparison once. Never retry, substitute a recipient or persist prompt text."""
    if approved is not True or not isinstance(id, str):
        raise Problem("Review and approve the comparison first.")
    with _lock:
        if _running:
            raise Problem("Another routing comparison is running.", "busy")
        pending = _pending.pop(id, None)
        if pending is None or pending[0] <= time.monotonic():
            raise Problem("Preview the routing comparison again.", "not_ready")
        _, policy, preview = pending
        run = _running[id] = _Run(preview["calls"])

    def check():
        if run.stop.is_set():
            raise Problem("Routing evaluation stopped. Previous calls may still count toward usage.", "cancelled")

    try:
        targets = [a["target"] for a in preview["agents"]]
        # If another target disappeared after review, avoid spending on a partial comparison.
        _eligible(policy, targets, preview["cases"][0]["task"])
        rows = []
        for n, case in enumerate(preview["cases"]):
            results = [None] * len(targets)
            # Rotate the starting model to spread order effects. Preserve the original column order.
            for offset in range(len(targets)):
                index = (n + offset) % len(targets)
                target = targets[index]
                check()
                _eligible(policy, [target], case["task"])
                check()
                results[index] = _measure(target, case["prompt"], check)
                with _lock:
                    run.done += 1
            check()
            rows.append({k: v for k, v in case.items() if k != "prompt"} | dict(results=results))
        record = dict(agents=preview["agents"], cases=rows)
        return dict(record=record, report=evaluate_agent_routing(record))
    finally:
        with _lock:
            _running.pop(id, None)
