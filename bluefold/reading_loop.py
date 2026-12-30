"""Bounded, opt-in follow-up comparisons for a saved reading draft."""

import time

from . import benchmark_optimization, benchmarks, reading_inference, traces
from .engine import Problem
from .engine.api import call


def _settings(review, budget):
    if (not isinstance(budget, dict) or budget.keys() != {"rounds", "seconds", "limit"}
            or any(type(value) is not int for value in budget.values())):
        raise Problem("Enter whole numbers for rounds, seconds and the concurrency limit.")
    method, preview, config = review["readingMethod"], review["preview"], review["config"]
    original, first = method["original"], method["concurrency"]
    rounds, seconds, limit = budget["rounds"], budget["seconds"], budget["limit"]
    direction = 1 if first > original else -1
    if not 1 <= limit <= min(8, len(preview["cases"])) or (limit - first) * direction < 0:
        raise Problem("Include the proposed load and stay within the available cases and concurrency 1 to 8.")
    levels = list(range(original + direction, limit + direction, direction))
    if not 2 <= rounds <= len(levels):
        raise Problem("Allow at least two distinct candidate loads, with one per round.")
    if not config["timeout"] < seconds <= 3600:
        raise Problem("Set a time budget above the request timeout and at most 3,600 seconds.")
    requests = preview["requests"] * rounds
    if requests > 500:
        raise Problem("Reduce rounds. All rounds together can send up to 500 requests, including warmups.")
    tokens = preview["maxOutputTokens"] * rounds
    side = config["before"]
    # These are ceilings at the entered rates, never a prediction of provider
    # invoices. The server controls input tokenization and metering.
    return dict(**budget, strategy=1, original=original, first=first, levels=levels, maxRequests=requests, maxOutputTokens=tokens,
                goal=config["optimization"]["goal"],
                outputCostUsd=None if side["outputPrice"] is None else tokens * side["outputPrice"] / 1_000_000,
                activeCostUsd=None if side["hourlyPrice"] is None else seconds * side["hourlyPrice"] / 3600)


@call
def preview_reading_loop(project, id, budget):
    """Bind the approved range and total limits to the exact same prompts and endpoint."""
    project = benchmarks._project(project)
    review = reading_inference.review_reading_inference(project, id)
    if "result" in review:
        raise Problem("This draft has already run. Open its result in Experiments.")
    settings = _settings(review, budget)
    preview, _, _ = benchmarks.packet(project, review["config"], reading_draft=id, reading_loop=settings)
    return dict(stamp=preview["stamp"], settings=settings)


@call
def run_reading_loop(project, id, budget, stamp, approved=False):
    if approved is not True:
        raise Problem("Review the full budget and approve automatic comparisons.")
    review = reading_inference.review_reading_inference(project, id)
    if "result" in review:
        return dict(id=review["result"])
    return benchmarks._start(project, review["config"], stamp, approved, id, _settings(review, budget))


def deadline(record, preview, started):
    """At the worker boundary recompute the full allowance from the sealed packet."""
    loop = record["readingLoop"]
    settings = loop["settings"]
    budget = {k: settings[k] for k in ("rounds", "seconds", "limit")}
    expected = _settings(dict(readingMethod=record["readingMethod"], config=record["config"], preview=preview), budget)
    if record["done"] or loop != dict(settings=expected, rounds=[], best=None, stop=None):
        raise Problem("This automatic test changed. Review the budget again.", "not_ready")
    return started + settings["seconds"]


class BudgetReached(Exception):
    """A normal stop before dispatching anything above the approved budget."""


def reserve(record, deadline, count):
    if deadline is None:
        return
    settings = record["readingLoop"]["settings"]
    config = record["config"]
    if time.monotonic() + config["timeout"] > deadline:
        raise BudgetReached("Time budget reached. No further requests were sent.")
    sent = record["done"] + count
    if sent > settings["maxRequests"] or sent * config["before"]["maxTokens"] > settings["maxOutputTokens"]:
        raise BudgetReached("Request or output token budget reached.")


def account(record, replies):
    """Include warmups and stop if a provider exceeds a requested token limit."""
    if loop := record.get("readingLoop"):
        usage = loop.setdefault("usage", dict(outputTokens=0, tokenCostUsd=0))
        for reply in replies:
            for field, value in (("outputTokens", reply["outputTokens"]), ("tokenCostUsd", reply["costUsd"])):
                usage[field] = usage[field] + value if usage[field] is not None and value is not None else None
        if any((r["outputTokens"] or 0) > record["config"]["before"]["maxTokens"] for r in replies):
            return "The server exceeded the requested output limit. Check token usage before retrying."


def _next(loop, original, options):
    """Expand on improvement, bisect the nearest rejected interval otherwise."""
    rounds = loop["rounds"]
    row = rounds[-1]
    summary = row["summary"]
    baseline, candidate = summary["before"], summary["after"]
    if summary["paired"] != summary["expected"] or summary["unstable"]:
        return None, "Incomplete or unstable grades. Review the replies."
    # Preserve exactly the same baseline cases and any gains in previous
    # accepted rounds. Equal pass rates can hide a new failure.
    prior = next((r for r in rounds if r["level"] == loop["best"]), None)
    if len(rounds) > 1:
        first = rounds[0]["summary"]["cases"]
        if any(a["before"] != b["before"] for a, b in zip(first, summary["cases"], strict=True)):
            loop["best"] = None
            return None, "Baseline answers changed across rounds."
        if prior and not summary["regressed"] and any(a["after"] > b["after"] for a, b in zip(prior["summary"]["cases"], summary["cases"], strict=True)):
            return None, "A previously improved case regressed."
    if summary["regressed"]:
        return None, "A baseline pass regressed. Review the changed replies."
    goal = benchmark_optimization.OBJECTIVES[options["goal"]]
    before, after = baseline[goal], candidate[goal]
    if not before or after is None:
        return None, "The selected metric is unavailable or has a zero baseline."
    gain = (after - before) / before if options["goal"] in benchmark_optimization.MAXIMIZE else (before - after) / before
    row["gain"] = gain
    issues = benchmark_optimization._reasons(dict(candidate, lost=[]), summary["expected"], options)
    if not candidate["passed"] or 100 * candidate["passed"] < options["minPassRate"] * summary["expected"]:
        return None, "Candidate pass rate missed the quality target."
    if not issues and gain > (prior["gain"] if prior else 0):
        loop["best"] = row["level"]
        row["reason"] = "Best so far, measured once. Repeat it before relying on a small gain."
    else:
        row["reason"] = issues[0] if issues else "No further improvement."
        loop["boundary"] = row["level"]
    levels = loop["settings"]["levels"]
    safe = loop["best"] or original
    if "boundary" in loop:
        next_level = (safe + loop["boundary"]) // 2
    else:
        next_level = levels[min(len(levels), 2 * abs(safe - original)) - 1]
    if next_level not in levels or any(r["level"] == next_level for r in rounds):
        return None, "No untested load remains in the search interval."
    return next_level, None


def execute(task, project, record, deadline, measure):
    loop, method = record["readingLoop"], record["readingMethod"]
    settings = loop["settings"]
    level = method["concurrency"]
    for _ in range(settings["rounds"]):
        task.check()
        try:
            reserve(record, deadline, settings["maxRequests"] // settings["rounds"])
            row = dict(level=level, summary=None, reason="In progress")
            loop["rounds"].append(row)
            measure(level)
            task.check()
            level, stop = _next(loop, method["original"], record["config"]["optimization"])
            if stop and row["reason"] == "In progress":
                row["reason"] = stop
            if stop:
                loop["stop"] = stop
                break
            with traces.store(project, writing=True) as db:
                benchmarks.update(db, record)
        except BudgetReached as exc:
            loop["stop"] = str(exc)
            break
    else:
        loop["stop"] = "Round limit reached."
