"""Describe two measured inference workloads without treating repeats as new cases."""

import math
import sys
from collections import Counter
from statistics import mean

from .engine import Problem
from .engine.evidence import ENOUGH

_GRADED = ("passed", "failed")
_STATUSES = (*_GRADED, "capped", "error", "ungraded")


def _nonnegative(value):
    return type(value) in (int, float) and 0 <= value <= sys.float_info.max


def tpot(row):
    """Estimate ms per output token after first text when usage is reported."""
    elapsed, first, tokens = row.get("elapsedMs"), row.get("ttftMs"), row.get("outputTokens")
    if (_nonnegative(elapsed) and _nonnegative(first) and first <= elapsed
            and type(tokens) is int and 1 < tokens <= 10**12):
        return (elapsed - first) / (tokens - 1)
    return None


def goodput(rows, options, expected, seconds):
    """Count exact matches within all individual budgets, including their overlap once."""
    unknown = dict(goodputPerSecond=None, inBudgetPasses=None, latePasses=None, missedLatency=None, missedTtft=None)
    token_limit = options.get("maxTpotMs")
    if token_limit is not None:
        unknown["missedTpot"] = None
    if not expected or not _nonnegative(seconds) or not seconds:
        return unknown
    latency_limit, first_limit = options.get("maxP95Ms"), options.get("maxTtftMs")
    seen = in_budget = late = missed_latency = missed_first = missed_token = 0
    for row in rows:
        if not isinstance(row, dict) or row.get("status") not in _GRADED:
            return unknown
        elapsed, first = row.get("elapsedMs"), row.get("ttftMs")
        if (not _nonnegative(elapsed) or not elapsed or elapsed > seconds * 1000 + 1e-6
                or first_limit is not None and first is None
                or first is not None and (not _nonnegative(first) or first > elapsed)):
            return unknown
        token_time = tpot(row)
        if token_limit is not None and token_time is None:
            return unknown
        seen += 1
        if row["status"] == "passed":
            slow = latency_limit is not None and elapsed > latency_limit
            delayed = first_limit is not None and first > first_limit
            missed_latency += slow
            missed_first += delayed
            over_token = token_limit is not None and token_time > token_limit
            missed_token += over_token
            late += slow or delayed or over_token
            in_budget += not (slow or delayed or over_token)
    if seen != expected or not math.isfinite(in_budget / seconds):
        return unknown
    return dict(goodputPerSecond=in_budget / seconds, inBudgetPasses=in_budget, latePasses=late,
                missedLatency=missed_latency, missedTtft=missed_first,
                **({"missedTpot": missed_token} if token_limit is not None else {}))


def _gap(row):
    """A single visible chunk provides no observation of a gap between chunks."""
    chunks, first = row.get("textChunks"), row.get("ttftMs")
    last, gap = row.get("lastTextMs"), row.get("maxTextGapMs")
    if (type(chunks) is int and chunks >= 2 and _nonnegative(first) and _nonnegative(last)
            and first <= last <= row["elapsedMs"] and _nonnegative(gap) and gap <= last - first + 1e-6):
        return gap
    return None


def _index(rows, cases, repeats):
    """Network completion order carries no information about the paired request."""
    sides = {"before": {}, "after": {}}
    for row in rows:
        if not isinstance(row, dict) or row.get("side") not in ("before", "after") or row.get("status") not in _STATUSES:
            raise Problem("Expected a benchmark request with a known side and outcome.")
        case, attempt = row.get("case"), row.get("attempt")
        if type(case) is not int or not 0 <= case < cases or type(attempt) is not int or not 0 <= attempt < repeats:
            raise Problem("A benchmark request falls outside the planned cases or attempts.")
        side = sides[row["side"]]
        if (case, attempt) in side:
            raise Problem("A benchmark request was recorded twice for the same case and attempt.")
        if row["status"] != "error" and not _nonnegative(row.get("elapsedMs")):
            raise Problem("Completed requests need a finite, nonnegative duration.")
        ttft = row.get("ttftMs")
        if ttft is not None and (not _nonnegative(ttft) or ttft > row["elapsedMs"]):
            raise Problem("First-token time must fall inside the request duration.")
        for key in ("inputTokens", "outputTokens"):
            value = row.get(key)
            if value is not None and (type(value) is not int or value < 0):
                raise Problem("Token usage must be a nonnegative integer or missing.")
        if row.get("costUsd") is not None and not _nonnegative(row["costUsd"]):
            raise Problem("Request costs must be finite, nonnegative amounts or missing.")
        side[case, attempt] = row
    return sides["before"], sides["after"]


def _case(index, repeats, before, after):
    seen = [set(), set()]
    pairs = Counter()
    first_regression = None
    for attempt in range(repeats):
        key = (index, attempt)
        a, b = (side.get(key, {}).get("status") for side in (before, after))
        for observed, status in zip(seen, (a, b), strict=True):
            if status in _GRADED:
                observed.add(status)
        if a in _GRADED and b in _GRADED:
            pairs[a, b] += 1
            if a == "passed" and b == "failed" and first_regression is None:
                first_regression = attempt
    retained = pairs["passed", "passed"]
    fixed, regressed = pairs["failed", "passed"], pairs["passed", "failed"]
    return dict(case=index, paired=pairs.total(), before=retained + regressed, after=retained + fixed,
                regressed=regressed, fixed=fixed, firstRegression=first_regression,
                unstable=any(len(observed) > 1 for observed in seen))


def _distribution(readings):
    """Nearest ranks over measured completions, with a denominator for every series."""
    values = sorted(value for value in readings if value is not None)
    count = len(values)

    def percentile(percent):
        return values[(count * percent - 1) // 100] if count else None

    return dict(count=count, mean=mean(values) if count else None,
                p50=percentile(50), p95=percentile(95), p99=percentile(99))


def _side(records, seconds, expected, hourly):
    counts = Counter(row["status"] for row in records)
    completed = [row for row in records if row["status"] != "error"]
    inputs = [r["inputTokens"] for r in completed if r.get("inputTokens") is not None]
    outputs = [r["outputTokens"] for r in completed if r.get("outputTokens") is not None]
    token_count = sum(r.get("inputTokens") is not None and r.get("outputTokens") is not None for r in completed)
    input_total = sum(inputs) if len(inputs) == expected else None
    output_total = sum(outputs) if len(outputs) == expected else None
    total = input_total + output_total if token_count == expected else None
    # TPOT is a request-level estimate. Visible text chunks may each contain multiple tokens.
    distributions = dict(
        latencyMs=_distribution(r["elapsedMs"] for r in completed),
        ttftMs=_distribution(r.get("ttftMs") for r in completed),
        tpotMs=_distribution(tpot(r) for r in completed),
        inputTokens=_distribution(inputs),
        outputTokens=_distribution(outputs),
        maxTextGapMs=_distribution(_gap(r) for r in completed),
        serverQueueMs=_distribution(r["serverQueueMs"] for r in completed if _nonnegative(r.get("serverQueueMs"))),
        serverTtftMs=_distribution(r["serverTtftMs"] for r in completed if _nonnegative(r.get("serverTtftMs"))),
    )
    costs = [r["costUsd"] for r in completed if r.get("costUsd") is not None]
    cost = math.fsum(costs) if len(costs) == expected else None
    if hourly is not None:
        cost = seconds * hourly / 3600 if seconds and len(completed) == expected else None
    # Keep all failed grades in the numerator. Missing grades and zero passes
    # make the per-pass denominator unknown or undefined.
    passes = counts["passed"] if counts["passed"] + counts["failed"] == expected else 0

    def complete(key, percentile="p95"):
        # Qualification and comparison still require every planned request to report this metric.
        series = distributions[key]
        return series[percentile] if series["count"] == expected else None

    def rate(value):
        return value / seconds if seconds and value is not None else None

    return dict(count=len(records), **{s: counts[s] for s in _STATUSES}, distributions=distributions,
                p50TtftMs=complete("ttftMs", "p50"), p95TtftMs=complete("ttftMs"), p95TpotMs=complete("tpotMs"),
                ttftCount=distributions["ttftMs"]["count"], activeSeconds=seconds,
                p95MaxTextGapMs=complete("maxTextGapMs"), gapCount=distributions["maxTextGapMs"]["count"],
                p95ServerQueueMs=complete("serverQueueMs"), serverQueueCount=distributions["serverQueueMs"]["count"],
                p95ServerTtftMs=complete("serverTtftMs"), serverTtftCount=distributions["serverTtftMs"]["count"],
                p50Ms=distributions["latencyMs"]["p50"], p95Ms=distributions["latencyMs"]["p95"],
                requestsPerSecond=rate(len(completed)), inputTokens=input_total, outputTokens=output_total,
                inputTokensPerSecond=rate(input_total), outputTokensPerSecond=rate(output_total),
                totalTokensPerSecond=rate(total), tokenCount=token_count, totalTokens=total,
                costCount=expected if hourly is not None and cost is not None else len(costs), totalCostUsd=cost,
                tokensPerPass=total / passes if total is not None and passes else None,
                costPerPass=cost / passes if cost is not None and passes else None)


def _guidance(a, b, cases, repeats, paired, regressed, unstable):
    sides = (a, b)
    expected = cases * repeats
    notes = []
    if any(s["count"] < expected for s in sides):
        notes.append("Some planned requests are missing. Run the full workload on both sides.")
    if any(s["error"] for s in sides):
        notes.append("Request errors are excluded from latency. Their time still counts toward throughput.")
    if any(s["capped"] for s in sides):
        notes.append("Some answers reached the token limit. Check truncation before scoring them.")
    if any(s["ungraded"] for s in sides):
        notes.append("Ungraded responses have no pass or fail evidence. Supply references to check quality.")
    if unstable:
        notes.append("The same case both passed and failed on one side. Inspect variation across attempts.")
    if cases < ENOUGH:
        notes.append(f"Fewer than {ENOUGH} cases. Repeated attempts do not expand task coverage.")
    if repeats == 1:
        notes.append("Use repeated attempts to check consistency.")
    if any(s["tokenCount"] < expected for s in sides):
        notes.append("Missing token usage prevents complete token totals.")
    if any(s["costCount"] < expected for s in sides):
        notes.append("Cost comparisons require prices and usage for every request.")
    if any(s["requestsPerSecond"] is None for s in sides):
        notes.append("Throughput requires a positive measured wall time for each side.")
    if regressed:
        return "attention", "Inspect newly failing attempts before comparing speed or cost.", notes
    if paired < expected:
        return "incomplete", "Resolve missing or ungraded pairs before comparing quality and efficiency.", notes
    if unstable:
        return "attention", "Review the unstable cases and repeat the benchmark under the same load.", notes
    if not b["passed"]:
        return "attention", "No candidate answers passed. Check the reference answers and model settings.", notes
    if b["passed"] > a["passed"] and b["p95Ms"] > a["p95Ms"]:
        return "review", "More answers passed and P95 latency rose. Check the latency budget for the extra passes.", notes
    if all(s["costPerPass"] is not None for s in sides):
        if b["p95Ms"] < a["p95Ms"] and b["costPerPass"] > a["costPerPass"]:
            return "review", "P95 latency fell and cost per pass rose. Check the extra spend against the time saved.", notes
        if b["p95Ms"] > a["p95Ms"] and b["costPerPass"] < a["costPerPass"]:
            return "review", "Cost per pass fell and P95 latency rose. Check the latency budget before adopting changes.", notes
    return "review", "Review task outcomes alongside latency, throughput and cost on the same inputs.", notes


def summarize(rows, cases, repeats, before_seconds, after_seconds, *, before_hourly=None, after_hourly=None, options=None):
    """Aggregate zero-based case and attempt pairs. Wall times exclude warmups.

    Latencies use nearest ranks among completed responses. Throughput uses the
    actual measured batch wall time, including errors and overlapping requests.
    Only a matched pair of grades can count as a fix or regression.
    """
    if any(type(n) is not int or n < 1 for n in (cases, repeats)):
        raise Problem("Choose positive whole numbers of cases and attempts.")
    if not all(_nonnegative(seconds) for seconds in (before_seconds, after_seconds)):
        raise Problem("Measured wall times must be finite, nonnegative seconds.")
    before, after = _index(rows, cases, repeats)
    expected = cases * repeats
    a = _side(before.values(), before_seconds, expected, before_hourly)
    b = _side(after.values(), after_seconds, expected, after_hourly)
    a.update(goodput(before.values(), options or {}, expected, before_seconds))
    b.update(goodput(after.values(), options or {}, expected, after_seconds))
    details = [_case(index, repeats, before, after) for index in range(cases)]
    totals = {key: sum(row[key] for row in details) for key in ("paired", "fixed", "regressed", "unstable")}
    status, step, notes = _guidance(a, b, cases, repeats, totals["paired"], totals["regressed"], totals["unstable"])
    return dict(status=status, nextStep=step, notes=notes, expected=expected, before=a, after=b, cases=details, **totals)
