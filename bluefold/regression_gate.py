"""Apply CI requirements to a Verify scorecard without rerunning any tasks.

Only issues[].id contains user text. Callers must omit it from shared reports
unless the user has explicitly opted in to displaying case IDs.
"""

import math

from .engine import Problem

_STATUS = {"blocked": "failed", "incomplete": "inconclusive", "review": "passed"}


def _side(measured, side):
    stats = measured[side]
    count = stats["pass"] + stats["fail"] + stats["unverified"]
    graded = count and not stats["unverified"]
    # Explicitly select the public aggregates. The card and its rows can contain
    # identifiers, verification metadata and records from the user's project.
    result = {key: stats[key] for key in ("pass", "fail", "unverified", "externalChecks", "elapsedCount",
                                          "tokenCount", "costCount", "totalTokens", "totalCostUsd")}
    result.update(count=count, attempts=measured.get(side + "Attempts", 1),
                  passRate=100 * stats["pass"] / count if graded else None,
                  p95Ms=stats["p95Ms"] if stats["elapsedCount"] == count else None,
                  tokensPerPass=stats["tokensPerPass"] if graded else None,
                  costPerPass=stats["costPerPass"] if graded else None)
    if any(v is not None and (type(v) not in (int, float) or not math.isfinite(v) or v < 0)
           for v in result.values()):
        raise Problem("A recorded version has invalid measurements.")
    return result


def _issues(card, *, require_checks, duration, cost, tokens):
    limits = card["limits"]
    regressions = set(card.get("efficiency", {}).get("regressedNames", ()))
    for row in card["rows"]:
        name, change = row["name"], row["change"]
        a, b = row["before"], row["after"]
        pair = (a, b)
        # Sample provenance still matters when a task was excluded from scoring.
        if any(t and (t.get("example") or t.get("promptTrial") or t.get("experimentId")
                      or t.get("stateSource") == "simulation") for t in pair):
            yield dict(id=name, reason="simulated")
        if change in ("missing", "changed"):
            yield dict(id=name, reason=change)
            continue
        if name in regressions or change == "regressed":
            yield dict(id=name, reason="regressed")
        elif row.get("evidenceReason"):
            if row["evidenceReason"] != "simulation":
                yield dict(id=name, reason=row["evidenceReason"])
        elif change == "unknown":
            yield dict(id=name, reason="unverified")
        elif b["checked"] == "fail":
            yield dict(id=name, reason="failed")
        if b["status"] == "error":
            yield dict(id=name, reason="runtime_error")
        if any(t["status"] == "unknown" and not t.get("answerOnly") for t in pair):
            yield dict(id=name, reason="runtime_unknown")
        if b.get("checkMissing") or require_checks and any(t.get("verdict") not in ("pass", "fail") for t in pair):
            yield dict(id=name, reason="missing_check")
        if any(t.get("trialEdited") or t.get("workflowEdited") for t in pair):
            yield dict(id=name, reason="edited")
        for field, limit, needed, subject, issue in (
            ("durationMs", limits["deadline_ms"], duration, "duration", "deadline"),
            ("costUsd", limits["budget_usd"], cost, "cost", "budget"),
        ):
            if (needed or limit is not None) and any(t.get(field) is None for t in pair):
                yield dict(id=name, reason="missing_" + subject)
            if limit is not None and b.get(field) is not None and b[field] > limit:
                yield dict(id=name, reason=issue)
        if tokens and any(t.get("inputTokens") is None or t.get("outputTokens") is None for t in pair):
            yield dict(id=name, reason="missing_tokens")


def evaluate(card, *, min_pass_rate=None, max_p95_ms=None, max_tokens_per_pass=None, max_cost_per_pass=None,
             require_checks=False):
    """Evaluate a scorecard made with for_regression=True in one read snapshot."""
    if type(require_checks) is not bool:
        raise Problem("Choose whether to require external checks.")
    if min_pass_rate is not None and (type(min_pass_rate) not in (int, float) or not 0 <= min_pass_rate <= 100):
        raise Problem("Give the minimum pass rate as a percentage from 0 to 100.")
    caps = (
        ("max_p95_ms", "P95 duration (ms)", max_p95_ms, "p95Ms", "elapsedCount"),
        ("max_tokens_per_pass", "Tokens per pass", max_tokens_per_pass, "tokensPerPass", "tokenCount"),
        ("max_cost_per_pass", "Cost per pass (USD)", max_cost_per_pass, "costPerPass", "costCount"),
    )
    require_checks = require_checks or card["limits"]["require_checks"]
    measured = card.get("efficiency", card)
    before, after = _side(measured, "before"), _side(measured, "after")
    sides = before, after
    cases, excluded = card["cases"], card["excluded"]
    covered = bool(cases and not excluded and all(s["count"] == cases * s["attempts"] for s in sides))
    checks = []

    def check(key, status, message):
        checks.append(dict(id=key, status=status, message=message))

    check("coverage", "passed" if covered else "inconclusive",
          f"Matched {cases} of {cases + excluded} tasks." if cases or excluded else "No comparable tasks.")
    evidence = card["evidence"]
    # Only the explicit minimum allows failures already present in the baseline.
    # The alternate assessment retains Verify's runtime, goal and evidence checks.
    relaxed = min_pass_rate is not None and "regressionStatus" in evidence
    verdict = evidence["regressionStatus" if relaxed else "status"]
    reasons = evidence["regressionReasons" if relaxed else "reasons"]
    check("evidence", _STATUS[verdict], "Verify found no blockers." if verdict == "review" else reasons[0])
    regressed = measured["regressed"]
    comparable = covered and not (card["unknown"] or card["evidenceGaps"] or card["checkGaps"]
                                  or before["unverified"] or after["unverified"])
    if require_checks:
        complete = (covered and not card["checkGaps"] and not card["evidenceGaps"]
                    and all(s["externalChecks"] == s["count"] for s in sides))
        check("require_checks", "passed" if complete else "inconclusive",
              "All attempts have comparable external checks." if complete else "Missing, unverified or incomparable external checks.")
        comparable = comparable and complete
    if regressed:
        check("regressions", "failed", "One previously passing task failed." if regressed == 1 else
              f"{regressed} previously passing tasks failed.")
    elif not comparable or verdict == "incomplete":
        check("regressions", "inconclusive", "Comparable evidence is missing for some tasks.")
    else:
        check("regressions", "passed", "No previously passing task failed.")

    if min_pass_rate is not None:
        if not comparable or verdict == "incomplete":
            check("min_pass_rate", "inconclusive", "Cannot establish the pass rate on the complete suite.")
        else:
            rate = after["passRate"]
            check("min_pass_rate", "passed" if rate >= min_pass_rate else "failed",
                  f"Pass rate {rate:.6g}% (minimum {min_pass_rate:g}%).")
    for key, label, cap, metric, coverage in caps:
        if cap is None:
            continue
        if type(cap) not in (int, float) or not 0 <= cap < 2**53:
            raise Problem(f"{label} requires a nonnegative limit below 2^53.")
        value = after[metric]
        if not comparable or verdict == "incomplete" or value is None:
            check(key, "inconclusive", f"{label} needs comparable results and complete measurements.")
        elif value > cap and not (metric == "costPerPass" and math.isclose(value, cap, rel_tol=1e-14)):
            check(key, "failed", f"{label} {value:.6g} exceeded {cap:g}.")
        elif any(s[coverage] < s["count"] for s in sides):
            check(key, "inconclusive", f"{label} needs measurements on both versions.")
        else:
            check(key, "passed", f"{label} {value:.6g} within {cap:g}.")

    statuses = {c["status"] for c in checks}
    status = "failed" if "failed" in statuses else "inconclusive" if "inconclusive" in statuses else "passed"
    issues = list(_issues(card, require_checks=require_checks, duration=max_p95_ms is not None,
                          cost=max_cost_per_pass is not None, tokens=max_tokens_per_pass is not None))
    return dict(schemaVersion=1, status=status, cases=cases, excluded=excluded, fixed=card["fixed"],
                regressed=regressed, before=before, after=after, checks=checks, issues=issues)
