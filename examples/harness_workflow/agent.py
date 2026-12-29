#!/usr/bin/env python3
"""Offline harness adapter. Simulated shipment reads, reviewers and model.

Run with Loopomi installed. A task such as "Status reads: timeout, shipped"
specifies transient failures followed by one immutable result for this request.
"""

import json
import sys

from bluefold.optimization import validate_patch

SAFE_READS = {"shipment_status"}
BASE = "Report the shipment status. Use unknown if the read failed."
HISTORY = ("Order placed.", "Payment received.", "Label created.", "Courier notified.")


def lookup(task, policy):
    prefix, _, raw = task.partition(":")
    outcomes = [s.strip() for s in raw.split(",")]
    if (prefix != "Status reads" or any(x != "timeout" for x in outcomes[:-1])
            or outcomes[-1] not in {"shipped", "pending", "timeout", "denied"}):
        raise ValueError("Use a shipment fixture such as 'Status reads: timeout, shipped'.")

    calls = errors = 0
    cache = {}  # One task, identity and permission scope. No writes or expiry in this fixture.

    def read(tool, item):
        nonlocal calls, errors
        if tool not in SAFE_READS:
            raise ValueError("Unsupported read.")
        if (tool, item) in cache:
            return cache[tool, item]
        for _ in range(1 + policy.get("limit_retries", 1)):
            value = outcomes[min(calls, len(outcomes) - 1)]
            calls += 1
            if value in {"shipped", "pending"}:
                if policy.get("reuse_read_only"):
                    cache[tool, item] = value
                return value
            errors += 1
            if value != "timeout":
                break
        return "unknown"

    status = read("shipment_status", "current")
    if status != "unknown":
        # A second consumer needs the same confirmed result.
        status = read("shipment_status", "current")
    return status, calls, errors


def simulated_model(messages, reviews):
    """This stub recognizes one formatting instruction. It never contacts a model."""
    status = dict(messages)["tool_result"] if reviews["evidence"] else "unknown"
    return status.upper() if "Use uppercase." in messages[0][1].splitlines() else status


def run(request, *, model=simulated_model):
    # In a patched run, instruction describes the patch. Apply only the structured value.
    patch = validate_patch(request["patch"]) if "patch" in request else None
    policy = {patch["op"]: patch["value"]} if patch else {"append_instruction": request["instruction"]}
    task = request["task"]
    status, calls, errors = lookup(task, policy)

    extra = policy.get("append_instruction")
    prompt = BASE + ("\n" + extra if extra else "")
    history = HISTORY[-policy.get("limit_history", len(HISTORY)):]
    messages = [("system", prompt), *(("history", item) for item in history),
                ("user", task), ("tool_call", "shipment_status"), ("tool_result", status)]

    # Simulate a mandatory evidence reviewer and two optional reviewers.
    reviews = {"evidence": status in {"pending", "shipped"}}
    optional = [("delivery", lambda: status == "shipped"), ("context", lambda: "Label created." in history)]
    for name, reviewer in optional[:policy.get("limit_delegations", len(optional))]:
        reviews[name] = reviewer()

    response = model(messages, reviews)
    result = dict(response=response, toolCalls=calls, toolErrors=errors)
    if patch:
        result["appliedPatch"] = patch
    return result


if __name__ == "__main__":
    print(json.dumps(run(json.load(sys.stdin))))
