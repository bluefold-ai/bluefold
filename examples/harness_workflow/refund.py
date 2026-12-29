#!/usr/bin/env python3
"""Offline retry experiment for Loopomi's synthetic refund tasks."""

import json
import re
import sys


def retry_limit(patch):
    if (not isinstance(patch, dict) or set(patch) != {"schema", "op", "value"}
            or type(patch["schema"]) is not int or patch["schema"] != 1
            or patch["op"] != "limit_retries" or type(patch["value"]) is not int
            or not 0 <= patch["value"] <= 3):
        raise ValueError("This example only supports a version 1 retry limit.")
    return patch["value"]


def run(request):
    # The structured setting controls the run. The instruction describes the same change.
    retries = retry_limit(request["patch"]) if "patch" in request else 1
    match = re.fullmatch(r"Classify refund (RF-\d{3})\. Lookup result: (pending|settled|unavailable)\. "
                         r"Reply settled, pending or unknown\.", request["task"])
    if not match:
        raise ValueError("Use the refund sample tasks.")
    case, receipt = match.groups()
    errors = 0
    response = "unknown"
    for attempt in range(retries + 1):
        # In the sample, the first read for RF-016 times out. Missing receipts stay unavailable.
        if receipt == "unavailable" or (case == "RF-016" and attempt == 0):
            errors += 1
            continue
        response = receipt
        break
    result = dict(response=response, toolCalls=attempt + 1, toolErrors=errors)
    if "patch" in request:
        result["appliedPatch"] = request["patch"]
    return result


if __name__ == "__main__":
    print(json.dumps(run(json.load(sys.stdin))))
