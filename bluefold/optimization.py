"""Turn a measured harness finding into one reviewable test-workflow change."""

from . import harness, traces
from .engine import Problem
from .engine.api import call
from .engine.files import digest

# Each diagnostic admits one bounded policy or a prompt-only alternative.
_POLICIES = {
    "repeated_success": ("reuse_read_only", True,
                         "Reuse a successful read only when the same arguments, permissions and freshness requirements still apply. Always execute required checks and writes."),
    "retry": ("limit_retries", 1,
              "Retry only transient errors on safe reads. When retries run out, use the existing fallback and never infer success from a failed call."),
    "input_growth": ("limit_history", 4,
                     "Keep only relevant optional history. Preserve all instructions, the current request, required tool results and unresolved commitments."),
    "delegation": ("limit_delegations", 1,
                   "Delegate optional work only when it requires a distinct capability. Preserve mandatory reviews and safety checks."),
}
_KINDS = {"reuse_read_only": "tools", "limit_retries": "workflow", "limit_history": "context",
          "limit_delegations": "routing", "append_instruction": "prompt"}
_RANGES = {"limit_retries": (0, 3), "limit_history": (1, 32), "limit_delegations": (0, 5)}
_GUARDS = {
    "reuse_read_only": "Use only a trusted allowlist of read-only tools. Match task, arguments, identity and permissions. Invalidate on writes or expiry. Never skip a required fresh read.",
    "limit_retries": "Apply only to transient errors on explicitly retryable reads. Keep the initial call, existing fallback and all write behavior unchanged.",
    "limit_history": "Count only optional messages. Preserve instructions, the current task, required evidence and complete tool call/result pairs.",
    "limit_delegations": "Count optional child launches across the task. Keep required reviews and safety checks, even when the limit is zero.",
    "append_instruction": "Append once to the current instruction. Preserve existing text, higher-priority constraints, model, tools and workflow settings.",
}


def validate_patch(patch):
    """Strict wire format shared by the planner, agent drafts and workflow receipts."""
    if (not isinstance(patch, dict) or set(patch) != {"schema", "op", "value"}
            or type(patch["schema"]) is not int or patch["schema"] != 1
            or not isinstance(patch["op"], str) or patch["op"] not in _KINDS):
        raise Problem("Choose one supported harness operation.")
    op, value = patch["op"], patch["value"]
    if op == "append_instruction":
        value = traces.field(value, 1000, "an instruction to append", multiline=True)
    elif op == "reuse_read_only":
        if value is not True:
            raise Problem("Only read-only reuse is supported.")
    else:
        low, high = _RANGES[op]
        if type(value) is not int or not low <= value <= high:
            raise Problem(f"Choose a whole number from {low} to {high}.")
    return dict(schema=1, op=op, value=value)


def resolve(trace, finding, op):
    if (trace["use"] != "regression" or trace.get("answerOnly") or trace.get("workflowId")
            or trace.get("promptTrial") or trace.get("trialEdited")):
        raise Problem("Choose an original regression trace with harness evidence.")
    if trace.get("changeKind") and trace.get("changeHarness", {}).get("finding") != finding:
        raise Problem("Review or remove the existing plan before starting another change.")
    if not isinstance(finding, str) or finding not in _POLICIES:
        raise Problem("Select an actionable harness finding.")
    policy, default, prompt = _POLICIES[finding]
    if op not in (policy, "append_instruction"):
        raise Problem("Choose a change supported by this finding.")
    report = harness.diagnose(trace)
    selected = next((f for f in report["findings"] if f["code"] == finding and f["proposal"]), None)
    if not selected:
        raise Problem("The current trace has no evidence for that change.", "not_ready")
    if finding == "delegation":
        default = min(report["metrics"]["agents"] - 1, _RANGES[policy][1])
    value = prompt if op == "append_instruction" else default
    return selected, validate_patch(dict(schema=1, op=op, value=value))


def _instruction(patch):
    op, value = patch["op"], patch["value"]
    title = {
        "reuse_read_only": "Reuse matching, still-valid successful reads within this task.",
        "limit_retries": f"Maximum additional attempts per eligible failed call · {value}.",
        "limit_history": f"Keep up to {value} of the most recent optional messages per model request.",
        "limit_delegations": f"Maximum optional child launches per task · {value}.",
        "append_instruction": "Append the following instruction once.",
    }[op]
    if op == "append_instruction":
        return title + "\n" + value
    return title + " " + _GUARDS[op]


def choice(patch):
    op = patch["op"]
    return dict(patch=patch, guard=_GUARDS[op], bounds=_RANGES.get(op))


@call
def harness_optimization_options(project, id, revision, finding):
    with traces.store(project) as db:
        source = traces.read(db, id, revision)
    selected, prompt = resolve(source, finding, "append_instruction")
    _, policy = resolve(source, finding, _POLICIES[finding][0])
    return dict(metric=selected["proposal"]["metric"], choices=[choice(policy), choice(prompt)])


def _preview(db, source, finding, patch, metric, threshold):
    patch = validate_patch(patch)
    selected, _ = resolve(source, finding, patch["op"])
    if metric not in ("correctness", "tokens", "cost", "latency"):
        raise Problem("Choose a measurable suite goal.")
    if type(threshold) not in (int, float) or not 0 <= threshold <= 100:
        raise Problem("Give the suite goal as a percentage from 0 to 100.")
    cases = traces.regression(db, source["version"], summaries=True)
    if not cases or any(t["example"] != source["example"] for t in cases.values()):
        raise Problem("Keep samples separate from real cases.")
    # Do not infer an old configuration from observed behavior. Highlight known
    # recoveries before a user removes retries across the whole suite.
    recoveries, examples = 0, []
    if patch["op"] == "limit_retries":
        for row in cases.values():
            t = traces.read(db, row["id"], row["revision"])
            if t.get("harness"):
                m = harness.diagnose(t)["metrics"]
                recovered = m["retries"] - m["failedRetries"] - m["unknownRetries"]
                recoveries += recovered
                if recovered and len(examples) < 5:
                    examples.append(dict(id=t["id"], name=t["name"]))
    packet = dict(finding=finding, title=selected["title"], steps=selected["steps"],
                  patch=patch, kind=_KINDS[patch["op"]], instruction=_instruction(patch),
                  metric=metric, threshold=threshold, count=len(cases), successfulRetries=recoveries, recoveryCases=examples)
    return dict(packet, stamp=digest([source["id"], traces.suite_stamp(cases), packet]))


@call
def harness_optimization_preview(project, id, revision, finding, patch, metric, threshold):
    with traces.store(project) as db:
        return _preview(db, traces.read(db, id, revision), finding, patch, metric, threshold)


@call
def save_harness_optimization(project, id, revision, finding, patch, metric, threshold, stamp):
    """Save a local plan only. Workflow execution requires a separate approval."""
    with traces.store(project, writing=True) as db:
        source = traces.read(db, id, revision)
        packet = _preview(db, source, finding, patch, metric, threshold)
        if packet["stamp"] != stamp:
            raise Problem("The patch, goal or baseline changed. Review the optimization again.", "not_ready")
        target = ("Preserve every baseline pass and meet the suite goal on the same tasks. "
                  "Check the recorded behavior and any missing measurements before deciding.")
        return save_plan(db, source, packet, target)


def save_plan(db, source, packet, target):
    """Persist only the validated workflow fields from a confirmed preview."""
    source.update(**traces.plan_metadata(source), changeKind=packet["kind"], changeNote=packet["instruction"], changeTarget=target,
                  changeMetric=packet["metric"], changeThreshold=packet["threshold"], changePaper=None,
                  changeHarness=dict(finding=packet["finding"], patch=packet["patch"]))
    return traces._with_findings(traces.persist(db, source))
