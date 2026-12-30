"""Prioritize a complete regression suite from explicitly selected local runs."""

from . import agent_metrics, traces, verification, workflows
from .engine import Problem


def _check_run(db, rows):
    for row in rows.values():
        if row.get("workflowAttempts", 1) != 1:
            raise Problem("Use the stability report for repeated workflow attempts.")
        if any(row.get(k) for k in ("example", "promptTrial", "experimentId", "trialEdited", "workflowEdited")):
            raise Problem("Use real executions without sample data, simulated trials or edited trial results.")
        if not row.get("answerOnly") and row["status"] != "ok":
            raise Problem("Resolve runtime errors or unknown execution status before planning a retest.")
    workflow = next((r for r in rows.values() if r.get("workflowId")), None)
    if workflow:
        source = traces.read(db, workflow["trialSource"], workflow["trialRevision"])
        workflows.require_current(db, source, workflow)


def memory(project, baseline, history):
    """Rebuild in one snapshot. The stamp still addresses the original, unsorted suite."""
    if not isinstance(history, list):
        raise Problem("Give an ordered list of versions, oldest first.")
    versions = [traces.field(v, 40, "a version") for v in [baseline, *history]]
    if len(set(versions)) != len(versions):
        raise Problem("Choose each version only once, including the baseline.")

    summaries = []
    seen = set()
    checks = {}
    with traces.store(project) as db:
        cases = traces.regression(db, versions[0])
        if not cases:
            raise Problem("Choose a baseline with labelled regression cases.")
        for version in versions:
            rows = cases if version == versions[0] else traces.regression(db, version)
            if rows.keys() != cases.keys():
                raise Problem("Every version must cover the same regression cases.")
            _check_run(db, rows)
            failed = []
            for name, original in cases.items():
                row = rows[name]
                if (row["prompt"], row["expected"]) != (original["prompt"], original["expected"]):
                    raise Problem("The task input or reference answer changed between versions.")
                outcome = agent_metrics.checked_outcome(row)
                if outcome == "unknown" or row.get("checkMissing") or row.get("verdict") == "unknown":
                    raise Problem("Resolve unverified answers and missing checks before planning a retest.")
                if row.get("verdict") is not None:
                    checks.setdefault(name, []).append({k: row.get(k) for k in ("check", "state", "verdict")})
                if outcome == "fail":
                    failed.append(name)
            summaries.append(dict(version=version, failed=failed, correct=len(cases) - len(failed)))
            seen.update(failed)

    # Compare the whole sequence: two candidates can reuse the same run even
    # when each one looks independent of the baseline.
    if any(len(group) != len(versions) or verification.group_issue(group) for group in checks.values()):
        raise Problem("Use matching external checks and comparable live evidence across all versions.")

    unresolved = summaries[-1]["failed"]
    repaired_ids = seen.difference(unresolved)
    repaired = [name for name in cases if name in repaired_ids]
    priority = unresolved + repaired
    order = priority + [name for name in cases if name not in seen]
    return dict(stamp=traces.suite_stamp(cases), inputs=[dict(id=n, prompt=cases[n]["prompt"]) for n in order],
                priority=priority, unresolved=unresolved, repaired=repaired, versions=summaries,
                nextAction="repair" if unresolved else "verify")
