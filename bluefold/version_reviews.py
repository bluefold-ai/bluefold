"""Pair two recorded versions under the CLI rules, without importing traces into the project."""

import datetime
import hashlib
import json
from pathlib import Path

from . import __version__, project_reports, regression_reports, traces
from .engine import Problem
from .engine.api import call
from .engine.files import digest


def _summary(review):
    result = review["report"]
    verdict = {"passed": "Check passed", "failed": "Check failed", "inconclusive": "Inconclusive"}[result["status"]]
    scores = " → ".join(f"{side['pass']}/{side['count']}" for side in (result["before"], result["after"]))
    return dict(
        id=review["id"], workspace=review["workspace"], kind="version_review", title=f"Version comparison · {scores}",
        subtitle=f"{verdict} · {result['fixed']} fixed · {result['regressed']} regressed",
        status="review" if result["status"] == "passed" else "attention",
        detail=f"{result['cases']} matched · {result['excluded']} excluded. " + review["nextStep"],
        ref=dict(reportId=review["id"]), updatedAt=review["createdAt"],
    )


@call
def compare_versions(baseline, candidate, policy=None, workspace="agent", project=None, save_stamp=None):
    """Preview file contents. To save, resubmit the inputs and the project-bound preview stamp."""
    from .regression_cli import review_data

    if workspace not in ("agent", "inference"):
        raise Problem("Choose Agent or Inference for the comparison.")
    if project is not None or save_stamp is not None:
        project_reports.check_project(project)
    result, cases = review_data(baseline, candidate, policy)
    sources = {key: hashlib.sha256(text.encode()).hexdigest()
               for key, text in (("baseline", baseline), ("candidate", candidate))}
    # File names and free-form TOML comments can contain private information.
    # Keep only the effective policy and approved display fields.
    settings = "\n".join(f"{k} = {json.dumps(v)}" for k, v in sorted(result["policy"].items()))
    review = dict(report=result, cases=cases, workspace=workspace, version=__version__, sources=sources,
                  policyToml=settings, command=regression_reports.command(result),
                  simulated=any(issue["reason"] == "simulated" for issue in result["issues"]),
                  nextStep=regression_reports.next_step(result, desktop=True), markdown=regression_reports.markdown(result))
    scope = str(Path(project).resolve()) if project else None
    stamp = digest(["version-review-v1", scope, review])
    if save_stamp is None:
        return dict(review, stamp=stamp)
    if save_stamp != stamp:
        raise Problem("The comparison changed. Review the files and policy again before saving.", "changed")
    if review["simulated"]:
        raise Problem("Simulated comparisons stay temporary. Use recorded results to save a report.")
    # Repeated clicks and concurrent saves refer to one immutable review. The
    # project flag revision stays unchanged, including after archival.
    key = "versions:" + stamp
    with traces.store(project, writing=True) as db:
        existing = project_reports.snapshot(db, key, "version_review")
        if existing:
            return existing
        review.update(id=key, createdAt=datetime.datetime.now(datetime.UTC).isoformat())
        project_reports.save_snapshot(db, _summary(review), review)
    return review


@call
def version_review(project, id):
    """Reopen exactly what was reviewed, including the original redacted CI artifacts."""
    project_reports.check_project(project)
    traces.field(id, 256, "a report ID")
    with traces.store(project) as db:
        review = project_reports.snapshot(db, id, "version_review")
        if review is None:
            raise Problem("This report is unavailable in the selected project.", "not_found")
        return review
