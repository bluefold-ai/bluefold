"""Run a user-configured test workflow against a frozen labelled suite."""

import uuid
from pathlib import Path

from . import platforms, traces, workflow_reliability, workflow_runner
from .engine import Problem, tasks
from .engine.api import call
from .engine.files import digest

tasks.WORK["workflow"] = __name__


@call
def workflows():
    platforms.require_training()
    return workflow_runner.workflows()


def _packet(db, id, revision, workflow, version, attempts=1):
    platforms.require_training()
    t = traces.read(db, id, revision)
    if t["use"] != "regression" or not t.get("changeKind"):
        raise Problem("Choose a regression case with a planned change.")
    version = traces.field(version, 32, "a new version")
    if type(attempts) is not int or not 1 <= attempts <= 5:
        raise Problem("Choose a whole number of attempts from 1 to 5.")
    versions = [version] + [f"{version} ({i})" for i in range(2, attempts + 1)]
    if any(db.execute("SELECT 1 FROM traces WHERE json_extract(summary,'$.version')=? LIMIT 1", (v,)).fetchone() for v in versions):
        raise Problem("That version already exists. Choose a new one.")
    cases = traces.regression(db, t["version"])
    if not 1 <= len(cases) <= 12 or any(row["example"] != t["example"] for row in cases.values()):
        raise Problem("Use a baseline of up to 12 cases. Keep samples separate from real cases.")
    baseline = t.get("changeReading", {}).get("baseline")
    if t.get("changeHarness") and baseline and baseline != traces.reading_baseline(cases.values()):
        raise Problem("The regression baseline changed. Review the cases and create a new retry plan.", "changed")
    runner = workflow_runner.configured(workflow)
    public = dict(name=runner.name, version=version, instruction=t["changeNote"],
                  inputs=[row["prompt"] for row in cases.values()], count=len(cases), attempts=attempts, versions=versions)
    if "changeHarness" in t:
        plan = t["changeHarness"]
        if not isinstance(plan, dict):
            raise Problem("Review the harness patch again before running.", "not_ready")
        public["patch"] = runner.review_patch(plan.get("patch"))
    stamp = digest([public, workflow, runner.stamp, id, revision, traces.suite_stamp(cases)])
    return dict(public, stamp=stamp), runner, cases


@call
def workflow_preview(project, id, revision, workflow, version, attempts=1):
    with traces.store(project) as db:
        return _packet(db, id, revision, workflow, version, attempts)[0]


@call
def run_workflow(project, id, revision, workflow, version, stamp, approved, attempts=1):
    if approved is not True:
        raise Problem("Review and approve the workflow before starting.")
    packet = workflow_preview(project, id, revision, workflow, version, attempts)
    if packet["stamp"] != stamp:
        raise Problem("The workflow or inputs changed. Review them again.", "not_ready")
    # Only references go to the worker. Never persist approved requests in a task log.
    args = dict(project=str(Path(project).absolute()), id=id, revision=revision, workflow=workflow,
                version=packet["version"], stamp=stamp, attempts=attempts)
    key = digest([args["project"], packet["version"]])
    return tasks.begin("workflow", {"source": id}, args, id="workflow-" + key[:24],
                       total=packet["count"] * attempts, unit="calls")


def _save(db, old, answer, version, metadata, *, sibling_check=False):
    duration = answer["durationMs"]
    events = [dict(kind="agent", label="Workflow process", startMs=0, durationMs=duration, parent=None, status="ok")]
    # Aggregate tool counters have no order or timestamps. Do not synthesize spans.
    data = dict(source="bluefold", status="ok", events=events, inputTokens=None, outputTokens=None,
                notes=["Elapsed time includes process startup. Tool totals and usage come from the workflow."])
    if "steps" in answer:
        data.update(events=answer["steps"], workflowSteps=True)
        data["notes"].append("The workflow supplied the recorded order and labels. Individual step times are unavailable.")
    elif metadata.get("samplePolicy"):
        events[0]["label"] = "Offline refund simulation"
        data.update(durationMs=None, notes=["Simulated lookup counts. No provider, real tool, timing or cost measurements."])
    if metadata.get("harnessApplied"):
        data.update(toolCallsReported=answer["toolCallsReported"], toolErrorsReported=answer["toolErrorsReported"])
        data["notes"].append("The workflow reported applying the approved harness patch. Bluefold cannot inspect how it was applied.")
    data.update(traces.stored_evidence(answer))
    row = traces.make(data, old["name"], version, old["example"])
    if "verdict" not in row and (old.get("verdict") is not None or sibling_check):
        # The check remains unresolved in Monitor and when this version becomes a new baseline.
        row.update(verdict="unknown", checkMissing=True)
    actual = answer["response"]
    row.update(use="regression", prompt=old["prompt"], expected=old["expected"], actual=actual,
               outcome=traces.outcome(old["expected"], actual), toolCalls=answer["toolCalls"],
               toolErrors=answer["toolErrors"], **metadata)
    return traces.persist(db, row)


def work(task, project, id, revision, workflow, version, stamp, attempts=1):
    def verified(db):
        task.check()
        snapshot = _packet(db, id, revision, workflow, version, attempts)
        if snapshot[0]["stamp"] != stamp:
            raise Problem("The workflow or inputs changed. No results were saved.", "not_ready")
        return snapshot

    with traces.store(project) as db:
        packet, _, cases = verified(db)
    batches = []
    for i in range(attempts):
        answers = []
        for j, prompt in enumerate(packet["inputs"]):
            task.tell(f"Attempt {i + 1} of {attempts}", done=i * len(cases) + j, at_once=True)
            with traces.store(project) as db:
                _, runner, _ = verified(db)
            answers.append(runner.run(prompt, packet["instruction"], check=task.check, patch=packet.get("patch")))
        batches.append(answers)
    run = uuid.uuid4().hex
    checked = {index for batch in batches for index, answer in enumerate(batch) if answer.get("verdict") is not None}
    with traces.store(project, writing=True) as db:
        verified(db)
        for i, (name, answers) in enumerate(zip(packet["versions"], batches, strict=True), 1):
            meta = dict(workflowId=run, workflowAttempt=i, workflowAttempts=attempts, workflowCases=len(cases),
                        workflowBaseline=traces.suite_stamp(cases), trialSource=id, trialRevision=revision)
            if "patch" in packet:
                meta["harnessApplied"] = True
            for index, (old, answer) in enumerate(zip(cases.values(), answers, strict=True)):
                _save(db, old, answer, name, meta, sibling_check=index in checked)
        task.check()
    task.tell(done=len(cases) * attempts, at_once=True)
    return dict(workflowId=run, scored=len(cases) * attempts, version=version, versions=packet["versions"])


def _cohort(db, row):
    count = row.get("workflowAttempts", 1)
    if type(count) is not int or not 2 <= count <= 5:
        raise Problem("Choose a workflow with repeated attempts.")
    groups = [[] for _ in range(count)]
    baseline_version = None
    for item in traces.records(db, "regression", summaries=True):
        if item["id"] == row.get("trialSource"):
            baseline_version = item["version"]
        if item.get("workflowId") == row["workflowId"]:
            index = item.get("workflowAttempt")
            if type(index) is not int or not 1 <= index <= count:
                raise Problem("The workflow attempt numbers changed.")
            groups[index - 1].append(traces.read(db, item["id"], item["revision"]))
    # Older workflows did not persist the check requirement. Use the original baseline only if it is intact.
    checked = set()
    if baseline_version:
        baseline = traces.regression(db, baseline_version, summaries=True)
        if traces.suite_stamp(baseline) == row.get("workflowBaseline"):
            checked.update(name for name, t in baseline.items() if t.get("verdict") is not None)
    report = workflow_reliability.summarize(groups, baseline_checks=checked)
    versions = [group[0]["version"] for group in groups]
    if any(len(traces.regression(db, v, summaries=True)) != report["cases"] for v in versions):
        raise Problem("The repeated versions contain unrelated cases. Run the workflow again.")
    return dict(report, versions=versions)


@call
def workflow_stability(project, version):
    """Rebuild a repeat report from all members of one completed workflow."""
    with traces.store(project) as db:
        suite = traces.regression(db, version, summaries=True)
        row = next((t for t in suite.values() if t.get("workflowId")), None)
        if not row:
            raise Problem("This version has no recorded workflow.")
        return _cohort(db, row)


def require_current(db, source, candidate):
    rows = traces.regression(db, candidate["version"], summaries=True)
    if not any(t.get("workflowId") for t in rows.values()):
        return
    baseline = traces.regression(db, source["version"], summaries=True)
    if (not candidate.get("workflowId") or len(rows) != candidate["workflowCases"]
            or candidate["workflowBaseline"] != traces.suite_stamp(baseline)
            or any(t.get("workflowId") != candidate["workflowId"] for t in rows.values())):
        raise Problem("The workflow suite changed. Run it again before deciding.", "not_ready")
    if candidate.get("workflowAttempts", 1) > 1:
        _cohort(db, candidate)
