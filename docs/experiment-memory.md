# Learn from earlier experiments

Yoomi rebuilds experiment memory from the open project's saved runs and benchmarks. Reopening a project restores the evidence. No additional service, embedding index or account is required. Reading the history does not launch a job, contact a model server or send a prompt.

## Post-training

Open a finished Yoomi run or a linked trial in **Post-training**. **Experiment memory** appears when there are related attempts. Refresh it after another run finishes. Select a completed pair to inspect the original practice answers. The comparison uses the same model revision, trainer version, device type, recorded computer, data splits and settings apart from the variable being tested. The device type and computer name cannot establish physical GPU identity.

- A row describes a change to step count, learning rate or batch size. The time allowance of a bounded session can change. Quality claims still require completion of both step schedules, checked job inputs, matching evaluation conditions and complete paired practice answers. Missing evidence, pending jobs and failures remain visible without a quality score.
- A candidate can fix five questions and break a different one. Both counts matter. Yoomi uses the same practice checks as **Compare training runs** and never reads final test answers to rank trials.
- If a trial both fixes and breaks answers, Yoomi proposes a value between the baseline and the nearest attempted value in that direction. Steps and batch size use an integer midpoint. Learning rate uses a rounded geometric midpoint. The current view scores up to twelve recent attempts. Older attempted values remain reserved. A clean improvement prompts independent verification. Contradictory repeats at the same setting cannot qualify as a clean result in this window.
- With matching logged counters, the view compares the highest observed VRAM usage and the most recent rates and timings. Each series needs at least three readings per run. These descriptive values do not control the quality verdict. Match token counts, GPU placement, sequence lengths and warmup before drawing performance conclusions. See [training hardware](training-hardware.md).

**Review next experiment** checks the selected value. **Create experiment draft** rechecks the evidence and creates a local job with the other settings preserved. A new draft, changed answer or altered job can invalidate the plan. Start training separately. External logs and remote runs cannot start a local training job through this control.

The existing **Plan better runs** flow can use the local fixed plan within an approved run and time budget. It consults eligible practice comparisons before searching neighboring settings, avoids repeating prior values and stops for outstanding trials or a clean candidate. A user-selected planning agent can receive aggregate counts of fixed and regressed practice answers from matching runs in addition to the usual training summary. The memory feature never supplies case text to the agent.

## Inference

Start from **Test GPU hypothesis** in [Live monitor](remote-gpu.md#diagnose-a-slow-model), enable **Sample NVIDIA GPUs** on the matched endpoint, run the reviewed sweep and use **Verify recommendation**. Open the original result to see matched verification records. The service verdict, measured change and recurrence of the bottleneck remain separate.

Yoomi considers up to five distinct verified pairs among the forty most recent project records. The workload, endpoint definitions, serving notes, monitored GPU fingerprint, hypothesis, base concurrency, request settings, objective and limits must match. The other tested loads may differ. Deleted or inconsistent source evidence is skipped. Even matching profiles cannot detect a silent change in weights behind a URL.

If a midpoint has already been covered by a matched repeat with a decisive verdict, Yoomi links to that evidence instead of proposing the same midpoint again. A percentage compares the selected load with the lowest load in the repeat. Positive favors the selected load. An unchanged concurrency or zero baseline has no percentage. A timing difference between repeated arms at the same load cannot establish a speedup.

## Agent regression

A failed case can catch a future regression long after the first fix. Yoomi rebuilds a retest order from the regression cases already saved in a project. Use `api.regression_memory(project, baseline, history)` with a baseline version and an explicit list of later versions, oldest first. Pass `[]` for a first investigation. Keep reserved test versions out of the list.

If a case fails in any selected version, it enters `priority` once. The latest failures (`unresolved`) come first, followed by earlier failures that now pass (`repaired`). Within each group the baseline order is stable. The full `inputs` list ends with every other control. A repaired case moves back to the front if it fails again. Each entry in `versions` records the version name, failed IDs and correct count, starting with the baseline.

Use `nextAction` to decide whether to repair the remaining failures or verify the clean result on fresh cases. A clean result by itself never authorizes a release. Use [the regression checks](regression.md) to review a change against a known good version.

### Retest a candidate

For a project with saved versions `v1` and `v2`, supply a local `run_case(prompt)` that returns a dictionary containing `response` and any required checks. This example runs the candidate only when the latest version still has a failure.

```python
from yoomi import api


def retest(project, run_case):
    plan = api.regression_memory(project, "v1", ["v2"])
    if plan["nextAction"] == "verify":
        return plan
    replies = [
        dict(run_case(row["prompt"]), id=row["id"])
        for row in plan["inputs"]
    ]
    api.score_traces(project, "v1", "v3", plan["stamp"], replies)
    return api.regression_memory(project, "v1", ["v2", "v3"])
```

The plan reads one local snapshot. It only returns IDs and prompts for model input. Treat the prompts as private project data. The stamp identifies the original baseline suite, so changing or removing a baseline case invalidates a pending submission. Rebuild the plan after a history edit. A recorded version must cover the same IDs, prompts and references as the baseline. Unverified or simulated results, stale workflows and incompatible external checks cannot drive this ordering. Evaluate multi-attempt workflows with `workflow_stability` before selecting a separate single-execution suite.

## Classifier research

[Research alternatives](desktop-classifier.md#research-alternatives) stores short-label classifier trials in the project's Eval database. An exact match includes the ordered development inputs, answers and references, seed examples, validation identity, fold protocol, implementation revision, runtime, accuracy target and latency limit. Changing one allows a new trial. Increasing the trial budget alone continues with untried methods.

For a similar workload, Yoomi groups trials by platform, machine architecture, Python version, classifier revision, and coarse ranges for input count, label count and prompt length. It prefers methods with no previous development losses and acceptable average timings, then ranks them by mean cross-validation accuracy and p95. A multi-trial round leaves room for an untested method when possible. Validation results are recorded separately and excluded from this ranking. A past score cannot satisfy the current acceptance checks.

The [CLI Assistant study](../examples/inference/docs-assistant/memory-loop/) shows a complete run. For optional sharing and storage details see [local method summaries](desktop-classifier.md#experiment-memory).
