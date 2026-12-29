# Learn from earlier experiments

Loopomi rebuilds experiment memory from the open project's saved runs and benchmarks. Reopening a project restores the evidence. No additional service, embedding index or account is required. Reading the history does not launch a job, contact a model server or send a prompt.

## Post-training

Open a finished Loopomi run or a linked trial in **Post-training**. **Experiment memory** appears when there are related attempts. Refresh it after another run finishes. Select a completed pair to inspect the original practice answers. The comparison uses the same model revision, trainer version, device type, recorded computer, data splits and settings apart from the variable being tested. The device type and computer name cannot establish physical GPU identity.

- A row describes a change to step count, learning rate or batch size. The time allowance of a bounded session can change. Quality claims still require completion of both step schedules, checked job inputs, matching evaluation conditions and complete paired practice answers. Missing evidence, pending jobs and failures remain visible without a quality score.
- A candidate can fix five questions and break a different one. Both counts matter. Loopomi uses the same practice checks as **Compare training runs** and never reads final test answers to rank trials.
- If a trial both fixes and breaks answers, Loopomi proposes a value between the baseline and the nearest attempted value in that direction. Steps and batch size use an integer midpoint. Learning rate uses a rounded geometric midpoint. The current view scores up to twelve recent attempts. Older attempted values remain reserved. A clean improvement prompts independent verification. Contradictory repeats at the same setting cannot qualify as a clean result in this window.
- With matching logged counters, the view compares the highest observed VRAM usage and the most recent rates and timings. Each series needs at least three readings per run. These descriptive values do not control the quality verdict. Match token counts, GPU placement, sequence lengths and warmup before drawing performance conclusions. See [training hardware](training-hardware.md).

**Review next experiment** checks the selected value. **Create experiment draft** rechecks the evidence and creates a local job with the other settings preserved. A new draft, changed answer or altered job can invalidate the plan. Start training separately. External logs and remote runs cannot start a local training job through this control.

The existing **Plan better runs** flow can use the local fixed plan within an approved run and time budget. It consults eligible practice comparisons before searching neighboring settings, avoids repeating prior values and stops for outstanding trials or a clean candidate. A user-selected planning agent can receive aggregate counts of fixed and regressed practice answers from matching runs in addition to the usual training summary. The memory feature never supplies case text to the agent.

## Inference

Start from **Test GPU hypothesis** in [Live monitor](remote-gpu.md#diagnose-a-slow-model), enable **Sample NVIDIA GPUs** on the matched endpoint, run the reviewed sweep and use **Verify recommendation**. Open the original result to see matched verification records. The service verdict, measured change and recurrence of the bottleneck remain separate.

Loopomi considers up to five distinct verified pairs among the forty most recent project records. The workload, endpoint definitions, serving notes, monitored GPU fingerprint, hypothesis, base concurrency, request settings, objective and limits must match. The other tested loads may differ. Deleted or inconsistent source evidence is skipped. Even matching profiles cannot detect a silent change in weights behind a URL.

If a midpoint has already been covered by a matched repeat with a decisive verdict, Loopomi links to that evidence instead of proposing the same midpoint again. A percentage compares the selected load with the lowest load in the repeat. Positive favors the selected load. An unchanged concurrency or zero baseline has no percentage. A timing difference between repeated arms at the same load cannot establish a speedup.
