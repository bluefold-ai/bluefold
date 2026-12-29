# Loopomi community roadmap

Did an agent or model really improve? Check whether a scoring rule, a trace import or a truncated reply could hide a regression. Each question below has a first step you can take without an agent account, a GPU or production data.

[Choose a smaller task](CONTRIBUTING.md#pick-a-first-contribution) or [offer to review an area](MAINTAINERS.md#areas).

## Now

### Can a developer verify a fix on their own agent?

[Start with three local results](docs/eval.md#start-with-your-own-results). Replace them with a reduced example from your own agent. Find a failure, identify a passing case to protect, test a single change and replay both. Report the first step that required manual work outside your usual test harness. Include a synthetic example and the expected decision.

We prioritize changes that make this comparison easier to reproduce or prevent an unsupported conclusion. Research and training features should show which failure they address and how the result will be tested.

### Did the agent improve or did the test get easier?

[Try the SQLite example](examples/verified-save/) and [review the cases in issue #12](https://github.com/bluefold-ai/bluefold/issues/12). Include the rule, observed state and whether the run was live or replayed. Can you construct a case where identical grades should lead to different decisions? Use synthetic data and omit private identifiers.

### Which ties matter in an evaluation?

[Try the order comparison](https://bluefold-ai.github.io/bluefold/paper/?k=3&q=Q08#order). With three samples per question, reversing the same answers changes the score from **8/16 to 5/16**. Both orders use 10,273 recorded tokens. When several answers tie for the most votes, the first of those answers wins.

Compare Q08, where the winner affects correctness, with Q05, where both winners are wrong. Should a report flag both? Check the [browser scorer](site/paper/experiment.js) against [Python replay](examples/paper-to-experiment/replay.py) on this recording. [Review the tie cases](https://github.com/bluefold-ai/bluefold/issues/7).

### Can a batch preview keep two traces separate?

The [OTLP reader](bluefold/trace_readers.py) accepts one trace per import. How could we preview a batch without changing this rule? Sketch a synthetic OpenTelemetry export with two different trace IDs that reuse a span ID. Give the two traces different durations and token counts.

What if a span’s parent exists only in the other trace? Describe what the user should see and one private field that must stay hidden. [Review the design](https://github.com/bluefold-ai/bluefold/issues/8) alongside the [existing privacy tests](tests/test_trace_readers.py).

### Should a truncated answer get a vote?

A model server can return a valid integer but say the reply hit its token limit. The [recorder](examples/paper-to-experiment/record.py) currently stores the answer and token counts without the finish reason. A later replay can’t distinguish a truncated answer from one that finished normally.

[Try three synthetic responses](https://github.com/bluefold-ai/bluefold/issues/9) and propose a scoring rule that accounts for every token. How should it handle older recordings? Test the agreed behavior with the [local stand-in server](tests/test_remote_recording.py). Keep credentials, server addresses and raw completions out of the recording.

## Next

Help choose what follows by adding one reproducible observation.

- **Research.** [Propose an experiment](https://github.com/bluefold-ai/bluefold/issues/new?template=experiment.yml) based on a public paper. Give a baseline, one change and a result that would challenge your prediction.
- **Post-training.** [Verify a training setup](https://github.com/bluefold-ai/bluefold/issues/new?template=compatibility.yml) using public or synthetic data. Was the job started by Loopomi on [an SSH host](docs/remote-gpu.md#train-over-ssh) or run directly on that machine? Include the hardware, tool versions and the first failing step, if any.
- **Desktop.** Try [Settings](docs/desktop.md#settings) with a draft in progress. Can you change the text size by keyboard and return to the draft? [Report a problem](https://github.com/bluefold-ai/bluefold/issues/new?template=bug.yml) with the platform, window size and steps.

## Help choose what comes next

[Propose a task](https://github.com/bluefold-ai/bluefold/issues/new?template=proposal.md) with one failure case and a way to check the fix. Check [open issues](https://github.com/bluefold-ai/bluefold/issues) for related work first. The [contribution guide](CONTRIBUTING.md) covers setup and pull requests.
