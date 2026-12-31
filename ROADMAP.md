# Yoomi community roadmap

We want engineers to be able to optimize agents, fine-tune models and improve inference on their own workloads. Across all three, the same questions matter. What changed from the baseline? Which cases got worse? Does the gain hold on fresh inputs within the budget?

[Pick a first contribution](CONTRIBUTING.md#pick-a-first-contribution) · [Offer a review](MAINTAINERS.md#areas) · [Propose an experiment](https://github.com/yoomi-labs/yoomi/issues/new?template=experiment.yml)

## Now

You can start each of these reviews without a GPU or an account. [Replay the three optimization decisions](examples/improvement/) and use the same Python interface to test a change in your own project.

### Agents · Did a targeted fix help on everyday requests?

In the [CLI Assistant study](examples/inference/docs-assistant/scope-loop/), we trained a classifier to distinguish a requested action from one the user wanted to avoid. Adding that training raised the score from **78/108 to 81/108** on targeted questions. Both versions scored **114/120** on general questions. Yoomi blocked the change.

Inspect the three fixes. All involve the word “without”. Can you write a pair of requests that swap the two actions and express the same distinction another way? [Try Auto improve](docs/desktop-classifier.md) in the source build with your own short-label examples.

### Post-training · Which run should we keep?

[Replay the simulated LoRA run](docs/post-training.md#inspect-a-run-without-training). The 60-step run gets more answers right but breaks RF-030. The 90-step run scores one point lower and keeps the original passes. Which one deserves an independent test?

Help us catch misleading comparisons. Add a [training comparison test](tests/test_training_comparison.py) with a different data split or an answer cut short by a token limit. Make it clear which answers the reviewer can still compare.

### Inference · Which replies are both correct and on time?

[Inspect the eight simulated replies](https://yoomi-labs.github.io/yoomi/llm-inference-benchmark/). A faster answer can be wrong, and a correct answer can miss the deadline. Change one timing or label in a [goodput test](tests/test_benchmark_goodput.py) and predict whether the recommended setting should change.

### GPU profiling · Where did the time go?

Start with the [simulated vLLM report](docs/remote-gpu.md#analyze-a-vllm-report) and inspect the queue time on request 4. Then open the [kernel example](docs/kernel-profiling.md). Which measurements would justify investigating a kernel? Which delays would remain even if that kernel ran twice as fast?

Help us keep server timings, GPU observations and kernel measurements separate. [Propose a small case](https://github.com/yoomi-labs/yoomi/issues/new?template=case.yml) where missing data should leave a diagnosis open.

### Experiments · Can another engineer reproduce the decision?

[Audit the bundled training and test splits](examples/template-overlap/). Every test question uses a familiar sentence pattern. Write a new version of one question, keep its label and describe how to keep that wording out of training. What should a [saved experiment](docs/desktop.md#experiments) show so a reviewer can tell the two tests apart?

## Next

### Which strategies transfer to other workloads?

The CLI Assistant is one worked example. We want to test whether a routing change helps a support agent, whether extra training helps on a different ticket dataset and when a prompt cache pays off under a different traffic mix.

For each experiment, set a budget and reserve fresh inputs before tuning. Compare the selected change with the baseline on both common requests and targeted failures. Report fixes, regressions and latency separately for each workload, including trials where nothing improved.

### Can a smaller model replace an existing deployment?

We want to connect the [training comparison](docs/post-training.md#compare-practice-answers) to the [serving benchmark](docs/remote-gpu.md#run-an-inference-benchmark). Today these are separate checks. [Try the manual workflow](docs/workflows.md#could-a-smaller-model-replace-yours) and tell us which step you had to script yourself.

- **Trace the weights.** Link a serving result to the model revision and adapter that produced it. Flag unverified versions when a server address is the only evidence.
- **Compare three configurations.** Keep the current model, the smaller base model and the tuned version together. Surface newly failing cases, latency and cost for the same workload.
- **Check the economics.** Distinguish a throughput gain from a lower hosting bill. Show which assumptions about training cost, traffic and idle capacity change the decision.

[Report a hardware test](https://github.com/yoomi-labs/yoomi/issues/new?template=compatibility.yml) with public or synthetic inputs. For training, say whether Yoomi started the job [over SSH](docs/remote-gpu.md#train-over-ssh) or you ran it directly on the host. Include tool versions and the first failure, if any.

## Research and agent evaluation

These existing reviews are also open to contributors. Try them on recorded or synthetic data.

### Can a developer verify a fix on their own agent?

[Start with three local results](docs/eval.md#start-with-your-own-results). Replace them with a reduced example from your own agent. Find a failure, identify a passing case to protect, test a single change and replay both. Report the first step that required manual work outside your usual test harness. Include a synthetic example and the expected decision.

### Did the agent improve or did the test get easier?

[Try the SQLite example](examples/verified-save/) and [review the cases in issue #12](https://github.com/yoomi-labs/yoomi/issues/12). Include the rule, observed state and whether the run was live or replayed. Can you construct a case where identical grades should lead to different decisions? Use synthetic data and omit private identifiers.

### Which ties matter in an evaluation?

[Try the order comparison](https://yoomi-labs.github.io/yoomi/paper/?k=3&q=Q08#order). With three samples per question, reversing the same answers changes the score from **8/16 to 5/16**. Both orders use 10,273 recorded tokens. When several answers tie for the most votes, the first of those answers wins.

Compare Q08, where the winner affects correctness, with Q05, where both winners are wrong. Should a report flag both? Check the [browser scorer](site/paper/experiment.js) against [Python replay](examples/paper-to-experiment/replay.py) on this recording. [Review the tie cases](https://github.com/yoomi-labs/yoomi/issues/7).

### Can a batch preview keep two traces separate?

The [OTLP reader](bluefold/trace_readers.py) accepts one trace per import. How could we preview a batch without changing this rule? Sketch a synthetic OpenTelemetry export with two different trace IDs that reuse a span ID. Give the two traces different durations and token counts.

What if a span’s parent exists only in the other trace? Describe what the user should see and one private field that must stay hidden. [Review the design](https://github.com/yoomi-labs/yoomi/issues/8) alongside the [existing privacy tests](tests/test_trace_readers.py).

### Should a truncated answer get a vote?

A model server can return a valid integer but say the reply hit its token limit. The [recorder](examples/paper-to-experiment/record.py) currently stores the answer and token counts without the finish reason. A later replay can’t distinguish a truncated answer from one that finished normally.

[Try three synthetic responses](https://github.com/yoomi-labs/yoomi/issues/9) and propose a scoring rule that accounts for every token. How should it handle older recordings? Test the agreed behavior with the [local stand-in server](tests/test_remote_recording.py). Keep credentials, server addresses and raw completions out of the recording.

## Help choose what comes next

[Propose a task](https://github.com/yoomi-labs/yoomi/issues/new?template=proposal.md) with one failure case and a way to check the fix. Check [open issues](https://github.com/yoomi-labs/yoomi/issues) for related work first. The [contribution guide](CONTRIBUTING.md) covers setup and pull requests.
