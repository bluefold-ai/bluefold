# Yoomi walkthroughs

[Yoomi](../README.md) · [Website](https://yoomi-labs.github.io/yoomi/) · [Desktop setup](desktop.md) · [Settings and compatibility](reference.md)

- [Fine-tune a model](#try-fine-tuning) and check how it handles unfamiliar wording.
- [Benchmark inference](#optimize-inference) and compare latency, throughput and cost per correct answer.
- [Profile a CUDA kernel](kernel-profiling.md) or [inspect training hardware](training-hardware.md).
- [Compare a smaller model with your current deployment](#could-a-smaller-model-replace-yours).
- [Turn a paper into an experiment](#from-paper-to-experiment), [test your own agent](#test-your-own-agent) or [check a change in CI](#catch-regressions-before-merging).

## Try the development build

Run [the current checkout](../README.md#command-line) to try the latest version of Yoomi. The following examples work without a GPU, model download or agent account.

- **Post-training** · [Inspect a simulated LoRA run](post-training.md#inspect-a-run-without-training). Review the answer that gets worse in the shorter run. [Try a follow-up](post-training.md#review-a-follow-up) with your own saved runs.
- **Inference** · [Explore a simulated sweep](remote-gpu.md#explore-inference-without-a-server) or [analyze a vLLM report](remote-gpu.md#analyze-a-vllm-report). Inspect the server queue for request 4.
- **Profiling** · [Compare two simulated kernels](kernel-profiling.md). Switch between a reduction and a matrix multiply. Check which operation comes closest to the memory bandwidth limit.

## How it works

Use the switcher at the top of the sidebar to move between **Post-training**, **Inference** and **Agent**. Your project stays open. Use [**Experiments**](desktop.md#experiments) to pin a training run, reopen a benchmark or compare versions. The [experiment history](experiment-memory.md) can help you avoid repeating a trial.

[Give Yoomi a goal](connect.md#run-a-team-in-yoomi) and choose Codex or Claude Code to work on it. You can use both in the same project. [Carry earlier results into the next task](connect.md#from-a-finding-to-a-repeatable-result), review proposed changes and compare them against the same baseline. You can also [work manually](#work-manually-or-with-your-own-agent).

## Metrics → Diagnosis → Experiment → Verification

Open [Live monitor](remote-gpu.md#test-a-live-finding) or a [post-training report](post-training.md#investigate-a-training-pattern). Both use **Metric diagnosis**.

1. **Metrics.** Start with the measurements your server, device or trainer actually reports. **Compare metrics** pairs two recorded series by exact poll time or training step. Select a point or choose **Show readings** to inspect the values. Each chart uses its own vertical scale.
2. **Diagnosis.** Local checks surface up to six patterns. An association requires at least six matched readings with variation in both metrics and an absolute Pearson correlation of at least 0.75. After removing the largest joint deviation, the correlation must keep its sign and have magnitude at least 0.50. A spike or drop compares a reading with the previous 5–12 values. The change must exceed 40% of the absolute median, five median absolute deviations and any metric-specific minimum. These are exploration rules. A shared trend or a third variable can produce the same pattern.
3. **Experiment.** Pick a hypothesis and change one setting. Keep cases, data splits and other settings fixed. A reviewed draft lets you inspect cost and scope before launching work.
4. **Verification.** Repeat the inference sweep or compare paired practice answers. Look for individual regressions even when the headline metric improves. Use fresh held-out data for an independent check.

### Investigate with your agent

Select **Ask my agent to investigate** to inspect the exact summary before sending it. The agent receives standard metric labels, units, counts, selected numeric readings with ordinal positions and available correlations. The summary excludes prompts, paths, model and host names, raw tags, timestamps and held-out answers. The response cites evidence rows, considers two explanations and proposes a test with verification criteria. **View last review** keeps the reviewed snapshot available in this view.

On a live source, **Watch with agent** authorizes one request to your chosen agent for the next new finding within 15 minutes. Existing patterns alone do not fire the watch. Choose **Cancel agent watch** to disarm it. Leaving the view, switching sources or GPUs, stopping monitoring or restarting the observation window ends the watch. A failed attempt also consumes it. Agent calls may incur charges. Training, benchmark traffic and verification each require a separate action.

## Optimize inference

**Will a prefix cache help?** On one M4 Pro, the median time to the first token fell from 142.1 ms to 13.0 ms with a warm shared prefix. Building the cache cost 141.9 ms up front. [Estimate the savings for 1–24 requests](https://yoomi-labs.github.io/yoomi/#experiments) or [run the MLX script](../examples/inference/prefix-cache/) to test 24 requests that share a 1,093-token prefix. The script runs outside Yoomi.

**How many samples do you need?** [Compare three, five, and seven samples](https://yoomi-labs.github.io/yoomi/labs/#voting) from the same Qwen recording. The first three samples per question used 10,273 tokens in total. The first five used 17,220. Both scored 8/16. When we reversed each vote’s sample order, the scores changed to 5/16 and 10/16 because the first tied answer wins. [Replay the votes locally](../examples/paper-to-experiment/).

**How many correct answers arrive on time?** Open [the simulated inference example](remote-gpu.md#explore-inference-without-a-server). Two correct replies arrive late at concurrency 4. Choose **Try concurrency 3** to check the same 250 ms deadline on the same eight prompts.

With your own results, [compare P95 latency, tokens, and cost per pass](eval.md#read-the-measurements). Failed attempts count toward the cost.

### Inference workspace

**Monitor a running server.** [**Inference → Live monitor**](remote-gpu.md#monitor-a-running-server) detects the serving engine, compares queue and latency trends with per-device activity and reads saved Nsight profiles. Choose a local port, saved server or SSH computer. No benchmark traffic is generated.

**Why is this model slow on this GPU?** [Inspect the GPU map](remote-gpu.md#inspect-gpu-architecture), follow a highlighted component to the recent readings and [test one change](remote-gpu.md#diagnose-a-slow-model). Repeat the sweep to verify service performance, check the host GPU and see whether the predicted pattern recurs at higher load.

**Inspect GPU performance.** [Analyze a kernel and its roofline](kernel-profiling.md), [compare tensor parallel deployments](multi-gpu.md) or [review matched inference experiments](experiment-memory.md#inference).

**Compare recorded results.** [Import two versions](desktop.md#compare-inference-results) to compare answers and timing without sending new requests. Choose **Save comparison** to keep the measurements alongside your experiment.

**Test a serving change.** Choose [**Inference → New benchmark**](desktop.md#benchmark-a-model-server). [Benchmark two endpoints](https://yoomi-labs.github.io/yoomi/llm-inference-benchmark/) with identical prompts. You can also test a [remote GPU over SSH](remote-gpu.md#run-an-inference-benchmark). Review the prompts and request count before sending. Inspect newly failing answers alongside P95 latency, throughput, and estimated cost per pass.

**Find a serving configuration.** [**Inference → Optimize inference**](remote-gpu.md#optimize-inference) tests several concurrency levels against the same baseline. [Inspect the results](../site/assets/inference.png) for throughput, first-token latency, and new failures. Adjust your quality or latency limits locally to see which tested settings qualify without sending the requests again.

## Try fine-tuning

**Use prior trials.** [Inspect training hardware](training-hardware.md) to compare VRAM, token rates and communication by step. [Experiment memory](experiment-memory.md) brings together earlier changes, failures and practice regressions before proposing a new value.

**Inspect a run without a GPU.** Choose **Post-training → Home → Analyze training → Explore example**. In this [simulated run](../site/assets/training.png), validation loss starts rising after step 60 while training loss keeps falling. [Check for overfitting](https://yoomi-labs.github.io/yoomi/llm-fine-tuning/) before deciding whether to try a shorter run.

**Did training help?** [Check your training data](post-training.md#check-data-before-training) before starting SFT or DPO. After training, choose [**Compare runs**](post-training.md#compare-practice-answers). A model going from 30/40 to 34/40 may have fixed five answers and broken one. Inspect that regression, then save a decision in **Experiments** before spending a held-out test.

**Try one change.** [Open your own logs](post-training.md#open-your-own-run) to inspect the recipe and replay the metrics. For eligible local Yoomi runs, choose **Plan a trial** or edit a suggestion in **Review trial**. Create a draft with one changed setting. Start training separately and compare both runs on the same practice questions. For external runs, copy the experiment plan to your trainer.

On Apple silicon, Linux, or [WSL 2](desktop.md#train-with-wsl-2), start an empty project. Open **Post-training → Runs → Sample dataset** to review the model and training tool. Choose **Start training** to sort fictional customer messages. Yoomi installs the tool and downloads a small model (272 MB) if needed. On an M4 Pro, MLX-LM and the model took about 0.8 GB in total and training took about 40 seconds.

**Can the model handle unfamiliar wording?** [Mask the product names](https://yoomi-labs.github.io/yoomi/labs/template-overlap/?row=2) in the sample or [audit the split locally](../examples/template-overlap/). All 17 sentence patterns in the test set appear among the 20 training patterns. In one trial, the model classified all 40 test messages correctly but only 13 of 20 reworded messages.

## Could a smaller model replace yours?

Suppose an 8B model routes support tickets. You want to try a 3B model on your own hardware. The steps below describe an experiment you can run. We have [tested training through 0.6B](reference.md#tested-and-not-tested) so far.

1. **Set the acceptance criteria.** Choose a minimum pass rate, a P95 latency limit and the errors that would rule out a switch. Reserve a separate final test set. Check for [reused templates](https://yoomi-labs.github.io/yoomi/labs/template-overlap/) even when no two prompts match exactly.
2. **Try the smaller model first.** In [Inference → Import results](desktop.md#compare-inference-results), import one JSONL file per version. Use the same IDs, prompts and reference labels for both models. Select the current model as **Baseline** and the smaller model as **Candidate**. Filter by **Regression**, inspect new mistakes, then choose **Save comparison**. If the smaller model already meets your targets, skip fine-tuning.
3. **Test training separately.** If failures cluster around one category, check the labels first. [Train a LoRA adapter](post-training.md#check-data-before-training) on separate examples. Compare its practice answers with the untuned 3B model to isolate the effect of training. The [training final test](post-training.md#saved-evidence) compares the adapter with its own base. A comparison with the 8B model needs a separate evaluation.
4. **Check the deployment.** Record each model revision, adapter and serving configuration. Verify what each server loaded. [Benchmark the two running endpoints](remote-gpu.md#run-an-inference-benchmark) on matched requests under the same load. Use practice inputs to choose settings. Once those settings are fixed, compare both systems on the reserved cases.
5. **Review the trade-off.** Reopen both comparisons in **Experiments**. Check critical failures, latency and cost per correct answer. The [cost estimate](remote-gpu.md#how-a-setting-qualifies) excludes training and idle capacity. If the same GPU still runs around the clock, higher throughput may leave your bill unchanged.

## Turn failures into tests

A [refund agent](https://yoomi-labs.github.io/yoomi/ai-agent-evaluation/) says `settled`. Both lookups failed. The runtime finished normally, but the agent gave the wrong answer. **How do you fix that without breaking refunds that have a receipt?**

[![Yoomi shows RF-018 with a failed task, an OK runtime and two HTTP 503 errors in the execution trace](../site/assets/eval.png)](https://yoomi-labs.github.io/yoomi/#desktop)

On [**Agent → Home**](../site/assets/home.png), choose **Open sample project**. Yoomi opens RF-018 in a separate project. You can investigate all eight simulated refunds offline without a model, GPU or account.

| Step | What to try |
| --- | --- |
| [**Evaluate**](../site/assets/score.png) | Open **Evaluate** in the sidebar. Version 1.7 passed 6/8 cases. With RF-018 selected, choose **Diagnose selected case**. |
| [**Diagnose**](../site/assets/diagnose.png) | Compare RF-018 with RF-011. The agent answered `settled` in both cases, but only RF-011 had a receipt. Choose **Plan a targeted change**. |
| [**Improve**](../site/assets/improve.png) | Select **Prompt** and enter “Return unknown when both refund lookups fail.” Choose **Set a suite goal**, enter **85** for **Minimum pass rate (%)** and choose **Save change**. |
| [**Verify**](../site/assets/verify.png) | Choose **Verify change**. Version 1.8 passed 7/8 cases (87.5%), yet **Suite goal missed** appears because a previously passing case failed. Select **Investigate RF-012** to see why Yoomi blocked the change. |

**The sample compares two recorded versions.** It shows how a higher score can hide a regression. Your proposed prompt still needs a [fresh experiment](eval.md#compare-two-prompts). You can also [compare the eight cases in your browser](https://yoomi-labs.github.io/yoomi/#refund-comparison).

## Test your own agent

Start in **Agent** to investigate a failure. **Home** brings back your planned change or last result. Expand **Evidence** for logs, comparisons and [decision history](eval.md#record-a-decision).

| Stage | What to do |
| --- | --- |
| **Evaluate** | Compare answers on matched tasks. Check [latency, cost, and repeatability](eval.md#evaluate-an-agent-under-limits). |
| **Diagnose** | [Explore findings in Monitor](eval.md#understand-your-traces) or [ask your own agent](eval.md#ask-your-own-agent) to identify patterns across recent traces. |
| **Improve** | [Compare two prompts](eval.md#compare-two-prompts) or [plan a change](eval.md#plan-and-verify-a-change) to a tool, memory, workflow, or model. Link a [research report](research.md#deep-research) or [fine-tune on separate examples](eval.md#send-corrections-to-train). |
| **Verify** | Check for regressions and bring back results from your test environment. [Check a suite goal](eval.md#check-a-suite-goal) for pass rate, P95 duration, tokens per pass, or cost per pass. |

On **Agent → Home**, use **Manual** mode to work locally. Native Windows opens in this mode. If you already have a project open, choose **New project** from the project menu to keep your evaluation separate.

| What you have | Choose on Home | Next step |
| --- | --- | --- |
| Expected answers and responses | [Import agent results](eval.md#start-with-your-own-results) | Choose a JSONL file, enter a baseline version and select **Evaluate baseline**. [Try three example tasks](../examples/agent-eval/baseline.jsonl). |
| [A Python agent](../site/assets/connect.png) | [Connect an agent → My app](connect.md#run-your-own-script) | Choose **Detect** to inspect the project locally. Check the script, interpreter and tracing adapter before **Run and capture**. Only run code you trust. |
| An app that exports OpenTelemetry traces | [Connect an agent → Receive traces](connect.md#receive-traces) | Choose **Start receiver**. Point your OTLP/HTTP exporter at the local endpoint, run a task and choose **Finish and save**. |
| Local Codex or Claude Code sessions | [Connect an agent](eval.md#connect-an-agent) | Choose **Find sessions**, select a project and preview the steps before importing. |
| A runtime log | [Import a trace](eval.md#bring-a-real-trace) | Open **Monitor** to inspect tool calls and timing. For an unverified task, choose **Label task** to record expected and observed answers. |

**Trace a failure.** [Try a LangGraph refund lookup](connect.md#try-a-refund-lookup) with a simulated model. Watch a tool fail and retry, compare the call durations and see which branch the agent skipped. Yoomi also supports the OpenAI Agents SDK and OpenTelemetry. Captures save call structure, timing, status and available token counts. Choose **Label task** to add the expected and observed answers.

**Test a real change.** Keep a failed case alongside one that passed. In a source build, open [**Agent → Code**](connect.md#edit-code-with-an-agent) or choose **Edit code** on a saved plan. Review and apply the fix, rerun the original inputs and use **Verify change → Score a new version** to [compare the results](eval.md#walk-through-a-regression). You can also [run a trusted test workflow](eval.md#run-a-workflow) after approving the inputs and repeat count. Use WSL 2 for external workflows on Windows.

**Did the agent really save the item?** In the [SQLite example](../examples/verified-save/) for source builds, three runs all return `saved`. One commits the write. Another passes by switching to a weaker check. Open **Regression** to see which change earned a fix and [how to supply evidence](eval.md#did-the-check-change) from your own test harness.

**Diagnose a failure locally.** Open [**Diagnose**](eval.md#automatic-diagnosis) on RF-018. RF-013 passed despite the same pattern of tool errors. Inspect both replies, review a proposed change and check whether the original failure repeats. No agent account is required.

**Reproduce a failure.** Open a regression trace and choose [**Replay & reproduce**](eval.md#replay-and-reproduce-one-case). Compare the first step that changed across saved runs without invoking your agent. In a source build, [run the SQLite test](../examples/reproduce-save/) with and without the proposed change. Both runs say `saved`. Only one writes the item. Check the full suite before deciding.

**Investigate retries.** On a regression trace with a suggested change, open **Diagnose → Harness diagnostics → Optimize**. [Review one setting](eval.md#harness-optimization) yourself or ask your agent for a draft. [Try the offline workflow](harness-workflows.md) before using your own test environment.

[Follow a live trace](trace-watch.md) · [Check efficiency and repeatability](../examples/agent-eval/README.md) · [Record a decision](eval.md#record-a-decision)

## Catch regressions before merging

Use [`yoomi regression`](regression.md) to check two recorded versions offline or [run it in CI](../examples/regression-ci/). The included router improves from 8/10 to 9/10, yet it mistakes “membership” for a shipping request. That new failure blocks the change even with a 90% pass-rate requirement.

From a checkout with this command, try the [example](../examples/regression-ci/README.md) in a virtual environment.

```sh
python -m pip install .
cd examples/regression-ci
yoomi regression --baseline baseline.jsonl --candidate candidate.jsonl --policy policy.toml --show-case-ids
```

The command exits with code 1 and identifies T-03. Replace `candidate.jsonl` with `fixed.jsonl` to see 10/10 and exit code 0. Only code 0 passes. In the desktop app, open **Regression → Review report → CLI & CI** for a CI template or an exact local comparison.

## Your agent passed once. Will it pass again?

[Try the refund agent in your browser](https://yoomi-labs.github.io/yoomi/#stability) without installing anything. With **Retry once**, all eight simulated refunds pass on the first run. On the second, the agent reports two refunds as settled after the retry times out. Switch to **Return unknown** and compare the results. [What would you test next?](https://github.com/yoomi-labs/yoomi/issues/1)

**[Reproduce the browser demo offline](eval.md#try-a-fix-offline).** Start a fresh sample project. Before saving a plan, choose **Try a fix → Retry once → Run sample**. Across three runs, 22 of 24 checks pass, but only 6 of 8 cases pass every time. Open **Review report** to see why Yoomi blocks the change and save a Markdown summary. The simulation runs offline on all three platforms.

[Watch the 15-second replay](pictures/refund-replay.gif) · [See the three-run report](../site/assets/stability.png)

## From paper to experiment

*Would fewer retries cut costs without losing successful tasks?* Open [**Research → Deep research**](../site/assets/research.png) to investigate a question like this with your own assistant.

1. **Find evidence.** Write your own keywords or choose **Plan searches**. Review the terms before searching public papers or your local library. [Save a draft](research.md#resume-work-offline) to resume later.
2. **Check the claims.** Select two to eight sources. Choose **Review sources**, then **Create report** to send the question and selected public summaries to your assistant. [Check each excerpt](research.md#check-the-findings-against-your-own-agent) against the original and mark conflicting evidence. Export the report as Markdown or start a follow-up search.
3. **Test the proposal.** With a project open, choose **Review change**, select a regression case and open the change plan. Set a goal such as a lower cost per pass. Save the plan, run your revised agent and use **Verify** to check that tasks which needed a retry still pass. Reopen the report to see linked plans, decisions and regressions in this project.

You can [read papers](research.md#read-a-paper) and [blog posts](research.md#read-a-blog-post) without an assistant. Select a passage and choose **Add as evidence** to save it under a [research question](research.md#collect-evidence-for-a-question). Link a report to see which changes you tested and which cases regressed.

Open [**Search & compare**](research.md#search-and-compare) to check a claim across papers and posts. Select the passages you want to share and review the citations. You can also [start from a failed task](research.md#start-from-a-failed-case), review an agent’s patch or test a new instruction on the same regression cases.

### Try a recorded experiment

**[Can five answers beat one?](https://yoomi-labs.github.io/yoomi/paper/)** Try the idea behind [self-consistency](https://arxiv.org/abs/2203.11171v4) on 16 math problems. Your browser replays recorded Qwen2.5 1.5B Instruct answers. Change the vote size, inspect a question and save the report. No account or model download required.

[![Yoomi compares greedy decoding and a five-sample vote on the same math problems](../site/paper/share.png)](https://yoomi-labs.github.io/yoomi/paper/)

The vote improved exact matches from **3/16 to 8/16** at **4.9×** the token use. Four of the five fixes started with an unparsed answer. [Inspect the one numerical correction](https://yoomi-labs.github.io/yoomi/paper/?k=5&q=Q02) or [replay the study in Yoomi](../examples/paper-to-experiment/README.md). [Watch the walkthrough](https://yoomi-labs.github.io/yoomi/paper/walkthrough.mp4).

**Have a GPU server?** [Run the 16 questions remotely](../examples/paper-to-experiment/README.md#run-on-a-remote-gpu) and choose **Load recording** in the browser demo. You can inspect the results without uploading the file.

## Work manually or with your own agent

For a second opinion, connect [Codex, Claude Code or a local model](reference.md#your-agent-your-own-sign-in). You can also [connect a remote GPU](remote-gpu.md) for training or inference without choosing an assistant.

Open [Settings](desktop.md#settings) from the bottom of the sidebar or press **⌘,** or **Ctrl+,** to choose fonts, a theme, an agent and workflow defaults.

Use **Manual** for local checks. After a local training run finishes, **Post-training → Plan runs** offers **Fixed plan**. Use **Post-training → Watch** to follow logs, including jobs you started elsewhere.

On **Agent → Home**, choose **Agent** to **Analyze traces** or **Find research**. On Windows, first choose **Yoomi → Restart with WSL 2**. Try “How often did tasks fail even when the runtime reported success?” Preview the request and approve what goes to the selected agent. Review its evidence and edit the proposed change before saving. Use the picker beside the send button to select an assistant for this task. Click the [Usage](reference.md#choose-a-model-and-check-your-usage) icon beside **Settings** for plan limits and token counts. [See what your agent receives](reference.md#your-agent-your-own-sign-in).

![Choosing a reviewer for one sample trace with model, effort and simulated plan limits](pictures/switch-agent.png)

Yoomi sends no telemetry. You can [work offline](reference.md#without-internet) once your tools and models are installed.

## Long-term vision

Our goal is to make model training and optimization accessible to every AI engineer. We want to make it easier to trace a model from its training run to the server benchmark, reproduce a result on different hardware and decide which configuration to keep. [See the roadmap](../ROADMAP.md#now).

## Community

[Find a project](https://yoomi-labs.github.io/yoomi/community/) · [Pick a first issue](https://github.com/yoomi-labs/yoomi/issues?q=is%3Aissue%20is%3Aopen%20label%3A%22good%20first%20issue%22) · [Start on GitHub](https://github.com/yoomi-labs/yoomi/issues/4) · [Community roadmap](../ROADMAP.md) · [Contributing](../CONTRIBUTING.md)

Help us improve [training comparisons](post-training.md#compare-practice-answers), [GPU diagnostics](remote-gpu.md#diagnose-a-slow-model) and [inference benchmarks](remote-gpu.md#run-an-inference-benchmark). The following open reviews use recorded or synthetic data. You can contribute a counterexample before writing any code.

| Open review | What you can try |
| --- | --- |
| [Which ties affect a release decision?](https://github.com/yoomi-labs/yoomi/issues/7) | [Replay Q08](https://yoomi-labs.github.io/yoomi/paper/?k=3&q=Q08#order). Reverse the same three answers and compare with Q05, where both winners are wrong. |
| [Can traces share a span ID safely?](https://github.com/yoomi-labs/yoomi/issues/8) | Sketch two OTLP traces. Show how you would keep their token counts and parent links separate in a batch preview. |
| [Should a truncated answer get a vote?](https://github.com/yoomi-labs/yoomi/issues/9) | Use three simulated server responses to decide what evidence a replay needs to preserve. |

Prefer a smaller task? [Review a refund decision](https://github.com/yoomi-labs/yoomi/issues/1), [share a synthetic failure](https://github.com/yoomi-labs/yoomi/issues/new?template=case.yml), [propose an experiment](https://github.com/yoomi-labs/yoomi/issues/new?template=experiment.yml) or [report a hardware test](https://github.com/yoomi-labs/yoomi/issues/new?template=compatibility.yml).

**Interested in reviewing changes?** Choose [one of six areas](../MAINTAINERS.md#areas) and [offer a review](https://github.com/yoomi-labs/yoomi/issues/new?template=review.yml). Start with one case. If you want to stay involved, help choose the next regression test or look after a specific integration.
