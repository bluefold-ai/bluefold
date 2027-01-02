<h1 align="center">
  <a href="https://yoomi-labs.github.io/yoomi/"><img src="docs/brand/readme.png" width="100%" alt="Yoomi — Your own AI research team."></a>
</h1>

<p align="center">Yoomi is an open-source desktop app for testing AI agents and models on your own workload.</p>
<p align="center">Ask Codex or Claude Code for a fix. Compare both versions on the same cases. See what got faster and which answers broke.</p>

<p align="center">
  <strong><a href="https://yoomi-labs.github.io/yoomi/#cuda-profile">Trace a request to CUDA</a></strong>
  · <strong><a href="#download-the-desktop-app">Download</a></strong>
  · <a href="examples/improvement/#start-with-a-predictor">Python quickstart</a>
  · <a href="docs/desktop.md">Docs</a>
  · <a href="#community">Contribute</a>
</p>

## Why did the gap between tokens nearly double?

Longer prompts take longer to read. But after the first token, why did the delay grow **25 ms at batch 4** and only **2.32 ms at batch 1**?

| Qwen2.5-1.5B-Instruct · NVIDIA T4 · KV cache on | 1,024 input tokens | 4,096 input tokens |
| --- | ---: | ---: |
| Output tokens/s, batch 4 | 79.47 | 24.26 |
| Time to first token, batch 4 | 551 ms | 2,726 ms |
| Mean gap between tokens, batch 1 | 27.83 ms | 30.15 ms |
| Mean gap between tokens, batch 4 | 28.55 ms | **53.55 ms** |

**[What Yoomi found](examples/inference/kv-profile/desktop.png).** Prefill and decode shared the T4. No KV transfer between workers. In the long batch, Yoomi traced **1,288 copies** to self-attention. Two per layer, every decode step. They took **359.73 ms** of GPU time, more than the **269.78 ms** spent in the attention kernel. At token 12, each copy had shape `[4, 2, 6, 4107, 128]`. The framework expanded the entire context to serve six queries per KV head.

**What we tested.** In a separate Python experiment we grouped queries to share the stored keys and values directly. For the same long batch, the gap fell to **29.69 ms**. Total time fell **13.80%**, with almost no change in first-token latency. At 128 input tokens the same batch size saved **4.80%** overall.

Four synthetic log tasks, three lengths, two batch sizes, 60 paired comparisons. All **96/96** output sequences matched across repeats. The results cover this model and workload on one T4.

[Inspect the trace in your browser](https://yoomi-labs.github.io/yoomi/#cuda-profile) · [Check all six settings](examples/inference/kv-profile/) · [Replay a vLLM batching decision](https://yoomi-labs.github.io/yoomi/#batch-check)

<details>
<summary>Reproduce the diagnosis offline</summary>

In Yoomi, open **Inference → Inference flow → CUDA kernels → Open kernel JSON**. Load [the T4 recording](https://yoomi-labs.github.io/yoomi/assets/runs/t4-long.json). Expand **Compare operators** and select the Decode cell for `self_attn · aten::copy_`.

To run the same analysis in Node 24 and replay the measurements in Python 3.11+, use the following commands. You don’t need a GPU, model download or account.

```sh
git clone --depth 1 https://github.com/yoomi-labs/yoomi.git
cd yoomi
node --experimental-strip-types examples/inference/kv-profile/inspect.mjs
python3 examples/inference/kv-profile/replay.py
```

</details>

## Investigate a change in Yoomi

1. **Check the claim.** Select [passages from a paper](docs/research.md#investigate-selected-passages) or [a saved run](docs/desktop.md#review-training-and-evaluation-results). Approve what the agent can read. Inspect its evidence or resume an interrupted investigation within the original budget.
2. **Try one change.** Bring a finding into a [project](docs/research.md#test-a-method-you-read-about). An [agent team](docs/connect.md#run-a-team-in-yoomi) can propose a patch and review it in separate Git worktrees.
3. **Decide what to keep.** Compare the same cases against your baseline. Check for lost answers, slower requests and higher costs before applying the change.

<a name="download-bluefold-024"></a>

## Download the desktop app

**Yoomi 0.2.22 requires the full installer.** Save your work, stop local training and quit Yoomi before upgrading.

| Platform | Installer |
| --- | --- |
| macOS | [Apple silicon](https://github.com/yoomi-labs/yoomi/releases/download/v0.2.22/Yoomi-0.2.22-mac-arm64.dmg) · [Intel](https://github.com/yoomi-labs/yoomi/releases/download/v0.2.22/Yoomi-0.2.22-mac-x64.dmg) |
| Windows x64 | [Installer](https://github.com/yoomi-labs/yoomi/releases/download/v0.2.22/Yoomi-0.2.22-win-x64.exe) |
| Linux x64 | [AppImage](https://github.com/yoomi-labs/yoomi/releases/download/v0.2.22/Yoomi-0.2.22-linux-x64.AppImage) · [Debian / Ubuntu](https://github.com/yoomi-labs/yoomi/releases/download/v0.2.22/Yoomi-0.2.22-linux-x64.deb) |

[Desktop setup](docs/desktop.md) · [In-app updates](docs/desktop.md#updating-yoomi) · [Python wheel](https://github.com/yoomi-labs/yoomi/releases/download/v0.2.22/yoomi-0.2.22-py3-none-any.whl) · [Installer checksums](https://github.com/yoomi-labs/yoomi/releases/download/v0.2.22/SHA256SUMS) · [Release notes](https://github.com/yoomi-labs/yoomi/releases/tag/v0.2.22)

**Try it offline.** In [Agents → Smart routing → Evaluate routing](docs/desktop.md#evaluate-routing), choose **View CLI Assistant results**. The router got 38 of 48 tasks right. Shuffling the same model assignments would average 37.8. [Inspect the six answers lost against the larger model.](examples/inference/docs-assistant/route-study.md)

The macOS app has an ad hoc signature and lacks notarization. The Windows installer is unsigned. See [installation and update instructions](docs/desktop.md#updating-yoomi) or use the [CLI](#command-line).

<details>
<summary>Training, updates, and older installations</summary>

**Moving from Yoomi 0.2.5 or Bluefold?** Install the full app manually once. Earlier builds check the old repository for updates. Keep your existing projects and settings. [Upgrade instructions](docs/desktop.md#updating-yoomi)

Local training on macOS requires Apple silicon. On Windows, use [WSL 2](docs/desktop.md#train-with-wsl-2) for training, live benchmarks and agent calls.

Open **Settings → Updates** and choose **Download**. Finish training and save your work before restarting.

Open the [notification bell](docs/desktop.md#notifications) for local messages across projects. **Check now** and optional automatic checks fetch the public announcement feed from GitHub. [Network access](docs/reference.md#without-internet)

</details>

## Try it on your project

On [Home](site/assets/dark/workbench.png), choose [Import project](docs/project-overview.md) to map a codebase or inspect a running service. To test a change in a Git checkout, open [Agent team](docs/connect.md#run-a-team-in-yoomi).

> Reduce p95 latency on this GPU. Keep the prompts, concurrency and output limit fixed. Preserve every passing answer.

1. **Check the plan.** Choose up to four agents and review their roles, file access and request budget. Each model must pass a public practice case before its assignment. Provider charges may apply.
2. **Review independently.** Members work in separate Git worktrees. Blind reviewers see assigned changes without the authors’ reports. You can allow one repair and recheck.
3. **Verify the result.** Read the manager’s recommendation and unresolved findings. Choose **Verify**, review the command and compare both versions on the same workload. You decide which changes to apply.

<a name="what-can-you-test"></a>

| Explore | Try it on your workload |
| --- | --- |
| [Post-training](https://yoomi-labs.github.io/yoomi/#post-training) | [Check your dataset](docs/post-training.md#check-data-before-training), run SFT or DPO with LoRA and [compare answers](docs/post-training.md#compare-practice-answers). |
| [Inference](https://yoomi-labs.github.io/yoomi/#inference) | [Compare serving settings](docs/remote-gpu.md#optimize-inference) on the same prompts. Check latency, throughput and cost per correct answer. |
| [Profiling](https://yoomi-labs.github.io/yoomi/#profiling) | [Inspect server queues and GPU activity](docs/remote-gpu.md#monitor-a-running-server), check [training memory](docs/training-hardware.md) or [analyze a CUDA kernel](docs/kernel-profiling.md) from an Nsight export. |
| [Agents](https://yoomi-labs.github.io/yoomi/#example) | [Trace tool calls](docs/connect.md), test a fix on the same cases and [check for regressions in CI](examples/regression-ci/). |
| [Experiments](https://yoomi-labs.github.io/yoomi/#experiments) | [Reopen saved runs](docs/desktop.md#experiments), inspect individual regressions and [plan the next trial](docs/experiment-memory.md). |
| [Research](https://yoomi-labs.github.io/yoomi/#research) | [Read papers and engineering blogs](docs/research.md), follow citations, and turn a finding into a change you can test. |

[Use your own predictor in Python](examples/improvement/#start-with-a-predictor) · [Run a goal-based experiment on desktop](docs/desktop.md#goal-based-experiments) · [Try Auto improve](docs/desktop-classifier.md)

<a name="two-experiments-you-can-reproduce"></a>
<a name="what-the-score-missed"></a>

## What would you change?

Compare candidates on the same development cases. By default, every passing case must keep passing. Set aside fresh cases for an independent check of the winner.

| Experiment | What changed | What the checks showed |
| --- | --- | --- |
| [Retry failed tool calls](examples/improvement/workflow/) | An order agent tried four policies with simulated timeouts. Checking receipts after a timeout raised held-out completions from **2/9 to 7/9**. | No duplicate writes. Tool calls rose from 26 to 40, within the limit of six per order. |
| [Fine-tune a ticket router](examples/improvement/finetune/) | We tried 12 and 24 steps against a 6-step baseline. At 24 steps, SmolLM2 went from **39/80 to 64/80** correct on development tickets. | It misrouted three tickets the baseline got right and used 32 extra tokens. Neither candidate qualified for independent testing. |
| [Choose a prompt cache](examples/transfer/serving/) | With one trial per search, prior catalog results led us to cache 32 examples instead of 16. On an Apple M4 Pro, SmolLM2’s median warm time to first token fell from **24.87 ms to 10.40 ms**. | All 24 held-out bookings were correct with identical output tokens. The larger cache took 14.13 ms more to build. |

[Replay the experiments on CPU](examples/improvement/#run-the-cross-workload-check) · [See when another project’s history helped or hurt](examples/transfer/)

<a name="try-two-candidates-on-cpu"></a>

<details>
<summary>Try two candidates on CPU</summary>

[Try the budget slider](https://yoomi-labs.github.io/yoomi/#overnight) or run the [library request router](examples/improvement/custom.py) from the repository root with Python 3.11 or later. It builds the search indexes locally without downloading a model.

```sh
python -m examples.improvement.custom
```

With six comparisons allowed per request, the smaller index wins at **4/6** correct on development requests. Allow nine comparisons and the larger index wins at **6/6** on those same requests. Each winner then faces a separate set of new requests.

[Try your own predictor](examples/improvement/#start-with-a-predictor) or [see when Yoomi sets aside past advice](examples/improvement/#when-to-reuse-experience).

</details>

<a name="our-cli-assistant-scored-9696-why-didnt-we-ship-it"></a>

<details>
<summary>Why we kept the original CLI Assistant after scoring 96/96 on development questions</summary>

Codex suggested new search terms. Yoomi tested 13 combinations, then checked the winner on 48 questions we’d set aside.

| Questions | Correct answers | Qwen calls | Fixed | New errors |
| --- | ---: | ---: | ---: | ---: |
| 96 used for tuning | 84 → **96** | 7 → 5 | 12 | 0 |
| 48 held back | 26 → **31** | 9 → 8 | 7 | **2** |

The revised search sent both [a TensorBoard export](https://yoomi-labs.github.io/yoomi/cli-assistant/?case=BLIND-10#cases) and [a tool installation](https://yoomi-labs.github.io/yoomi/cli-assistant/?case=BLIND-25#cases) to the log reader.

In a separate [CLI cache benchmark](examples/inference/docs-assistant/) on an Apple M4 Pro, Qwen2.5’s median time to first token fell from **109.3 ms to 12.5 ms** (−88.6%). Cache setup took 104.4 ms. [All 12 replies](https://yoomi-labs.github.io/yoomi/#latency) stayed identical, including three wrong commands.

[Inspect all 144 answers](https://yoomi-labs.github.io/yoomi/cli-assistant/) · [Rescore both controls](docs/cli-assistant-study.md) · [Check your agent in CI](docs/regression.md)

</details>

<details>
<summary>Why a higher score on Banking77 still needed work</summary>

In a [separate SmolLM2 experiment](examples/post-training/banking77/), doubling training from 12 to 24 steps raised the practice score (**62/80 → 64/80**). The model fixed nine tickets but introduced [seven new errors](https://yoomi-labs.github.io/yoomi/#routing). All seven sent transfer cancellations to the refund queue.

</details>

<details>
<summary>How to run your own overnight training experiment</summary>

Open [Auto training](docs/post-training.md#auto-training) on a completed run with at least 30 distinct practice questions. Pick a goal such as higher accuracy with no new errors. Set a limit of three trials in eight hours, review the plan, start the run and leave the computer awake.

Yoomi changes one setting at a time. Use the local planner, Codex or Claude Code to choose the next trial from [past results](docs/experiment-memory.md). In the morning, review each changed answer and decide which settings to keep. Your original model stays intact.

</details>

<a name="fine-tune-models"></a>

<a name="would-you-stop-training-at-step-60"></a>

<details>
<summary>Would you stop training at step 60?</summary>

In this simulated LoRA run, training loss keeps falling through step 120. Validation loss hits its low at **step 60**. A separate 60-step run fixes five mistakes but introduces one new error. Open **RF-030** to see which payment it misread.

<a href="https://yoomi-labs.github.io/yoomi/#post-training"><img src="site/assets/dark/training.png" width="100%" alt="From step 60 to 120, validation loss rises from 1.07 to 1.26 while training loss falls from 0.91 to 0.48."></a>

[Replay the run offline](docs/post-training.md#inspect-a-run-without-training) · [Fine-tune a classifier](docs/workflows.md#try-fine-tuning) · [Check for repeated templates](https://yoomi-labs.github.io/yoomi/labs/template-overlap/)

</details>

<a name="would-you-ship-the-faster-endpoint"></a>

<details>
<summary>Would you ship the faster endpoint?</summary>

A refund cleared. In this simulation, INT4 cut the response time from **215 ms to 140 ms** but changed the answer from `settled` to `pending`. Watch Yoomi test a different fix on the same eight requests.

[![Yoomi compares BF16 and INT4, traces two late replies and tests concurrency 3 on eight simulated refunds.](docs/pictures/inference-debug.gif)](https://yoomi-labs.github.io/yoomi/#inference)

At concurrency 4, two correct BF16 replies miss the 250 ms deadline. At 3, **all eight arrive on time and match their references**. Compared with concurrency 2, goodput rises from 12.50 to 14.29 correct answers per second.

[Inspect the replies](https://yoomi-labs.github.io/yoomi/llm-inference-benchmark/) · [Compare serving settings](https://yoomi-labs.github.io/yoomi/#serving) · [Reproduce the benchmark](https://yoomi-labs.github.io/yoomi/llm-inference-benchmark/#reproduce)

### Where did the time go?

- **Profiling** · A request in the [simulated vLLM report](docs/remote-gpu.md#analyze-a-vllm-report) waits 350 ms for the first token. It spends 280 ms in the server queue. [Inspect request 4](https://yoomi-labs.github.io/yoomi/#profiling) before tuning a kernel.
- **Experiments** · On one Apple M4 Pro, a warm prefix cache cut Qwen2.5’s median time to first token from 142.1 ms to 13.0 ms. Building it took 141.9 ms. All 24 replies matched. An independent check is still needed. [Vary the number of requests](https://yoomi-labs.github.io/yoomi/#experiments) to see when it pays off, or [rerun the MLX script](examples/inference/prefix-cache/).

</details>

<a name="verify-agent-changes"></a>

<a name="why-did-the-agent-confirm-a-refund"></a>

<details>
<summary>Why did the agent confirm a refund?</summary>

Both receipt lookups failed, yet the agent said the refund had settled. In this offline simulation, Yoomi tested two fallback rules on the same eight cases over three runs.

[![Yoomi traces RF-018 from two HTTP 503 responses to the incorrect refund confirmation.](site/assets/slides/agents-1.webp)](https://yoomi-labs.github.io/yoomi/#example)

Retrying once passed **22/24** checks. Returning `unknown` when a receipt was unavailable passed **24/24**. The review still calls for real executions before release.

[Compare both rules](https://yoomi-labs.github.io/yoomi/#stability) · [Reproduce the simulation](examples/agent-eval/) · [Connect your agent](docs/connect.md)

</details>

<a name="would-you-keep-a-model-that-scored-higher"></a>

<details>
<summary>Watch Codex and Claude Code review a different training run</summary>

Codex proposed taking SmolLM2 from 4 training steps to 6. Claude Code reviewed the practice score and proposed 8 steps. Both required every previously correct answer to stay correct. The screenshot shows an English translation.

<a href="https://yoomi-labs.github.io/yoomi/#inside">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="site/assets/slides/agent-review.webp">
    <img src="site/assets/slides/agent-review-light.webp" width="100%" alt="Claude Code reviews the 9/40 baseline and proposes an 8-step trial with at least three more correct answers and no regressions.">
  </picture>
</a>

The 8-step model scored **10/40, up from 9/40**. Yoomi compared the answers one by one. All nine previously correct answers were now wrong, so it recommended keeping the baseline. [See the trial results](site/assets/slides/trial-results.webp).

</details>

<a name="follow-a-token-to-the-gpu"></a>

<details>
<summary>Follow a token to the GPU</summary>

[![Yoomi shows prefill, decode, KV cache reuse and the time spent on token 12 in a recorded Qwen2.5 run on a Tesla T4.](site/assets/slides/token-flow.webp)](docs/remote-gpu.md#inspect-one-token-on-a-t4)

Pick a token, inspect its layers and ask Yoomi which operation to investigate. The timing traces come from a Modal T4. The memory paths illustrate how the components connect. With your own Nsight capture, [draft a kernel edit and compare the new launch](docs/kernel-profiling.md#compare-a-kernel-change) against the original.

**GPU architecture.** Explore the H100 SXM's compute and memory layout using published specifications from the in-app catalog.

![Yoomi's H100 SXM reference diagram with 132 streaming multiprocessors selected.](site/assets/slides/gpu-layout.webp)

**CUDA kernels.** In the [T4 profile](docs/remote-gpu.md#trace-a-token-to-cuda-kernels), inspect individual attention launches and the PyTorch operations that triggered them.

![Inspecting an attention kernel among 28,700 recorded CUDA launches.](site/assets/slides/cuda-kernels.webp)

</details>

<a name="turn-failures-into-tests"></a>
<a name="test-your-own-agent"></a>

<a name="try-your-own-workload"></a>

<details>
<summary>Import your own training logs, model outputs or agent traces</summary>

- **Training data or logs** · [Run a trial](docs/post-training.md#pick-one-experiment), [open a training log](docs/post-training.md#open-your-own-run) or [compare MLflow and W&B exports](docs/training-integrations.md#compare-mlflow-and-wb).
- **Serving reports** · [Compare vLLM, SGLang or AIPerf summaries](docs/serving-results.md) or [open a detailed vLLM report](docs/remote-gpu.md#analyze-a-vllm-report).
- **Model outputs** · [Compare a smaller model with your current deployment](docs/workflows.md#could-a-smaller-model-replace-yours) using saved replies before spending GPU time on a new run.
- **Agent traces** · [Import saved answers](docs/eval.md#start-with-your-own-results) or [receive OpenTelemetry traces](docs/connect.md#receive-traces).

</details>

<a name="turn-research-into-experiments"></a>

<details>
<summary>More examples, research and optional integrations</summary>

[Inspect training](site/assets/dark/training.png) · [Benchmark inference](site/assets/dark/inference.png) · [Trace a tool call](site/assets/dark/connect.png) · [Read a paper](site/assets/dark/research.png)

In a recorded Qwen2.5 1.5B run, three samples per vote used **40.3% fewer tokens** than five. Both scored **8/16**. [Reverse the order](https://yoomi-labs.github.io/yoomi/paper/?k=3&q=Q08#order) to see how ties change the result, or [start your own study](docs/research.md#deep-research).

For an optional second opinion, review the exact request before sending it to [Codex, Claude Code or a local model](docs/reference.md#your-agent-your-own-sign-in). The refund inference recording uses Yoomi 0.2.5 with simulated traffic.

To replay the refund example in the app, choose **Home → Agent → Manual → Open sample project**.

[Evaluate](site/assets/score.png) → [Diagnose](site/assets/diagnose.png) → [Improve](site/assets/improve.png) → [Verify](site/assets/verify.png)

</details>

## Command line

To run Yoomi from this checkout, install [uv](https://docs.astral.sh/uv/getting-started/installation/) and run this command in the repository root.

```sh
uv run yoomi
```

To install the released CLI separately, use the [migration instructions](docs/desktop.md#command-line) if you have an older CLI installed.

```sh
uv tool install https://github.com/yoomi-labs/yoomi/releases/download/v0.2.22/yoomi-0.2.22-py3-none-any.whl
yoomi
```

[CLI guide](docs/reference.md#command-line) · [Python API](docs/api.md) · [Remote GPUs](docs/reference.md#a-graphics-card-of-your-own)

## Guides

<a name="optimize-inference"></a>
<a name="try-fine-tuning"></a>
<a name="from-paper-to-experiment"></a>
<a name="your-agent-your-own-sign-in"></a>
<a name="choose-a-model-and-check-your-usage"></a>
<a name="without-internet"></a>
<a name="a-graphics-card-of-your-own"></a>
<a name="tested-and-not-tested"></a>

- [Workflows](docs/workflows.md) · [Post-training](docs/post-training.md) · [Inference and GPUs](docs/remote-gpu.md) · [From paper to experiment](docs/workflows.md#from-paper-to-experiment) · [Account usage](docs/reference.md#choose-a-model-and-check-your-usage)
- [Tools](docs/tools.md) · [Integrations](docs/lab-tools.md) · [Offline setup and privacy](docs/reference.md#without-internet) · [Tested configurations](docs/reference.md#tested-and-not-tested)

## Community

You can help with a browser, a test case or a GPU. [See open requests](https://github.com/yoomi-labs/yoomi/issues?q=is%3Aissue%20is%3Aopen%20label%3A%22help%20wanted%22) or [find a project](https://github.com/yoomi-labs/yoomi/issues/4). Check the comments before starting.

- **Review a vote.** [Change the order of recorded Qwen answers](https://yoomi-labs.github.io/yoomi/community/) in your browser. Both orders score 7/16. Explain which one you would keep and [why in #7](https://github.com/yoomi-labs/yoomi/issues/7).
- **Design a regression test.** How can we tell whether an agent improved or its test got easier? [Suggest a case in #12](https://github.com/yoomi-labs/yoomi/issues/12). Use synthetic examples and keep private prompts and logs out of GitHub.
- **Test on hardware.** Serve a Yoomi-trained model with vLLM and [compare 40 answers in #16](https://github.com/yoomi-labs/yoomi/issues/16).

[Set up the tests](CONTRIBUTING.md#set-up) · [Share a failure](https://github.com/yoomi-labs/yoomi/issues/new?template=case.yml) · [Report a bug](https://github.com/yoomi-labs/yoomi/issues/new?template=bug.yml) · [Roadmap](ROADMAP.md) · [Security](SECURITY.md)

[Apache 2.0](LICENSE) · [Third-party notices](THIRD_PARTY_NOTICES.md)
