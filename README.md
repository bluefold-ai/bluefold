<h1 align="center">
  <a href="https://yoomi-labs.github.io/yoomi/"><img src="docs/brand/readme.png" width="100%" alt="Yoomi — Your personal agent for AI engineering."></a>
</h1>

<p align="center">Turn research into code, train models, speed up inference, and build agents with Yoomi.</p>
<p align="center">It works with Codex and Claude Code, learning from your experiments to decide what to try next.</p>

<p align="center">
  <strong><a href="#download-the-desktop-app">Download</a></strong>
   ·  <a href="https://yoomi-labs.github.io/yoomi/#runs">Explore real runs</a>
   ·  <a href="https://yoomi-labs.github.io/yoomi/#inside">Product tour</a>
   ·  <a href="docs/desktop.md">Docs</a>
   ·  <a href="CONTRIBUTING.md">Contribute</a>
</p>

**“Make my model faster without breaking a single answer.”** Give Yoomi a goal like this and a budget. It can [turn a paper into an experiment](docs/workflows.md#from-paper-to-experiment), [coordinate Codex and Claude Code](docs/connect.md#run-a-team-in-yoomi) on your code, and benchmark the change on your own workload. You review the diff and decide what to keep.

**Your project remembers what worked.** Yoomi keeps your evals, failed cases, and run history together. Switch coding agents or upgrade models and you can still rerun the same checks. Yoomi uses [past results](docs/experiment-memory.md) to skip settings you already tried and suggest the next experiment.

## Would you keep a model that scored higher?

Codex proposed taking SmolLM2 from 4 training steps to 6. Claude Code reviewed the practice score and proposed 8 steps. Both required every previously correct answer to stay correct. Here's the recorded review in English.

<a href="https://yoomi-labs.github.io/yoomi/#inside">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="site/assets/slides/agent-review.webp">
    <img src="site/assets/slides/agent-review-light.webp" width="100%" alt="Claude Code reviews the 9/40 baseline and proposes an 8-step trial with at least three more correct answers and no regressions.">
  </picture>
</a>

The 8-step model scored **10/40, up from 9/40**. Yoomi compared the answers one by one. All nine previously correct answers were now wrong, so it recommended keeping the baseline. [See the trial results](site/assets/slides/trial-results.webp).

## Follow a token to the GPU

[![Yoomi shows prefill, decode, KV cache reuse and the time spent on token 12 in a recorded Qwen2.5 run on a Tesla T4.](site/assets/slides/token-flow.webp)](docs/remote-gpu.md#inspect-one-token-on-a-t4)

Pick a token, inspect its layers and ask Yoomi which operation to investigate. The timing traces come from a Modal T4. The memory paths illustrate how the components connect. With your own Nsight capture, [draft a kernel edit and compare the new launch](docs/kernel-profiling.md#compare-a-kernel-change) against the original.

<details>
<summary>Explore the H100 architecture and a recorded T4 kernel trace</summary>

**GPU architecture.** Explore the H100 SXM's compute and memory layout using published specifications from the in-app catalog.

![Yoomi's H100 SXM reference diagram with 132 streaming multiprocessors selected.](site/assets/slides/gpu-layout.webp)

**CUDA kernels.** In the [T4 profile](docs/remote-gpu.md#trace-a-token-to-cuda-kernels), inspect individual attention launches and the PyTorch operations that triggered them.

![Inspecting an attention kernel among 28,700 recorded CUDA launches.](site/assets/slides/cuda-kernels.webp)

</details>

## Two experiments you can reproduce

We ran these projects from source with MLX on an Apple M4 Pro. Each includes a script, recorded predictions and an offline check.

- **[Fine-tune a ticket router](examples/post-training/banking77/).** Codex suggested doubling the training steps for SmolLM2. Yoomi measured **62/80 → 64/80** on the same Banking77 practice set. Nine fixes hid seven new mistakes, all transfer cancellations routed to refunds. We kept the baseline.
- **[Speed up a CLI assistant](examples/inference/docs-assistant/).** Reusing a prompt cache cut Qwen2.5’s median time to first token from **109.3 ms to 12.5 ms** after a 104.4 ms cache build. Yoomi found the same three wrong answers in both runs. Neither met the 12/12 release requirement.

## Try it on your project

<a name="what-can-you-test"></a>

| Explore | Try it on your workload |
| --- | --- |
| [Post-training](https://yoomi-labs.github.io/yoomi/#post-training) | [Check your dataset](docs/post-training.md#check-data-before-training), run SFT or DPO with LoRA and [compare answers](docs/post-training.md#compare-practice-answers). |
| [Inference](https://yoomi-labs.github.io/yoomi/#inference) | [Benchmark two endpoints](docs/remote-gpu.md#run-an-inference-benchmark) on the same prompts. Check latency, throughput and cost per correct answer. |
| [Profiling](https://yoomi-labs.github.io/yoomi/#profiling) | [Inspect server queues and GPU activity](docs/remote-gpu.md#monitor-a-running-server), check [training memory](docs/training-hardware.md) or [analyze a CUDA kernel](docs/kernel-profiling.md) from an Nsight export. |
| [Agents](https://yoomi-labs.github.io/yoomi/#example) | [Trace tool calls](docs/connect.md), test a fix on the same cases and [check for regressions in CI](examples/regression-ci/). |
| [Experiments](https://yoomi-labs.github.io/yoomi/#experiments) | [Reopen saved runs](docs/desktop.md#experiments), inspect individual regressions and [plan the next trial](docs/experiment-memory.md). |
| [Research](https://yoomi-labs.github.io/yoomi/#research) | [Read papers and engineering blogs](docs/research.md), follow citations, and turn a finding into a change you can test. |

<a name="fine-tune-models"></a>

## Would you stop training at step 60?

In this simulated LoRA run, training loss keeps falling through step 120. Validation loss hits its low at **step 60**. A separate 60-step run fixes five mistakes but introduces one new error. Open **RF-030** to see which payment it misread.

<a href="https://yoomi-labs.github.io/yoomi/#post-training"><img src="site/assets/dark/training.png" width="100%" alt="From step 60 to 120, validation loss rises from 1.07 to 1.26 while training loss falls from 0.91 to 0.48."></a>

[Replay the run offline](docs/post-training.md#inspect-a-run-without-training) · [Fine-tune a classifier](docs/workflows.md#try-fine-tuning) · [Check for repeated templates](https://yoomi-labs.github.io/yoomi/labs/template-overlap/)

## Would you ship the faster endpoint?

A refund cleared. In this simulation, INT4 cut the response time from **215 ms to 140 ms** but changed the answer from `settled` to `pending`. Watch Yoomi test a different fix on the same eight requests.

[![Yoomi compares BF16 and INT4, traces two late replies and tests concurrency 3 on eight simulated refunds.](docs/pictures/inference-debug.gif)](https://yoomi-labs.github.io/yoomi/#inference)

At concurrency 4, two correct BF16 replies miss the 250 ms deadline. At 3, **all eight arrive on time and match their references**. Compared with concurrency 2, goodput rises from 12.50 to 14.29 correct answers per second.

[Inspect the replies](https://yoomi-labs.github.io/yoomi/llm-inference-benchmark/) · [Compare serving settings](https://yoomi-labs.github.io/yoomi/#serving) · [Reproduce the benchmark](https://yoomi-labs.github.io/yoomi/llm-inference-benchmark/#reproduce)

## Where did the time go?

- **Profiling** · A request in the [simulated vLLM report](docs/remote-gpu.md#analyze-a-vllm-report) waits 350 ms for the first token. It spends 280 ms in the server queue. [Inspect request 4](https://yoomi-labs.github.io/yoomi/#profiling) before tuning a kernel.
- **Experiments** · On one M4 Pro, a warm prefix cache cut median time to first token from 142.1 ms to 13.0 ms. Building it took 141.9 ms. [Vary the number of requests](https://yoomi-labs.github.io/yoomi/#experiments) to see when it pays off, or [rerun the MLX script](examples/inference/prefix-cache/).

<a name="verify-agent-changes"></a>

## Why did the agent confirm a refund?

Both receipt lookups failed, yet the agent said the refund had settled. In this offline simulation, Yoomi tested two fallback rules on the same eight cases over three runs.

[![Yoomi traces RF-018 from two HTTP 503 responses to the incorrect refund confirmation.](site/assets/slides/agents-1.webp)](https://yoomi-labs.github.io/yoomi/#example)

Retrying once passed **22/24** checks. Returning `unknown` when a receipt was unavailable passed **24/24**. The review still calls for real executions before release.

[Compare both rules](https://yoomi-labs.github.io/yoomi/#stability) · [Reproduce the simulation](examples/agent-eval/) · [Connect your agent](docs/connect.md)

<a name="download-bluefold-024"></a>

## Download the desktop app

In Yoomi 0.2.9, open [Ask Yoomi](docs/desktop.md#ask-yoomi) on [Home](site/assets/dark/workbench.png). Type `@` to attach a training run or benchmark, or `/` to try a question. You can still explore the training and inference examples offline without a GPU or an agent account.

**Moving from Yoomi 0.2.5 or Bluefold?** Install the full app manually once. Earlier builds check the old repository for updates. Keep your existing projects and settings. [Upgrade instructions](docs/desktop.md#updating-yoomi)

| Platform | Installer |
| --- | --- |
| macOS | [Apple silicon](https://github.com/yoomi-labs/yoomi/releases/download/v0.2.9/Yoomi-0.2.9-mac-arm64.dmg) · [Intel](https://github.com/yoomi-labs/yoomi/releases/download/v0.2.9/Yoomi-0.2.9-mac-x64.dmg) |
| Windows x64 | [Installer](https://github.com/yoomi-labs/yoomi/releases/download/v0.2.9/Yoomi-0.2.9-win-x64.exe) |
| Linux x64 | [AppImage](https://github.com/yoomi-labs/yoomi/releases/download/v0.2.9/Yoomi-0.2.9-linux-x64.AppImage) · [Debian / Ubuntu](https://github.com/yoomi-labs/yoomi/releases/download/v0.2.9/Yoomi-0.2.9-linux-x64.deb) |

[Desktop setup](docs/desktop.md) · [In-app updates](docs/desktop.md#updating-yoomi) · [Python wheel](https://github.com/yoomi-labs/yoomi/releases/download/v0.2.9/yoomi-0.2.9-py3-none-any.whl) · [Installer checksums](https://github.com/yoomi-labs/yoomi/releases/download/v0.2.9/SHA256SUMS) · [Release notes](https://github.com/yoomi-labs/yoomi/releases/tag/v0.2.9)

The macOS app has an ad hoc signature and lacks notarization. The Windows installer is unsigned. See [installation and update instructions](docs/desktop.md#updating-yoomi) or use the [CLI](#command-line).

<details>
<summary>Training, updates, and older installations</summary>

Local training on macOS requires Apple silicon. On Windows, use [WSL 2](docs/desktop.md#train-with-wsl-2) for training, live benchmarks and agent calls.

Open **Settings → Updates** and choose **Download**. Finish training and save your work before restarting. Users of Yoomi 0.2.5 and Bluefold need [one manual install](docs/desktop.md#updating-yoomi).

Open the [notification bell](docs/desktop.md#notifications) for local messages across projects. **Check now** and optional automatic checks fetch the public announcement feed from GitHub. [Network access](docs/reference.md#without-internet)

</details>

<a name="turn-failures-into-tests"></a>
<a name="test-your-own-agent"></a>

## Try your own workload

- **Training data or logs** · [Run a trial](docs/post-training.md#pick-one-experiment), [open a training log](docs/post-training.md#open-your-own-run) or [compare MLflow and W&B exports](docs/training-integrations.md#compare-mlflow-and-wb).
- **Serving reports** · [Compare vLLM, SGLang or AIPerf summaries](docs/serving-results.md) or [open a detailed vLLM report](docs/remote-gpu.md#analyze-a-vllm-report).
- **Model outputs** · [Compare a smaller model with your current deployment](docs/workflows.md#could-a-smaller-model-replace-yours) using saved replies before spending GPU time on a new run.
- **Agent traces** · [Import saved answers](docs/eval.md#start-with-your-own-results) or [receive OpenTelemetry traces](docs/connect.md#receive-traces).

<a name="turn-research-into-experiments"></a>

<details>
<summary>More examples, research and optional integrations</summary>

[Inspect training](site/assets/dark/training.png) · [Benchmark inference](site/assets/dark/inference.png) · [Trace a tool call](site/assets/dark/connect.png) · [Read a paper](site/assets/dark/research.png)

In a recorded Qwen2.5 1.5B run, three samples per vote used **40.3% fewer tokens** than five. Both scored **8/16**. [Reverse the order](https://yoomi-labs.github.io/yoomi/paper/?k=3&q=Q08#order) to see how ties change the result, or [start your own study](docs/research.md#deep-research).

For an optional second opinion, review the exact request before sending it to [Codex, Claude Code or a local model](docs/reference.md#your-agent-your-own-sign-in). The inference recording above uses Yoomi 0.2.5 with simulated traffic.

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
uv tool install https://github.com/yoomi-labs/yoomi/releases/download/v0.2.9/yoomi-0.2.9-py3-none-any.whl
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

[Contribute](CONTRIBUTING.md) · [Open experiments](docs/workflows.md#community) · [Roadmap](ROADMAP.md) · [Report a bug](https://github.com/yoomi-labs/yoomi/issues/new?template=bug.yml) · [Security](SECURITY.md)

[Apache 2.0](LICENSE) · [Third-party notices](THIRD_PARTY_NOTICES.md)
