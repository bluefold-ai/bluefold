<h1 align="center">
  <a href="https://yoomi-labs.github.io/yoomi/"><img src="site/icon.svg" alt="" width="56" valign="middle"></a> Yoomi
</h1>

<p align="center">
  <a href="https://github.com/yoomi-labs/yoomi/releases/latest"><img src="https://img.shields.io/github/v/release/yoomi-labs/yoomi?label=release&amp;color=3576b8" alt="Latest release"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-Apache_2.0-3576b8" alt="Apache 2.0 license"></a>
  <a href="docs/desktop.md"><img src="https://img.shields.io/badge/macOS_%C2%B7_Windows_%C2%B7_Linux-334760" alt="macOS, Windows and Linux"></a>
</p>

<h2 align="center">AI builds it. Yoomi makes it better.</h2>

<p align="center">An open-source agent for inference optimization, model improvement, and agent evaluation.</p>

<h3 align="center">
  <a href="https://yoomi-labs.github.io/yoomi/#download">Download</a>
  &nbsp;·&nbsp; <a href="https://yoomi-labs.github.io/yoomi/#inference">Watch the demo&nbsp;→</a>
</h3>

[![Yoomi investigates a simulated inference workload. It compares BF16 and INT4 replies, traces two late requests and tests concurrency 3.](docs/pictures/inference-debug.gif)](https://yoomi-labs.github.io/yoomi/#inference)

## Can we serve more requests under 250 ms without getting an answer wrong?

Your coding agent suggests switching from BF16 to INT4. Would you deploy it? [Watch Yoomi compare the two](https://yoomi-labs.github.io/yoomi/#inference) on eight simulated refund requests.

1. **Which answer changed?** Yoomi pairs the replies for RF-001. The refund cleared. BF16 says `settled`, but the faster INT4 endpoint says `pending`.
2. **Where did BF16 slow down?** At concurrency 4, Yoomi flags two correct but late replies. RF-004 took 255 ms and RF-006 took 251 ms.
3. **What should we test?** Yoomi tests concurrency 3 with the same endpoints, cases and deadline.
4. **Did it work?** All eight replies are correct and on time. Goodput rises from **12.50 to 14.29 answers/s** compared with concurrency 2.

[Reproduce the benchmark in Yoomi](https://yoomi-labs.github.io/yoomi/llm-inference-benchmark/) · [Inspect a local prefix-cache experiment](https://yoomi-labs.github.io/yoomi/#prefix-cache)

This recording uses Yoomi 0.2.5 with simulated traffic. On macOS and Linux, **Ask my agent** lets you review your own benchmark metrics with [Codex, Claude Code, or a local model](docs/reference.md#your-agent-your-own-sign-in). Yoomi shows the exact message before you approve it.

<table>
<tr>
<td width="48%" valign="middle">

### Optimize inference

Compare two endpoints locally or over SSH, or [import vLLM, SGLang or AIPerf reports](docs/serving-results.md). Check whether the faster configuration still meets your quality and latency targets.

[Benchmark a server](docs/remote-gpu.md#run-an-inference-benchmark) · [Inspect GPU metrics](docs/remote-gpu.md#monitor-a-running-server)

</td>
<td width="52%">
  <a href="https://yoomi-labs.github.io/yoomi/#serving"><img src="site/assets/dark/inference.png" width="100%" alt="The simulated INT4 endpoint passes seven of eight tasks at three loads. The BF16 baseline passes all eight."></a>
</td>
</tr>
<tr>
<td valign="middle">

### Fine-tune models

In one trial, the model classified all 40 test messages correctly but only 13 of 20 reworded messages. Check for shared templates, run SFT or DPO with LoRA, and compare answers case by case.

[Watch Yoomi compare checkpoints](https://yoomi-labs.github.io/yoomi/#models) · [Train a model](docs/workflows.md#try-fine-tuning)

</td>
<td>
  <a href="https://yoomi-labs.github.io/yoomi/#train"><img src="site/assets/dark/training.png" width="100%" alt="Validation loss rises after step 60 as training loss keeps falling in a simulated LoRA run."></a>
</td>
</tr>
<tr>
<td valign="middle">

### Verify agent changes

The simulated refund agent improved from 6/8 to 7/8. With a two-second deadline, both versions score 4/8. Trace the failed calls, test a prompt change, and catch regressions in CI.

[Watch Yoomi test a fix](https://yoomi-labs.github.io/yoomi/#example) · [Connect your agent](docs/connect.md) · [Run in CI](examples/regression-ci/)

</td>
<td>
  <a href="https://yoomi-labs.github.io/yoomi/#connect"><img src="site/assets/dark/connect.png" width="100%" alt="A receipt lookup fails and the retry succeeds. The final answer still needs verification."></a>
</td>
</tr>
<tr>
<td valign="middle">

### Turn research into experiments

In a recorded Qwen2.5 1.5B run, three samples per vote used **40.3% fewer tokens** than five. Both scored **8/16**. [Reverse the order](https://yoomi-labs.github.io/yoomi/paper/?k=3&q=Q08#order) to see how ties change the result.

[Compare sampling budgets](https://yoomi-labs.github.io/yoomi/#sampling) · [Start your own study](docs/research.md#deep-research)

</td>
<td>
  <a href="https://yoomi-labs.github.io/yoomi/#research"><img src="site/assets/dark/research.png" width="100%" alt="A retry policy study with highlighted evidence from two example sources."></a>
</td>
</tr>
</table>

<a name="download-bluefold-024"></a>

## Download the desktop app

**Moving from Yoomi 0.2.5 or Bluefold?** Install Yoomi 0.2.6 once using the links below. Earlier builds check the old repository for updates. Keep your existing projects and settings. [Upgrade instructions](docs/desktop.md#updating-yoomi)

| Platform | Installer |
| --- | --- |
| macOS | [Apple silicon](https://github.com/yoomi-labs/yoomi/releases/download/v0.2.6/Yoomi-0.2.6-mac-arm64.dmg) · [Intel](https://github.com/yoomi-labs/yoomi/releases/download/v0.2.6/Yoomi-0.2.6-mac-x64.dmg) |
| Windows x64 | [Installer](https://github.com/yoomi-labs/yoomi/releases/download/v0.2.6/Yoomi-0.2.6-win-x64.exe) |
| Linux x64 | [AppImage](https://github.com/yoomi-labs/yoomi/releases/download/v0.2.6/Yoomi-0.2.6-linux-x64.AppImage) · [Debian / Ubuntu](https://github.com/yoomi-labs/yoomi/releases/download/v0.2.6/Yoomi-0.2.6-linux-x64.deb) |

[Desktop setup](docs/desktop.md) · [In-app updates](docs/desktop.md#updating-yoomi) · [Python wheel](https://github.com/yoomi-labs/yoomi/releases/download/v0.2.6/yoomi-0.2.6-py3-none-any.whl) · [Installer checksums](https://github.com/yoomi-labs/yoomi/releases/download/v0.2.6/SHA256SUMS) · [Release notes](https://github.com/yoomi-labs/yoomi/releases/tag/v0.2.6)

The macOS app has an ad hoc signature and lacks notarization. The Windows installer is unsigned. See [installation and update instructions](docs/desktop.md#updating-yoomi) or use the [CLI](#command-line).

<details>
<summary>Training, updates, and older installations</summary>

Local training on macOS requires Apple silicon. On Windows, use [WSL 2](docs/desktop.md#train-with-wsl-2) for training and agent calls.

Open **Settings → Updates** and choose **Download**. Finish training and save your work before restarting. Users of Yoomi 0.2.5 and Bluefold need [one manual install](docs/desktop.md#updating-yoomi).

In source builds, open the [notification bell](docs/desktop.md#notifications) for local messages across projects. **Check now** and optional automatic checks fetch the public announcement feed from GitHub. [Network access](docs/reference.md#without-internet)

</details>

<a name="turn-failures-into-tests"></a>
<a name="test-your-own-agent"></a>

## Try your own workload

- **Inference** · [Compare vLLM, SGLang, or AIPerf reports](docs/serving-results.md) or [benchmark a remote GPU](docs/remote-gpu.md#run-an-inference-benchmark).
- **Models** · [Check your dataset](docs/post-training.md#check-data-before-training), [open training logs](docs/post-training.md#open-your-own-run), or [compare MLflow and W&B exports](docs/training-integrations.md#compare-mlflow-and-wb).
- **Agents** · [Import saved responses](docs/eval.md#start-with-your-own-results) or [receive OpenTelemetry traces](docs/connect.md#receive-traces).

<details>
<summary>Explore the desktop app</summary>

[Benchmark inference](site/assets/dark/inference.png) · [Inspect training](site/assets/dark/training.png) · [Trace a tool call](site/assets/dark/connect.png) · [Read a paper](site/assets/dark/research.png)

Choose **Home → Manual → Open sample project** to investigate eight simulated refunds offline.

[Evaluate](site/assets/score.png) → [Diagnose](site/assets/diagnose.png) → [Improve](site/assets/improve.png) → [Verify](site/assets/verify.png)

</details>

## Command line

To run Yoomi from this checkout, install [uv](https://docs.astral.sh/uv/getting-started/installation/) and run this command in the repository root.

```sh
uv run yoomi
```

To install the released CLI separately, use the [migration instructions](docs/desktop.md#command-line) if you have an older CLI installed.

```sh
uv tool install https://github.com/yoomi-labs/yoomi/releases/download/v0.2.6/yoomi-0.2.6-py3-none-any.whl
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

- [Workflows](docs/workflows.md) · [From paper to experiment](docs/workflows.md#from-paper-to-experiment) · [Account usage](docs/reference.md#choose-a-model-and-check-your-usage)
- [Tools](docs/tools.md) · [Integrations](docs/lab-tools.md) · [Offline setup and privacy](docs/reference.md#without-internet) · [Tested configurations](docs/reference.md#tested-and-not-tested)

## Community

[Contribute](CONTRIBUTING.md) · [Open experiments](docs/workflows.md#community) · [Roadmap](ROADMAP.md) · [Report a bug](https://github.com/yoomi-labs/yoomi/issues/new?template=bug.yml) · [Security](SECURITY.md)

[Apache 2.0](LICENSE) · [Third-party notices](THIRD_PARTY_NOTICES.md)
