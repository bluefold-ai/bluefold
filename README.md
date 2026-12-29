<h1 align="center">
  <a href="https://bluefold-ai.github.io/bluefold/"><img src="site/icon.svg" alt="" width="56" valign="middle"></a> pomi
</h1>

<p align="center">
  <a href="https://github.com/bluefold-ai/bluefold/releases/latest"><img src="https://img.shields.io/github/v/release/bluefold-ai/bluefold?label=release&amp;color=3576b8" alt="Latest release"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-Apache_2.0-3576b8" alt="Apache 2.0 license"></a>
  <a href="docs/desktop.md"><img src="https://img.shields.io/badge/macOS_%C2%B7_Windows_%C2%B7_Linux-334760" alt="macOS, Windows and Linux"></a>
</p>

<h2 align="center">AI builds it. pomi makes it better.</h2>

<p align="center">An open-source agent for inference optimization, model improvement, and agent evaluation.</p>

<h3 align="center">
  <a href="https://bluefold-ai.github.io/bluefold/#download">Download</a>
  &nbsp;·&nbsp; <a href="https://bluefold-ai.github.io/bluefold/#inference">Watch the demo&nbsp;→</a>
</h3>

[![pomi investigates a simulated inference workload. It compares BF16 and INT4 replies, traces two late requests and tests concurrency 3.](docs/pictures/inference-debug.gif)](https://bluefold-ai.github.io/bluefold/#inference)

## Can we serve more requests under 250 ms without getting an answer wrong?

Your coding agent suggests switching from BF16 to INT4. Would you deploy it? [Watch pomi compare the two](https://bluefold-ai.github.io/bluefold/#inference) on eight simulated refund requests.

1. **Which answer changed?** pomi pairs the replies for RF-001. The refund cleared. BF16 says `settled`, but the faster INT4 endpoint says `pending`.
2. **Where did BF16 slow down?** At concurrency 4, pomi flags two correct but late replies. RF-004 took 255 ms and RF-006 took 251 ms.
3. **What should we test?** pomi tests concurrency 3 with the same endpoints, cases and deadline.
4. **Did it work?** All eight replies are correct and on time. Goodput rises from **12.50 to 14.29 answers/s** compared with concurrency 2.

[Reproduce the benchmark in pomi](https://bluefold-ai.github.io/bluefold/llm-inference-benchmark/) · [Inspect a local prefix-cache experiment](https://bluefold-ai.github.io/bluefold/#prefix-cache)

This recording uses the pomi development build and simulated traffic. On macOS and Linux, **Ask my agent** lets you review your own benchmark metrics with [Codex, Claude Code, or a local model](docs/reference.md#your-agent-your-own-sign-in). pomi shows the exact message before you approve it.

<table>
<tr>
<td width="48%" valign="middle">

### Optimize inference

Compare two endpoints locally or over SSH, or [import vLLM, SGLang or AIPerf reports](docs/serving-results.md). Check whether the faster configuration still meets your quality and latency targets.

[Benchmark a server](docs/remote-gpu.md#run-an-inference-benchmark) · [Inspect GPU metrics](docs/remote-gpu.md#monitor-a-running-server)

</td>
<td width="52%">
  <a href="https://bluefold-ai.github.io/bluefold/#serving"><img src="site/assets/dark/inference.png" width="100%" alt="The simulated INT4 endpoint passes seven of eight tasks at three loads. The BF16 baseline passes all eight."></a>
</td>
</tr>
<tr>
<td valign="middle">

### Fine-tune models

In one trial, the model classified all 40 test messages correctly but only 13 of 20 reworded messages. Check for shared templates, run SFT or DPO with LoRA, and compare answers case by case.

[Watch pomi compare checkpoints](https://bluefold-ai.github.io/bluefold/#models) · [Train a model](docs/workflows.md#try-fine-tuning)

</td>
<td>
  <a href="https://bluefold-ai.github.io/bluefold/#train"><img src="site/assets/dark/training.png" width="100%" alt="Validation loss rises after step 60 as training loss keeps falling in a simulated LoRA run."></a>
</td>
</tr>
<tr>
<td valign="middle">

### Verify agent changes

The simulated refund agent improved from 6/8 to 7/8. With a two-second deadline, both versions score 4/8. Trace the failed calls, test a prompt change, and catch regressions in CI.

[Watch pomi test a fix](https://bluefold-ai.github.io/bluefold/#example) · [Connect your agent](docs/connect.md) · [Run in CI](examples/regression-ci/)

</td>
<td>
  <a href="https://bluefold-ai.github.io/bluefold/#connect"><img src="site/assets/dark/connect.png" width="100%" alt="A receipt lookup fails and the retry succeeds. The final answer still needs verification."></a>
</td>
</tr>
<tr>
<td valign="middle">

### Turn research into experiments

In a recorded Qwen2.5 1.5B run, three samples per vote used **40.3% fewer tokens** than five. Both scored **8/16**. [Reverse the order](https://bluefold-ai.github.io/bluefold/paper/?k=3&q=Q08#order) to see how ties change the result.

[Compare sampling budgets](https://bluefold-ai.github.io/bluefold/#sampling) · [Start your own study](docs/research.md#deep-research)

</td>
<td>
  <a href="https://bluefold-ai.github.io/bluefold/#research"><img src="site/assets/dark/research.png" width="100%" alt="A retry policy study with highlighted evidence from two example sources."></a>
</td>
</tr>
</table>

<a name="download-bluefold-024"></a>

## Download the desktop app

**pomi was previously called Bluefold.** The current installers and the 0.2.4 update still carry the Bluefold name. Install Bluefold 0.2.3 below, then open **Settings → Updates** to get 0.2.4. For the pomi development build, [run from source](#command-line).

| Platform | Installer |
| --- | --- |
| macOS | [Apple silicon](https://github.com/bluefold-ai/bluefold/releases/download/v0.2.3/Bluefold-0.2.3-mac-arm64.dmg) · [Intel](https://github.com/bluefold-ai/bluefold/releases/download/v0.2.3/Bluefold-0.2.3-mac-x64.dmg) |
| Windows x64 | [Installer](https://github.com/bluefold-ai/bluefold/releases/download/v0.2.3/Bluefold-0.2.3-win-x64.exe) |
| Linux x64 | [AppImage](https://github.com/bluefold-ai/bluefold/releases/download/v0.2.3/Bluefold-0.2.3-linux-x64.AppImage) · [Debian / Ubuntu](https://github.com/bluefold-ai/bluefold/releases/download/v0.2.3/Bluefold-0.2.3-linux-x64.deb) |

[Desktop setup](docs/desktop.md) · [In-app updates](docs/desktop.md#updating-pomi) · [Python wheel](https://github.com/bluefold-ai/bluefold/releases/download/v0.2.4/bluefold-0.2.4-py3-none-any.whl) · [Installer checksums](https://github.com/bluefold-ai/bluefold/releases/download/v0.2.3/SHA256SUMS) · [Release notes](https://github.com/bluefold-ai/bluefold/releases/tag/v0.2.4)

The macOS app has an ad hoc signature and lacks notarization. The Windows installer is unsigned. See [installation and update instructions](docs/desktop.md#updating-pomi) or use the [CLI](#command-line).

<details>
<summary>Training, updates, and older installations</summary>

Local training on macOS requires Apple silicon. On Windows, use [WSL 2](docs/desktop.md#train-with-wsl-2) for training and agent calls.

Open **Settings → Updates** and choose **Download**. Finish training and save your work before restarting. Legacy builds from the previous 0.2.0–0.6.0 series need [one manual install](docs/desktop.md#updating-pomi).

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

To run pomi from this checkout, install [uv](https://docs.astral.sh/uv/getting-started/installation/) and run this command in the repository root.

```sh
uv run pomi
```

For the published Bluefold 0.2.4 release, use the original command name.

```sh
uv tool install https://github.com/bluefold-ai/bluefold/releases/download/v0.2.4/bluefold-0.2.4-py3-none-any.whl
bluefold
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

[Contribute](CONTRIBUTING.md) · [Open experiments](docs/workflows.md#community) · [Roadmap](ROADMAP.md) · [Report a bug](https://github.com/bluefold-ai/bluefold/issues/new?template=bug.yml) · [Security](SECURITY.md)

[Apache 2.0](LICENSE) · [Third-party notices](THIRD_PARTY_NOTICES.md)
