# Yoomi on GitHub

Use **Your own AI research team.** on the banner, homepage and share images. Introduce Yoomi first. Codex and Claude Code are tools people can use inside Yoomi.

> Yoomi is an open-source desktop app for testing AI agents and models on your own workload.
> Ask Codex or Claude Code for a fix. Compare both versions on the same cases. See what got faster and which answers broke.

**GitHub repository About**

> Test changes to AI agents and models on your own workload. Compare answers, latency and cost before you ship. Open-source desktop app for macOS, Windows and Linux.

**Organization bio · Yoomi Labs**

> We build Yoomi, an open-source desktop app for testing AI agents and models on your own workload.

Lead with the [T4 investigation](https://yoomi-labs.github.io/yoomi/#cuda-profile). Use the cached baseline throughout. Separate the operator evidence Yoomi surfaces from the experimental change tested in Python. [Replay both recordings](../../examples/inference/kv-profile/) before changing a number. The retest samples tokens 2, 12 and 24. Neither experiment measures disaggregated serving.

The [browser replay](https://yoomi-labs.github.io/yoomi/#batch-check) rescores an offline vLLM run with user-selected targets. Show the original decision separately. The [team workflow](../connect.md#run-a-team-in-yoomi) describes product behavior. Avoid attributing the recorded benchmark to automated manager orchestration.

Show what carries over when a user changes coding agents. [Experiment memory](../experiment-memory.md) uses saved results from the project to guide the next trial. Keep claims about learning tied to those records. Avoid implying that Yoomi continually retrains its own model.

The overnight example describes [auto training](../post-training.md#auto-training) on a prepared job with a reviewed budget. An improvement is never guaranteed. For inference, distinguish an approved benchmark from a separate verification run. Present the two M4 Pro recordings separately from the overnight example. Name the model and hardware alongside any speed claim. Show regressions even when the score improves. Label simulations wherever they appear.

The [Banking77 trial](../../examples/post-training/banking77/) and [CLI assistant benchmark](../../examples/inference/docs-assistant/) supply the homepage examples. The site serves a copy of each recording in `site/assets/runs/` so readers can download exactly what the charts use. After replacing a recording, update its summary and run `pytest tests/test_site.py` to check the numbers and file copies.

The [CLI assistant study](../cli-assistant-study.md) follows the timing experiment through search changes and a fresh evaluation. Always show the 96 known questions separately from the 48 held back. Treat the automated search as an experiment. Never imply that the release shipped that search or that fewer model calls guarantee lower latency. The [interactive comparison](../../site/cli-assistant/) and the [offline check](../../examples/inference/docs-assistant/recheck.py) use the same [144 answers](../../site/assets/cli-study.json).

## Product screenshots

Use the source build of Yoomi with an isolated project. Keep account names and local paths out of frame. Capture the actual screen or panel at high resolution and export WebP. Keep the originals in English for the homepage and README.

| View | What the screen shows |
| --- | --- |
| Agent review | **Runs → Validate → Investigate with agent → Review with agent**. English translation of a recorded exchange about a 4-step SmolLM2 run. Codex proposed 6 steps. Claude Code reviewed the 9/40 baseline and proposed 8. Keep the cited measurements, settings and thresholds unchanged. |
| Trial results | **Compare runs → Practice results**. The 8-step trial fixed 10 questions and lost all 9 previously correct answers. Keep this 40-question example separate from Banking77. |
| Token flow and CUDA kernels | **Inference flow → GPU trace / CUDA kernels**. The [bundled Modal T4 recordings](../remote-gpu.md#inspect-one-token-on-a-t4) use a synthetic prompt and real GPU timing measurements. Component paths are schematic. |
| GPU architecture | **Live monitor → Explore GPU architectures**. The H100 SXM diagram shows the catalog entry with 132 SMs selected. |
| Agent trace | **Monitor → RF-018 → Try a fix**. The [refund simulation](../../examples/agent-eval/) compares two fallback rules over three rounds. Retry passes 22/24 checks. Returning unknown passes 24/24. The separate version comparison uses one run per version. |
| Banking77 | **Investigate with agent → Compare runs → Regressed**. The [recorded Codex proposal](../../examples/post-training/banking77/proposal.json) uses the 12-step baseline. The ticket comes from [PolyAI Banking77](https://huggingface.co/datasets/PolyAI/banking77), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). |
| CLI assistant | **Regression → Compare answers → Diagnose**. We imported the 12 generated replies per mode. Only MLX measured first-token latency. The final screenshot shows a proposed change awaiting review. |

Run `node checks/site_layout.mjs` with the UI checks’ Playwright installation to verify the galleries, experiment results and cache calculator offline. Add `--webkit` to check WebKit when installed.

| Surface | Source |
| --- | --- |
| Organization avatar | [avatar.png](avatar.png) |
| Organization profile | [organization.md](organization.md) goes in `profile/README.md` in the public `yoomi-labs/.github` repository. The image points to the main branch of this project. |
| Repository social preview | [github.png](github.png) |
| Repository README | [readme.png](readme.png) |
| Website link preview | [yoomi.png](../../site/assets/yoomi.png) |

The [app mark](../../site/icon.svg) stays simple at small sizes. The [line drawing](../../site/assets/loop.svg) is for large surfaces. With Playwright and Chromium installed as for the UI checks, run `node ui/scripts/brand-assets.mjs` from the repository root to regenerate the four PNGs.
