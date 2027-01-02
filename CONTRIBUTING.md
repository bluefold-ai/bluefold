# Working on Yoomi

Help us catch a change that looks good on average but fails on a real request. You can start in a browser, replay a recorded experiment on a CPU or test with your own hardware.

- **Browser** · [Switch the voting order](https://yoomi-labs.github.io/yoomi/community/) and [suggest a rule for ties](https://github.com/yoomi-labs/yoomi/issues/7). Include an input where it fails.
- **CPU** · [Replay a vLLM benchmark](examples/inference/vllm-batching/). [Suggest a test](https://github.com/yoomi-labs/yoomi/issues/12) for a score that rises because a hard input disappeared.
- **GPU** · [Check a vLLM deployment](https://github.com/yoomi-labs/yoomi/issues/16) or [test recovery over SSH](https://github.com/yoomi-labs/yoomi/issues/19). Share the versions, settings and first unexpected result.

[Choose an open question](ROADMAP.md#now) · [Browse open tasks](https://github.com/yoomi-labs/yoomi/issues?q=is%3Aissue%20is%3Aopen%20label%3A%22help%20wanted%22) · [Set up locally](#set-up) · [Offer a review](MAINTAINERS.md#offer-a-review)

## Pick a first contribution

- **Post-training** · [Inspect the synthetic support messages](https://yoomi-labs.github.io/yoomi/labs/template-overlap/). Run `python3 examples/template-overlap/audit.py` with Python 3.11+ and propose a case that a duplicate check misses.
- **Inference** · [Check the eight simulated requests](https://yoomi-labs.github.io/yoomi/llm-inference-benchmark/). Add a [test](tests/test_benchmark_goodput.py) for a reply exactly at a latency limit. Which replies should count toward goodput?
- **GPU profiling** · [Open the kernel example](docs/kernel-profiling.md) or [inspect a vLLM report](docs/remote-gpu.md#analyze-a-vllm-report). [Share a synthetic case](https://github.com/yoomi-labs/yoomi/issues/new?template=case.yml) where one missing measurement changes the diagnosis.
- **Experiments** · [Replay Q08](https://yoomi-labs.github.io/yoomi/paper/?k=3&q=Q08#order) with the same three answers in both orders. [Review the tie cases](https://github.com/yoomi-labs/yoomi/issues/7) or [propose an experiment](https://github.com/yoomi-labs/yoomi/issues/new?template=experiment.yml) with one change and a measurable result.
- **Hardware support** · Pick a gap in [tested configurations](docs/reference.md#tested-and-not-tested) and [report the result](https://github.com/yoomi-labs/yoomi/issues/new?template=compatibility.yml). Include versions, settings and the first step that failed, if any.

Keep raw logs, credentials, private prompts, local paths and customer data out of public reports. Use [private vulnerability reporting](#security-problems) for security issues.

## From a first pull request to reviewing changes

1. **Check the latest comments.** If someone is working on a task, offer to verify it independently. Otherwise, leave a note with the case you plan to cover. For a new integration or scoring change, agree on a small example and the expected behavior in an [issue](https://github.com/yoomi-labs/yoomi/issues/new/choose) first.
2. **Open a draft pull request.** Fork the repository and work on a branch. Link the issue, show what happens before and after, and list the checks you ran. If you get stuck, share the smallest example and the question blocking you.
3. **Review a related change.** Reproduce it independently. Report the environment, what you observed and anything you couldn’t verify. To keep helping, [choose an area and offer a review](MAINTAINERS.md#areas).

See the [code of conduct](CODE_OF_CONDUCT.md) and [how decisions and credit work](MAINTAINERS.md#who-decides).

## Set up

From the root of your fork, use [uv](https://docs.astral.sh/uv/) with Python 3.11 or newer. Use Node 22.12 or newer to build the window. The website demo test needs Node 22 or newer. These checks run without a GPU or an agent account.

```sh
uv venv
uv pip install -e ".[dev]"
.venv/bin/pytest -q tests/test_training_comparison.py tests/test_benchmark_goodput.py tests/test_gpu_diagnosis.py
.venv/bin/pytest -q tests/test_trace_readers.py
.venv/bin/pytest -q tests/test_remote_recording.py
.venv/bin/pytest -q -rs tests/test_paper_replay.py tests/test_site.py  # browser comparisons need Node
```

On Windows, use `.venv\Scripts\pytest.exe` and `.venv\Scripts\ruff.exe` for pytest and Ruff. For the full Python suite and style checks, run the following from the repository root.

```sh
.venv/bin/pytest -n 4          # about two minutes. No model, no network and no account is used
.venv/bin/ruff check .
```

The tests above use stand-ins for training tools and agents. The following checks use the real tools and take longer.

```sh
.venv/bin/python checks/real.py --model-dir FOLDER --tool trl    # trains the sample: trl, llamafactory, ms-swift or mlx-lm
.venv/bin/python checks/offline.py KIT       # the whole way without network, on a Mac. The file says how to make the kit
.venv/bin/python checks/ssh.py               # a run over a real SSH connection, from this computer to itself
.venv/bin/python checks/serving.py PROJECT RUN    # one whole model in Ollama, llama.cpp and MLX-LM, with the printed commands
```

`checks/tools_and_models.py`, `changes_later.py`, `chip_and_thinking.py`, `passes.py`, `at_once.py` and `groups.py` try single parts of the engine with real models, such as limits, lost programs, several seeds and answers in groups. Each file says at the top what it needs.

## The window

Work in `ui/`. You can leave generated files out of a feature branch when a maintainer uses the [merge helper](#merging-into-main). Main and release wheels still include `bluefold/web/`, so installing Yoomi needs no Node. Include updated notices with dependency changes.

On macOS or Linux, after [setup](#set-up), run `.venv/bin/python checks/preview.py` from the repository root. It serves a build from `dist/merge-cache/window`, using `dist/preview-home` unless you set `BLUEFOLD_HOME`. For live edits, run `npm run watch -- --outDir ../dist/merge-cache/window --emptyOutDir` in `ui/` in a second terminal and reload the page.

For a self-contained checkout, including standalone browser tests or a PR to be merged with the GitHub button, build and include the generated files.

```sh
cd ui && npm ci
npm run build                  # writes ../bluefold/web
npm run notices                # after a change of packages: writes ../THIRD_PARTY_NOTICES.md
```

`yoomi open --no-browser` prints the address. The page is read from disk each time, so a build and a reload are enough. If you also use the published app, start it with `BLUEFOLD_HOME=~/.bluefold-dev yoomi open`. Otherwise a window that is already open with the same version is used again.

`ui/clicks.mjs` uses the built window with clicks only and the real tools, from a new project to one whole model. It takes a few minutes and finds what the tests cannot see. It says at the top what it needs.

Run these checks in `ui/` with the same Playwright setup. They use isolated projects and simulated providers.

| Command | Coverage |
| --- | --- |
| `node agent-investigation.mjs` | Benchmark investigation approval, evidence, reopening, cancellation and local deletion with a test provider |
| `node home.mjs` | Sample project, Quick open, back and forward navigation, saved plan, paired verification and narrow Home layout |
| `node automatic-diagnosis.mjs` | Local diagnosis, counterexamples, linked steps, proposal review and updated retest evidence |
| `node reproduction.mjs` | Paired step playback, workflow approval, a real SQLite read-back, history and deletion |
| `node verification.mjs` | External check identity, live and replayed state, evidence gaps and rechecking a fix |
| `node cycle.mjs` | Suite goals, scoring limits, saved decisions and follow-up diagnosis |
| `node assistant.mjs` | Agent consent, editable proposals, prompt trials and research handoff |
| `node connect.mjs` | Session discovery, private preview, import and comparison |
| `node project-overview.mjs` | Import a local project, browse its architecture, approve one loopback service sample and verify workspace handoffs without external requests. |
| `node connect-app.mjs` | Local capture, live steps, saved run, responsive layout and OTLP. For the [LangGraph example](docs/connect.md), set `BLUEFOLD_TEST_ENV` to a test virtual environment with LangGraph, langchain-core, openinference-instrumentation-langchain and opentelemetry-sdk installed. |
| `node workspaces.mjs` | Switch workspaces, inspect experiments, filter JSONL previews, import complete versions and save a comparison |
| `node inference-benchmark.mjs` | SSH preview, approved streaming and non-streaming benchmarks, server timings, GPU sampling, goodput and local re-ranking |
| `node inference-live.mjs` | Local vLLM and DCGM fixtures, GPU catalog, single-device diagnosis, device switching, recovery, Nsight and two approved sweeps with verification |
| `node kernel-profile.mjs` | Kernel counters, roofline, missing data and memory hierarchy |
| `node gpu-topology.mjs` | Interconnect matrix, DCGM rates and tensor parallel comparison |
| `node training-hardware.mjs` | Training hardware, phase timers and a batch-size trial |
| `node --experimental-strip-types --test nsight.test.mjs` | Offline Nsight Compute and Systems CSV parsing |
| `node inference-local.mjs` | Offline inference sweep, simulated regression and vLLM timing analysis without a project or provider |
| `node inference-agent.mjs` | Local evidence preview, simulated Codex and Claude Code review, cited launch navigation and an editable change draft |
| `node --experimental-strip-types --test vllm.test.mjs` | vLLM result validation, missing server timings and sensitive text removal |
| `node training-start.mjs` | First run, dataset import, reviewed cases and local sample setup with simulated training |
| `node training-workspace.mjs` | SFT and DPO checks, run comparisons, practice reviews and manual trials |
| `node post-training.mjs` | SFT replay, live DPO metrics, paired readings, manual and watched agent reviews, trial drafts and planner selection |
| `node training-agent.mjs` | Inspect post-training signals, review a local check with a second agent and create a single-setting draft without training |
| `node eval.mjs` | Trace previews and redaction, paired answers, regression scoring, DPO handoff and responsive layouts |
| `node switch-agent.mjs` | Agent, model and effort selection across Eval, Train, and Research, browser sign-in recovery, plan usage, saved preferences, and consent |
| `node agent-accounts.mjs` | Sign in with a disposable CLI, cancel authorization and check that switching accounts never repeats a request |
| `node research.mjs` | Research search, review, and reading workflows |
| `node research-search.mjs` | Local search, saved evidence, comparison consent, citations and answer history |
| `node team.mjs` | Parallel agents, Git worktrees, local checks, review and undo with offline provider fixtures |
| `node reading-project.mjs` | From a passage to a retry plan, loopback concurrency test and unstarted training draft |
| `node research-workflow.mjs` | Research handoff to a code change, a bounded prompt experiment and regression checks |
| `node resources.mjs` | Search a simulated inventory of tools, agents, computers and models, and check removal confirmation |
| `node remote-gpu.mjs` | Add, test and remove a model server using a local stand-in |
| `node settings.mjs` | Keyboard access, appearance, privacy and saved settings |
| `node usage.mjs` | Usage popover, account selection, keyboard focus, partial costs and request history |
| `node windows.mjs` | Windows navigation with a simulated platform response |

### Parallel UI checks

The [Checks workflow](.github/workflows/checks.yml) runs three groups in parallel. Each group logs the duration of every suite and continues after a failure. All three must pass. To include a new offline UI suite in CI, add its filename without `.mjs` to one group in the `ui-smoke` matrix. Use recent run times to keep the groups balanced.

## Regression checks

Run `python -m pytest -q tests/test_regression*.py` and the [two CLI examples](examples/regression-ci/README.md). The package job runs the fixed router through the installed wheel and publishes aggregate reports. The intentionally regressed version must exit 1. The desktop integration in `ui/verification.mjs` checks the generated local command against the same project.

## Desktop builds

The [desktop workflow](.github/workflows/desktop.yml) builds each package on its target operating system. Use Python 3.12, uv, Node 24 and an empty `desktop/runtime` directory. On Windows, first copy the Linux archive described below into `desktop/`. Intel Mac builds also need Xcode command line tools, Rust and Homebrew `openssl@3`. The build verifies the pinned cryptography source, builds a wheel with static OpenSSL and checks the relocated runtime.

```sh
python desktop/runtime.py desktop/runtime
cd desktop
npm ci
npm test
npm run build
python smoke.py
```

This builds **Yoomi Dev**, a separate app that can be installed and open next to the published one.

| | Yoomi | Yoomi Dev |
| --- | --- | --- |
| Command | `npm run build:release` | `npm run build`, or `npx electron .` from the source |
| Application ID | `org.bluefold.desktop` | `org.bluefold.desktop.dev` |
| Window profile and lock | `bluefold-desktop` | `bluefold-desktop-dev` |
| Data folder | `~/.bluefold` | `~/.bluefold-dev` |
| Updates | From the published releases | None. Build it again |

Both use `~/Yoomi` for new projects. Each app queues only its own training, so avoid training in both at once. `BLUEFOLD_HOME` still chooses another data folder for either app.

Only the release workflow needs `build:release`. To test that package here, run `python smoke.py --release`, then delete `desktop/out`. A copy left there has the published app's ID, and the system may open it instead of the installed app.

`smoke.py` opens a hidden window with an isolated profile. It checks the renderer, the local API and shutdown. Run it under `xvfb-run -a` on a headless Linux builder. On Windows it tests the unpacked app locally. The disposable GitHub runner installs the EXE first.

To prepare the WSL component, run the following commands from the repository root on Linux x86-64, after building the runtime from the same revision.

```sh
tar -czf desktop/linux-runtime.tar.gz -C desktop/runtime .
python desktop/test_wsl.py desktop/linux-runtime.tar.gz
```

This exercises extraction and startup using simulated WSL kernel and path information. A Windows host with a working WSL 2 distribution is needed to verify actual forwarding and training.

## Where things are

| | |
| --- | --- |
| `bluefold/core/agent/` | Shared turn limits, cancellation checks, read tools, model context and events. Each caller validates its tools, evidence and result |
| `bluefold/engine/` | Runs, records, answers and comparisons. It knows nothing of agents or other computers |
| `bluefold/trainers.py`, `templates/`, `locks/` | The training tools next to those of the engine: their settings, their steps and their packages. Start here to add one |
| `bluefold/api.py` | Every call. The window and the command line use nothing else |
| `bluefold/agents.py`, `plan.py`, `improve.py`, `verdict.py` | Who plans, how, and the last check |
| `bluefold/choices.py`, `spent.py` | The models and plan limits an agent reports, and the count of our own requests |
| `bluefold/computers.py`, `there.py` | Training on another computer. `there.py` runs on that one, with nothing but Python |
| `bluefold/training_comparison.py`, `training_loop.py` | Practice comparisons and controlled post-training trials |
| `bluefold/benchmarks.py`, `benchmark_optimization.py` | Inference measurements, constraints and recommendations |
| `bluefold/traces.py`, `trace_readers.py`, `trace_review.py`, `trace_watch.py` | Agent Eval, local collection, labels, regression suites and the handoff to Train |
| `bluefold/logs.py`, `evals.py`, `convert.py` | Reading what other tools write: logs, results, examples |
| `bluefold/merge.py`, `endpoint.py` | Handing a finished run to other tools |
| `bluefold/kit.py` | The folder for a computer without internet |
| `bluefold/catalog.py` | What Yoomi does with each tool, and what was tried |

### Adding an agent workflow

Start with the [agent architecture and recovery contract](docs/agent-architecture.md). Register read-only skills in [the manager](bluefold/agent_manager.py) with an explicit tool allowlist. Use [the shared loop](bluefold/core/agent/loop.py) for a bounded sequence of model decisions. Keep the implementation in `bluefold/core/agent` independent of providers, storage and domain rules.

* The host builds the model-visible request from approved data, checks the recipient and reserves billable work at dispatch. Only a new session starts with a fresh budget. Resume restores the previous request offset, correction, used handles and deadline. Opening a saved result must never start a loop.
* `choose(turn)` validates the reply and returns a `Call`, `Revise` or `Finish`. A correction consumes another request. Keep the final request for a decision. A host may offer fewer tools than the remaining allowance.
* `execute(call)` checks authority and source freshness before acting, records the outcome locally and selects the fields for the next request. `check()` can interrupt the loop at turn boundaries. Long-running operations also need to call it while waiting.

For read-only investigations, build a fresh `Registry` of `Tool` definitions for each run. Use opaque handles for approved inputs. Each tool and handle pair can run once. Put only the approved fields in `Context`. Its 128 KiB message limit preserves complete quotes by stopping before dispatch if the evidence no longer fits. The shared [investigation host](bluefold/agent_loop.py) records turn, correction and tool events alongside checkpoints. The worker commits terminal events after the last authorization check or when stopped. Keep prompts, arguments, provider errors and results out of event metadata.

Benchmark investigations check each metric group once and verify the decision locally. [Research investigations](bluefold/research_investigation.py) offer one read per approved passage and check citations against opened evidence. [Team members](bluefold/team_worker.py) can read multiple selected files with the same tool. The team still owns command approval, file access and the manager's overall request limit. Keep single-request approvals separate.

## Security problems

Use [private vulnerability reporting](SECURITY.md) for security problems. Leave sensitive details out of public issues and pull requests.

## Rules

- **Say what was tried.** `tested` in `catalog.py` and `agents.py` names a version, and only when the real program was on the other side. Everything else is called "not tested".
- **Keep network access explicit.** Users initiate new connections or transfers. Document new destinations and the data sent in the [network access table](docs/reference.md#without-internet).
- **Test questions stay back.** Nothing may read, show or send them before they are used.
- **A reader brings a real file.** Put a small file that the tool itself wrote into `tests/files`, without names, addresses and paths of a person.
- **Plain words.** Errors and texts say what happened and what to do next, in one or two short sentences.

By sending a change you agree that it is published under the Apache License 2.0.

## Merging into main

Run the helper on macOS or Linux with Git, Python 3.11+, uv and Node 22.12+. Use it for reviewed, trusted code. It runs the branch’s build scripts and tests on your machine. Keep the main checkout between merges to reuse dependencies and verified builds.

On a feature branch, inspect the checks or bring in main without rebuilding the window.

```sh
python3 checks/integrate.py plan HEAD
python3 checks/integrate.py sync
python3 checks/integrate.py sync --watch 30  # optional, in the foreground until Ctrl+C
```

The plan compares against local main. Sync fetches origin/main and keeps its generated files. Watch skips a dirty checkout and stops on a branch change or source conflict.

From a clean main checkout, give the helper a local branch name or a fetched commit.

```sh
python3 checks/integrate.py merge my-feature
```

This fetches origin/main and fast-forwards a behind main. It resolves conflicts only under `bluefold/web/`, rebuilds from the merged UI sources when needed and runs affected checks before committing. Unmapped Python changes fall back to the full Python suite. Use `--local` for offline integration against local main. Add `--push` to the original merge command to also push the verified commit to origin/main. These options are mutually exclusive. The helper never pushes tags or force-pushes.

For a conflict, resolve and stage the listed sources. For a failed check, fix the cause and stage any changes. Run `python3 checks/integrate.py continue` (add `--push` to request a push again) or cancel with `git merge --abort`. If a push is rejected, the local merge commit is preserved.

PR checks build the UI once for the Python, wheel and browser jobs. **Use the helper for source-only UI branches.** The GitHub merge button cannot add the rebuilt files. Main and release checks verify the committed build and run the full test matrix.
