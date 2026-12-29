# pomi desktop

[pomi](https://bluefold-ai.github.io/bluefold/) is an open-source agent for inference optimization, model improvement, and agent evaluation.

**Bluefold is now pomi.** The published installers and their app menus still say Bluefold. The homepage shows the pomi development build. This guide covers the current source tree. Some features require the [development build](#command-line).

[Download Bluefold desktop 0.2.3](https://github.com/bluefold-ai/bluefold/releases/tag/v0.2.3) for your operating system. The app includes Python, uv, and the interface. Get [Bluefold 0.2.4](https://github.com/bluefold-ai/bluefold/releases/tag/v0.2.4) through **Settings → Updates**.

[macOS](#macos) · [Windows](#windows) · [Linux](#linux) · [Updates](#updating-pomi) · [Local files](#local-files)

## Your first investigation

Watch pomi work with simulated data before connecting any hardware or accounts.

- **Inference** — [Trace two late requests and test a new load](https://bluefold-ai.github.io/bluefold/#inference), then [benchmark your server](remote-gpu.md#run-an-inference-benchmark).
- **Models** — [Compare two checkpoints](https://bluefold-ai.github.io/bluefold/#models), then [fine-tune a classifier](workflows.md#try-fine-tuning).
- **Agents** — [Replay two failed lookups and test a fix](https://bluefold-ai.github.io/bluefold/#example), then [connect your agent](connect.md).

[pomi Labs](https://bluefold-ai.github.io/bluefold/#labs) also lets you [compare sampling budgets](https://bluefold-ai.github.io/bluefold/#sampling), [check for reused templates](https://bluefold-ai.github.io/bluefold/#overlap) and [inspect paired answers](https://bluefold-ai.github.io/bluefold/#refund-comparison) in the browser.

### Try the sample agent

On **Home**, select **Manual**, then **Open sample project**. pomi creates a separate local project with two versions of a simulated refund agent. The sample works offline without a model download, GPU, or agent account.

1. pomi opens **RF-018** in version **1.7**. The lookup and retry both failed, but the agent reported a settled payment.
2. Select **Plan a change**, choose **Prompt**, and enter “Report unknown when neither lookup returns a receipt.” Choose **Save change**, then **Verify change** to compare **1.7** with the recorded **1.8** results. Two cases improved and one got worse. Open **RF-012** to inspect the new failure.
3. Expand **Scoring rules**, enter **2** in **Deadline (s)** and choose **Apply**. Both versions answered four of eight cases correctly within the deadline. [Try more checks](../examples/agent-eval/README.md) using cost limits and repeated runs.

### Use your own data

**Start with saved answers.** Choose **Home → Manual → Import agent results**. Open **Example JSONL and optional fields** to check the format. [Try three sample tasks](eval.md#start-with-your-own-results).

**Watch your app run.** Choose **Home → Connect an agent** to [detect a Python entry point or receive OpenTelemetry traces](connect.md). Try the simulated refund lookup without a model account.

**Start with an agent run.** [Try a simulated failure in your browser](https://bluefold-ai.github.io/bluefold/#stability) or inspect your own work in the app. For a recent session on this computer, choose **Home → Connect an agent**, select **Codex** or **Claude Code**, then choose **Find sessions**. Pick a project, preview the steps and import up to 12 sessions. [See where pomi looks and what it saves](eval.md#connect-an-agent).

Open **Monitor** and [select a finding](eval.md#understand-your-traces) to see which traces need attention. For a failed tool call, open the trace and check whether a retry succeeded. You can do this offline without asking an agent for help.

### Find a tool

Choose the workspace name at the top of the sidebar. **Agent** has the four improvement stages and **Evidence**. **Post-training** checks training data, tracks runs and compares practice answers. **Inference** runs paired benchmarks and compares recorded results. [Experiments](#experiments), **Research** and **Resources** are available across workspaces. In a source build on macOS, Linux or WSL 2, each workspace has its own [Code tasks](connect.md#code-experiments) with a shared diff and approval flow.

**Compare trained models.** In **Post-training → Runs**, choose [**Compare runs**](post-training.md#compare-practice-answers). Inspect the changes against another run or the base model. Save the decision in **Experiments** and run any final test separately.

**Inspect a training run.** Choose **Post-training → Home → Analyze training** to [replay your metrics](post-training.md), compare training and validation loss, and design a trial with one changed setting. Choose **Explore example** to try it without a GPU.

**Start with a paper.** Open **Research** to [search for papers](research.md#find-something-worth-testing) or look one up by arXiv ID. Save a paper and write down one change you could test. You can [attach the citation](eval.md#plan-and-verify-a-change) to an evaluation plan. Use [Deep research](research.md#deep-research) to compare several sources and bring one proposed experiment into a case plan. Check the quoted passages, save your assessment and [return to the report](research.md#check-the-findings-against-your-own-agent) after verification to see decisions and regressions. Research never starts a run.

**Inspect your tools.** In a source build, open [**Resources → Tools**](tools.md). Check a local environment or saved SSH host. Drop a benchmark or profiler export on **Open report** for local analysis. Use **Watch** for growing training logs.

**Use a remote GPU.** Choose **Inference → Model servers** for HTTPS. Add an SSH computer in **Resources → Computers** and select it in [**Inference → Benchmark**](#benchmark-a-model-server) for automatic forwarding. On Windows, [switch to WSL 2](#train-with-wsl-2) first. [Set up a remote connection](remote-gpu.md).

### Test a change

Start a new project for your own data. [Choose a local session](eval.md#connect-an-agent) or [import a trace](eval.md#bring-a-real-trace), select **Label task**, and keep the case for **Regression**. Investigate the recorded steps yourself or [choose an assistant](#switch-agents) and review the summary before sending it for a second opinion.

- **To compare two prompts**, open [**Improve → Prompt experiment**](eval.md#compare-two-prompts). Write a candidate instruction or ask your agent for a draft. Review and approve two requests to test both instructions on the same inputs. pomi scores the replies locally and shows fixes and regressions.
- **To test just the proposed instruction**, save a **Prompt** plan and choose [**Verify change → Test prompt**](eval.md#test-a-prompt). This sends one request.
- **To test an agent change**, [record a plan](eval.md#plan-and-verify-a-change) and apply it in your own agent. Choose **Verify change → Score a new version**, run the cases in your test environment, and [import the answers](eval.md#keep-a-regression-suite).
- **To test a model change**, [prepare corrections from separate examples](eval.md#send-corrections-to-train) and fine-tune a model. In **Post-training → Plan runs**, use **Fixed plan** to work without an agent or **Use agent** for suggested settings. Check the model against the same regression cases, then test the full agent separately.

Once you have results for the same case, [record your decision](eval.md#record-a-decision) and open **Repeat** to plan the next change.

Training packages, model weights, and third-party agents are separate. In an empty project, open **Post-training → Runs → Sample dataset** to check local requirements. **Start training** installs the training tool and downloads a 272 MB base model if needed. The tool can take considerably more space than the model. For offline training, [prepare a kit](../README.md#without-internet) on a compatible machine.

<a name="updating-bluefold"></a>

## Updating pomi

**Already using Bluefold?** Keep your current installation. The published desktop is still Bluefold 0.2.3 with the 0.2.4 application patch. You can [try pomi from source](#command-line) today.

Bluefold’s updater looks for the original Bluefold filenames. When the first pomi desktop ships, use the full installer linked in its [release notes](https://github.com/bluefold-ai/bluefold/releases). The old updater cannot install that release. Finish local runs, quit Bluefold and back up your [local files](#local-files) before switching. Leave your existing folders in place. Use **Open a folder** if a project does not appear.

**Updating to 0.2.4?** On desktop 0.2.3, open **Settings → Updates** and choose **Download**. Save your work, finish local training and choose **Restart to update**. On 0.2.1 or 0.2.2, update to 0.2.3 first and check again after restarting. On 0.2.0, follow the installer steps. On 0.0.1–0.1.6, choose **Bluefold → Check for Updates… → Update**. Complete the installation or replace your AppImage, then reopen Bluefold.

### Moving from legacy 0.2.0–0.6.0 builds

**Install 0.2.3 manually once.** Bluefold’s version numbering has restarted. Older apps can’t offer an equal or lower version through **Check for Updates…**.

1. Save your work, stop local training and quit Bluefold. Back up your [project and data folders](#local-files) and keep them in place.
2. Replace the app using the instructions for [macOS](#macos), [Windows](#windows) or [Linux](#linux). If you installed the CLI separately, [reinstall it with uv](#command-line).
3. Launch the new copy. If needed, choose **Open a folder** to reopen your project. The new app ignores cached updates from the previous release series.

### Sidebar updates in 0.2.0 and later

The first upgrade from 0.1.6 or earlier still uses the old prompt. Install the full desktop app once to get the new controls.

1. Open **Settings → Updates** or choose **Check for Updates…** from the app menu. If you opt into automatic checks, a new version appears at the bottom of the sidebar without interrupting your work. In narrow windows, look in the top toolbar.
2. Open **Update available** to see the version, size and release notes. Choose **Download** to start. Minimize the panel to keep working, or select **Cancel** to stop the download.
3. Choose **Update ready** when you’re ready to install. **Later** keeps the download, even if you quit pomi. Save your drafts and finish local training before installing.
4. Choose **Restart to update** for an in-place update. If the full app needs replacing, choose **Open installer**, **Quit and install** on Windows or **Show AppImage** on Linux. Complete the system steps and reopen pomi.

### Updating from 0.0.1 or later

The original desktop prompt works as follows through version 0.1.6.

1. Choose **Bluefold → Check for Updates…**. Bluefold checks GitHub’s latest stable release and verifies its signed list of files.
2. Review the new version and download size. Choose **Later** to continue working, or save any drafts and click **Update**. You can choose **Bluefold → Cancel Update** during the download.
3. For a compatible update, Bluefold downloads the interface and Python service together and restarts. Reopen **Check for Updates…** to see the running version. The installed desktop shell can still show its original version in Finder or your system’s application list.

### Application patches

The updater in 0.2.0 needs one full desktop upgrade to support application-only releases. Install that upgrade when offered. After reopening Bluefold, check **Settings → Updates** again for newer patches.

A compatible patch downloads the interface and local Python service in a single package. Choose **Download** and then **Restart to update** when ready. You can skip intermediate patches. **Settings → Updates** shows the running version even when the app in Finder or your system application list shows an earlier installer version. Changes to the desktop runtime still require an installer.

### Automatic checks

For notifications, turn on **Automatically Check for Updates** in the app menu. This is off by default. When enabled, pomi checks about once a day while open, including shortly after launch if a check is due. Only checks run automatically. No background service runs when pomi is closed.

The check contacts GitHub without a login. Patch-capable desktops also check the public version index on GitHub Pages when no newer full release is available. The request includes no project content, agent credentials or device identifier. GitHub receives ordinary connection information, including your IP address. You can disable automatic checks and keep using the installed version offline.

### Recovery and native upgrades

The desktop checks the release signature with a built-in public key and verifies the download size and SHA-256. It keeps the last working version until the updated local service and interface start. If a trial fails or is interrupted, reopen pomi to use the previous version. A failed or cancelled download leaves your current version in place.

Occasionally the desktop runtime itself changes, for example when upgrading Electron or bundled dependencies. pomi will tell you before downloading the larger package. Stop local training first. pomi verifies the installer or disk image before opening it. Complete the remaining steps in your operating system. For an AppImage, it shows the verified file to move into place. The operating system can require permission to finish installation. Separate CLI and Python installations have their own update process.

For maintainers, see [Publishing a desktop update](publishing-updates.md).

### Check which copy is running on macOS

If an old window keeps returning, save your work and press **⌘Q** to quit pomi completely. Open the intended copy from Finder. pomi allows one window per application profile, so starting a second copy can bring the first one to the front. Full Mac installers from 0.0.2 onward show the running app’s location in **About pomi** (**About Bluefold** on older releases). A hot update from 0.0.1 keeps the earlier native panel and shows the active version.

## Workspace

pomi opens in **Agent** by default. Switching workspaces changes the sidebar and Home page while keeping the current project. Use the project menu in the toolbar to change folders. Opening a specific result takes you to the relevant workspace. Only an explicit workspace selection changes your Home preference.

On **Agent → Home**, choose **Manual** to work without an agent. Choose **Agent** to ask a question with **Analyze traces** or **Find research**. Review the request before sending. On Windows, [restart with WSL 2](#train-with-wsl-2) to use an agent.

The **Improvement** group follows four stages. **Evaluate** scores your agent’s tasks. **Diagnose** links failures to evidence. **Improve** lets you plan a change or compare prompts. **Verify** checks the results against the same tasks. Under **Evidence**, choose **Observe** for recorded activity and **Repeat** for decision history. **Research** stays available from any stage.

The [Research library](research.md) and [reading positions](research.md#read-a-paper) are shared across projects in the same pomi home.

### Quick open

Press `⌘K` on macOS or `Ctrl+K` on Windows and Linux. Type a page name, case ID, experiment title, run name or research question. Choose a category to browse without typing. Use ↑ and ↓ to select a result, Enter to open it and Esc to close. Searching stays on your computer. Opening a result never starts a job.

When a search field offers a suggestion, press Tab to fill it and keep editing. If there is a list, use ↑ and ↓ to choose a suggestion first. Tab moves focus as usual when there is nothing to complete. Shift+Tab always moves back.

In **Models → Download a model** and **New run → Base model**, type a family name such as `Qwen` or a few terms such as `qwen 3 0.6b`. pomi searches public safetensors models on Hugging Face as you type. Press Tab to fill a model ID or select a result to check its size and license. You can also paste an exact ID such as `Qwen/Qwen3-0.6B` and choose **Look it up**. Downloading is a separate action.

Use the toolbar arrows to go back and forward. pomi remembers the Monitor sort order and your Runs filters when you return. Switching projects clears the navigation history and those filters.

In **Monitor**, choose **Preview trace** on a row to see the task, expected answer and recorded output. In **Regression**, choose **Compare answers** to view both versions together. Use ← and → to step through the filtered cases.

### Experiments

Open **Experiments** to see the active work in this project. Existing projects populate the list from their saved records. **New experiment** offers a change plan, a results import, a training run, an inference benchmark or a recorded comparison. Native Windows offers training data preparation until you switch to WSL 2.

![A pinned change plan, an inference regression, a training run and a recorded decision in the same project](pictures/experiments.png)

- Choose a workspace filter, search for a case or version, or select a status. **Ready for review** means results are available. Check regressions and evidence before accepting a change.
- Select a row to see its details beside the list or below the row in a narrow window. Use the arrows in the details panel to move through the results. Choose **Pinned** to see only pinned experiments.
- Follow a link in the details to open the original case, comparison, retest, decision or run. A workflow with multiple attempts gets one entry. Opening a saved retest plays back the original evidence without starting another test.
- **Pin** moves a row to the top. **Archive** clears the pin and hides the row from **Active**. Choose **Archived → Restore** to bring it back. These actions leave the evidence intact and any running jobs continue.
- A saved decision closes its plan. Editing a plan keeps its pin. Clearing it and starting another plan creates a new entry. **Out of date** flags results whose source records changed or disappeared.
- Saved training reviews show the decision at the time of review. Open one to recheck the practice evidence. Training status uses the latest local information, including previously synchronized remote jobs. The list opens without connecting to a training computer.

The [project API](api.md#project-experiments) exposes the same list and organization controls.

### Benchmark a model server

1. Choose **Inference → New benchmark**. Pick two saved model servers or [connect to a model on a GPU host over SSH](remote-gpu.md#run-an-inference-benchmark). To compare settings on one model, select the same endpoint twice. Start with one change.
2. Select the eight synthetic refund cases or a recorded regression suite. Set the number of repeats, concurrent requests, warmups and timeout. Add **Serving details** or **Token pricing** if available.
3. Choose **Preview requests** and inspect the prompts, request limits and destinations. Approval sends the prompts to both endpoints. A warmup can cost money. pomi saves measured replies locally. You can leave the page and return through **Experiments → Inference**.
4. Check how many attempts were paired. Expand a regression and compare individual replies before considering latency, throughput or cost per correct answer. Network time is included. This checks single responses with exact references. Use **Agent** for tool calls and multi-turn workflows.
5. **Run again** copies settings into a new draft for review. **Delete benchmark** removes that run and its replies. **Archive** simply hides it from the active list.

### Find a serving configuration

Choose **Inference → Optimize inference**. Compare two deployed model variants under several loads. Set a quality floor, choose a cost, throughput or latency goal and select the concurrency levels. Enable streaming to measure time to first token. GPU sampling is optional and requires a loopback endpoint or SSH access.

pomi rejects settings that lose any pass from the baseline at the lowest concurrency. Open a point on the curve to inspect individual replies. Choose **Adjust limits** to rank the saved results locally under different thresholds. [Read the pricing, hardware and measurement details](remote-gpu.md#optimize-inference).

### Compare inference results

1. Choose **Inference → Import results**. Use [one JSONL file per version](eval.md#start-with-your-own-results) with matching case IDs, inputs and expected answers. Include `durationMs` for the entire request, `generationMs` for model time alone, `inputTokens`, `outputTokens` and `costUsd` where available. Review coverage, enter a unique version name and choose **Import version**. Repeat for the second version. You can also select versions already in the project.
2. Select **Baseline** and **Candidate**. Check regressions and exclusions first. Open a case to investigate it in **Diagnose**. pomi reads recorded results locally. This comparison makes no inference requests.
3. Read pass-rate changes in percentage points and resource changes relative to the baseline. P95 duration covers the whole request. Tokens and cost per pass include resources spent on failed attempts. Missing measurements stay unavailable. For repeated workflows, check whether the table includes all attempts.
4. Choose **Save comparison**. pomi keeps version names and aggregate results in the project. Find the snapshot under **Experiments → Inference**. After source edits, the old figures remain visible with an **Out of date** status and links to changed cases disappear.

Samples stay separate from real runs. Prompt simulations belong in **Agent**. The table hides changes for samples and comparisons with incomplete evidence. A lower cost per pass can still hide a regression.

### Run a regression check from the terminal

Choose **Agent → Evidence → Regression**. Select the baseline and candidate, apply any scoring rules and open **Review report → CLI & CI**. Copy the JSONL command for your pipeline, or choose **Show local command** and run it from the project folder with the [CLI](regression.md). The local command checks the selected versions, plan if present, scoring rules and evidence stamp. Reopen the comparison after an edit to get a new command.

### Switch agents

1. On Windows, [restart with WSL 2](#train-with-wsl-2) first. For Claude Code, choose **Agents → Claude Code → Sign in** and approve access in your browser. pomi verifies the sign-in automatically. For other agents, sign in through the agent’s own program.
2. In **Settings → Agents**, choose a default program or model server, model and reasoning effort. A program can also accept a typed model ID. Choose **No agent** to clear the saved choice.
3. Open a task such as **Agent review**. Select the assistant beside **Send for review**. You can change the model and reasoning effort here without changing the default for other tasks.
4. Use **Set as default** to save the current choice for new tasks. Running jobs keep their original settings. Review the message and the recipient before sending.

If an agent is missing, choose **Manage agents** to check setup. If Claude Code signs out while selected, open the task’s agent menu and choose **Sign in to Claude Code**. Your draft stays in place. You can also [add a backup account](reference.md#switch-accounts) and enable automatic switching for new requests.

For example, ask Codex to review a trace, then switch to Claude Code to study a paper. **Post-training → Plan runs** starts with **Fixed plan**. Choose **Use agent** if you want the selected agent to propose settings. See [agent setup](../README.md#your-agent-your-own-sign-in).

### Usage

Click the **Usage** icon beside **Settings** at the bottom of the sidebar. The popover shows saved plan limits and reset times, including activity outside pomi. Switching accounts here leaves your task and default agent unchanged.

If the list is empty, choose **Find agents**. Refresh the selected account for a new reading. See [what each agent reports](../README.md#choose-a-model-and-check-your-usage).

Open either view in the popover without leaving your work.

- **Project usage** shows tokens and costs for saved traces and inference requests separately. Trace totals exclude examples and prompt trials. Benchmarks include measured sample workloads, use saved rates and exclude warmups. Partial totals show how many records contributed. Missing amounts appear as **Not reported**.
- **Request history** counts assistant calls across projects on this computer over 7, 30 or 90 days. It shows reported tokens without estimating subscription charges.

### Settings

Choose **Settings** at the bottom of the sidebar or press **⌘,** on macOS and **Ctrl+,** on Windows or Linux. Settings opens over the current page. Changes save automatically. Press **Esc** to return to your work.

| Section | What you can change |
| --- | --- |
| Appearance | Choose a color theme and a light or dark mode. Preview the interface font, text size and code font. Reduce motion across the app. A missing font uses a local fallback. |
| General | Choose **Experiments** or another launch page. Set the Home workspace, default Agent Home mode and first Research tab. Collapse the docked sidebar or open the pages for tools, models and computers. Direct links still open the requested page. |
| Agents | [Select an agent](#switch-agents), its model and its reasoning effort when available. Refresh the list or open **Manage agents** for setup. A task can override this default. |
| Workflows | Set refresh intervals for Live trace and Watch. Set the number of attempts for new workflow verifications. Existing plans keep their approval requirements. |
| Privacy | Hide recent activity and suggestions on Home. Stop remembering log paths to clear the Watch shortcuts from this browser or desktop session. The log files stay on disk. |
| Updates | See the running version. The new desktop installer adds manual and optional daily update checks here. Earlier installations can use the application menu after an in-app update. Development builds and browser sessions link to GitHub releases. |

Choose **Training method** for each run in **Post-training → New run** or in **Prepare data** on Windows. **Auto-detect** uses the examples to recommend SFT or DPO. [Choose a data source](post-training.md#check-data-before-training) to work with mounted folders, existing runs, public Hugging Face files or a saved SSH computer. You can choose the method yourself. Data sent from Eval starts with its selected method.

**Restore defaults** resets the current section. Agent choices and update consent are managed separately. Preferences apply to projects that share a pomi home. pomi Dev and the Windows and WSL backends use separate homes by default.

### Appearance and shortcuts

In **Settings → Appearance**, select **pomi** (the default, called **Bluefold** on earlier releases), **GitHub**, **VS Code**, or **Solarized** under **Color theme**. The previews show how each palette looks in the current mode. Choose **System** to follow your device, or select **Light** or **Dark** to keep a fixed mode.

Changing the mode keeps the selected color theme.

| Desktop action | macOS | Windows and Linux |
| --- | --- | --- |
| Quick open | `⌘K` | `Ctrl+K` |
| Fill a search suggestion | `Tab` | `Tab` |
| Open Settings | `⌘,` | `Ctrl+,` |
| Search within Settings | `⌘F` | `Ctrl+F` |
| Open the agent monitor | `⌘1` | `Ctrl+1` |
| Open training runs | `⌘2` | `Ctrl+2` |
| Open Research | `⌘3` | `Ctrl+3` |
| Open Home | `⌘4` | `Ctrl+4` |
| Toggle the sidebar | `⌘\` | `Ctrl+\` |

On macOS, use **Settings…** in the app menu or the **View** menu for navigation. The sidebar button switches between labels and icons. In a narrow window it opens a drawer. Browser sessions support the Settings shortcut when the browser allows it.

## Check your download

Download [SHA256SUMS](https://github.com/bluefold-ai/bluefold/releases/download/v0.2.3/SHA256SUMS) from the same release. Run the command for your platform in the download folder, substituting the exact filename you downloaded.

| System | Command |
| --- | --- |
| macOS | `shasum -a 256 Bluefold-0.2.3-mac-arm64.dmg` |
| Windows PowerShell | `Get-FileHash -Algorithm SHA256 .\Bluefold-0.2.3-win-x64.exe` |
| Linux | `sha256sum Bluefold-0.2.3-linux-x64.AppImage` |

Compare the full hash with the line for your filename. Letter case is immaterial. If the values differ, stop and download the file again from the release page.

The macOS app is ad hoc signed and has no Apple notarization. The Windows installer is unsigned. A checksum verifies that the file matches the release manifest. It cannot establish the publisher’s identity. If your system blocks installation, keep the security settings in place. Use the [CLI](#command-line) if your policy allows it, or ask your administrator.

## macOS

The app requires macOS 13 or newer. Choose the [Apple silicon DMG](https://github.com/bluefold-ai/bluefold/releases/download/v0.2.3/Bluefold-0.2.3-mac-arm64.dmg) for an M-series Mac or the [Intel DMG](https://github.com/bluefold-ai/bluefold/releases/download/v0.2.3/Bluefold-0.2.3-mac-x64.dmg) for an Intel Mac. Open the disk image, drag Bluefold to Applications and launch it from there.

Local training requires Apple silicon. TRL requires macOS 14 or later and MLX-LM requires macOS 15 or later. On Intel, you can compare evaluation files and monitor logs. Use the Apple silicon build on an M-series Mac so the trainers see its native architecture.

## Windows

Run the [Windows x64 installer](https://github.com/bluefold-ai/bluefold/releases/download/v0.2.3/Bluefold-0.2.3-win-x64.exe) and open Bluefold. It starts in native Windows mode. WSL is optional for working with existing data and results.

| Task | Where to start |
| --- | --- |
| Create or reopen a local project | Select **New project** or **Open a folder** from the project menu. |
| Investigate a trace | In **Monitor**, import a trace or open the sample project. Use **Regression** to compare versions and **Repeat** to review decisions. |
| Study papers | In **Research**, follow papers and blogs by topic, search arXiv and read [PDFs](research.md#read-a-paper) and [blog posts](research.md#read-a-blog-post) with your notes beside them. What you downloaded opens offline. |
| Prepare SFT or DPO data | In **Prepare data**, drop one file to split it into training, practice and test files, or check separate files. Copy the output paths from the results. |
| Compare evaluations | In **Compare**, select **Before** and **After** files for the same questions, then choose **Compare**. |
| Inspect a running job | In **Watch**, enter a log path such as `C:\Training\logs`. With a project open, choose **Keep as a run** to save its metrics under **Runs**. |
| Browse integrations | **Tools** shows the catalog. Installation, training and agent planning require a supported training backend. |

### Train with WSL 2

Training and agent calls require the Linux backend on Windows. Install and sign in to your agent inside the WSL distribution to use it there.

The desktop app can start its bundled Linux backend in your **default x86-64 WSL 2 distribution**. You need an existing distribution with localhost forwarding enabled. pomi does not install WSL or change the default distribution.

1. In PowerShell, run `wsl --list --verbose`. Check that the default distribution, marked with an asterisk, uses version 2. Run `wsl --exec uname -m` and check for `x86_64`.
2. Choose **Bluefold → Restart with WSL 2**. On first use, Bluefold copies the bundled Linux runtime into your Linux home directory. The window title shows **(WSL 2)** once connected.
3. Create a project in the Linux environment. Choose **Post-training → Runs → Sample dataset**, review the requirements and click **Start training**. GPU training requires a compatible GPU and drivers available to the distribution.
4. Choose **Bluefold → Restart in Windows** to return to native mode.

Windows and Linux use separate home directories, project lists, agent preferences and research libraries by default. Use paths that the active backend can read. For example, if Windows drive C is mounted at `/mnt/c`, the Linux path for `C:\Training\scores.csv` is `/mnt/c/Training/scores.csv`. Switching modes leaves your original project in place.

If the app cannot connect, reopen Bluefold in Windows mode. Check that your default WSL 2 distribution starts, can read the installation folder and forwards local ports to Windows. You can also install the CLI inside your distribution and use `pomi open --no-browser` (`bluefold open --no-browser` on 0.2.4) to print the local address.

## Linux

Choose one package for x86-64 Linux.

- **[AppImage](https://github.com/bluefold-ai/bluefold/releases/download/v0.2.3/Bluefold-0.2.3-linux-x64.AppImage)**. After checking the file, run `chmod +x Bluefold-0.2.3-linux-x64.AppImage`, then `./Bluefold-0.2.3-linux-x64.AppImage` from the same folder.
- **[Debian or Ubuntu package](https://github.com/bluefold-ai/bluefold/releases/download/v0.2.3/Bluefold-0.2.3-linux-x64.deb)**. Open the file in your package manager, install it and launch Bluefold from the applications menu.

If you already installed the Debian package from the previous series, the package manager treats 0.2.3 as a downgrade. From the folder containing the [verified download](#check-your-download), run the following command and review the proposed changes before confirming.

```sh
sudo apt install --allow-downgrades ./Bluefold-0.2.3-linux-x64.deb
```

The AppImage keeps a copy of its Python runtime under `$XDG_DATA_HOME/bluefold` (normally `~/.local/share/bluefold`) so training environments still work after the image unmounts.

For a machine without a graphical desktop, use the CLI or [connect to it over SSH](../README.md#a-graphics-card-of-your-own) from a training-capable pomi client.

## Command line

The desktop app works without a separate CLI. To run the local interface in your browser, choose one of the installations below. Both use [uv](https://docs.astral.sh/uv/getting-started/installation/). For training on Windows, run these commands in WSL 2.

**Try pomi from source.** Quit Bluefold first. If you started it in a terminal, press **Ctrl+C** there to stop its local service. From the root of this checkout, run `uv run python -m pomi`. This uses the project environment and leaves an existing Bluefold CLI installed.

**Install the pomi CLI.** pomi provides both `pomi` and the legacy `bluefold` command. If `uv tool list` shows Bluefold and you want to replace it, run `uv tool uninstall bluefold` first. If you used pip, use a separate virtual environment for pomi because both packages provide the same `bluefold` Python modules. You can keep your [project and data folders](#local-files).

From the checkout root, install the tool and open the interface.

```sh
uv tool install .
pomi --version
pomi
```

The [terminal walkthrough](reference.md#command-line) uses the `pomi` command.

**Bluefold 0.2.4.** This published wheel and the corresponding Git tag still use the `bluefold` command.

```sh
uv tool install https://github.com/bluefold-ai/bluefold/releases/download/v0.2.4/bluefold-0.2.4-py3-none-any.whl
bluefold --version
bluefold
```

Check that `bluefold --version` prints `0.2.4`. To reinstall from the matching source tag with Git, use `uv tool install --reinstall git+https://github.com/bluefold-ai/bluefold.git@v0.2.4`.

## Local files

- pomi creates new projects under `~/pomi`, or `%USERPROFILE%\pomi` in native Windows mode. Existing projects stay in place. Use **Open a folder** to reopen a project from `~/Bluefold` or another location.
- The project’s `eval/traces.sqlite3` contains saved traces, labels, plans and prompt experiments. Treat instructions and answers as private.
- The local backend keeps the agent preference, research library, tool environments and downloaded models under `~/.bluefold` by default. Set `POMI_HOME` to choose another directory. Existing installations keep their data directory. The app checks `BLUEFOLD_HOME` first, then `POMI_HOME`, then the earlier preview variable `LOOPOMI_HOME`.
- The local preference in `agent-preference.json` contains only agent IDs, model names and effort levels. `agent-choices.json` holds what each agent last reported about its models and your plan, and `agent-questions.jsonl` counts pomi’s own requests and tokens. Neither contains a sign-in, an email address or the text of a request. The shared reading library in `research.sqlite3` holds private notes, `papers/` holds the PDFs and `posts/` the pages of blog posts. All of them live in the pomi data folder.
- WSL 2 stores the bundled Linux runtime under `~/.local/share/bluefold` inside the distribution.

The desktop window connects to a local service on `127.0.0.1`. The app keeps its session cookie in memory. Closing the window ends the service it started. A service already running from the terminal remains under the terminal’s control. Detached training jobs can continue after the window closes. To stop training, use **Stop** on the run page.

Back up your project folders before removing a runtime or moving to another computer. Keep the local service address and any URLs containing a session key private.
