# Yoomi desktop

[Yoomi](https://yoomi-labs.github.io/yoomi/) is your personal agent for AI engineering. Turn research into code, train models, speed up inference, and build agents with Yoomi. It works with Codex and Claude Code, learning from your experiments to decide what to try next. [See how experiment memory works](experiment-memory.md).

[Download Yoomi 0.2.22](https://github.com/yoomi-labs/yoomi/releases/tag/v0.2.22) for your operating system. The app includes Python, uv and the interface. If you use Yoomi 0.2.5 or Bluefold, [install Yoomi manually once](#updating-yoomi).

[macOS](#macos) · [Windows](#windows) · [Linux](#linux) · [Updates](#updating-yoomi) · [Local files](#local-files)

## Your first investigation

From **Home**, choose **Set a goal** to define success and a budget, **Compare versions** to check Agent or inference results, or **Continue experiments** to reopen project work. You can find all three actions in **Quick open**. You can [compare two files](#compare-two-files) without a project.

Try the simulated examples without a GPU, model download or agent account. Open **Home** and select **Post-training** or **Inference**. Both groups include offline examples, GPU profiling tools and **View experiments** for saved work.

To ask about your own results, open [**Ask Yoomi**](#ask-yoomi) on Home and type `@` to select a run or benchmark.

| Question | Try it on desktop | Learn more |
| --- | --- | --- |
| Would a shorter run fix the model? | **Home → Post-training → Explore an SFT example**. Select **Validate**, then **Compare example answers**. Inspect RF-030. | [Replay the training run](post-training.md#inspect-a-run-without-training) |
| Which requests missed the deadline? | **Home → Inference → Explore an inference example**. Choose **Goodput** at concurrency 4, then **Try concurrency 3**. | [Check the replies](remote-gpu.md#explore-inference-without-a-server) |
| Is a kernel limited by memory or compute? | **Home → Inference → CUDA kernel profile → Explore kernel example**. Compare the reduction and matrix multiply. | [Read the roofline](kernel-profiling.md#interpret-a-point) |

You can also [explore the post-training demo](https://yoomi-labs.github.io/yoomi/#post-training), [inspect a serving change](https://yoomi-labs.github.io/yoomi/#inference) or [audit a dataset](https://yoomi-labs.github.io/yoomi/labs/template-overlap/) in your browser.

### Use your own data

**Training data.** [Check a dataset](post-training.md#check-data-before-training) for conflicting labels and split overlap. Start with a [sample classifier](workflows.md#try-fine-tuning) if you want to try the workflow first.

Training packages, model weights, and third-party agents are separate. In an empty project, open **Post-training → Runs → Sample dataset** to check local requirements. **Start training** installs the training tool and downloads a 272 MB base model if needed. The tool can take considerably more space than the model. For offline training, [prepare a kit](reference.md#without-internet) on a compatible machine.

**Training logs.** Open **Post-training → Watch** to [read a training log](post-training.md#open-your-own-run). To [compare practice answers](post-training.md#compare-practice-answers) from finished Yoomi runs, choose **Post-training → Runs → Compare runs**. Save the decision in [**Experiments**](#experiments) and run any final test separately.

**Inference results.** [Import two versions](#compare-inference-results) with matching cases, [compare server reports](serving-results.md) or [benchmark two running endpoints](#benchmark-a-model-server). To inspect a slowdown, [compare server queues with GPU activity](remote-gpu.md#diagnose-a-slow-model) or [open a saved Nsight profile](kernel-profiling.md#use-a-capture).

**Inspect your tools.** Open [**Resources → Tools**](tools.md). Check a local environment or saved SSH host. Drop a benchmark or profiler export on **Open report** for local analysis. Use **Watch** for growing training logs.

**Use a remote GPU.** Choose **Inference → Model servers** for HTTPS. Add an SSH computer in **Resources → Computers** and select it in [**Inference → Benchmark**](#benchmark-a-model-server) for automatic forwarding. On Windows, [switch to WSL 2](#train-with-wsl-2) first. [Set up a remote connection](remote-gpu.md).

### Find a tool

[Experiments](#experiments), **Research** and **Resources** are available across workspaces. On macOS, Linux or WSL 2, Yoomi also offers [Code tasks](connect.md#code-experiments) in each workspace.

**Start with a paper.** Open **Research** to [search for papers](research.md#find-something-worth-testing) or look one up by arXiv ID. Save a paper and write down one change you could test. You can [attach the citation](eval.md#plan-and-verify-a-change) to an evaluation plan. Use [Investigate](research.md#investigate-selected-passages) to let an agent choose which selected passages to read. Use [Deep research](research.md#deep-research) to compare several sources and bring one proposed experiment into a case plan. Check the quoted passages, save your assessment and [return to the report](research.md#check-the-findings-against-your-own-agent) after verification to see decisions and regressions. Research never starts a run.

### Try the sample agent

On **Home → Agent**, select **Manual**, then **Open sample project**. Yoomi creates a separate local project with two versions of a simulated refund agent. The sample works offline without a model download, GPU, or agent account.

1. Yoomi opens **RF-018** in version **1.7**. The lookup and retry both failed, but the agent reported a settled payment.
2. Select **Plan a change**, choose **Prompt**, and enter “Report unknown when neither lookup returns a receipt.” Choose **Save change**, then **Verify change** to compare **1.7** with the recorded **1.8** results. Two cases improved and one got worse. Open **RF-012** to inspect the new failure.
3. Expand **Scoring rules**, enter **2** in **Deadline (s)** and choose **Apply**. Both versions answered four of eight cases correctly within the deadline. [Try more checks](../examples/agent-eval/README.md) using cost limits and repeated runs.

### Inspect an agent run

**Start with saved answers.** Choose **Home → Agent → Manual → Import agent results**. Open **Example JSONL and optional fields** to check the format. [Try three sample tasks](eval.md#start-with-your-own-results).

**Watch your app run.** Choose **Home → Agent → Connect an agent** to [detect a Python entry point or receive OpenTelemetry traces](connect.md). Try the simulated refund lookup without a model account.

**Start with an agent run.** [Try a simulated failure in your browser](https://yoomi-labs.github.io/yoomi/#stability) or inspect your own work in the app. For a recent session on this computer, choose **Home → Agent → Connect an agent**, select **Codex** or **Claude Code**, then choose **Find sessions**. Pick a project, preview the steps and import up to 12 sessions. [See where Yoomi looks and what it saves](eval.md#connect-an-agent).

Open **Monitor** and [select a finding](eval.md#understand-your-traces) to see which traces need attention. For a failed tool call, open the trace and check whether a retry succeeded. You can do this offline without asking an agent for help.

### Test a change

Start a new project for your own data. [Choose a local session](eval.md#connect-an-agent) or [import a trace](eval.md#bring-a-real-trace), select **Label task**, and keep the case for **Regression**. Investigate the recorded steps yourself or [choose an assistant](#switch-agents) and review the summary before sending it for a second opinion.

- **To compare two prompts**, open [**Improve → Prompt experiment**](eval.md#compare-two-prompts). Write a candidate instruction or ask your agent for a draft. Review and approve two requests to test both instructions on the same inputs. Yoomi scores the replies locally and shows fixes and regressions.
- **To test just the proposed instruction**, save a **Prompt** plan and choose [**Verify change → Test prompt**](eval.md#test-a-prompt). This sends one request.
- **To test an agent change**, [record a plan](eval.md#plan-and-verify-a-change) and apply it in your own agent. Choose **Verify change → Score a new version**, run the cases in your test environment, and [import the answers](eval.md#keep-a-regression-suite).
- **To correct short labels**, open [**Regression → Auto improve**](desktop-classifier.md). Choose **Replay rules** to test corrections on saved answers or **Train classifier** to compare local models. Use a separate version with new requests to check accuracy, lost passes and prediction time. Nothing is activated automatically.
- **To test a model change**, [prepare corrections from separate examples](eval.md#send-corrections-to-train) and fine-tune a model. In **Post-training → Plan runs**, use **Fixed plan** to work without an agent or **Use agent** for suggested settings. Check the model against the same regression cases, then test the full agent separately.

Once you have results for the same case, [record your decision](eval.md#record-a-decision) and open **Repeat** to plan the next change.

### Run a custom experiment in Python

The [desktop experiment](#goal-based-experiments) replays recorded predictions. To call your own predictor, use [`yoomi.experiment.run`](../examples/improvement/#start-with-a-predictor) in a separate environment with Python 3.11 or later. Set a [`Goal`](../examples/improvement/#choose-what-counts-as-success) and a trial budget. You can require specific cases to pass and use development feedback to propose more candidates. Supply a validation loader to check the selected candidate once on fresh inputs. A training job or batch benchmark can also [provide measurements directly](../examples/improvement/#use-your-own-evaluator).

Desktop [**Strategy history**](desktop-classifier.md#experiment-memory) tracks classifier research. Python's optional [`History`](../examples/improvement/#when-to-reuse-experience) uses a separate file you choose. Pass `context` to compare projects and preview the order with `history.plan` before running any trials.

<a name="updating-bluefold"></a>

## Updating Yoomi

**Yoomi 0.2.22 includes a new desktop runtime.** If you are upgrading from an earlier version, save your work and stop local training before opening the installer. Your projects and settings stay in place.

**Moving from Yoomi 0.2.5 or Bluefold?** Install the full Yoomi 0.2.22 desktop app manually once. Earlier builds check for updates at the previous repository address and reject redirects. After switching, use **Settings → Updates** to check for new versions.

### Moving from legacy 0.2.0–0.6.0 builds

The same manual steps apply if you used an early build with a higher version number.

1. Save your work, stop local training and quit Yoomi or Bluefold. Back up your [project and data folders](#local-files) and keep them in place.
2. Replace the app using the instructions for [macOS](#macos), [Windows](#windows) or [Linux](#linux). If you installed the CLI separately, [reinstall it with uv](#command-line).
3. Launch the new copy. If needed, choose **Open a folder** to reopen your project. The new app ignores cached updates from the previous release series.

### Sidebar updates in 0.2.0 and later

After installing Yoomi, use the sidebar or the app menu to check for updates.

1. Open **Settings → Updates** or choose **Check for Updates…** from the app menu. If you opt into [automatic checks](#automatic-checks), a new version appears at the bottom of the sidebar without interrupting your work. In narrow windows, look in the top toolbar.
2. Open **Update available** to see the version, size and release notes. Choose **Download** to start. Minimize the panel to keep working, or select **Cancel** to stop the download.
3. Choose **Update ready** when you’re ready to install. **Later** keeps the download, even if you quit Yoomi. Save your drafts and finish local training before installing.
4. Choose **Restart to update** for an in-place update. If the full app needs replacing, choose **Open installer**, **Quit and install** on Windows or **Show AppImage** on Linux. Complete the system steps and reopen Yoomi.

### Application patches

A compatible patch downloads the interface and local Python service in a single package. Choose **Download** and then **Restart to update** when ready. You can skip intermediate patches. **Settings → Updates** shows the running version even when the app in Finder or your system application list shows an earlier installer version. Changes to the desktop runtime still require an installer.

### Automatic checks

Turn on **Automatically check for updates** in **Settings → Updates** or the app menu. This is off by default. When enabled, Yoomi checks shortly after every launch and then about every hour while open. It also catches up after your computer wakes. If GitHub can’t be reached, it tries again after two minutes and gradually waits longer, up to an hour. **Settings → Updates** shows the last successful check.

To have updates ready to install, also turn on **Download app updates automatically**. This is off by default and covers [application updates](#application-patches) of a few megabytes. Yoomi asks before downloading a full installer. It never restarts or installs an update by itself. No background service runs when Yoomi is closed.

Desktop apps up to 0.2.12 check about once a day and don’t download in the background. These controls are available in desktop versions 0.2.13 and later.

The check contacts GitHub without a login. Patch-capable desktops also check the public version index on GitHub Pages when no newer full release is available. The request includes no project content, agent credentials or device identifier. GitHub receives ordinary connection information, including your IP address. You can disable automatic checks and keep using the installed version offline.

### Recovery and native upgrades

The desktop checks the release signature with a built-in public key and verifies the download size and SHA-256. It keeps the last working version until the updated local service and interface start. If a trial fails or is interrupted, reopen Yoomi to use the previous version. A failed or cancelled download leaves your current version in place.

Occasionally the desktop runtime itself changes, for example when upgrading Electron or bundled dependencies. Yoomi will tell you before downloading the larger package. Stop local training first. Yoomi verifies the installer or disk image before opening it. Complete the remaining steps in your operating system. For an AppImage, it shows the verified file to move into place. The operating system can require permission to finish installation. Separate CLI and Python installations have their own update process.

For maintainers, see [Publishing a desktop update](publishing-updates.md).

### Check which copy is running on macOS

If an old window keeps returning, save your work and press **⌘Q** to quit Yoomi completely. Open the intended copy from Finder. Yoomi allows one window per application profile, so starting a second copy can bring the first one to the front. Full Mac installers from 0.0.2 onward show the running app’s location in **About Yoomi** (**About Bluefold** on older releases). A hot update from 0.0.1 keeps the earlier native panel and shows the active version.

## Notifications

In a build with the notification bell, open it next to **Quick open**. Choose **Unread** or **Official** to filter messages. Open an item to read it, then choose **Dismiss** to remove it from this profile. **Mark all read** leaves the messages in the inbox.

The app includes a snapshot of official announcements for offline use. **Check now** fetches the latest public list from GitHub. To keep it current while Yoomi is open, enable **Settings → Notifications → Official announcements**. Checks run about every 15 minutes. They are separate from desktop updates and off by default. There is no background service after you quit. If a check fails, saved posts stay available until they expire.

Choose **New local message** under the pencil icon to leave a note across projects on this computer. A script can do the same with the CLI.

```sh
yoomi notify "Benchmark complete" "Compare the two runs in Inference." --level success
```

Messages are shared only by windows using the same Yoomi home. The inbox keeps the latest 100 local messages and task notices, plus up to 50 official posts. In **Notification settings**, turn off **In-app banners** for quiet reading or disable **Background tasks** to stop saving new task notices. Disabling banners keeps the unread count.

## Workspace

A new installation opens in **Post-training**. Use **Switch workspace** to change the sidebar and save your Home preference. Opening a result or following a shortcut leaves that preference intact. Your project stays open across workspaces. Use the project menu in the toolbar to change folders.

Every workspace shares **Home**. Choose **Post-training** to start a run, **Inference** to benchmark a server, **Agent** to inspect a failure or **Research** to find papers. One group of tools opens at a time. Select it again to close it. **Research** keeps your current sidebar and offers a shortcut to **Deep research**.

With a project open, select **Recent experiments** to see up to three active records. In **Post-training**, you can also filter recent runs by **In progress**. Turn off **Settings → Privacy → Show recent activity on Home** to hide the shortcut and history.

On **Home → Agent**, choose **Manual** under **Agent tools** to work without an agent. Choose **Agent** to ask a question with **Analyze traces** or **Find research**. Review the request before sending. On Windows, [restart with WSL 2](#train-with-wsl-2) to use an agent.

In **Agent**, the **Improvement** group follows four stages. **Evaluate** scores your agent’s tasks. **Diagnose** links failures to evidence. **Improve** lets you plan a change or compare prompts. **Verify** checks the results against the same tasks. Under **Evidence**, choose **Observe** for recorded activity and **Repeat** for decision history. **Research** stays available from any stage.

The [Research library](research.md) and [reading positions](research.md#read-a-paper) are shared across projects in the same Yoomi home.

### Ask Yoomi

On **Home**, type a question directly in **Ask Yoomi**. On Windows, [restart with WSL 2](#train-with-wsl-2) first. For suggested questions, open **Post-training**, **Inference** or **Agent** with an empty chat. Try a simulated example or use **Add context** to select a training run or a recent completed benchmark from your project. To analyze recorded traces, open **Home → Agent** and select **Agent** under **Agent tools**.

Type `/` to find a starter or `@` to attach a run or benchmark. For example, type `/lora` or `/benchmark` and press **Enter** to fill the editor with an editable question and a simulated example. Use **↑** and **↓** to browse, **Tab** or **Enter** to select, and **Esc** to dismiss. In an empty editor, **↑** recalls an earlier question from this chat. Attachments stay visible above your draft.

To investigate a new question, type up to 500 characters in an empty chat without attachments and choose **Draft in Research**. Yoomi carries only the question into Research and leaves the public search terms blank. You decide when to search or contact an agent. If you’ve already opened Research, you can cancel before replacing an unsaved draft.

1. Describe the decision you need to make. For example, ask “Which run kept the most previously correct answers?” or “Which concurrency level meets my latency target?”
2. With an active agent, **Enter** sends a plain question. **Shift+Enter** adds a line. Choose **Preview** to inspect the request before sending. Attachments and new context open a review automatically. Expand **Full request and available tools** to check what will be shared. **Esc** returns to editing. Your provider may charge for each turn.
3. Check the agent’s interpretation against the local measurements. A lower training loss can coincide with worse validation results. A faster endpoint can lose a correct answer. If the agent selects a tool, Yoomi runs it locally after the reply. Choose **Ask about this result** to prepare a follow-up that includes its summary.
4. Ask a follow-up or review a suggested change. To draft a recipe, include the exact model ID and chat template. For a concurrency test, review the proposed levels and select both endpoints in the benchmark editor. Saving a trial draft and starting a job each require a separate action.

**Connect an agent.** Open **Agents → Connect agent** to choose a browser sign-in, a command-line tool or a model server. Yoomi checks installed tools and displays setup instructions. Testing a connection sends a small request and can use your plan.

**Choose a recipient for one chat.** Use the selector beside the Home composer. Each saved turn remembers the agent, model, effort and, for Claude Code and Codex, the CLI profile. Opening a chat or branching from an earlier turn restores that selection. The account picker in Home affects only that chat. Use Settings for the app default. If a profile was removed, choose an available account before sending. Older chats without these fields use the current default and require review before continuing.

**Use your ChatGPT plan.** In **Agents → Connect agent → ChatGPT**, choose **Continue with ChatGPT** and approve plan usage in your browser. Select the connected account and a model for a request or set it as your default. Yoomi sends the approved input to OpenAI and usage counts toward your plan. [Manage usage](https://chatgpt.com/settings/usage). Choose **Refresh models** to check availability, **Reconnect** for an existing account or **Sign out** to revoke access and clear local tokens. Signing out keeps the account label and registration for next time.

This connection uses [OpenAI’s open-source sign-in flow](https://developers.openai.com/siwc/token-sharing-open-source/sign-in). It needs a browser on the same computer. Keep the private file `.chatgpt/accounts.json` under Yoomi’s data directory out of shared folders and backups accessible to others. It contains unencrypted credentials protected by filesystem permissions. Codex and Claude Code keep their own separate CLI sign-ins.

ChatGPT, Codex, Claude Code, compatible OpenAI-style servers and Ollama can show the answer while it arrives. A custom command can also stream by writing the `answer` field first and flushing its output. Some programs or response formats show the complete answer at the end. Wait for the local check before acting on a preview. If the provider rejects streaming, choose **Retry request**, turn off **Stream replies** and review the new request. Yoomi never automatically resends an approved question after a failed response.

While waiting, type another question and press **Enter** to queue it. Queue up to five follow-ups. Use the arrows beside them to change their order. Moving a question never sends it. Use **Edit queued question** to change one in place without replacing your draft. Choose **Save** or **Cancel** before previewing another request. After the reply, choose **Review** to preview a queued message with the latest results. Each one needs your approval. **Stop** interrupts the local command or stops Yoomi waiting for the provider. The provider may still process and bill the request. **Retry request** opens a fresh preview and keeps your follow-up drafts.

Select text in an answer, a local result or an expanded measurements table and choose **Quote in reply**. Yoomi appends the passage to your draft. Quoted model IDs and templates do not select the target for a training recipe. Specify them outside the quote.

Expand **Experiment & verification** under a reply to see the proposed change and copy the experiment brief. After a second question, open **Ask Yoomi** above the conversation to jump to any question in this chat. If you scroll back while waiting, **New reply** takes you to the start of the new turn. **Latest** takes you to the end of a long answer.

#### Review training and evaluation results

With **Save locally** on, add a training run or the training example to **Ask Yoomi**, then choose **Investigate**. Review the training signals and practice scores you can share. Test answers, raw logs and dataset rows stay out of the model request.

In **Agent → Regression**, choose **Investigate** under **Review saved evaluation** for the candidate version or the sole baseline. Yoomi shares aggregate grades and tool counts. Case text and individual answers stay private. Both investigations are read-only and can suggest what to check next.

**Run activity** lists each request, local check and correction. Choose **Investigation history** when several sessions exist for this source. **Research** keeps its own library history under **Investigations**. After an interruption, choose **Review resume** if available. Recheck the recipient, evidence and remaining limits before choosing **Resume investigation**. The five minutes include time spent interrupted. A request already sent may still be billed. Closing the dialog alone leaves the worker running. Choosing **Stop investigation** ends the session.

#### Investigate an inference benchmark

On **Home → Ask Yoomi**, keep **Save locally** on. Use **Add context** to select the inference example or a completed inference benchmark. Choose **Investigate** to check whether a candidate preserves correct answers and meets the recorded goal. Leave the question blank to use the suggested one. The example uses simulated measurements, but starting an investigation still contacts your selected agent.

Review the recipient, shareable measurements and limits before choosing **Start investigation**. The agent can check quality, performance and, for a sweep with a goal, the ranking. Yoomi shares your question and the selected checks with the agent across up to six model requests and five local checks in five minutes. Charges depend on the provider. Chat history, attachments, raw benchmark prompts and answers stay out of this request. Yoomi checks the decision against the evidence. It never runs a suggested experiment automatically.

Choose **View evidence** to inspect a check. Closing the dialog leaves the worker running. Select the same benchmark and choose **View investigation** or **Latest investigation** to return. **Stop investigation** prevents further steps. A request already sent may still incur charges. The local question, evidence and result are stored unencrypted under `agent-runs` in the Yoomi data folder. Use **Delete investigation** to remove them. A new attempt needs a fresh approval.

#### Work on two questions at once

While a reply is running, choose **Open chats → Open new chat**. Each view has its own agent selection, attachments, approvals and Stop button. Switch back from **Open chats** to read the reply. An unread dot marks new results. **Close this view** is available for an idle view without unsent work. Keep the same project open. A provider may limit simultaneous requests and charge for each.

Use **Attach files** or paste an image into the editor. Long pasted text becomes a file. Attach up to four UTF-8 text files or logs (16,000 characters each) or PNG, JPEG and WebP images (2 MiB each). For images select a vision model on an OpenAI-compatible or Ollama server. Expand each attachment in the preview and check for sensitive data. Files are sent for one turn. History records file names and the agent’s answer, which can quote the files. Reattach files for a new request.

Expand **Run details** to check elapsed time, tool inputs and any result data. On a saved turn, **Message actions** lets you branch through that reply or edit and regenerate the question with the preceding context. The original chat stays intact. A regenerated request still needs review. In History use the star to keep a chat at the top, or duplicate it to make a full independent copy.

#### Save and reopen a conversation

Before the first message, **Save locally** is on by default. For a request with attachments, use **Save chat and attached results on this device** in the preview. Each chat keeps the most recent 100 completed exchanges, including attached measurements and local tool results. Yoomi stores them in local SQLite files under `home-chats` in its data folder, without application-level encryption. Turn the switch off before sending the first question for a temporary chat. This setting applies to the current conversation. The provider may still keep requests and [Agent usage](#usage) is recorded separately.

Open **History** beside **Ask Yoomi** or press **Ctrl+Shift+H** on Home. Search by title, use **↑** or **↓** to select a chat and press **Enter** to open it. You can also rename or delete a chat here. History is separate for each project and for chats without a project. Reopening a chat restores the attachment and results without contacting an agent or rerunning tools. A new preview includes up to three previous turns and their tool summaries. Check the full request before each send. Deleting a chat leaves its original runs and benchmarks intact.

Switching modules in the same project keeps your chat, draft and queue in memory and closes any pending approval. Choose **New chat** or change the attachment to start a fresh conversation. If you leave a saved chat with unsent text, its **Draft** label in History marks a draft or queued questions kept in this window. Return to the chat to continue editing. Each chat keeps its own draft and queue. Temporary chats and partial replies stay out of History. In-memory drafts and queues disappear when you change projects or close the window.

To keep a text snapshot across restarts, use **Saved drafts → Save a copy**. It includes the message, queued text and run reference. Finish any queue edit before saving. Files and approvals stay out of the snapshot. In an empty editor, open **Saved drafts** to restore or delete it. Saved copies remain on this device unencrypted until deleted. Deleting a linked chat also deletes its saved drafts. Temporary chats do not offer this option. An approved request may finish and save its completed answer after the window closes. Use **Stop** to interrupt it.

### Quick open

Press `⌘K` on macOS or `Ctrl+K` on Windows and Linux. Type a page name, case ID, experiment title, run name or research question. Choose a category to browse without typing. Use ↑ and ↓ to select a result, Enter to open it and Esc to close. Searching stays on your computer. Opening a result never starts a job.

When a search field offers a suggestion, press Tab to fill it and keep editing. If there is a list, use ↑ and ↓ to choose a suggestion first. Tab moves focus as usual when there is nothing to complete. Shift+Tab always moves back.

In **Models → Download a model** and **New run → Base model**, type a family name such as `Qwen` or a few terms such as `qwen 3 0.6b`. Yoomi searches public safetensors models on Hugging Face as you type. Press Tab to fill a model ID or select a result to check its size and license. You can also paste an exact ID such as `Qwen/Qwen3-0.6B` and choose **Look it up**. Downloading is a separate action.

Use the toolbar arrows to go back and forward. Yoomi remembers the Monitor sort order and your Runs filters when you return. Switching projects clears the navigation history and those filters.

In **Monitor**, choose **Preview trace** on a row to see the task, expected answer and recorded output. In **Regression**, choose **Compare answers** to view both versions together. Use ← and → to step through the filtered cases.

### Experiments

Open **Experiments** to see the active work in this project. Existing projects populate the list from their saved records. **New experiment** lets you start a training run, benchmark an endpoint, compare saved results, plan an agent change or import responses. Native Windows offers training data preparation until you switch to WSL 2.

![A pinned change plan, an inference regression, a training run and a recorded decision in the same project](pictures/experiments.png)

- Choose a workspace filter, search for a case or version, or select a status. **Ready for review** means results are available. Check regressions and evidence before accepting a change.
- Select a row to see its details beside the list or below the row in a narrow window. Use the arrows in the details panel to move through the results. Choose **Pinned** to see only pinned experiments.
- Follow a link in the details to open the original case, comparison, retest, decision or run. A workflow with multiple attempts gets one entry. Opening a saved retest plays back the original evidence without starting another test.
- **Pin** moves a row to the top. **Archive** clears the pin and hides the row from **Active**. Choose **Archived → Restore** to bring it back. These actions leave the evidence intact and any running jobs continue.
- A saved decision closes its plan. Editing a plan keeps its pin. Clearing it and starting another plan creates a new entry. **Out of date** flags results whose source records changed or disappeared.
- Saved training reviews show the decision at the time of review. Open one to recheck the practice evidence. Training status uses the latest local information, including previously synchronized remote jobs. The list opens without connecting to a training computer.

The [project API](api.md#project-experiments) exposes the same list and organization controls.

### Goal-based experiments

Choose **Home → Set a goal** or **Experiments → New experiment → Goal-based experiment**. Choose **Replay predictions** to compare recorded outputs, [**Train models**](#train-models) to fit a classifier or run your own Python trainer, or [**Route requests**](#route-requests) to test when a second model is worth the cost.

The replay example uses simulated support tickets and three fictional projects. Open **Project similarity** to see why only two projects count. Both favor `full`. Choose **Run experiment** to see what happens on the current tickets. At 200 ms, `full` exceeds the 150 ms limit. With one trial left, Yoomi tries `compact`. Its p95 latency is 100 ms on development and 90 ms on separate validation cases. It gets both validation answers right.

1. **Bring your own results.** Choose **Edit or import JSON**. Use the [case format](api.md#goal-based-experiments) for recorded outputs from an agent, model or inference configuration. Remove `"example": true` for your own data. The desktop runs the comparison locally without executing code from the file.
2. **Define success.** Choose the metric, direction and trial budget. Set a target or leave it blank to search for improvements. Add limits such as a maximum latency or minimum accuracy. Required cases must pass. The budget counts development trials, regardless of the cost of generating the recorded outputs.
3. **Review the order.** For real data, history starts off. To enable it, open a project before importing and provide a protocol and comparable text attributes. Review the proposed order and [adjust the criteria](experiment-memory.md#goal-based-experiments). Switching history off prevents a history write. Optional [study settings](api.md#goal-based-experiments) can prioritize estimated benefit per unit of work and reserve a separate regression check. The preview shows the resulting order. Replay time only measures the local comparison.
4. **Check the decision.** Only the development winner can reach validation. Without separate cases a qualifying change still needs validation. If you tune again after seeing validation results, use fresh cases. **Ready for review** leaves deployment to you.

#### Save and check a report

With your own data and an open project, **Save report in project** starts on in all three modes. Choose **Saved in project** after a run or return through **Home → Continue experiments**, then select a row and **Open report**. You can inspect the original decision, budget, trials, costs when supplied, fixes and regressions, and export JSON without rerunning the experiment. Pin or archive reports as needed. [Cross-project history](experiment-memory.md#goal-based-experiments) is a separate choice.

Examples, runs without a project and runs with saving off stay out of the project. Export temporary replay and routing reports before leaving. Training tasks remain under **Recent training runs**. Project reports keep measurements, settings, case IDs and input fingerprints. The original input JSON and model files stay separate. Treat the project database and exported reports as private.

- **Source unverified** means the check ran on supplied cases. Even a passing score cannot establish that the cases were kept separate during tuning.
- **Previously seen inputs** gives the overlap with inputs used in saved runs here, including archived runs. Editing case IDs or changing the budget does not make a new check. A passing candidate with overlap needs fresh validation before policy or model export.
- **Validation skipped** means the runner never evaluated the held-out cases. They stay out of the reuse check.

On a saved report, choose **Check source JSON** to compare a file with the original input. The app has no ongoing access to the imported file. A mismatch shows the historical decision and withholds candidate export in this view. Training reports also check linked models and custom trainer files when reopened. Nothing is deployed automatically.

### Route requests

Open **Experiments → New experiment → Goal-based experiment → Route requests**. Yoomi learns when a fast answer needs a second opinion. Start with the example or load [paired predictions](api.md#selective-reranking) from your own agent. Record signals that are cheap to compute before the second model runs, such as a score margin or agreement between two fast predictors. Desktop replay runs locally with no model calls.

Choose the maximum percentage of requests to rerank on each split. **Run routing** compares using only the fast model, reranking everything and following the learned rule. The search protects every correct fast answer. Mark other cases you must preserve as required. Known regression cases can rule out a candidate before the final validation check. Compare the number correct, extra cost and calls saved. Only a policy that passes validation and any project reuse checks can be exported for use with [your predictors](../examples/improvement/#learn-when-to-rerank). Check the call rate on live traffic separately.

Enable **Estimate reranking gain** to weigh the chance of fixing a mistake against the risk of losing a correct answer and the cost of another model call. The default loss weight counts one loss as two fixes. Leave the cost weight at zero to use the call limit alone for budgeting, or raise it to penalize more expensive requests. The [gain score](api.md#expected-gain) must exceed a learned threshold before Yoomi recommends a call. The same protections still apply.

If you have separate paired predictions for estimating these rates, include them in the optional `evidence` array in your JSON file. Keep them distinct from all three scored sets. Compare predicted fixes and losses with the actual changes on fresh cases. Also check what happened when Yoomi kept the fast answer. A skipped fix means reranking would have corrected the answer. An avoided loss means reranking would have spoiled it.

When a group has few examples, enable **Check confidence reliability** under **Estimate reranking gain**. Supply separate `evidence` and add [`confidence`](api.md#confidence-reliability) beside `signals` on every case, including evidence. Use a score from 0 to 1 available before reranking. Higher values mean more confidence in the fast answer.

Yoomi can adjust estimates for a group with fewer than 32 evidence cases and no observed losses. It needs at least 32 low-confidence cases from other groups. Check **Extra calls** in the case IDs to see which requests the same policy would otherwise have skipped. Compare their fixes and regressions on fresh validation cases. These calls count toward the usual limit and cost.

To see **Remaining errors**, include the [candidate labels](api.md#diagnose-remaining-errors) on every case of a split. If the correct answer was missing from the shortlist, consider changing how candidates are retrieved. If the reranker would have fixed it, check whether routing skipped the call or verification rejected the fix. A ranking error means the full reranker had the correct option and chose another.

If the correct option is often missing, enable **Expand uncertain shortlists** under **Estimate reranking gain**. Record both the original and [expanded candidates](api.md#dynamic-candidate-recall) along with pre-call confidence on every case, including separate evidence. Choose how much extra cost to allow over the original lists, initially 25%. The comparison keeps the same requests and number of calls for fixed, always wider and dynamic lists.

Check **Candidate recall** to see whether the expected label entered more lists. Open the case IDs to distinguish recovered labels from fixed answers. Validation must keep all answers the fixed route got right and earn a positive gain after expansion cost. A blocked policy cannot be exported.

To compare different ways of generating candidates, enable **Optimize candidates and P95** under **Estimate reranking gain**. Supply [timed alternatives](api.md#joint-candidate-and-routing-search) and separate evidence. Set the maximum P95 in milliseconds and the extra cost allowed over the original lists on the same calls. This mode replaces the single expansion switch. It works with both verification and confidence reliability.

Check **Candidate and routing trials** for the development results. Each split must keep at least 95% of requests within the time limit, including skipped calls. A measured P95 comes from a separate run of the selected route. Replay P95 combines each recorded fast or reranked path. Where both are present, both must pass. The results also show which lists gained or lost the correct option. Future traffic may have different latency.

Enable **Verify reranked answers** to require evidence before replacing a fast answer. Include an [`advantage` score](api.md#verify-reranked-answers) beside the pre-call `signals` in each recording. For example, subtract the fast answer’s reranker score from the proposed answer’s score. Yoomi keeps the fast answer if the advantage is missing, nonpositive or below the threshold learned on development cases.

Check how many proposed changes were accepted and rejected. Compare protected answers with missed fixes to see the effect on quality. The reranker has already run, so rejecting its answer still uses the call and its full cost. You can use this check with either routing strategy. When estimating gain from a separate `evidence` array, include the scores there too. A missing score counts as keeping the fast answer.

### Train models

Choose **Experiments → New experiment → Goal-based experiment → Train models**. Start with **Text classifier**. No account, GPU or download is needed. The example trains a baseline on four labeled tickets. The first candidate still misses a development case. **Generate candidates** lets Yoomi use those results to suggest a model that matches three-character fragments. Choose **Start training** and inspect the configuration and reason for each trial.

1. **Edit or import JSON** accepts [training data and configurations](api.md#train-models). Use different inputs and IDs across training, development and validation. Split related groups yourself so variants of one question do not leak across splits. For the CPU classifier use 2–64 text labels, inputs up to 4,096 characters each and up to 512,000 training characters. Remove the example flag for your own datasets.
2. Set a baseline and optional named starting configurations. Choose word or character sequences of length 1–5 and a vocabulary limit of 1–2,048 features. Yoomi fits each model independently on the training split. It scores the results on development cases. The `features` metric counts retained model features.
3. Set the goal, limits, trial budget and time limit. Dynamic candidates share the same budget as the starting configurations. Yoomi can also start directly from the baseline with no initial candidates. Turn generation off to run only your named configurations. [Project history](experiment-memory.md#goal-based-experiments) can reorder comparable initial trials.
4. Follow progress, cancel, or leave and reopen the task under **Recent training runs**. Once a candidate qualifies, Yoomi checks the fitted baseline and winner on validation inputs. That check cannot start another trial. The report includes the tried configurations and explains the decision. Use new validation cases after tuning.
5. **Export model** is available after successful validation when the trainer supplies a JSON model. You decide whether to deploy it. Reload a text classifier with `from yoomi.text_trainer import load_model` and `predict = load_model(json.loads(path.read_text()))`. Calling `predict("Where is my parcel?")` returns a response and feature count.

**Run a pilot first** is on by default for the built-in classifier. Review label coverage and possible duplicate text before starting. Yoomi checks the grader on a known match and mismatch and proposes two hypotheses. Each fitted model first sees up to 16 development cases, including failures and protected passes when available. A trial can stop when even a perfect remainder cannot qualify it. Only full trials produce scores and contribute to project history. Custom Python trainers retain the original input order and full checks.

**Run efficiency** shows elapsed time, process CPU time and predictions. Imported cases do not establish independence, so these runs contribute work and zero independently validated improvements. The example simulates a validation gain. A run without one has no per-improvement average. Include unsuccessful attempts when [combining comparable reports](api.md#stage-a-python-experiment).

**Recover lost passes.** When you maximize accuracy or the correct count with zero regressions allowed, **Generate candidates** can spend a trial repairing a higher-scoring text classifier that lost previous passes. Yoomi compares it with the original baseline. On disagreements, it checks which answer has stronger support from the training terms, giving common terms less weight. Ties keep the baseline answer. The model stores both classifiers and a term table. The `features` metric counts entries across all three tables, so a tight feature limit can rule out a repair.

Expand **Repair case IDs** in a trial to see what changed. A repair must recover every lost baseline pass, retain every fix from the rejected trial, avoid new regressions and satisfy the ordinary checks. A high total alone cannot replace lost passes. Only the selected model reaches validation. See the [CLI Assistant example](../examples/improvement/#train-a-new-cli-classifier-on-desktop).

**When progress stalls.** The development diagnosis counts consecutive rejections and shows how many remaining mistakes another trial or the original baseline got right. These are possible opportunities for routing. A router still needs to identify the right answer without seeing the label. If most trials miss the same cases, start with features, training or a different model. When timing or cost limits block progress, measure each stage first. Replay and custom training also show this diagnosis.

For the built-in classifier, enable **Generate candidates → Auto research** to try a different approach after three consecutive rejections or when ordinary proposals run out. Pending regression repairs get priority. Within the remaining budget, Yoomi can train word and character TF-IDF centroids and, if NumPy is installed, a ridge classifier. Leave room in your feature limit for these larger vocabularies. **Search local Research library** adds related sources from your saved reading. Both switches start off. Desktop research runs locally.

Expand an alternative to see the hypothesis, test, risk and sources. **Proposed only** means no trial ran. Each executed alternative links to a named development trial and has to pass the same checks. For other workloads, [connect local builders and run the CLI Assistant study](../examples/improvement/#research-a-plateau).

Training requests are stored locally while a task runs and removed on normal completion, failure or cancellation. An abrupt process exit can leave the request behind. The task report and exported model stay under `tasks/<task-id>` in the Yoomi data folder. Saving in a project adds a report snapshot to its Eval database. Reports include case IDs, metrics, settings and proposal reasons. Models can contain labels or other information learned from training. Keep both private. The list shows the 12 most recent tasks for the current project or the workspace without a project.

### Project Python trainers

Open a project, choose **Custom Python**, and select **Download starter trainer** for a working example. Put that file in the project as `trainer.py` and enter its relative path. Use macOS, Linux or WSL 2. Preview shows the actual source and interpreter. Yoomi looks for `.venv/bin/python`, then `venv/bin/python`, then uses its own Python. Install dependencies in the project environment beforehand.

**Review the code and environment before approving.** A trainer runs in a separate process with your account's file and network access. It can change files or send data. Only run trusted code. Yoomi checks the reviewed entry source and interpreter identity again at launch. Imported modules and installed dependencies can still change. The working directory and home are temporary. Use `Path(__file__).parent` to locate project resources. Imported datasets cannot select an executable.

| Synchronous function | Contract |
| --- | --- |
| `train(training, config)` | Receive training rows and one configuration. Return an independent callable taking one JSON input and returning `{"response": ..., "ms": ...}` with exactly the declared numeric metrics. Predictions should leave the model unchanged. Yoomi grades by exact JSON answer. |
| `propose(feedback)` | Required for dynamic generation. Use the current score, development failures, trial history, previous configurations and remaining budget to return a new name, configuration and reason. Add `repairOf` to protect the gains of an earlier rejected trial. Return `None` when out of ideas. See [the feedback contract](api.md#train-models). |
| `export_model(predictor)` | Optional. Return a JSON object for the validated predictor. Keep the reply within 8 MiB including the response envelope. Other replies are limited to 128 KiB each. |

For other scoring rules, use the [Python predictor API](#run-a-custom-experiment-in-python) directly.

### Benchmark a model server

1. Choose **Inference → New benchmark**. Pick two saved model servers or [connect to a model on a GPU host over SSH](remote-gpu.md#run-an-inference-benchmark). To compare settings on one model, select the same endpoint twice. Start with one change.
2. Select the eight synthetic refund cases or a recorded regression suite. Set the number of repeats, concurrent requests, warmups and timeout. Add **Serving details** or **Token pricing** if available.
3. Choose **Preview requests** and inspect the prompts, request limits and destinations. Approval sends the prompts to both endpoints. A warmup can cost money. Yoomi saves measured replies locally. You can leave the page and return through **Experiments → Inference**.
4. Check how many attempts were paired. Expand a regression and compare individual replies before considering latency, throughput or cost per correct answer. Network time is included. This checks single responses with exact references. Use **Agent** for tool calls and multi-turn workflows.
5. **Run again** copies settings into a new draft for review. **Delete benchmark** removes that run and its replies. **Archive** simply hides it from the active list.

### Find a serving configuration

Choose **Inference → Optimize inference**. Compare two deployed model variants under several loads. Set a quality floor, choose a cost, throughput or latency goal and select the concurrency levels. Enable streaming to measure time to first token. GPU sampling is optional and requires a loopback endpoint or SSH access.

Yoomi rejects settings that lose any pass from the baseline at the lowest concurrency. Open a point on the curve to inspect individual replies. Choose **Adjust limits** to rank the saved results locally under different thresholds. [Read the pricing, hardware and measurement details](remote-gpu.md#optimize-inference).

### Compare two files

1. Choose **Home → Compare versions → Compare two files**. Open a project first if you want to save the report. Select **Agent** or **Inference** and choose a baseline and candidate in [JSONL format](regression.md#bring-your-own-results).
2. Under **Regression policy**, optionally open or paste the same TOML you use in CI. Choose **Compare versions**. Review any lost passes and missing evidence before comparing latency or cost. A passing check applies only to the recorded results. It cannot establish independent validation.
3. Use **Copy Markdown for PR**, **Export Markdown** or **Export JSON** to share aggregate results. Case IDs stay local. Expand **Reproduce in CLI** to check file fingerprints and copy the [command](regression.md#reproduce-a-desktop-review).
4. Choose **Save report** to keep the results, affected case IDs, policy and fingerprints in the project. Prompts and answers stay out of the report. Simulated comparisons stay temporary. Return through **Home → Continue experiments**, select the comparison and choose **Open report**. **Compare again** restores the policy and lets you select both files again to see what changed. The original report stays intact.

For case-by-case investigation in **Diagnose** or workflows with multiple attempts, import versions into the project.

### Compare inference results

1. Choose **Inference → Import results**. Use [one JSONL file per version](eval.md#start-with-your-own-results) with matching case IDs, inputs and expected answers. Include `durationMs` for the entire request, `generationMs` for model time alone, `inputTokens`, `outputTokens` and `costUsd` where available. Review coverage, enter a unique version name and choose **Import version**. Repeat for the second version. You can also select versions already in the project.
2. Select **Baseline** and **Candidate**. Check regressions and exclusions first. Open a case to investigate it in **Diagnose**. Yoomi reads recorded results locally. This comparison makes no inference requests.
3. Read pass-rate changes in percentage points and resource changes relative to the baseline. P95 duration covers the whole request. Tokens and cost per pass include resources spent on failed attempts. Missing measurements stay unavailable. For repeated workflows, check whether the table includes all attempts.
4. Choose **Save comparison**. Yoomi keeps version names and aggregate results in the project. Find the snapshot under **Experiments → Inference**. After source edits, the old figures remain visible with an **Out of date** status and links to changed cases disappear.

Samples stay separate from real runs. Prompt simulations belong in **Agent**. The table hides changes for samples and comparisons with incomplete evidence. A lower cost per pass can still hide a regression.

### Run a regression check from the terminal

Choose **Agent → Evidence → Regression**. Select the baseline and candidate, apply any scoring rules and open **Review report → CLI & CI**. Copy the JSONL command for your pipeline, or choose **Show local command** and run it from the project folder with the [CLI](regression.md). The local command checks the selected versions, plan if present, scoring rules and evidence stamp. Reopen the comparison after an edit to get a new command.

### Switch agents

1. On Windows, [restart with WSL 2](#train-with-wsl-2) first. For Claude Code, choose **Agents → Claude Code → Sign in** and approve access in your browser. Yoomi verifies the sign-in automatically. For other agents, sign in through the agent’s own program.
2. In **Settings → Agents**, choose a default program or model server, model and reasoning effort. A program can also accept a typed model ID. Choose **No agent** to clear the saved choice.
3. Open a task such as **Agent review**. Select the assistant beside **Send for review**. You can change the model and reasoning effort here without changing the default for other tasks.
4. Use **Set as default** to save the current choice for new tasks. Running jobs keep their original settings. Review the message and the recipient before sending.

If an agent is missing, choose **Manage agents** to check setup. If Claude Code signs out while selected, open the task’s agent menu and choose **Sign in to Claude Code**. Your draft stays in place. You can also [add a backup account](reference.md#switch-accounts) and enable automatic switching for new requests.

For example, ask Codex to review a trace, then switch to Claude Code to study a paper. **Post-training → Plan runs** starts with **Fixed plan**. Choose **Use agent** if you want the selected agent to propose settings. See [agent setup](reference.md#your-agent-your-own-sign-in).

### Smart routing

Open the agent picker in a task and choose **Suggest an agent**. **Compare options** shows available evidence and reasons for skipping models. **Use this selection** applies to the current task. Ranking uses local records and cached plan usage. It sends no test prompts.

To let Yoomi choose for new tasks, open **Agents → Smart routing**.

1. Select an agent and model, mark the tasks it handles well, and optionally enter an estimated cost in USD per request. For a vision model, confirm it accepts images. Choose **Add to routing list** for each approved recipient.
2. Optionally set a maximum estimated cost. Models without an estimate are excluded when a limit is set. This guides selection and cannot enforce a provider billing cap.
3. Enable **Automatically select from this list for new tasks** and choose **Save routing**. The picker shows **Auto** and the selected agent. You can still make a manual choice. If no listed model qualifies, choose manually or adjust the list.

Yoomi uses the current tool to identify the task and simple English and Chinese keywords in Home. A new automatically routed chat requires review before sending. Saved chats keep their recipients. A failed request is never automatically sent to a second agent.

In a saved Home chat, open **Message actions → Mark helpful** or **Mark unhelpful** to guide later recommendations in this project. The same menu lets you clear a rating. These ratings are separate from the fraction of requests that received a reply.

### Evaluate routing

In **Agents → Smart routing → Evaluate routing**, choose **View CLI Assistant results** to inspect [48 recorded tasks](../examples/inference/docs-assistant/route-study.md) offline. **Open saved results** replays an exported JSON file.

To test your own agents, save two to four available models in Smart routing. Auto can stay off. Choose the models to compare and paste a JSON object per line. Use short answers that can be graded by exact text after trimming whitespace.

```jsonl
{"id":"A","prompt":"How many days are in a leap year? Reply in digits.","expected":"366"}
{"id":"B","task":"code","prompt":"What does len([3,4]) return in Python?","expected":"2"}
```

Home identifies the task type unless you set `task` yourself. Preview the models, prompts, routing choices and total request count. Each checked model gets every prompt once, even when another model was selected. Keep private material out of the prompts. Providers may charge for every request. Approve the comparison to begin or go back to edit. Stop cancels further requests.

The results compare routing with using each model for every task. The shuffled comparison shows how well random assignment would do with the same number of calls per model. Inspect missed cases before enabling Auto. Export results to keep them after closing. The export includes expected answers, model replies and target IDs. It omits prompts.

### Usage

Click the **Usage** icon beside **Settings** at the bottom of the sidebar. The popover shows saved plan limits and reset times, including activity outside Yoomi. Switching accounts here leaves your task and default agent unchanged.

If the list is empty, choose **Find agents**. Refresh the selected account for a new reading. See [what each agent reports](reference.md#choose-a-model-and-check-your-usage).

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
| Privacy | Hide recent activity and suggested next steps on Home. Stop remembering log paths to clear the Watch shortcuts from this browser or desktop session. The log files stay on disk. |
| Notifications | Control public announcement checks, background task notices and in-app banners. |
| Updates | See the running version. The desktop app adds manual checks, optional hourly checks and optional background downloads here. Earlier installations can use the application menu after an in-app update. Development builds and browser sessions link to GitHub releases. |

Choose **Training method** for each run in **Post-training → New run** or in **Prepare data** on Windows. **Auto-detect** uses the examples to recommend SFT or DPO. [Choose a data source](post-training.md#check-data-before-training) to work with mounted folders, existing runs, public Hugging Face files or a saved SSH computer. You can choose the method yourself. Data sent from Eval starts with its selected method.

**Restore defaults** resets the current section. Agent choices and update consent are managed separately. Preferences apply to projects that share a Yoomi home. Yoomi Dev and the Windows and WSL backends use separate homes by default.

### Appearance and shortcuts

In **Settings → Appearance**, select **Yoomi** (the default, called **Bluefold** on earlier releases), **GitHub**, **VS Code**, or **Solarized** under **Color theme**. The previews show how each palette looks in the current mode. Choose **System** to follow your device, or select **Light** or **Dark** to keep a fixed mode.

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

Download [SHA256SUMS](https://github.com/yoomi-labs/yoomi/releases/download/v0.2.22/SHA256SUMS) from the same release. Run the command for your platform in the download folder, substituting the exact filename you downloaded.

| System | Command |
| --- | --- |
| macOS | `shasum -a 256 Yoomi-0.2.22-mac-arm64.dmg` |
| Windows PowerShell | `Get-FileHash -Algorithm SHA256 .\Yoomi-0.2.22-win-x64.exe` |
| Linux | `sha256sum Yoomi-0.2.22-linux-x64.AppImage` |

Compare the full hash with the line for your filename. Letter case is immaterial. If the values differ, stop and download the file again from the release page.

The macOS app is ad hoc signed and has no Apple notarization. The Windows installer is unsigned. A checksum verifies that the file matches the release manifest. It cannot establish the publisher’s identity. If your system blocks installation, keep the security settings in place. Use the [CLI](#command-line) if your policy allows it, or ask your administrator.

## macOS

The app requires macOS 13 or newer. Choose the [Apple silicon DMG](https://github.com/yoomi-labs/yoomi/releases/download/v0.2.22/Yoomi-0.2.22-mac-arm64.dmg) for an M-series Mac or the [Intel DMG](https://github.com/yoomi-labs/yoomi/releases/download/v0.2.22/Yoomi-0.2.22-mac-x64.dmg) for an Intel Mac. Open the disk image, drag Yoomi to Applications and launch it from there.

Local training requires Apple silicon. TRL requires macOS 14 or later and MLX-LM requires macOS 15 or later. On Intel, you can compare evaluation files and monitor logs. Use the Apple silicon build on an M-series Mac so the trainers see its native architecture.

## Windows

Run the [Windows x64 installer](https://github.com/yoomi-labs/yoomi/releases/download/v0.2.22/Yoomi-0.2.22-win-x64.exe) and open Yoomi. It starts in native Windows mode. WSL is optional for working with existing data and results.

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

The desktop app can start its bundled Linux backend in your **default x86-64 WSL 2 distribution**. You need an existing distribution with localhost forwarding enabled. Yoomi does not install WSL or change the default distribution.

1. In PowerShell, run `wsl --list --verbose`. Check that the default distribution, marked with an asterisk, uses version 2. Run `wsl --exec uname -m` and check for `x86_64`.
2. Choose **Yoomi → Restart with WSL 2**. On first use, Yoomi copies the bundled Linux runtime into your Linux home directory. The window title shows **(WSL 2)** once connected.
3. Create a project in the Linux environment. Choose **Post-training → Runs → Sample dataset**, review the requirements and click **Start training**. GPU training requires a compatible GPU and drivers available to the distribution.
4. Choose **Yoomi → Restart in Windows** to return to native mode.

Windows and Linux use separate home directories, project lists, agent preferences and research libraries by default. Use paths that the active backend can read. For example, if Windows drive C is mounted at `/mnt/c`, the Linux path for `C:\Training\scores.csv` is `/mnt/c/Training/scores.csv`. Switching modes leaves your original project in place.

If the app cannot connect, reopen Yoomi in Windows mode. Check that your default WSL 2 distribution starts, can read the installation folder and forwards local ports to Windows. You can also install the CLI inside your distribution and use `yoomi open --no-browser` to print the local address.

## Linux

Choose one package for x86-64 Linux.

- **[AppImage](https://github.com/yoomi-labs/yoomi/releases/download/v0.2.22/Yoomi-0.2.22-linux-x64.AppImage)**. After checking the file, run `chmod +x Yoomi-0.2.22-linux-x64.AppImage`, then `./Yoomi-0.2.22-linux-x64.AppImage` from the same folder.
- **[Debian or Ubuntu package](https://github.com/yoomi-labs/yoomi/releases/download/v0.2.22/Yoomi-0.2.22-linux-x64.deb)**. Open the file in your package manager, install it and launch Yoomi from the applications menu.

If a legacy Debian package has a higher version number, the package manager treats 0.2.22 as a downgrade. From the folder containing the [verified download](#check-your-download), run the following command and review the proposed changes before confirming.

```sh
sudo apt install --allow-downgrades ./Yoomi-0.2.22-linux-x64.deb
```

The AppImage keeps a copy of its Python runtime under `$XDG_DATA_HOME/bluefold` (normally `~/.local/share/bluefold`) so training environments still work after the image unmounts.

For a machine without a graphical desktop, use the CLI or [connect to it over SSH](reference.md#a-graphics-card-of-your-own) from a training-capable Yoomi client.

## Command line

The desktop app works without a separate CLI. To run the local interface in your browser, choose one of the installations below. Both use [uv](https://docs.astral.sh/uv/getting-started/installation/). For training on Windows, run these commands in WSL 2.

**Try Yoomi from source.** Quit Bluefold first. If you started it in a terminal, press **Ctrl+C** there to stop its local service. From the root of this checkout, run `uv run python -m yoomi`. This uses the project environment and leaves an existing Bluefold CLI installed.

**Install the Yoomi CLI.** Yoomi provides both `yoomi` and the legacy `bluefold` command. If `uv tool list` shows an earlier installation, uninstall that tool first with `uv tool uninstall bluefold`, `uv tool uninstall pomi` or `uv tool uninstall loopomi` as applicable. If you used pip, use a separate virtual environment for Yoomi because both packages provide the same `bluefold` Python modules. You can keep your [project and data folders](#local-files).

From the checkout root, install the tool and open the interface.

```sh
uv tool install .
yoomi --version
yoomi
```

The [terminal walkthrough](reference.md#command-line) uses the `yoomi` command.

**Install the released wheel** if you do not have a source checkout.

```sh
uv tool install https://github.com/yoomi-labs/yoomi/releases/download/v0.2.22/yoomi-0.2.22-py3-none-any.whl
yoomi --version
yoomi
```

Check that `yoomi --version` prints `0.2.22`. To reinstall from the matching tag, use `uv tool install --reinstall git+https://github.com/yoomi-labs/yoomi.git@v0.2.22`.

## Local files

- Yoomi creates new projects under `~/Yoomi`, or `%USERPROFILE%\Yoomi` in native Windows mode. Existing projects stay in place. Use **Open a folder** to reopen a project from `~/Bluefold` or another location.
- The project’s `eval/traces.sqlite3` contains saved traces, labels, plans, prompt experiments, goal reports, version comparisons and input fingerprints. Keep it private.
- The local backend keeps [saved Home chats](#save-and-reopen-a-conversation), the agent preference, research library, tool environments and downloaded models under `~/.bluefold` by default. Set `YOOMI_HOME` to choose another directory. Existing installations keep their data directory. The app checks `BLUEFOLD_HOME` first, then `YOOMI_HOME`, then the preview variables `POMI_HOME` and `LOOPOMI_HOME`.
- The local preference in `agent-preference.json` contains only agent IDs, model names and effort levels. `agent-choices.json` holds what each agent last reported about its models and your plan, and `agent-questions.jsonl` counts Yoomi’s own requests and tokens. Neither contains a sign-in, an email address or the text of a request. The shared reading library in `research.sqlite3` holds private notes, `papers/` holds the PDFs and `posts/` the pages of blog posts. All of them live in the Yoomi data folder.
- WSL 2 stores the bundled Linux runtime under `~/.local/share/bluefold` inside the distribution.

The desktop window connects to a local service on `127.0.0.1`. The app keeps its session cookie in memory. Closing the window ends the service it started. A service already running from the terminal remains under the terminal’s control. Detached training jobs can continue after the window closes. To stop training, use **Stop** on the run page.

Back up your project folders before removing a runtime or moving to another computer. Keep the local service address and any URLs containing a session key private.
