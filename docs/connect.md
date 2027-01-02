# Capture an agent run

Open **Home → Agent → Connect an agent**. Run a Python script, [receive OpenTelemetry traces](#receive-traces) or [import a Codex or Claude Code session](eval.md#connect-an-agent).

## Try a refund lookup

The [example](../examples/agent-eval/trace_agent.py) uses a fake model and simulated receipts. From the repository root on macOS, Linux or WSL 2, set up an isolated folder.

```sh
demo=$(mktemp -d)
cp examples/agent-eval/trace_agent.py "$demo/"
uv venv --python 3.12 "$demo/.venv"
uv pip install --python "$demo/.venv/bin/python" 'langgraph==1.3.6' 'langchain-core==1.9.7'
echo "$demo"
```

1. Under **My app**, paste the printed folder path and choose **Detect**. Yoomi reads source and dependency files locally without running or editing the project.
2. Check the destination project, version, interpreter, entry point (`trace_agent.py`) and tracing adapter (**LangGraph / LangChain**). Leave temporary downloads enabled for this example. To see `find_receipt` and its definition line, enable **Show matching function names and lines**.
3. Choose **Run and capture**. In **Calls**, select the failed tool call and its successful retry. **Timing** shows how long each took. In **Workflow**, look for the unvisited branch marked **Not observed**.
4. Choose **Inspect saved run**. The task stays unverified until you supply evidence. Use [**Label task**](eval.md#connect-an-agent) to record expected and observed answers.

## Test and improve a Python function

In a source build on macOS, Linux or WSL 2, choose **My app → Detect → Auto improve**. You can also start from a completed local capture in the same view. A public top-level function must accept one text argument. Sync and async functions can return a nonempty string or a dictionary with `response` and optional `inputTokens`, `outputTokens`, `costUsd`, `toolCalls` and `toolErrors`.

1. Use a new version name. Add 2–12 distinct tasks, including one that should keep passing. Alternatively, select an existing version with 2–12 real exact-answer checks. Simulations, external verdicts, state checks and incomplete answers are excluded.
2. Choose **Review checks** and inspect the interpreter, entry, tasks and expected answers. **Run baseline** runs each input in a fresh process. Only the task is passed to the function. Yoomi compares trimmed text locally and stores the labelled answers in the project for later comparisons.
3. Choose **Review fix request** to inspect the selected file and excerpts from failed tasks and observed answers. Check for private data. The request excludes the separate reference fields and passing examples. **Propose fix** sends it to your selected assistant after approval. The provider may charge for this.
4. Inspect the diff and syntax result. **Apply change** writes the selected file and prepares a fresh preview. If you edited the file yourself, choose **Verify local change**. Choose **Run candidate** to approve execution on the saved inputs. A new failure blocks a positive recommendation even when the total score rises. Review each case and run independent tests.
5. **Undo change** restores the original file only while it still matches the applied edit. Leaving the view or dismissing undo leaves the file on disk. Undo expires after 30 minutes or earlier if evicted.

**Use trusted code only.** Each check starts the project interpreter with a temporary working folder and a limited environment for up to 60 seconds. The process runs with your local permissions and can change files, contact services or incur charges. A stopped or failed batch saves no partial grades. External effects can persist. Duration includes interpreter startup. See the [Python API](api.md#check-a-python-function).

## Run a local project

Choose **Run project** in Project overview, Code or Agent team, or send “Run it” as a standalone request. Home uses the imported local folder. Yoomi looks for startup commands locally and reopens any active run. In Agent team, the composer shows the command and folder before you click **Start project**. Click the command to see other options. No model request is needed.

- Check the command and folder, then choose **Start project**. Use **Custom command** for other programs. For missing Node dependencies, **Review install** offers a separate install action.
- Choose **Run & remember** to reuse this launcher in the current window. Your next explicit run request starts it directly. Open **Run options** to forget it. Changes to detected startup files require a fresh choice. Custom commands, installers, missing dependencies and detected schedulers require a separate decision.
- The process starts in the background. Select its status to see logs and ports, or use the stop button beside it. The task center also opens the logs. **Stop project** stops its process group. The last 32 KiB of output stays local. **Draft question with logs** prepares an editable excerpt after a failure. Inspect it before sending.

Use trusted projects only. Scripts have your local permissions and can read settings, write files and contact external systems. A warning about scheduled jobs is a hint. Other scripts can also trigger external actions. Use one foreground command per folder on macOS, Linux or WSL. Interactive input and programs that detach themselves are unsupported.

## Run a team in Yoomi

Open **Agent team**, describe a goal and choose a trusted Git checkout. For example, ask to lower P95 latency on a fixed workload while preserving every passing response. Select Agent, Inference or Model. Yoomi plans locally. It may suggest one member for a typo, an engineer and reviewer for a performance change, or up to four members for several distinct tasks. Check the proposed split, files, accounts, models and edit permissions. You can use Codex or Claude Code more than once. Asking the first member to refine the plan uses one separate provider request.

Choose **Add member**, then **Add engineer** or **Add reviewer**. Each member works in a separate Git worktree. Added reviewers start with editing turned off.

**Yoomi Manager** is on by default and uses none of the four member slots. Expand a member and select **Review after teammates**. With multiple authors, use **Review work from** to choose whose work that member reviews. Each reviewer starts as soon as the selected authors finish. If everyone is marked for review, everyone starts together. Turn off the manager to keep conversations independent.

**Blind review** is on by default when each reviewer is read-only and reviews at least one member who can edit. Reviewers see the assigned patches without author labels, author reports or previous conversation history. The goal, instructions and shared files can still identify an author. Turn this option off to include reports, especially when reviewing analysis without code changes. Yoomi shares identical patches once per review.

**Allow one fix and recheck** is on by default with blind review. A reviewer can flag a specific input, the expected result and what the changed code would do instead. After all initial reviews finish, each affected author gets one chance to revise their own worktree. Reviewers assigned to those authors check the latest changes once more. Both steps run without tools. Expand unresolved findings in the manager report to see the cases and open the affected changes. A review can miss a problem or misread the code. Verify the result before applying it.

In **Review plan**, expand **Role preparation** to see each member’s skill, sources and exercise. Yoomi picks a built-in skill for each job and matches up to two short references to the goal, assignment and selected paths. Planning stays local. No skill installation or MCP setup is needed.

**Include project metrics** is on by default. Yoomi prepares read-only [MCP summaries](lab-tools.md#give-an-assistant-read-only-access) for the current project and workspace. It also picks up to two related observations from earlier team experiments in this repository. Raw logs, case names, commands and private notes stay out of these automatic summaries. Turn this option off to omit both sources. Files, notes and evidence you explicitly select are separate. Changing a role name cannot grant command or edit access.

After **Start team**, each assigned model first handles a public case with no project data or tools. Yoomi checks three requirements, the decision and the next action. All five must be correct. Cases use [CLI assistant results](../site/assets/cli-study.json), [vLLM measurements](../site/assets/runs/vllm.json), [Banking77 practice results](../site/assets/runs/banking77.json) or the [window scripts](../ui/package.json). A pass is a narrow check. You still need to verify the proposed change. See the score under **Plan**. A failed check withholds that assignment. Retry explicitly or start a new plan with another model.

Check the [maximum provider requests](api.md#managed-teams) before starting. With one author, one reviewer, a manager and file tools off, the first round uses up to three role checks and three work requests. A fix and recheck can bring the total to eight. Later turns reuse passing checks for the same role in this team. A single-member team checks the manager only if you ask it a question. Provider charges vary by request.

After each comparison, Yoomi updates local project memory. The next plan can retrieve a successful setting, a regression or a failed trial. A single observation remains distinct from a confirmed gain. Forgetting a lesson removes it from future plans. An existing team keeps the context you approved.

**Manager** shows progress, links to pending command decisions and presents one recommendation. A one-member team uses that member’s reply. Larger teams make one additional read-only request to the first member’s account and model with all reports and shared-file changes. **Ask manager** sends a question about this saved report to the same model. **Run team** sends a new instruction to all members with the same assignments and permissions. Both actions can incur provider charges.

Choose **Verify** next to a candidate to compare the original and proposed versions. Review the command before running it. The latest result for the current patch appears here. **Use results** puts a question and aggregate metrics into an editable draft. You choose whether to send it to the manager or the team. **Saved to memory** opens the recorded evidence. The manager cannot approve commands, apply patches or start another round on its own.

**Matched** means the case IDs agree, at least one candidate case passed, and no previous pass or reported accuracy was lost. This alone cannot establish an improvement. If both runs omit the workload ID, Yoomi can still match cases. Confirm the same inputs and load before comparing speed.

Select a member to see its tools, conversation and worktree. Sending a private instruction during a managed stage ends automatic coordination of that round. Members already running can finish. Direct messages stay in that member’s conversation. If only the summary fails, **Retry report** uses the saved results without repeating the assignments.

Click the model beside a member's name. Pick **Codex** or **Claude Code**, then choose a model. **Default** follows that agent's settings. You can also search by name or enter a model ID. Press Escape to leave the current selection unchanged.

Expand a member to edit their assignment, account, reasoning effort and permissions. Changing accounts resets the model and effort to that account's defaults. Expand **Shared files** to change which files the team receives.

For a quick explanation, choose **Ask project** in the project menu or on the project overview. During a task, choose **Ask** beside the conversation. Review the proposed files and select a provider. Click a citation to read that line in the reviewed snapshot. Your question runs separately from the current assignment.

To investigate a slow GPU, enter “Why is my model slow on this GPU?” in **Ask Yoomi** or **Agent team**. Choose **Measure on GPU** and review a connection in **Live monitor**. Once readings arrive, choose **Open team workspace**. You can also start from **Experiment** in a GPU or training investigation. Review the frozen readings, missing metrics and source folder. Monitoring continues in the background. Open **Timeline** to inspect steps or use **Task center** in the title bar to return to a pending approval. After edits, choose **Test both versions**. If the agent suggests a check, inspect the command, review the patch and approve both runs. You can also enter your own command. [Report named cases and measurements](api.md#reviewing-matched-checks) to see gains and regressions together. Check **Memory** before trying another change.

In Home, press Enter to send a plain question to the active agent or follow up with the same context. Choose **Preview** to inspect the full request. A different destination, new attachment or change to the available tools brings back review.

The official command-line tools must be installed and authorized. You can close their windows. Starting a team sends the goal, each assignment and the selected context to the respective workers. Each worker starts from the same commit. Existing local edits stay in your original folder. Agents return proposed text replacements in selected files. Yoomi checks them and edits each private Git worktree.

**Use tools** is optional for each assignment. You can also turn it on or off beside **Send** when the worker and queue are idle. Your choice carries over to later turns for that worker. With tools off, the agent receives the selected source text in one request. With tools on, the agent starts with the selected filenames and can search those files or read individual files on demand. Each tool call starts another provider request. The plan suggests two, four or eight calls depending on the assignment. Adjust **Calls per turn** before starting. For larger projects, approve additional read-only references to follow imports, locate definitions and search beyond the files selected for edits. Each request can incur charges.

For startup help, ask “How do I run this project?” in **Agent team**. Yoomi looks for manifests, startup scripts and entry points at the team’s commit. If an existing task is missing these files, **Share startup files?** lets you inspect the additional read-only files. **Share and send** includes them for this turn only. **Cancel** keeps the draft. The agent can explain the commands and flag side effects. Use **Run project** for servers in the original folder. Team checks use temporary checkouts and stop after three minutes.

Try asking “Find the batch setting, read the file and check that the configured value is four.” Expand **Search** for matching lines. Choose a matching line to open **Files** and highlight the text. If it has changed, Yoomi shows the current file with a notice. A worker with **Allow edits** can also propose a local check. On a later turn with an existing patch, ask it to compare the original commit and the patched version. Proposed edits in a final reply have not been tested by earlier checks.

Inspect the command in the conversation and expand **Review patch** for changes. Choose **Run once** or **Allow for task**. The latter reuses permission for the exact command and patch on this worker. Expand the task details and choose **Reset permissions** to revoke saved checks. The shell has your local permissions, including access outside the disposable Git checkout. Approve only commands and code you trust. **Decline** or let the five-minute timer expire to skip the command and get a final response. **Stop** interrupts the turn and clears its queue. Live output stays on this device. The agent receives exit codes and elapsed time. A successful exit alone does not prove that the change fixed the problem.

Select a role to switch agents. With a role focused, use the arrow keys to move between agents. Hover or focus for the account and current activity. In narrow windows, open the current role to see the team. **Review** jumps to a pending command without approving it. **Regression** flags a measured loss on the current patch.

Open **Conversation** to follow each worker. **Activity** lists the files Yoomi checked, the stages reported by the provider and the checks on the reply. Expand the first step to see approved filenames. Choose one to open it in **Files**. **Changed this turn** lists files Yoomi updated for that reply. Each link opens the current worktree version. Save or discard any edits in the open file before switching. A long reply keeps the current step in view. Select it to jump back to the activity log. Expand a past turn to inspect its steps or choose **Review changes** to inspect the current diff.

**First text** measures the wait for readable reply text. **Message tokens** covers one provider message, while **Turn tokens** covers the full turn when the provider reports it. After 30 seconds without progress, Yoomi shows how long the turn has been quiet. **Local worker responding** means the local process is still checking for updates. The provider can remain quiet during that time. When a provider announces a retry, Activity shows the reported reason, attempt count and delay when available. Once the countdown ends, the next provider event determines the status. If the connection to Yoomi drops, you can continue typing in the open conversation. Yoomi refreshes automatically, or you can choose **Retry now**.

Select text in a completed response and choose **Reply** to attach a short quote. Without a selection, Yoomi quotes the beginning of the reply. Choose the quote to return to the source or press Escape in the composer to remove it. The quote and your text share a 4,000-character limit. You can copy completed code blocks separately.

Use **Steer** for a live correction when available, or **Queue** to send another request after a successful turn. A steer appears in the conversation immediately. Its timer tracks delivery independently of the running turn. **Confirmed** means the CLI acknowledged the instruction. Claude Code may finish the current response first. If delivery remains unconfirmed when the turn ends, check the reply before choosing **Restore to draft**. This puts the instruction into an empty composer. You decide whether to send it again.

Press Enter to send an ordinary follow-up with the same approved context. Shift+Enter adds a line. During a turn, Cmd/Ctrl+Enter queues a message and Cmd/Ctrl+Shift+Enter steers when available. **Preview** shows the message and files. Expand the activity row for timing and tokens. **Resume** continues the task. Yoomi asks for review when sharing changed files, including teammate results, changing tool access or handling queued messages. New shell commands and changed patches require approval. If a local receipt is missing, **Check status** reads the latest conversation without resending anything.

Above the composer, expand a queued message to read it or use the arrows to reorder it. **Steer now** moves one message into the current turn. **Pause queue** keeps the current turn running. Choosing the pencil also pauses the queue so the worker cannot send the original while you edit. Saving or cancelling leaves the queue paused, even if you reopen Yoomi. Unsaved text stays in the open window only.

Choose **Resume queue** while the worker is active to restore automatic dispatch after a successful turn. Once the worker is idle, **Review next** lets you start the first queued message directly. Review the files and remaining queue before choosing **Send next**. **Pause** interrupts the current turn. **Stop & clear queue** discards pending follow-ups.

A paused turn can restart using saved messages and files. Closing the Yoomi window leaves active jobs running while the computer stays on. Returning to the project reopens saved goals. A failed request waits for you to retry.

With the manager turned off, you can compare two implementations manually. Open a reviewer's conversation and choose **Results**. Select both engineers once they finish, type a question and choose **Review**. Expand each name to see the report and diff. Sending shares the selected results with this reviewer for one turn. It leaves the worktrees separate.

Use **Terminal** for local checks. **Compare versions** runs the same command on clean copies of the original commit and the proposed patch. Pick a reproducible test and review its output. On your next goal in this project and checkout, expand **Previous checks** to reuse a command after reviewing its earlier result. A passing exit code alone cannot prove a speed or quality improvement. Shell commands have your local permissions and can affect files outside the worktree. Output remains in the local session. Look at **Changes** before applying the diff. Undo works while the applied files and base revision still match. Delete a team only when you no longer need its local history, pending files and undo action.

### From a finding to a repeatable result

Choose **Plan with team** from a reading selection, an agent trace, a benchmark or a training result. The goal is editable. In **Project evidence**, review the source summary and add any other relevant records. **Project memory** lets you include a few earlier results. Check the exact text in the preview before sending.

In **Optimize**, choose a numeric setting such as `max_retries` and enter alternatives. Give Yoomi a repeatable command for this project, such as `python3 evaluate.py`. The command must finish with exit code 0 even if some cases fail. It can print diagnostics before its final JSON line.

```json
{"p95_ms":145,"cases":{"correct_route":true,"timeout":false}}
```

Use stable case IDs and identical inputs. Failures to run or parse a check can use the shared retry allowance. A valid regression stays recorded. The assigned agent can choose the next value using aggregate measurements, or Yoomi can search locally. Commands run with your permissions. A time limit cannot cap charges from an external service. Use local checks or configure separate spending limits.

The best value of the search may only have been lucky. So Yoomi runs it and the current value three more times each, taking turns. Every new run of the value must beat every new run of the current one, with no lost pass. A value that changes nothing passes this in at most one of 20 experiments. Leave time for these six runs in the limit, and review them before keeping a value. Variable workloads still need representative samples. **Memory** keeps results and notes after team deletion. Share a confirmed method to offer its direction as a hypothesis to another project on this device. The receiving project needs its own baseline and verification.

## Edit code with an agent

In a source build on macOS, Linux or WSL 2, open **Code** in **Agent**, **Inference** or **Post-training**. For kernel and training changes, see [Code experiments](#code-experiments). Choose a local source folder, with or without Git. If you have already detected your app, choose **Edit code** to use that folder. Starting from a saved change plan fills in the request for you.

1. Click a filename to read it locally. Use **Find in file** or Cmd/Ctrl+F to search the open file. Attach files with their checkboxes, the paperclip, or by typing `@` in your message. Select up to eight existing UTF-8 files, 128 KiB combined. A source folder can be separate from the Yoomi project where you keep evaluations.
2. Describe the fix. For example, “When both lookups fail, return unknown. Keep the status from a valid receipt.”
3. Choose **Preview request** or press Cmd/Ctrl+Enter. Check the selected files for credentials, private data and anything you do not want to send. Approve the request for your chosen agent and select **Send to agent**. The provider receives your instructions, relative filenames and the selected contents. It may charge for this request.
4. Open **Changes** to inspect each diff. Drag the divider to widen the panel for a side-by-side view. Hover over a line and select its comment button, then **Add to request**. Edit or remove queued comments in the composer. To refine the draft, preview the comments and any new instructions together. The agent sees the current draft and up to five prior requests. **Discard** leaves the source alone. **Apply changes** writes the reviewed files after checking that the inputs still match.
5. Use [Check draft](research.md#check-a-code-change) before applying to compare syntax and optionally run selected tests in Docker. Rerun your agent on the same inputs. Choose **Verify change** to compare results. Applying a draft does not execute your project or mark a test as passed.

**Undo changes** restores the edited files only if they have not changed since the write. Keep a backup or use version control. Yoomi replaces files individually and attempts to roll back failures. A multi-file write can fail partway through. File mode is preserved, but extended attributes and custom access lists may be lost.

Use **New task** (+) to start a separate conversation in the same folder. The folder menu can open another folder in a new task. Each project and workspace keeps its own tasks in this window. Tasks that point to the same folder share the files on disk. If another task changes a selected file, review its new contents and request a fresh draft.

Closing a task removes its conversation and undo action. Reloading or closing the window clears all tasks. Draft and undo handles expire after 30 minutes and can be evicted earlier. For the programmatic workflow see [Editing project code](api.md#editing-project-code).

## Code experiments

Open **Code** to start with a source folder. To compare measurements in the same task, start from a capture or a training report instead.

| Entry point | Suggested files | Check after applying |
| --- | --- | --- |
| **Inference → Live monitor → Edit kernel** | CUDA source and header, Triton kernel, launch wrapper, reference test | [Compare the same Nsight Compute launch](kernel-profiling.md#compare-a-kernel-change), check reference outputs and measure unprofiled latency |
| **Inference → Live monitor → Edit benchmark** or **Edit launch config** | Serving settings, launcher, benchmark driver | Deploy the candidate separately. Compare prepared endpoints at fixed request mix, output limits and quality targets |
| **Post-training → Watch → Edit training code** | Training script, recipe, loader or loss | [Compare candidate logs](post-training.md#compare-a-training-code-change), then review paired practice answers |
| **Post-training → Inspect rollouts → Edit reward code** | Reward function and deterministic tests | Replay the same prompts and inspect the new groups. Check quality on fresh practice examples |

A diagnosis fills in an editable request with a proposed experiment. Review the measurements and controls before sending. Imported CSVs, original kernel names, raw logs and rollout text stay out of the generated request. Files you attach are sent in full after approval. Simulated examples are labeled and cannot serve as measured baselines.

Work on a local source checkout, even when the GPU runs elsewhere. Applying a patch only edits the reviewed files. Build, deploy or run the candidate separately on the intended device. **Check draft** checks Python and JSON syntax. It cannot compile CUDA, execute Triton or verify model quality. Keep the task open to compare measurements or undo the edit. The comparisons are temporary and never mark a change as verified.

## Run your own script

Install your app's dependencies first. Yoomi looks for Python in `.venv` or `venv` before checking the system path and its own runtime. Detection checks up to 192 files (6 MiB total). For a partial scan, choose a smaller folder or enter the full script path.

**Review next run** scans the project again and asks you to check the new plan. Local names are optional hints matched against unique function definitions in the entry script. They disappear when you leave the view. Neither names nor line numbers go into the saved trace.

For help picking an entry and adapter, choose **Ask my agent**. Review the frameworks, tracing libraries and numbered candidates before choosing **Suggest a connection**. The request excludes code, filenames and paths. Each launch needs separate approval.

| Tracing | What you can see |
| --- | --- |
| LangGraph / LangChain | OpenInference calls and, when available, the first compiled LangGraph workflow with up to 100 nodes and 300 edges |
| OpenAI Agents SDK | Spans emitted by the SDK's tracing processor |
| OpenTelemetry SDK | Spans created by your Python app |
| Python process only | Duration and exit status |

**Run only trusted code.** The script runs as you without arguments or interactive input. It can read credentials, change files, incur charges and send data to existing providers. With downloads enabled, uv installs missing tracing packages in a temporary folder. Yoomi saves available steps when the run ends (five minutes and 2,000 steps maximum). **Stop capture** cannot undo side effects.

## Receive traces

1. Choose **Receive traces → Start receiver**. Keep the temporary write key private. Only one capture can run per Yoomi service.
2. Apply the displayed settings to an instrumented app or collector on this computer, including Node.js apps. In a POSIX shell, prefix each assignment with `export`. The temporary endpoint `http://127.0.0.1:<port>/v1/traces` accepts uncompressed OTLP/HTTP JSON and, when shown, Protobuf.
3. Run a task and flush the exporter. The preview shows the most recently updated trace as completed spans arrive. Choose **Finish and save** to save all received traces. The receiver also finishes after 10 idle minutes or one hour.

Filter sensitive fields before exporting. Raw spans can remain in memory until the receiver closes. Keep requests within 2 MiB and each capture within 16 MiB, 100 traces and 5,000 spans.

Both modes save structural evidence in the local project, including call relationships, timing, status and available token counts. Yoomi excludes raw prompts, answers, tool names and arguments from these saved traces. [Automate captures with the Python API](api.md#automatic-agent-connections).
