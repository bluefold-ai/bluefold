# Changes

## 0.2.22

**Trace a result back to the evidence. Test the next change on your own workload.**

- **[Follow the evidence](docs/research.md#investigate-selected-passages).** Select passages from papers or posts. Check each citation, then choose **Apply** or **Reproduce** to draft a test for your project.
- **[Investigate a saved run](docs/desktop.md#review-training-and-evaluation-results).** Review inference benchmarks, training signals or regression results. Approve what the agent can read, inspect each check and resume an interrupted investigation within its original budget. Starting a new run requires a separate decision.
- **[Check your team](docs/connect.md#run-a-team-in-yoomi).** Review each role, its project evidence and its request limit. Each assigned model must pass a public practice case before it works on your project.
- **[Choose who handles a task](docs/desktop.md#evaluate-routing).** Home remembers the agent, model and account for each chat. Sign in with ChatGPT or use an existing connection. Compare automatic routing with fixed models and shuffled assignments on 48 recorded tasks or your own cases.
- **[Follow a request down to CUDA](https://yoomi-labs.github.io/yoomi/#cuda-profile).** Replay a T4 investigation from throughput and first-token latency to the tensor copies in attention. Check the results of a second experiment with grouped queries.
- **Import training logs** with mixed-case extensions or JSON Lines in a `.json` file.

**[Install the full desktop update](docs/desktop.md#updating-yoomi)** for the new sign-in dependencies. Save your work, stop local training and quit Yoomi first.

## 0.2.21

**Import training logs without renaming the step column.**

- **Training logs.** Yoomi now recognizes headers such as `STEP` and `Global_Step` when importing a metrics table. Existing matches still take priority, and custom metric names keep their original spelling.
- **Background tasks.** Workers now remove temporary requests and command output before reporting completion. If a file cannot be removed, the task status names it and preserves the original result.
- **Website.** [Replay a recorded vLLM benchmark](https://yoomi-labs.github.io/yoomi/#batch-check) and change the throughput and latency targets to see why a 49% throughput gain missed the original requirements. The replay runs in your browser without a GPU or an account.

## 0.2.19

**Give Yoomi a goal and review the team's work in one place.**

- **Plan the team.** Yoomi suggests one to four members based on the work you describe. Choose models, assign reviewers to specific engineers and see the maximum number of automatic requests before you start.
- **Start reviews as changes arrive.** Each reviewer waits only for their own assignments. Blind review shows anonymous patches without the authors' conclusions. With automatic repair enabled, a concrete counterexample goes back to the original engineer once. Affected reviewers check the result again. Expand unresolved findings to inspect the case and open the changes.
- **Verify the result.** The manager keeps disagreements visible and links to separate checks. Review alone cannot establish a performance gain. Compare recorded versions from the desktop, save a report for a pull request and see when experiments reuse validation inputs.
- **Run a trusted local project from chat.** Choose a detected command, follow its output and ports, and stop it from Yoomi. Routine follow-ups take fewer clicks. Background work stays in Task center, and long replies stay inside the conversation.

Install this application patch from **Settings → Updates → Check for updates** on Yoomi 0.2.15 or newer.

## 0.2.18

**Follow an agent’s review of your project step by step.**

- **[Watch the review as it happens](docs/project-overview.md#ask-an-agent-for-a-review).** The project page lists each step, and findings, the proposed experiment and its verification appear as the agent writes them. Claude Code also reports an estimate of its reasoning tokens. Choose **Stop** to end a request, or visit other pages while it runs.
- **Get findings about your code structure.** The agent now sees your frameworks, the files with the most connections, how long they are and what they import. Earlier reviews of ordinary projects had little more than component counts to work with. Numbers replace file names, no source code is included, and you approve the exact text before Yoomi sends it.

Choose **Rescan** once on projects you imported before this update to include these details.

In the [browser experiment](https://yoomi-labs.github.io/yoomi/community/), you can now switch the voting order and see which answer changes.

## 0.2.17

**Check whether a better score translates into more completed tasks.**

- **[Protect working answers](docs/api.md#optimize-against-multiple-references).** Compare routing rules and trained models against several baselines in Python. Reject changes that lose a previously correct answer and count the cost of every review, even when the answer stays the same.
- **[Find gaps in your examples](docs/api.md#acquire-verified-data-for-missing-decisions).** See which actions lack training data and which errors you cannot reproduce on development cases. Choose examples within a budget and verify what each action does before using it.
- **[Test on fresh workflows](docs/api.md#optimize-against-multiple-references).** Record predictions before grading and keep a local record of cases already used. Check whether the candidate completes more groups of related tasks within your cost limit.

In our [CLI Assistant study](https://github.com/yoomi-labs/yoomi/tree/v0.2.17/examples/improvement#acquire-data-and-make-a-stop-decision), extra training examples raised the development score from 94 to 100 correct answers out of 115. On 22 new synthetic requests, all five policies gave the same answers. Each completed 7 of 16 workflow groups. We kept the existing router.

## 0.2.16

**Keep held-out examples out of training.**

- **Check the source columns.** Yoomi stops if a CSV or TSV header repeats a column name. Previously the last column could silently replace an answer or a split label.
- **Check split labels before a run.** When you supply separate files, Yoomi rejects recognized labels that disagree with the file's role. This also applies when you add test questions later. See the [data checks](docs/post-training.md).
- **Read more training data.** Import math datasets with `problem` and `solution` while keeping an explicit `answer` first. CSV fields now accept up to 4,194,304 characters. For JSON Lines syntax errors, `split` and `check` report the line in the file.
- **Read logs and questions.** Find verl experiment logs inside folders. Use UTF-8 question files with a byte order mark in `yoomi ask --file` and `yoomi tokens --file`.

If an earlier import had duplicate headers or conflicting split labels, check the original files. Correct them and import again before relying on the evaluation. This update leaves existing runs unchanged.

Two fixes shipped in 0.2.15 but were missing from its notes. Ollama instructions now account for a missing system prompt in the Modelfile ([#25](https://github.com/yoomi-labs/yoomi/pull/25)), and `yoomi log` keeps the first step of JSON Lines logs with a UTF-8 byte order mark ([#29](https://github.com/yoomi-labs/yoomi/pull/29)).

## 0.2.15

**Ask why a model is slow, then check whether the fix holds up.**

- **[Investigate a slow GPU](docs/connect.md).** Ask “Why is my model slow on this GPU?” on Home and choose **Measure on GPU**. Take a snapshot of latency, throughput and GPU readings into the team workspace. Review missing measurements and inspect the source while monitoring continues.
- **Follow the work.** Use **Timeline** to see tool calls, elapsed time and pending approvals. Ask a separate question about the project and open the cited source lines without interrupting a running task. Return to an approval from **Task center**.
- **[Test both versions](docs/api.md#reviewing-matched-checks).** Review the patch and command before running them against the baseline and candidate. With matching cases and reported metrics, see when a faster result loses a passing case or reduces accuracy. Review the comparison in project memory before the next experiment.
- **Import more datasets.** The split command now accepts semicolon-separated CSV files and recognizes capitalized column names. JSON Lines imports handle additional Unicode separators inside text.

On Yoomi 0.2.6 or later, open **Settings → Updates**. On 0.2.5 or Bluefold, quit the app and [install Yoomi manually once](docs/desktop.md#updating-yoomi). Keep your project folders.

The macOS app is ad hoc signed and has no Apple notarization. The Windows installer is unsigned.

## 0.2.14

**Map your project and test which requests need a second model.**

- **[Read code beside a project map](docs/project-overview.md).** Choose **Home → Import project** to inspect a local folder, public GitHub repository, remote folder or running service. Follow a workflow branch or function call to the source line that explains it.
- **[Run goal-based experiments](docs/desktop.md#goal-based-experiments).** Replay saved predictions or train a text classifier. Set a trial budget and protect existing passes. Yoomi can propose new candidates from development errors, check whether past experience applies and try other approaches when progress stalls. You can also [run a trusted Python trainer](docs/desktop.md#project-python-trainers).
- **[Decide when to rerank](docs/desktop.md#route-requests).** Compare fast answers with a second model under a call limit. Inspect missed fixes, rejected changes and answers missing from the shortlist. Desktop replay uses recorded predictions and makes no model calls.

In our [CLI Assistant study](https://github.com/yoomi-labs/yoomi/tree/v0.2.14/examples/improvement#check-confidence-when-evidence-is-scarce), the router answered 105 of 114 new synthetic requests correctly with 42 reranker calls. It missed two required fixes, so Yoomi blocked the policy. The default assistant is unchanged.

On Yoomi 0.2.6 or later, open **Settings → Updates**. Version 0.2.13 can update in place. On 0.2.5 or Bluefold, quit the app and [install Yoomi manually once](docs/desktop.md#updating-yoomi). Keep your project folders.

The macOS app is ad hoc signed and has no Apple notarization. The Windows installer is unsigned.

## 0.2.13

**Hear about new versions within the hour.** Automatic checks used to wait a full day after every check, even one you started yourself or one that failed offline. New releases could go unnoticed.

- **Catch up sooner.** With automatic checks on, Yoomi looks for a new version shortly after each launch, about every hour while open and after your computer wakes. If GitHub can’t be reached, it tries again after two minutes.
- **See when Yoomi last checked.** **Settings → Updates** shows the last successful check and tells you when GitHub is out of reach.
- **Have updates ready to install.** Turn on **Download app updates automatically** to fetch [application updates](docs/desktop.md#automatic-checks) of a few megabytes in the background. This is off by default. You still choose when to restart.

**This release needs the full desktop installer once.** On Yoomi 0.2.6 or later, save your work, stop local training and open **Settings → Updates**. Choose **Download**, open the installer and finish the steps in your operating system. On 0.2.5 or Bluefold, quit the app and [install Yoomi manually once](docs/desktop.md#updating-yoomi). Keep your project folders.

The macOS app is ad hoc signed and has no Apple notarization. The Windows installer is unsigned.

## 0.2.12

**Check whether a change meets your goal on fresh cases before you adopt it.** See which answers improved, which regressed and whether the change stayed within your limits.

- **Test short-label fixes on desktop.** Open [Regression → Auto improve](docs/desktop-classifier.md) to replay rules on saved answers or train a local classifier. Review accuracy and prediction time on separate requests. Your agent stays unchanged. The CLI supports rule replay with `yoomi auto-improve`.
- **Run your own experiments in Python.** Give [`yoomi.experiment.run`](https://github.com/yoomi-labs/yoomi/tree/v0.2.12/examples/improvement#start-with-a-predictor) a `Goal` and a trial budget. Mark cases that must pass, propose changes from development results and check the winner once on separate data.
- **Choose what to try first.** Optional [Python history](https://github.com/yoomi-labs/yoomi/tree/v0.2.12/examples/transfer) lets you preview how comparable projects would reorder your trials. Version 1 summaries stay in the file but no longer influence ranking. Desktop [strategy history](docs/experiment-memory.md#classifier-research) is separate.
- **[Replay three experiments offline](https://github.com/yoomi-labs/yoomi/tree/v0.2.12/examples/improvement#run-the-cross-workload-check).** Compare agent recovery policies, six training runs and two cache sizes. In follow-up tests, history led to a faster warm cache. The suggested retry policy exceeded its call limit and neither training change qualified.

On Yoomi 0.2.6 or later, open **Settings → Updates**. On 0.2.5 or Bluefold, quit the app and [install Yoomi manually once](docs/desktop.md#updating-yoomi). Keep your project folders.

The macOS app is ad hoc signed and has no Apple notarization. The Windows installer is unsigned.

## 0.2.11

**Work on multiple questions in Ask Yoomi and track which fixes survive the next experiment.**

- **Keep chats running side by side.** Preview attached logs and images before sending, branch from a saved reply and save a draft for later. Saved drafts stay on this device without encryption.
- **Retest old failures first.** The [regression memory API](docs/experiment-memory.md) builds a queue of unresolved cases, previous fixes and passing controls.
- **Replay the CLI assistant study.** The [source example](https://github.com/yoomi-labs/yoomi/tree/v0.2.11/examples/inference/docs-assistant/model-study) improved from 61 to 84 correct on 96 new questions. One regression blocked adoption. The classifier remains experimental.
- **Check the strength of a training result.** Yoomi flags when too few practice answers are wrong to show a clear gain.

On Yoomi 0.2.6 or later, open **Settings → Updates**. On 0.2.5 or Bluefold, quit the app and [install Yoomi manually once](docs/desktop.md#updating-yoomi). Keep your project folders.

The macOS app is ad hoc signed and has no Apple notarization. The Windows installer is unsigned.

## 0.2.10

**Read answers as they arrive and pick up a conversation where you left off.** Open Ask Yoomi on Home to try it with a training run or an inference benchmark.

- **Stream replies.** Supported agents show the answer as they generate it. Yoomi waits for the complete response before running a local check. If your provider rejects streaming, turn it off when reviewing a retry.
- **Return to an experiment.** Search, rename and reopen chats in History. Each project has its own history. Switching modules keeps your draft and queued questions in memory.
- **Choose what to save.** By default, Yoomi keeps the last 100 completed turns per chat, including attached results, on this device without application-level encryption. Turn off saving in the first preview for a temporary chat. Each follow-up includes up to three previous turns for review.
- **Ask about a detail.** Select a passage to quote it, jump to a previous question or edit a queued follow-up while keeping your current draft.

On Yoomi 0.2.6 or later, open **Settings → Updates**. On 0.2.5 or Bluefold, quit the app and [install Yoomi manually once](docs/desktop.md#updating-yoomi). Keep your project folders.

The macOS app is ad hoc signed and has no Apple notarization. The Windows installer is unsigned.

## 0.2.9

**A visual refresh for Home and the [Yoomi website](https://yoomi-labs.github.io/yoomi/).** This release keeps the same workflows, shortcuts and settings.

- **Home.** The Ask Yoomi title lines up with the message field. Quieter icons and a lighter selection treatment make the active workspace easier to spot.
- **Desktop.** Primary actions stand out from secondary controls in dark mode. The colors used for charts and warnings are unchanged.
- **Website.** The download link takes priority over secondary actions. The product tour uses simpler screenshot frames and keeps all six topics in two rows on small screens.

On Yoomi 0.2.6 or later, open **Settings → Updates**. On 0.2.5 or Bluefold, quit the app and [install Yoomi manually once](docs/desktop.md#updating-yoomi). Keep your project folders.

The macOS app is ad hoc signed and has no Apple notarization. The Windows installer is unsigned.

## 0.2.8

**Ask Yoomi about a training run or benchmark from Home.** Type `@` to attach results or `/` to try a starter question. For example, choose `/lora` to compare two simulated runs. Review the measurements and choose what to send to your agent.

- **Check the answer.** See the agent’s recommendation alongside a separate local check. Inspect a regression, compare concurrency levels or review a proposed training recipe before starting a job.
- **Keep writing while you wait.** Queue up to five follow-ups, edit them and send each one when ready. Stop or retry a request without losing the next draft. A remote provider may continue processing a stopped request.
- **Find the right tool.** Expand Post-training, Inference, Agent or Research below the chat box. Open recent experiments when you need them.

[Using Ask Yoomi](docs/desktop.md#ask-yoomi) · On Windows, choose **Yoomi → Restart with WSL 2** for chat.

On Yoomi 0.2.6 or later, open **Settings → Updates**. On 0.2.5 or Bluefold, quit the app and [install Yoomi manually once](docs/desktop.md#updating-yoomi). Keep your project folders.

The macOS app is ad hoc signed and has no Apple notarization. The Windows installer is unsigned.

## 0.2.7

**Start with post-training or inference.** The new home screen puts offline examples, GPU profiling and saved experiments within reach. Your saved workspace stays selected, and the Agent workspace remains available.

- **Compare training runs.** Inspect answers that improved or regressed, review the evidence with an agent and preview a proposed follow-up trial.
- **Trace inference delays.** Open Inference flow to follow tokens through prefill and decoding, inspect GPU memory use and connect operations to kernel activity.
- **Track background work.** Check the notification inbox for task updates and local messages. Automatic checks for official announcements are opt-in.

On Yoomi 0.2.6, open **Settings → Updates**. On 0.2.5 or Bluefold, finish local runs, quit the app and [install Yoomi manually once](docs/desktop.md#updating-yoomi). Keep your existing project folders.

The macOS app is ad hoc signed and has no Apple notarization. The Windows installer is unsigned.

## 0.2.6

**Yoomi has moved.** This release points the desktop updater, help links and command-line tools to the new repository and website.

If you use Yoomi 0.2.5 or Bluefold, finish local runs, quit the app and [install this release manually once](docs/desktop.md#updating-yoomi). Earlier installers still check the old address. Projects, settings and the update verification key stay the same.

The macOS app is ad hoc signed and has no Apple notarization. The Windows installer is unsigned.

## 0.2.5

**Bluefold is now Yoomi.** Install the full desktop app once on macOS, Windows or Linux. The Bluefold updater cannot install the renamed packages. Finish any local runs, quit Bluefold and [install Yoomi](docs/desktop.md#updating-yoomi). Keep your projects and settings in place.

- **Investigate inference changes.** Compare replies, trace slow requests and test a new concurrency level on the same cases. Try the offline example with simulated traffic.
- **Test a research idea in your project.** Find a passage that addresses a measured problem, preview a change and check its effect against the original result.
- **Review work with an agent team.** Connect project evidence to experiments and keep lessons from verified changes.
- **Choose a reading background.** Yoomi remembers your preference for articles, papers and PDFs.
- **Use Yoomi in your terminal.** The wheel includes the `yoomi` command and Python API. Existing scripts using `bluefold` continue to work. [CLI installation](docs/desktop.md#command-line)

The macOS app is ad hoc signed and has no Apple notarization. The Windows installer is unsigned.

## 0.2.4

- **Ask about the open paper or post.** The [reading assistant](docs/research.md) includes the title and available abstract or summary. Summarizing an open blog post also draws on the article itself. Preview or remove the context before sending, or select a passage to focus on it.
- **Ask about the page in front of you.** In a PDF, ask “What does this page show?” or name a page. Follow the page links under the answer to check the source.
- **Read technical posts more comfortably.** Headings, lists, captions and inline icons follow your reading settings. Short posts with a figure and caption now open in the reader.
- **Inspect charts without losing your place.** Zoom in several steps, drag to pan, and press **0** to fit or **Esc** to return. Long screenshots start at the top when enlarged.

## 0.2.3

- **Sign in to Claude Code from Bluefold.** Start browser authorization in **Agents**. Bluefold rechecks your account when you return and retries temporary failures without asking you to sign in again.
- **Ask about what you read.** Chat directly with the [reading assistant](docs/research.md) or select a passage across PDF pages. View figures in the text of supported arXiv papers and use **Show in source** to return to a quote.
- **Find models by partial name.** Search for a model family such as Qwen and press **Tab** to accept a suggestion.
- **Plan and compare training runs.** [Prepare mixed datasets](docs/training-preparation.md), review a proposed run and compare it with earlier experiments. See which examples improved or regressed in [experiment memory](docs/experiment-memory.md).
- **Investigate slow inference.** Compare benchmarks, review GPU activity and inspect [kernel profiles](docs/kernel-profiling.md) before testing a change.

On 0.2.1 or 0.2.2, open **Settings → Updates**, choose **Download** and restart when ready. For older versions, see [desktop updates](docs/desktop.md#updating-bluefold).

## 0.2.2

- **Switch Claude Code and Codex accounts.** [Add accounts](docs/reference.md#switch-accounts) in **Agents** and choose one beside a request. Turn on automatic switching to use another signed-in account for new requests when you hit a usage limit. Bluefold keeps running jobs on their original account and never resends a failed request automatically.
- **Steer a reply in progress.** In **Code** and the **Research** reading assistant, [send a follow-up](docs/reference.md#steer-a-running-request) with **Steer** when supported, or choose **Queue** to keep it as a draft.
- **Check Claude Code sign-in.** Bluefold rechecks the active CLI profile when you return from signing in. An inconclusive check no longer asks you to sign in again.
- **Read with Gemini CLI.** Bluefold now works with Gemini CLI 0.16.0. If a request fails, the reader explains what happened and offers a next step, such as retrying or changing agents, without losing the selected passage.

## 0.2.1

- **Test a method from a paper or blog.** Select a passage, choose [Plan experiment](docs/research.md#test-a-method-you-read-about) and link a failed case. Start with a local draft or ask an agent to adapt the method. Verify the change on the original tasks and keep the source with your decision.
- **Read two sources side by side.** Use the wider reader, enter focus mode or compare papers and posts. Preview citations and return to your place after following a link.
- **Ask about a passage.** Select text to open the reading assistant. Review a translation alongside the original, highlight key passages and save useful answers with your notes.
- **Catch regressions behind a higher score.** A numerical goal for a reading experiment requires the selected case to pass and every earlier pass to hold. Bluefold flags changes to the saved baseline.

This release requires a [full desktop update](docs/desktop.md#updating-bluefold). Save your work and stop local training before installing. After this upgrade, compatible application updates can use a smaller signed download.

## 0.2.0

- **Choose an agent for each task.** Switch the reviewer, model or effort beside the request. Choose **Set as default** to reuse that choice.
- **Check usage without leaving your work.** Click the gauge beside **Settings** for plan limits and reset times. Open project costs or request history when needed.
- **Review changes in Code.** Inspect edits to selected project files line by line and verify the result.
- **Compare experiments across workspaces.** Track agent regressions, compare training runs and benchmark inference on local or remote GPUs.

- **Keep evidence with your question.** Preview papers and posts in **Research → Inbox**. Select a passage, choose **Add as evidence** and revisit the original from [**Questions**](docs/research.md#collect-evidence-for-a-question). Link a report to see your project's decisions and regressions alongside the research.
- **Compare evidence.** Search local papers, PDFs and posts, check cited answers across sources, and tune reading suggestions for each question.
- **Research a failed task.** Link a case to a question, review code changes and [test prompt changes](docs/research-trials.md) with a request limit and automatic stops on regressions.
- **Update when you’re ready.** Check the sidebar for a new version, read the release notes and download it while you work. Choose **Later** to keep the download for your next session. Bluefold waits for you to restart or open the installer.

The new [update controls](docs/desktop.md#updating-bluefold) require a full desktop installation. Existing copies use their current update prompt for this upgrade.

## 0.1.6

- **Watch your agent run.** Choose [**Home → Connect an agent**](docs/connect.md) to detect a Python project and review the launch before running it, or receive OpenTelemetry traces from an instrumented app. Inspect calls, retries and timing. Label the task to check whether the agent got the answer right.
- **Compare sources.** In [**Research → Deep research**](docs/research.md#deep-research), review search terms, search public papers or your library and select two to eight sources. Ask your agent to draft a report, check each claim against the quoted passages and export your assessments to Markdown.
- **Test a finding on your own cases.** Choose [**Review change**](docs/research.md#check-the-findings-against-your-own-agent) to link a proposed experiment to a case. Set a goal, verify the change on the same cases and return to the report to see decisions and investigate regressions.
- **Pick up where you left off.** Adjust reading fonts independently of the interface. Resume saved [papers](docs/research.md#read-a-paper) and posts where you stopped. Save a study draft or follow up on gaps in a previous report.
- **Investigate a training run.** Choose [**Home → Analyze training**](docs/post-training.md) to replay training and validation curves. For supported local Bluefold runs, draft a trial that changes one setting and compare practice scores. Starting training takes a separate action.

**This release requires the full desktop installer** for runtime 3. Save your work and stop local training first. On 0.0.1–0.1.5, choose **Bluefold → Check for Updates… → Update**, then finish the installation or replace your AppImage. From the previous 0.2.0–0.6.0 series, [install 0.1.6 manually once](docs/desktop.md#updating-bluefold).

## 0.1.5

- **Start with one failed task.** Choose **Home → Open sample project** to investigate a refund error and test a fix on eight cases offline. You can also [import your own results](docs/eval.md#start-with-your-own-results), connect a session or open a trace.
- **Find the next step.** Home helps you resume an investigation or check a change. The sidebar keeps **Evaluate**, **Diagnose**, **Improve** and **Verify** in view. Expand **Evidence**, **Train** or **Workspace** for more tools.
- **See why a task failed.** Review failures by cause and compare the expected and observed answers. Expand the scoring rules when you need to check how a result was judged.
- **Focus on the run you’re planning.** Review the selected computer and training tool first, then expand advanced options to adjust the run.

On 0.0.1–0.1.4, choose **Bluefold → Check for Updates… → Update**. From the previous 0.2.0–0.6.0 series, [install 0.1.5 manually once](docs/desktop.md#updating-bluefold).

## 0.1.4

- **Evaluate your own agent.** [Import labelled results](docs/eval.md#start-with-your-own-results) from a JSONL file or connect a local session. Diagnose a failed case beside one that passed and turn it into a regression test.
- **Inspect how the agent worked.** [Harness diagnostics](docs/eval.md#harness-diagnostics) separates retries from repeated successful calls, highlights growing inputs and shows work delegated to subagents. Follow the evidence back to individual steps.
- **Test one change.** Choose **Optimize** to set a retry limit, reuse safe reads, trim optional history, limit optional delegations or append an instruction. Edit the setting yourself or ask your agent for a draft. Review the patch and inputs before running a [compatible test workflow](docs/harness-workflows.md).
- **Verify across attempts.** Compare efficiency over all recorded attempts and check for regressions even when the overall score improves. Missing measurements and unverified outcomes stay visible in the decision report.
- **Preserve failed Claude tool calls.** A later success leaves the earlier failure visible. Duplicate results and separate runs no longer create misleading retry histories.
- **Read papers in the window.** Choose **Read PDF** in [Research](docs/research.md#read-a-paper) to see the original pages with their figures and formulas. Follow a citation and return with one click, find words, jump to a section and write notes beside the page. Downloaded papers open offline on the page where you stopped.
- **Follow blogs as well as papers.** [Load the latest](docs/research.md#follow-papers-and-blogs) popular papers and posts from 23 AI lab and engineering blogs. Filter them by agents, pre-training, post-training, evaluation, inference or infrastructure. The same topics filter your library.
- **Read blog posts in the window.** Select a post to see [the article](docs/research.md#read-a-blog-post) with its pictures, tables, code and formulas. Save it to your library to read it offline and keep notes.
- **See what is close to your library first.** Choose **For you** to sort new papers and posts by how much they resemble the ones you saved. The comparison runs on your computer.
- **Keep your place.** When you close a paper or post, Bluefold returns to the same spot in the list.
- **Choose a color theme.** Preview Bluefold, GitHub, VS Code and Solarized in [Settings → Appearance](docs/desktop.md#appearance-and-shortcuts). Each theme supports light, dark and system modes. The default light sidebar is now paler.
- **Build better agents and models.** This message now appears on Home and in the command-line help.

On 0.0.1–0.1.3, choose **Bluefold → Check for Updates… → Update**. From the previous 0.2.0–0.6.0 series, [install 0.1.4 manually once](docs/desktop.md#updating-bluefold).

## 0.1.3

**Run inference on a remote GPU.** Keep Bluefold on your laptop and use a model hosted by your team or provider. Open **Agents → Remote GPU → Add model server** and enter the API base URL and model ID. [Connect over HTTPS or an SSH tunnel](docs/remote-gpu.md).

- **Test and select a model.** Use an OpenAI-compatible server with structured JSON outputs for Research, Eval and Train. Saving a profile sends no requests. **Test it** sends one request, which may incur charges. On Windows, [switch to WSL 2](docs/desktop.md#train-with-wsl-2) first.
- **Keep credentials out of profiles.** If your server requires a token, enter the name of a dedicated environment variable. Manage the same connections from the CLI with `bluefold servers`.
- **Try a paper experiment.** [Run the 16 questions on your own server](https://github.com/yoomi-labs/yoomi/blob/v0.1.3/examples/paper-to-experiment/README.md#run-on-a-remote-gpu) with the separate Python example. In the [browser demo](https://yoomi-labs.github.io/yoomi/paper/), choose **Load recording** to compare the answers and token counts locally.

On 0.0.1–0.1.2, choose **Bluefold → Check for Updates… → Update**. From the previous 0.2.0–0.6.0 series, [install 0.1.3 manually once](docs/desktop.md#updating-bluefold).

## 0.1.2

- **Open [Settings](docs/desktop.md#settings) anywhere.** Use the gear in the toolbar, **⌘,** on macOS or **Ctrl+,** on Windows and Linux. Press **Esc** to return to your work.
- **Adjust the interface.** Preview light, dark or system appearance, pick interface and code fonts, change text size and reduce motion. Choose the launch page, Home mode, Research tab and sidebar layout. Bluefold remembers your preferences locally.
- **Choose an agent.** Select your agent, model and reasoning effort where available. The toolbar uses the same choices for new requests. Running jobs keep their original settings.
- **Set workflow defaults.** Adjust live trace and log refresh intervals, the training method and the number of verification attempts. Review each new workflow before it runs.
- **Control recent activity.** Hide recent activity on Home or clear the Watch list and stop remembering log paths.

On 0.0.1 or later, use **Bluefold → Check for Updates… → Update**. The full 0.1.2 installer also adds **Bluefold → Settings…** and update controls inside Settings. On earlier desktop shells, manage updates in the existing Bluefold menu. Automatic checks remain opt-in.

From the previous 0.2.0–0.6.0 series, [install 0.1.2 manually once](docs/desktop.md#updating-bluefold).

## 0.1.1

- **Choose a model for each agent.** The agent menu lists the models your agent offers and how much effort each one can spend. Search the list or type an ID. Bluefold remembers the last choice for each agent. The CLI has `bluefold agents models` and `--effort`.
- **See your plan’s usage before you start.** The toolbar, the agent menu and **Agents** show how much of your Claude Code or Codex plan is used and when each limit resets. The numbers come from the agent’s own program. Bluefold never reads your sign-in, and no request goes to a model. Cursor’s CLI does not report usage, so Bluefold links to your account page. In the CLI, use `bluefold agents usage`. [What each agent reports](https://github.com/yoomi-labs/yoomi/blob/v0.1.1/README.md#choose-a-model-and-check-your-usage)
- **Count Bluefold’s own requests.** **Agents** lists requests and tokens for each agent, model and purpose. An improvement shows its tokens for each round, including proposals that were refused. Earlier versions left those out.
- A message about a reached limit says when the limit resets.
- Fixed: a model you typed for Cursor also became the default in Cursor’s CLI. If you did this in an earlier version, check which model the CLI uses.
- Fixed: an agent such as Claude Code showed as unavailable when its model was saved through the Python API.

On 0.0.1 or later, choose **Bluefold → Check for Updates… → Update**. From the previous 0.2.0–0.6.0 series, [install 0.1.1 manually once](docs/desktop.md#updating-bluefold).

## 0.1.0

- **Try the whole loop offline.** Choose **Open sample project → Try a fix**. Choose a refund policy, inspect three rounds of simulated results and export a [change review](docs/eval.md#share-a-change-review). No account or GPU is required.
- **Review the evidence.** Open an aggregate change report from Regression. Check failures, missing measurements and limits, then copy or save a Markdown summary without case text or identifiers.
- **Check stability.** Repeat a workflow up to five times on the same tasks. Inspect inconsistent answers first and see which cases pass every time.
- **Run a workflow.** Test a planned change with a trusted local program. Review the inputs first, then compare actual answers, elapsed time and any reported usage with the recorded version.
- **Compare two prompts.** Open [Improve → Prompt experiment](docs/eval.md#compare-two-prompts) on a regression case. Write a new instruction or ask your agent for a draft based on a local finding. Review both requests before running the experiment.
- **Inspect the differences.** Bluefold tests the current and proposed instructions on the same inputs, scores the answers locally and shows fixes and regressions. Reopen saved results from **Improve**. These trials test text responses without replaying tools.
- **Connect a local agent.** Choose [Home → Connect an agent](docs/eval.md#connect-an-agent), select Codex or Claude Code, then choose **Find sessions**. Preview the recorded steps and import up to 12 sessions from one project at a time.
- **Understand your traces.** [Monitor](docs/eval.md#understand-your-traces) checks the latest 100 matching records for tool errors, missing task evidence and unusually high duration or token use. Find tasks that failed despite a successful runtime, then open a trace to see the evidence and what to check next.
- **Measure efficiency.** See tokens and reported cost per passed task when measurements are complete. Label the task to establish correctness, even when the process finished successfully.
- **Keep conversations private.** Local session imports exclude raw chat, commands, tool names and paths. Monitor works offline. You can preview a summary and approve it for an optional agent review.

On 0.0.1 or 0.0.2, choose **Bluefold → Check for Updates… → Update**. From the previous 0.2.0–0.6.0 series, [install 0.1.0 manually once](docs/desktop.md#updating-bluefold).

## 0.0.2

- **Set a suite goal.** In a manual or agent-assisted plan, set a minimum pass rate or a required reduction in P95 duration, tokens per pass or cost per pass. A new failure prevents the suite from meeting its goal.
- **Review the evidence.** Verify shows the selected case beside the full comparison. Missing measurements and incomplete suites stay visible. Applying scoring rules preserves your draft reason and asks for fresh confirmation.
- **Return to a decision.** Repeat keeps the original scores, limits and goal result. Follow a regression into Diagnose to start the next experiment.
- **Check the running copy on Mac.** The full installer adds the application path to About Bluefold.

From 0.0.1, choose **Bluefold → Check for Updates… → Update**. This delivers the new evaluation features and keeps your existing native shell. From the previous 0.2.0–0.6.0 series, [install 0.0.2 manually once](docs/desktop.md#updating-bluefold).

## 0.0.1

Bluefold brings agent evaluation, research and model training into one desktop app for macOS, Windows and Linux.

- **Observe and evaluate.** Inspect traces, follow live logs and compare correctness, latency, token usage, cost and reliability.
- **Diagnose and improve.** Work manually or ask your own agent to [review up to 100 recent traces](docs/eval.md#ask-your-own-agent). Set a target, attach a saved paper and plan a change. Training is optional.
- **Verify and repeat.** [Test a prompt](docs/eval.md#test-a-prompt) on up to 12 approved inputs or import results from your own agent. Check for regressions and [record a decision](docs/eval.md#record-a-decision) to guide your next experiment.

**Moving from 0.2.0–0.6.0?** Version numbering has restarted. [Install 0.0.1 manually once](docs/desktop.md#updating-bluefold), then use **Check for Updates…** for future releases.
