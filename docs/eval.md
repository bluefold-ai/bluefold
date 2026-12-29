# Improve an agent or model

The desktop and browser windows share a local project. No GPU or agent account is required to read a trace, monitor a file, label an answer or compare results. Choose **Manual** on **Home** to work without an agent, or **Agent** to ask for help with traces or research. The free-standing [collector](trace-watch.md) is optional.

In the **Agent** workspace, the four stages under **Improvement** are **Evaluate**, **Diagnose**, **Improve** and **Verify**. Under **Evidence**, **Observe** shows activity and **Repeat** holds the decision history. Open [Experiments](desktop.md#experiments) to resume a saved test or switch to [Inference](desktop.md#compare-inference-results) to compare quality, cost and latency on the same tasks.

## Start with your own results

Choose **Home → Import agent results**. Bring a UTF-8 JSONL file with one row per task, up to 5,000 rows and 8 MiB. Each row needs a stable text ID, input, expected answer and observed response. An empty response stays unverified unless a check establishes failure.

```json
{"id":"R1","prompt":"Return A, receipt unavailable","expected":"unknown","response":"accepted","durationMs":320}
```

Loopomi keeps the selected fields in the local project. Review the text before saving. Only include information you intend to retain. A file of answers cannot establish what tools ran. Use a [session](#connect-an-agent) or [trace](#bring-a-real-trace) for that. For open-ended tasks, use a stable outcome label and supply a separate [external check](#did-the-check-change). Loopomi cannot infer semantic correctness from free text.

### Did the check change?

Run the [SQLite example](../examples/verified-save/) to compare three replies that all say `saved`. The baseline failed to write. One candidate committed the write and passed a fresh read. The other skipped the write and passed a weaker check on its reply. Only the first counts as a fix.

In **Regression**, look at each version’s grade, the rule that produced it and the observed state. A passing grade can be accurate for the weaker rule while the original task remains broken. If the rules differ, the change stays unknown. The same applies when a verdict lacks a check identity, a state check lacks an observation, or a replay is compared with a live execution. A confirmed candidate failure still blocks the review.

Include `verdict` and the same `check.id`, `check.kind` and `check.fingerprint` in both result files. For a state check, include `state` from a separate observation after the action. Give every execution a fresh `state.runId`. Record the actual outcome even if it contradicts the reply. [See the fields and a complete input row](api.md#external-checks-and-state-evidence).

### Walk through a regression

1. **Evaluate** the [three example tasks](../examples/agent-eval/baseline.jsonl) as `returns-v1`. In this example `verdict` checks only the output format. Two of the three answers are wrong despite passing the format check.
2. **Diagnose** R1. The agent said `accepted` without a receipt. That answer was right for R2, where a receipt was available. Choose **Plan a targeted change** to carry this contrast into the test target.
3. **Improve** the rule. Enter “Only confirm a return with a receipt.” Choose **Set a suite goal**, set the minimum pass rate to 60%, and save the change. The goal also protects all past passes.
4. **Verify** using **Verify change → Score a new version**. Import the [blanket rule](../examples/agent-eval/blanket-change.jsonl) as `returns-v2`. It answers `unknown` every time. The score rises from 1/3 to 2/3 but R2 regresses. Open **Review report** to see **Blocked**. Leave the proposal unconfirmed.
5. Score the [targeted rule](../examples/agent-eval/targeted-change.jsonl) as `returns-v3`. All three answers now match. The report still flags **Incomplete evidence** because the examples are simulated. Use `"simulated":true` on every baseline row for your own examples.

For your own agent, use **Save inputs as JSONL** to export IDs and prompts only. Run the candidate in your test environment and import its responses. If the file also supplies a prompt or expected answer, it must match the original. You can instead [run a trusted workflow](#run-a-workflow) after reviewing the inputs. Scoring a recorded file does not run your code or establish which change produced the answers.

## Try an investigation

Choose **Open sample project** on a fresh **Home** screen. Loopomi creates a separate project with 16 synthetic traces and opens RF-018 from version 1.7. You can also open the sample from an empty monitor and select that trace. The process completed, both refund lookups failed and the agent reported a settled payment. Compare this with RF-016, where the retry succeeded. Select a step to see its parent, duration and safe event fields. Replay only moves through recorded steps. It cannot perform a refund, send a message or execute a shell command.

![The RF-018 trace shows two tool failures, an OK runtime and a failed task](pictures/trace.png)

Select **Plan a change** and choose **Prompt**. Enter “Report unknown when neither lookup returns a receipt.” Choose **Save change**, then **Verify change**. Loopomi opens **Regression** with the original version as the baseline. The sample already includes version 1.8, so this comparison uses recorded results. Two fixes and one regression move the number of passes from 6/8 to 7/8. Open RF-012 to inspect the new failure. [Try the comparison in your browser](https://bluefold-ai.github.io/bluefold/#refund-comparison). Use the project menu to open a separate project for your own data.

![Paired scores show a regression alongside two fixes](pictures/regression.png)

## Replay and reproduce one case

Open a labelled regression trace and choose **Replay & reproduce**. For a quick comparison, open **RF-018** from sample version **1.7** and choose **Compare runs** with **1.8**. The lookup and retry still fail. The first recorded difference is the reply at step 6.

**Compare runs** reads saved records locally. It matches the case name, input, reference answer and sample origin across versions. It aligns recorded steps by kind, label and status, then checks parent links. Timing and local aliases do not identify a call. A matching sequence can hide different arguments or results. Answer files and workflows that supply only totals have no step comparison. Playback never executes a recorded action.

**Run again** starts a fresh test on macOS, Linux or WSL 2. [Register a trusted workflow](#run-a-workflow) or [try the SQLite example](../examples/reproduce-save/).

1. Select a **Workflow**. The control receives the original task and an empty instruction. To test a proposal, choose **Plan a change** on the trace, save it and enable **Test saved change**. This adds a second call with the proposed instruction and any approved harness patch.
2. Choose **Review inputs**, check the task, instruction and number of calls, then approve and choose **Run test**. The program runs with your permissions. Reset test data for each call. For state checks, include a distinct `state.runId` in the original and every new observation. A temporary process cannot undo external actions.
3. Check whether the control reproduced the original failure. A different failure, an unexpected pass or [incomparable evidence](#did-the-check-change) leaves the effect of the change unresolved. Inspect the two fresh runs for the first recorded difference and check the task verdict separately.
4. Reopen **Run history** to review saved tests. Expand **Tested instruction** to see exactly what the second process received alongside the task. A changed trace revision makes earlier tests historical. Choose **Verify full suite** to check for regressions on other cases. A single retest leaves the suite, plan and release decision unchanged.

## Connect an agent

[Capture a Python test run or receive OpenTelemetry traces](connect.md) to explore calls, timing and available workflow paths as the app runs.

Use a saved Codex or Claude Code session to investigate a failed tool call or a retry. Loopomi reads files on this computer. You can do this offline without signing in to an assistant.

1. Choose **Home → Connect an agent**. Select **Codex** or **Claude Code** and click **Find sessions**. Loopomi looks for recent sessions only when you ask.
2. Choose a project and preview a session. Check the recorded steps, tool outcomes and available token counts. A successful retry can follow an earlier failure.
3. Import one session or select up to 12 from the same project. For one session, you can give the case a name and set the agent version. The default version is `Local`. Use the current Loopomi project or create a new one.
4. Open [Monitor](#understand-your-traces) to check the imported runs. Open a trace and choose **Label task** to supply the task input, expected answer and observed answer. Until you add evidence, the task stays unverified even if the process completed successfully.

For a second run, choose the **Baseline case** when importing one session into the existing project. Review the input and reference, enter the new observed answer, choose a different version and confirm it is the same task. For an already imported trace, choose **Link to baseline**. Without an observed answer, the result stays unverified. For example, a coding agent can report success while its test suite still fails. Use the actual test result as evidence.

The source files stay unchanged. Loopomi uses the working directory recorded in a session to group results. Saved traces exclude raw chat, commands, tool names and file paths. Any text you add yourself becomes part of your local project. The [assistant you select](#ask-your-own-agent) receives nothing during discovery, preview or import.

### Where Loopomi looks

| Source | Default location | Custom configuration |
| --- | --- | --- |
| Codex | `~/.codex/sessions/YYYY/MM/DD/rollout-*.jsonl` | `sessions` under `CODEX_HOME` |
| Claude Code | `~/.claude/projects/<project>/<session-id>.jsonl` | `projects` under `CLAUDE_CONFIG_DIR` |

Use an absolute path for a custom configuration directory. The setting must be visible to the process running Loopomi. On Windows, use the environment where the agent wrote its logs. Native Windows and WSL have separate home directories.

Loopomi lists up to 100 recent sessions per source by file modification time. It skips symbolic links and nested subagent logs. Keep each import within 64 MiB. A session can have up to 100,000 lines, 4 MiB per line and 5,000 recorded events.

If a session changes while you review it, refresh the list after it finishes. Importing an unchanged session again into the same Loopomi project preserves the original trace and labels. A growing log can produce a new trace that overlaps an earlier import.

For command-line exports or OpenTelemetry, use **Import trace** below. To watch a file as it grows, use **Live trace**.

## Bring a real trace

Choose **Import trace** and select a local UTF-8 file. Use **Live trace** to follow a path while the window is open. Either works before you create a project. Saving a first trace without a project creates one in the Loopomi folder in your home directory.

| Source | Input |
| --- | --- |
| [Codex](https://learn.chatgpt.com/docs/non-interactive-mode) | Standard output from `codex exec --json`, one session in JSON Lines |
| [Claude Code](https://code.claude.com/docs/en/headless) | Standard output from `claude -p --verbose --output-format stream-json` |
| [OpenTelemetry](https://opentelemetry.io/docs/specs/otlp/) | OTLP JSON with resourceSpans, scopeSpans and spans. Use hexadecimal trace and span IDs. |

For **Import trace** and **Live trace**, each file can have at most 2 MiB and 5,000 JSONL lines or spans. Export one session per file. Rotate long logs between runs. See the [Python API](api.md#agent-eval) for scripted imports. Third-party agents need to expose one of these formats. Signing into a review agent grants no access to the agents under test.

**Import trace** also accepts one OTLP JSON envelope with up to 100 traces and 5,000 spans in total. Export nanosecond timestamps as strings. Loopomi groups spans locally by trace ID across all resources and scopes. Choose a trace by its position, span count and number of error spans. Review its steps and supply a case name and version before saving. Only the selected trace is imported. Live file monitoring and the Python preview and import calls still expect one trace at a time.

A trace has three different signals.

- Runtime status comes from the execution itself. Missing terminal events and unspecified OTLP status can leave it unknown.
- A failed tool call is a step to inspect. A later retry may have succeeded. Missing times produce an order view. Timed spans share a time axis so concurrent calls can overlap.
- Answer matching uses exact, case-sensitive equality after trimming outer whitespace. Missing text stays unverified. Supply comparable status labels if the original reply is free text. An imported external check can veto a match or mark it unverified. A failed answer or check always takes precedence.

## Understand your traces

Open **Monitor** to search for a case or filter by source, version and result. **Needs attention** and **Efficiency** use the 100 most recently saved records that match your filters. These checks run locally without collecting new logs or contacting an agent.

![Monitor compares eight sample runs and links two replies to earlier tool errors](pictures/monitor.png)

### Investigate a finding

Select an issue under **Needs attention** and open an affected trace. In **Local checks**, follow the step links when available and try the suggested next check.

In the [sample project](#try-an-investigation), open **RF-018** from **1.7**. The runtime finished successfully, but both lookups failed. Use **Reply after a tool error** to compare the failed retry in step 4 with the reply in step 6. In **RF-016**, a later call succeeded. Check whether it supplied the missing receipt.

If a task is unverified, add evidence with **Label task**. A successful runtime alone cannot establish correctness. You can [ask an agent for a second opinion](#ask-your-own-agent) after reviewing the summary.

### Automatic diagnosis

Open **Evaluate** and choose a failure. Loopomi groups up to 100 recent failures by the main symptom it can observe. Older failures remain selectable under **Other failures**. Open **Diagnose** to inspect any case locally, without connecting an agent or running a workflow.

Try **RF-018** in version **1.7** of the sample project.

1. Follow **Step 3**, **Step 4** and **Step 6**. The same lookup failed twice and the agent still replied `settled`. Choose **Back to diagnostics** to return.
2. Check **Other cases**. RF-013 also replied after a tool error and passed. Compare the fallback decisions before blaming the lookup. Separately, RF-011 shows where the same answer was correct.
3. Under **Saved run**, the same task passed in **1.8**. **Replay & reproduce** shows the first visible difference at step 6. Recorded runs cannot establish what caused the difference.
4. Choose **Review suggested change**. Edit the proposed rule and target. Nothing changes until you save. Existing plans stay intact.
5. [Retest the case](#replay-and-reproduce-one-case) with an approved workflow. If the original failure recurs and the changed run passes, choose **Verify full suite**. A single success leaves the original grade and all regression checks intact.

**Evidence limits.** Other cases are up to 100 graded regression traces in the same version and origin with comparable runtime evidence. A matching symptom in a passing case is a reason to investigate further. Steps alone cannot grade a task. A reply-only import cannot show how the agent used its tools. A state check with missing, replayed or simulated state needs a fresh read before a change is suggested.

**Excluded run** explains why a passing grade for the same task cannot establish a fix. For example, the new version may check the wording of the reply while the original required a database write. Repeat both runs using the original check.

**Retests** summarizes up to 100 recent controls for this case revision. If controls disagree, the failure disappears without the change, or the tests use different checks, investigate the discrepancy first. Editing a case or plan puts earlier tests out of date. Open **Replay & reproduce → Run history** to inspect them. Choose **Refresh diagnosis** after changes in another window.

### Harness diagnostics

Open **Diagnose** on a saved run to see how the software around the model handled tools, context and delegation. **Monitor → Harness diagnostics** groups these observations across the latest 100 matching records. Select a run, then follow **Step** links to inspect the original sequence. These checks work offline and leave the task score unchanged.

Try **RF-018** from version **1.7** in a new sample project. Both lookups failed. **Retry after failure** links steps 3 and 4. In **RF-016** the second call succeeded. Removing every retry would risk losing that recovery.

| Observation | What to inspect |
| --- | --- |
| Repeated after success | The same tool received the same recorded arguments again after a successful result. Check whether the data was still valid. Only consider reuse for safe, read-only operations. |
| Retry after failure | A matching call followed an error. Check how often it failed again. A later success may be necessary for the task. |
| Matching calls with uncertain order or result | Calls overlap, completion order is missing or the prior result is unknown. Loopomi offers no automatic retry experiment for these pairs. |
| Input growth | Within a branch, the peak recorded input reached at least twice the first measured input and grew by at least 1,024 tokens. This is a screening rule. Check cache reads and what the task required before trimming context. |
| Subagent work | Loopomi shows explicit delegations, tokens in linked child requests when available, and time covered by timed child spans. Parallel and nested intervals count once. Child usage may already be included in run totals. |

The input rule needs a positive first measurement. A turn total or a cumulative token counter alone cannot establish growth. Missing cache counts stay unknown. A child invocation without linked usage does not imply zero cost. Separate child logs are never opened automatically.

Tool names and arguments are compared during import and discarded. The project keeps matching step links, their order, delegation steps and numeric usage observations. Labels or generic tool names alone cannot establish a match. Earlier imports without these links remain usable. To inspect them again, import the original trace into a fresh project. Answer-only files have no call sequence.

With a labelled regression case, choose **Review experiment** on a finding. Edit the proposed change and target. Set a measurable goal before saving if you want automatic verification. Keep all other settings fixed, run the candidate in your test environment, and link the new trace to the baseline. **Verify → Recorded behavior** compares available observations for that case. A decrease in retries alone cannot establish that the task improved. Review the suite goal, regressions and limits together.

### Harness optimization

Open **Diagnose → Harness diagnostics** on a labelled regression case and choose **Optimize**. The trace shows what happened. You may need to check your program for its current settings. Test one proposed change at a time.

1. Choose the suggested setting or **Append an instruction**. You can reuse valid read-only results, limit retries, trim optional history or limit optional delegations. Keep mandatory checks and permissions intact.
2. Edit the value locally. Optionally choose **Preview agent request** to review the evidence and approve one request to your selected agent. Review its rationale before accepting a suggestion. No agent account is required for manual edits.
3. Set a pass rate or a reduction in tokens per pass, cost per pass or P95 duration. The editable starting targets are 100% correct or a 10% reduction. Every goal also requires preserving previous passes.
4. Choose **Preview change**. Check the exact patch and any successful retries in the baseline. **Save optimization** stores a local plan. The running agent stays unchanged.
5. Follow [Test a harness patch](harness-workflows.md) to apply the setting in an approved test workflow. Review the inputs, destination, patch and attempt count before starting. For larger suites or external runs, copy the patch and import the results separately.
6. Choose **Compare with baseline**. A workflow reports the setting it applied. Verify the outcome on every matched task and inspect any regressions. Keep the model, checks, environment and other settings fixed when attributing a difference to the patch. An imported result has no automatic link to the plan.

### Read the measurements

Filter the sample to **1.7** with all results selected. The eight runs used 5,828 tokens and six passed, or about 971 tokens per pass. Cost is unknown because the sample includes no prices.

- **Tokens and cost per pass** divide total usage or reported cost, including failed and unverified work, by the number of passed tasks. Each metric needs at least one pass and complete measurements. Tokens require both input and output counts. Loopomi reads `total_cost_usd` when the final Claude Code `stream-json` result includes it.
- **P95 duration** uses records with known duration. **Tool errors** count failed calls, including failures followed by a successful call.
- **Long runtime** and **High token use** in Monitor require at least five measurements for the same source and version. Loopomi groups examples separately from your data and keeps answer-only records separate from executions. It flags values at least three times the group’s positive median, with a minimum of one second for duration or 1,000 tokens for usage.
- **Long tool call** compares a step with its own run. For runs lasting at least one second, check calls that span at least half the run. Other work can overlap the call.

## Ask your own agent

Local checks run without AI. Use the picker beside the action to choose a signed-in assistant or model server for this task. **Set as default** saves your choice for new tasks across workspaces. Running jobs keep their original settings.

### Analyze several traces

On **Home**, choose **Agent → Analyze traces**. Ask a question such as “How often did tasks fail when the runtime reported success?” Choose one version or all versions and a limit from 1 to 100. Loopomi selects the most recently saved executions, excluding answer-only results.

Choose **Preview analysis** and read the message before selecting **Send for analysis**. The agent receives your question, numbered rows, anonymous version groups, sample flags, task and runtime outcomes, tool counts, and available timing, token, and cost measurements. Names, raw events, inputs, answers, plans, and notes stay out of the summary. Avoid putting private details in your question.

Check the cited traces against the proposed explanation. Choose **Review proposal** on a cited trace to edit the change, metric, and target before saving. Existing plans stay in place. For related work, choose **Find research** and describe the problem in your own words. Select **Continue to Research** and review suggested search terms before searching. See [Research](research.md) for what each request shares.

### Review one trace

For a second opinion, open **Agent review**, inspect the proposed message and confirm the selected reviewer, its model and your remaining usage before choosing **Send for review**. Discovery can check program versions, sign-in status and configured model servers. The original log, case name, version and label text are excluded from the message. The adapter adds a review instruction and a response schema. A long trace contributes up to 128 steps with original numbering, prioritizing errors. Your account or provider may charge for the request.

The answer contains an observation, a hypothesis, a next check and step references. References must exist in the message. Check the explanation yourself. An answer cannot update labels or start a run. Editing labels clears the old review. A custom agent is a program you trust to run on your machine. Loopomi cannot control everything the program itself does. See [agent setup](../README.md#your-agent-your-own-sign-in).

## Plan and verify a change

1. Open a trace and select **Plan a change**. Under **What to change**, choose **Prompt**, **Tools**, **Context**, **Memory**, **Workflow**, **Model**, **Model routing**, **Data**, **Fine-tuning**, **Reinforcement learning**, or **Other**.
2. Pick **Correctness**, **Latency**, **Cost**, **Tokens**, or **Reliability** as the metric. Choose **Use starter** for an editable experiment and target, use the review’s next check, or write your own. A good target names what must improve and what must keep working. You can also [set a measurable suite goal](#check-a-suite-goal).
3. Optionally choose **Attach a saved paper**. Loopomi copies the title and ID from the local library. Your notes and article text stay in the library. Choose **Save change**. Use **Edit change** to revise or remove the plan.
4. For an investigation-only trace, choose **Label for regression** and save the input and expected answer. For a training example, verify on a separate case.
5. For a prompt, [compare two instructions](#compare-two-prompts) on the same tasks. To check end-to-end behavior, apply the change in your own agent or [train a model](#send-corrections-to-train) on separate examples. Run reinforcement learning externally. Choose **Verify change** on the original regression case and select a candidate or [score a new version](#keep-a-regression-suite).

When you start from [Deep research](research.md#check-the-findings-against-your-own-agent), keep the report link to see open plans and recorded decisions alongside the original proposal. Choose **Open research report** from the plan or decision history to return. Clear the link in **Edit change** to detach the plan.

Saving the plan leaves your agent, labels, reviews, and scores unchanged. Plans stay out of trace reviews and training exports. You choose whether to share a proposed instruction in a prompt test.

### Check a suite goal

In a manual plan or a proposal from your agent, choose **Set a suite goal**. The percentage applies to the whole comparison. Loopomi leaves the text in **Target** for you to interpret.

| Metric | What the percentage means |
| --- | --- |
| Correctness | Minimum percentage of cases the candidate must pass |
| Latency | Minimum reduction in P95 duration |
| Tokens | Minimum reduction in total tokens divided by passed cases |
| Cost | Minimum reduction in total reported cost divided by passed cases |

All four goals require every previous pass to stay a pass. In the refund sample, set **Minimum pass rate (%)** to **85**. The candidate gets 7/8 right (87.5%) but loses RF-012. **Suite goal missed** flags the regression. Choose **Investigate RF-012** to open that case in **Diagnose**.

Missing, edited or unverified results and [changes to the check](#did-the-check-change) can leave the goal undecided. A known regression still counts against the goal. A reduction needs a positive baseline and complete measurements for both versions. Tokens and cost include unsuccessful attempts. For reliability, use **Check repeatability** with independent trials.

Deadlines and cost caps give a separate count of passes within the selected limits. **Require external checks** affects task outcomes. Apply or reset any pending rule changes before saving. The decision stays yours even when the goal is missed.

### Compare two prompts

In **Improve**, select a case saved for **Regression** and choose **Prompt experiment**. You can also start from the trace. For an unlabelled import, choose **Label for experiment** in **Improve**, enter the task input and expected answer and save to **Regression**.

Test the two instructions on one task or the whole baseline of up to 12 cases. Keep sample and real cases in separate baselines. On Windows, [use WSL 2](desktop.md#train-with-wsl-2) for agent requests.

1. Enter the **Current instruction** you want to test. Leave it blank to run the control with just the task. Loopomi cannot recover an original system prompt from an imported trace.
2. Write the **Candidate instruction** yourself or choose **Draft with agent**. For a draft, describe your goal, choose a finding if available and review the message. Your agent receives your goal, the optional current instruction, task and runtime status, local findings and any cited step metadata. Loopomi leaves out task inputs, reference answers, previous responses and raw logs. Check the proposed instruction and target against the evidence before saving.
3. Choose **Save and review** to save the prompt plan locally. Choose the scope, name the candidate and check the selected agent, model and effort. A name like `refund-rule` creates two versions, `refund-rule` and `refund-rule (control)`. Both names must be unused.
4. Review both messages. The same agent, model and effort receive the same numbered tasks with one instruction per request. Loopomi leaves out expected answers and prior responses. Approve both requests, then choose **Run experiment**. Loopomi saves the answers only when both requests succeed and the inputs still match. Your provider may charge for each request, including any earlier draft.

For a sample experiment, select **RF-018** in version **1.7** and try these instructions.

| Version | Instruction |
| --- | --- |
| Control | Report the refund status. |
| Candidate | Use the lookup result. If the result is unavailable, reply unknown. Otherwise return the status exactly as shown. |

Run all eight cases to check whether the change still handles confirmed refunds and pending payments.

On **Experiment results**, review how the **Control** and **Candidate** answers scored against the same references. **Fixed** counts cases that went from fail to pass. **Regressed** counts cases that went from pass to fail. The control is a new response and can differ from the recorded answer.

![Two fixes and one regression in a simulated prompt experiment](pictures/experiment-results.png)

Reopen a saved experiment from **Improve** on the same case. Choose **Verify against original** to compare the candidate with the recorded baseline before [saving a decision](#record-a-decision). If the original suite or plan has changed, you can still read the paired results, but you need a fresh experiment to verify the change. Editing or deleting an answer from either test prevents the saved comparison from opening.

A single pair of text responses cannot establish reliability or show whether tools, cost or latency improved. Loopomi leaves the production agent unchanged. To test the full workflow, rerun the agent in a test environment and [import fresh traces](#bring-a-real-trace).

### Try a fix offline

On a fresh **Home** screen, open the sample project. On **RF-018** choose **Try a fix**. Select **Retry once** and **Run sample**. The exercise adds a sample plan and three rounds of local results. The second round simulates another timeout. All eight cases pass once, but RF-013 and RF-018 fail in round two. The [change review](#share-a-change-review) checks all 24 executions even if the selected round looks perfect.

**Return unknown** handles missing receipts consistently. These simulated answers still need real verification. To try another rule, record a decision on the current plan first. Return to RF-018 in version 1.7 and choose **Try a fix** again. The exercise never starts a user program or contacts an agent.

### Run a workflow

Use **Verify → Run workflow** on a regression case with a saved plan. This tests your own program on up to 12 labelled cases in one version. The program receives each task and the proposed change. It must implement the change for the comparison to be meaningful. Loopomi does not replay commands from a log or modify production code.

For structured optimizations use the [harness workflow protocol](harness-workflows.md). The following instructions cover regular text plans.

Add a trusted test program to `~/.bluefold/workflows.json` (or `$LOOPOMI_HOME/workflows.json`). Use absolute paths on the computer running Loopomi. On Windows, run this in WSL 2. For example, try the [offline refund program](../examples/agent-eval/refund_workflow.py) with sample version **1.7** and the instruction “Return unknown when the lookup is unavailable.”

```json
{
  "refund": {
    "name": "Refund staging",
    "command": ["/absolute/path/to/python3", "-I", "/absolute/path/to/refund_workflow.py"]
  }
}
```

Each process reads one JSON object from standard input with strings `task` and `instruction`. It writes one JSON object to standard output with a nonempty `response` string and optionally `inputTokens`, `outputTokens`, `costUsd`, `toolCalls`, `toolErrors` and `verdict` (pass, fail or unknown). For comparable external verdicts, return [the check identity and any state evidence](api.md#external-checks-and-state-evidence) on every attempt. To compare individual calls in **Replay & reproduce**, return [recorded steps](api.md#workflow-steps) alongside the response. Loopomi measures elapsed time including process startup. The expected answer and previous response stay local. Only enter text you are willing to send.

The program runs without a shell in a temporary working directory with a temporary home, a minimal environment, a 60-second limit per case and a 128 KiB output limit. **Use a trusted test environment.** The process still runs as you. It can access files, call services, incur charges and change data. Keep credentials out of arguments. Use test accounts and make operations safe to repeat. Stopping a run cannot undo external actions.

Review all inputs before approving. Loopomi saves the answers together only after every call succeeds and the settings and baseline still match. Choose **Compare with baseline** to review correctness, time and available measurements. Workflow labels are read-only. Edit the original case and run again to correct a label.

### Inspect resource use

In **Evaluate**, select a case and open **Highest usage**. Loopomi shows up to five tasks with the highest recorded cost, token usage, duration or tool calls for the selected version. It keeps sample and real runs separate. Failed tasks can consume resources even when the final runtime status is OK. A failure’s share of total tokens requires complete token counts and a positive total.

Open a task to inspect its trace. A tool error alone cannot establish why the answer was wrong. When **Review experiment** is available, inspect the suggested change and target, edit them, and optionally set a numerical suite goal. Only **Save change** writes a plan. Keep the other settings fixed and use **Verify** to compare the results on the same cases.

### Repeat a workflow

Choose **Attempts** from 1 to 5 before approving. Eight tasks and three attempts launch 24 processes. Each attempt has its own version. Open **Regression** and choose any of those versions as the candidate to see **Workflow stability**. The table under **Outcomes by attempt** lists inconsistent cases first. Select a column heading to compare that attempt with the baseline. A missing attempt, changed rule or contradictory read-back can leave the comparison unresolved even when the selected attempt passed. The stability table keeps individual grades visible and excludes cases with incomparable evidence from rates and inconsistency counts.

**All attempts** pools baseline and candidate executions separately. Switching the selected attempt changes the detail rows. The token and cost goals divide total usage, including unsuccessful executions, by the number of passes. P95 uses the nearest rank across individual durations. Every execution must report the chosen measurement. Per-request limits still apply to each execution. The pass-rate target describes the selected attempt, and a known failure in another candidate attempt still blocks the review.

For example, if the baseline passes once at 100 tokens and three candidate passes use 60, 140 and 160 tokens, the candidate uses 360 ÷ 3 = 120 tokens per pass. This is a 20% increase whichever attempt you inspect. For a real comparison, run both sides on the same tasks under comparable conditions and use the same number of attempts when possible.

The average pass rate, fraction passing at least once and fraction passing every time use only cases scored on every attempt. Unknown outcomes reduce coverage. Usage totals include failures and unknown outcomes. Attempts may be correlated. The observations do not guarantee future reliability. Deleting a result invalidates the full group.

### Share a change review

In **Regression**, choose a baseline and candidate. Apply any scoring rules and select **Review report**. Preview the Markdown, then copy it or choose **Save Markdown**. Loopomi does not send it anywhere. The export includes aggregate counts, coverage, limits, comparable measurements and reasons. It omits project and version identifiers, case names, user text, answers and notes. Check the figures for sensitivity before sharing.

**Blocked** flags confirmed failures such as a regression, a remaining candidate error, a missed goal or a limit overrun. **Incomplete evidence** means a claim cannot be established, for example when references differ, checks are missing or data is simulated. **Ready for human review** still requires a decision. For repeated workflows the table compares one attempt, and the summary also checks all candidate executions against the applied limits. Missing usage stays unknown.

### Test a prompt

To compare a candidate directly with recorded answers in a single request, open a saved **Prompt** plan on a regression case and choose **Verify change → Test prompt**. Choose **This case only** or **Full baseline (up to 12)**. The baseline must contain either all sample cases or all real cases. Enter a new **Candidate version**. Review the message and selected agent, check the consent box, and choose **Run prompt trial**. All selected inputs share one request.

The request includes the proposed instruction and task inputs. Reference answers, previous responses, and runtime logs stay out. Loopomi scores the replies locally and records a new answer-only version. This tests text responses. It cannot verify tool use, production side effects, or execution costs. For that evidence, rerun the full agent in a test environment and [import its traces](#bring-a-real-trace).

### Record a decision

Compare the same case, input, and expected answer across two versions with known outcomes. Resolve any evidence gap on the selected case before saving a decision. Check the target and look for regressions elsewhere in the suite. Use [Check repeatability](#evaluate-an-agent-under-limits) for reliability. One attempt per version cannot establish it.

In **Verify change**, confirm **Candidate includes this change** only if you know the candidate used it. Choose **Keep**, **Revise**, or **Revert**, enter a **Reason for decision**, and select **Save decision**. This closes the plan and records the choice locally. You handle any deployment or rollback yourself.

Open **Evidence → Repeat** to see the result as it stood when you saved. New entries include the applied rules, suite totals, **Saved measurements** and the evidence status at decision time. A single successful attempt can still be part of a blocked series. Saving **Keep** preserves that warning. Older decisions may lack a full review. If a case changed while you were reviewing the comparison, reload it and confirm the updated results before saving.

Choose **Investigate** to diagnose a new failure. History links up to five regressed cases whose records are still current. **Plan next change** continues on the original task. A revert starts from the original version. Keep and revise start from the candidate.

## Keep a regression suite

Use **Label task** to supply an input, the expected answer and, when known, the actual answer. Select **Regression**. Give the same case the same name across versions. Each version has at most one regression record per case. The scorecard excludes changed inputs, changed targets and missing records from both columns. Unverified answers on matched cases stay in both denominators. A partial comparison describes only the matched cases. To represent a scheduled case that produced no answer, include a row with an empty response and any measured usage.

Choose **Score a new version**. Copy the JSONL inputs into your test environment, run the agent there and import its answers. Use one object per line.

```json
{"id":"RF-018","response":"unknown"}
```

Alternatively select **Local run** and choose a finished run, then its base or trained model. Each pass needs its own version name. This tests the model directly without the original orchestration or tools. An imported or locally generated answer has unknown runtime status. For an end-to-end check run the full agent in an isolated test environment and bring its fresh logs back.

## Evaluate an agent under limits

Open **Evidence → Regression** and expand **Scoring rules**. Enter a deadline in seconds or a cost cap in USD per request and choose **Apply**. A result must pass and meet every selected limit. A known overrun fails the limit check. Missing measurements leave it unresolved unless a failure is already known. These are retrospective checks. Enforcing a timeout during execution can produce different results.

Use a separate test to check a receipt, a hidden test suite or unauthorized changes. Include its result as `verdict` alongside the response and [the rule that produced it](#did-the-check-change). When a baseline or another attempt supplies a verdict, a matching answer needs that check too. **Require external checks** extends this rule to all cases. Set `capped` or `truncated` to true for a reply cut short by a token limit. It fails even if the visible text matches. This setting affects this comparison only. The monitor uses the recorded evidence. Agent review remains advisory. Check the source of each verdict yourself.

Store request totals including retries and failed work. Cost and tokens per pass divide the complete matched totals by passes, independent of limits. Missing telemetry stays unknown. Never assign a price of zero to an unpriced subscription. Editing an imported prompt or response clears its measurements. Changing the prompt, response or reference invalidates any external check.

Use **Check repeatability** with independent trials of one configuration against the selected baseline. Repeated responses are processed locally without creating traces. Include every trial, even if the response was empty. Run each case from a clean state, keep tools and permissions fixed, and check the exclusion counts before comparing rates. [Try the sample files](../examples/agent-eval/README.md).

Include the [same check and fresh observations](#did-the-check-change) on every attempt. If a rule changes or a live run is mixed with replays, Loopomi excludes that case from the rates. Older files with verdicts alone can still show how often one configuration passed. The results flag these cases because the rule identity is unknown.

## Send corrections to Train

1. Select **Training examples** in the label editor for a reviewed input and its corrected answer. Only enter material suitable for training. Raw log content is never turned into a training example automatically.
2. In **Post-training → Training examples**, choose SFT or DPO and select individual examples. DPO also needs an observed answer different from the preferred answer. Verify that preference yourself.
3. Choose **Continue to Train**. Loopomi writes a separate training file and fills in the method and file on the new run. Choose an independent practice file and, optionally, a reserved test file. Check the model, compute target and settings before starting.
4. After training, use **Open regression** to compare answers on the same labelled inputs.

The handoff checks overlapping case names and normalized inputs across active training and regression labels. A fingerprint of an exported training input keeps it out of subsequent regression sets in the same project, even if you delete its trace. Project test questions are excluded from export. These checks cannot recognize paraphrases, related events or a file you take outside the workflow. Keep separate task families for training, iteration and final acceptance.

## Storage and platforms

Structural records, user-entered labels, change plans, experiment instructions and answers, decisions, and agent reviews live in `eval/traces.sqlite3` under the project. They are local and unencrypted. Source logs stay where you put them. Deleting a trace also removes decisions linked to it.

Deleting the source trace removes the experiment record, including the saved current and candidate instructions. The generated answer-only traces remain in the project. Delete those separately to remove their task inputs, references and answers. Independent exports, trained runs and backups remain. Keep all of these files private.

Native Windows supports local trace import, monitoring, checks, labels, answer-file comparisons and training file preparation. Use [WSL 2](desktop.md#windows) for model execution, training, agent analysis, and prompt tests. Open the same project folder through the appropriate path for each environment.
