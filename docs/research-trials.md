# Test a prompt from a research question

Use **Research → Questions** to compare a proposed prompt with the current instruction. Each trial asks the same agent to answer the same cases twice, once per instruction. Loopomi saves the two sets of answers together and checks for regressions before starting the next trial.

## Run a controlled experiment

1. Link a project case to your research question. In **Improve**, save a **Prompt** change on a case labelled for regression. The saved text should be the exact instruction you want to test. For a harness change, use [harness workflows](harness-workflows.md).
2. Open **Run experiments** for the linked case. Enter the current instruction or leave it blank to test the tasks alone. Pick a new version prefix and choose a limit of one to five trials. The default of two trials allows up to four agent requests.
3. Select an agent and choose **Preview trials**. Review both messages, including the task inputs. Every trial uses the full baseline of up to 12 cases, all sample cases or all your own. Choose another baseline if the collection is too large.
4. Confirm the request limit and choose **Start trials**. Loopomi sends the two instructions separately. Each request includes the task inputs. Expected answers, earlier responses, research excerpts and private plan targets stay in the project or local library. Check the instructions and inputs for any sensitive text you included yourself.
5. Open **View results** to inspect a pair. Choose **Verify against original** to compare that candidate with the recorded baseline. You decide whether to keep, revise or discard the change.

These trials simulate text responses. They do not run your project, replay tools, edit files or automatically accept a change. Use a real run to evaluate tool behavior, latency or cost. The limit controls the number of requests. Provider charges can vary. On native Windows, use WSL 2 to run trials.

## Read the outcome

A control is a fresh answer using the current instruction. The original is the answer already recorded for that case. A candidate can outperform its control overall and still break a previously passing case. Review the individual regressions before deciding.

| Outcome | What happened |
| --- | --- |
| Completed | Every approved pair finished with no detected regressions or missing scores. This alone does not establish improvement. |
| Stopped on regression | A candidate failed a case that passed in the control, the original or both. Follow the case link to investigate. |
| Stopped on an unverified result | At least one paired answer could not be scored. A required external check may be missing. |
| Stopped | You chose **Stop trials**. An in-flight request can finish and incur charges. Loopomi drops the unfinished pair and makes no further requests. |
| Trial failed | A request failed, an answer was invalid or the approved inputs changed. Check the agent and current plan, then preview again. |
| Interrupted | The process ended before the run finished. Loopomi keeps complete pairs and waits for a new approval. |

The project keeps the history for the source case. Only one batch can run at a time in a project. Closing the panel leaves the batch running. Reopen it to check progress or stop. Removing the source case removes its batch history. The experiment answers remain separate project traces.

## Local API

Use [the local API](api.md) with a saved prompt plan's trace ID and revision. Preview and submission must use the same settings.

| Call | Result |
| --- | --- |
| `research_trial_preview(project, id, revision, current, version, max_trials, agent, model=None, effort=None)` | The exact `before` and `after` messages, combined `message`, approval `stamp`, input `count` per request, `maxCalls`, generated `versions`, `baseline` and candidate `instruction`. No agent request. |
| `run_research_trials(project, id, revision, current, version, max_trials, agent, stamp, preview, model=None, effort=None)` | Submit the approved stamp and combined message as `preview`. Returns the run summary when finished. An accepted approval is single-use, including after a failed request. |
| `research_trials(project, source)` | List runs for the source trace ID, newest first. Poll during submission to see the run ID, status, request count and completed pairs. |
| `stop_research_trials(project, id)` | Request a stop using the **run ID**. The current request may still be in progress while the status is `stopping`. |

Use up to 2,000 characters for `current` and 26 for the version prefix. For a prefix of `retries-v2`, the first pair uses `retries-v2 #1 (control)` and `retries-v2 #1`. Each pair's `experimentId` opens its saved answers through `experiment_result(project, id)`. The `regressed` count compares with the fresh control, and `baselineRegressed` compares with the original. The same case can contribute to both counts. Use the `regressions` list for distinct cases.
