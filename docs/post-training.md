# Post-training

## Choose a starting point

| Goal | Open |
| --- | --- |
| Clean multiple exports or map unfamiliar columns | [New run → Prepare data](training-preparation.md) |
| Prepare a portable SFT, preference or reward model job | [Build recipe](training-recipes.md) |
| Test how reward weights change the preferred completion | [Inspect rollouts → Try reward mix](training-reward-analysis.md) |
| Compare new hyperparameters with previous attempts | [Plan sweep](#plan-a-parameter-sweep) |
| Train and verify several changes locally or over SSH | [Auto training](#auto-training) |

## Inspect a run without training

Choose **Home → Post-training → Explore an SFT example**. Saved runs also appear in [Experiments](desktop.md#experiments). The simulated receipt assistant uses supervised fine-tuning (SFT) with LoRA. You can inspect it offline without a model or GPU.

Select **Replay steps** and pause or scrub to compare points along the two curves. Open **Validate** for the lowest recorded loss. Validation loss reached 1.07 at step 60, then rose to 1.26 at step 120 while training loss kept falling. Would a shorter run give better answers? Compare both runs on the same practice questions. A fresh 60-step schedule can produce different weights from checkpoint 60 of a longer run.

Choose **Compare example answers**. The simulated 60-step run improves from 30 to 34 exact matches on 40 receipts, but it breaks one previously correct answer. Open **Regressed → RF-030** to see the assistant mark a pending payment as settled.

Choose **Try 90 steps** to see a possible outcome halfway between the two training budgets. The simulated follow-up gets 33 receipts right, keeps RF-030 correct and has no regressions against the original 120-step run. Both comparisons use fictional answers and stay out of your experiments. This walkthrough never launches a trainer.

## Inspect training while it runs

Open **Inspect training** from a watched log, a saved job or a remote training mirror. Select a finding in **Diagnosis**. The chart, recipe and proposed experiment use a pinned snapshot. The current step and latest reading keep updating while monitoring is active. **Follow latest** returns to the incoming data.

**Source** links a job to its project. For watched files, Yoomi checks recent local imports for the nearest enclosing repository. Without a match it looks only for eligible recipes beside the selected log. Database run labels never select paths. Select another imported project if needed. Follow a parameter to its declaration and check overrides before editing.

In **Experiment**, preview a patch request with one local file, the finding, numeric evidence and previous observations for this phase. Inspect the exact request before sending. Review the agent’s plan and diff, then apply or discard the local change. A remote checkout stays read-only. Start or deploy the candidate separately.

Use **Verify** to compare the next three readings against a pinned baseline, or enter a single candidate log to compare the last three matching steps of the selected signal. Choose the metric and minimum gain before selecting **Compare logs** or **Start verification**. Switching metrics clears the target. A check already in progress retains its original target. Close the inspector to keep collecting while the training page is active. To verify later, choose **Save baseline** and return to the same run. **Start candidate** begins a new window. Leaving the page stops polling. A missing or rewritten anchor requires fresh collection. Check the six readings under **Readings and checks**. The last 40 local observations are available when reopening this baseline. A lower training loss later in the same job is a trend. Check the token budget, validation loss and paired practice answers before crediting a change. Linked jobs also show the experiment memory for the matching trainer, model, device and data splits.

## Compare a training code change

Open a log in **Watch** or a saved run. Choose **Edit training code** on a recommended trial, or **Edit experiment code** on a metric finding. Review the proposed change in [Code](connect.md#code-experiments). For a rollout issue, expand a group and choose **Edit reward code** to prepare a scorer check without copying the prompt or answers into the request.

After applying a change, run the candidate separately and keep its outputs apart from the baseline. In the code task, enter a log file or folder for one candidate run and choose **Compare logs**. Yoomi reads the log once. It pairs the latest values only when phase, metric, units and step agree. It reports missing measurements, ambiguous sources, detected recipe differences and known failure signals. Earlier finite readings can survive a failed training step.

Equal steps can represent different amounts of work after a batch change. Check tokens processed, sequence lengths, model revision, device, seed and data splits. Use **Compare runs** for paired practice answers from saved runs. Keep the final test separate.

## Explore metrics

Select **Explore metrics** in the post-training workflow. Search for a name, group or original log field. Filter by **Training** or **Validation**. **Compare phases** overlays matching measurements when a single series exists for each phase with the same label, group and unit. The summary stays on the selected series. The table leaves unreported steps blank. A side-by-side latest reading appears only when the last steps match.

Try **Explore example → Explore metrics → Validation · Mean token accuracy → Compare phases**. In the simulated SFT run, training token accuracy rises from 76% at step 60 to 91% at step 120 while validation falls from 78% to 71%. Check paired answers before choosing a checkpoint. [TRL's token accuracy](https://huggingface.co/docs/trl/main/en/sft_trainer#logged-metrics) scores the predicted tokens under the training mask. A full answer can still be wrong.

| Group | Measurements to look for | How to interpret them |
| --- | --- | --- |
| Objective | Training and validation loss, mean token accuracy | Check the gap on a fixed split. Keep per-step loss separate from the whole-run average. |
| Preferences | Chosen and rejected rewards, margin, accuracy, log probabilities | A wider [DPO margin](https://huggingface.co/docs/trl/main/en/dpo_trainer#logged-metrics) can come from either side of the pair. |
| Rewards | Reward, standard deviation, zero spread, critic scores | Check whether the scorer distinguishes different answers to the same prompt. |
| Rollouts | Completion length, truncated completions, responses at the length cap | Review termination and token budgets separately. |
| Policy | KL, entropy, policy clipping | [GRPO policy clipping](https://huggingface.co/docs/trl/main/en/grpo_trainer#logged-metrics) concerns the update. Completion clipping concerns the generated text. |
| Optimization | Learning rate, gradient norm, epoch | Compare spikes with the schedule and validation checks. |
| Throughput | Step duration, batch tokens, generation time, tokens per second | Keep [verl throughput per GPU](https://github.com/verl-project/verl/blob/main/verl/trainer/ppo/metric_utils.py) separate from whole-job throughput. |
| Resources | Peak allocated and reserved memory, host memory | Check which memory pool the trainer actually measured. |

For a second exercise, open the [simulated GRPO log](../examples/training-metrics/grpo-simulated.jsonl) in **Analyze training**. Search for **Reward** and compare phases. Training reward rises to 0.78 while validation reward slips from 0.48 to 0.44. Check `frac_reward_zero_std` and `completions/clipped_ratio` alongside the answers. The example contains no model outputs.

The explorer shows recognized numeric fields supplied by the current run. It preserves step numbers, source tags and units, shows ratios as percentages, and uses at most 120 representative points per chart. Summary values use the full set of valid steps. Extra series stay local when you preview an agent review. Check the exact summary before sending it.

## Inspect training rollouts

Open **Post-training → Inspect rollouts → Try example**. Start with group 4. Two copies of the answer `3` receive different scores for the same division question. Recheck the scorer, environment state and reward weights before changing the policy. Group 1 shows a different pattern. Two distinct wrong answers receive the same score. A tie can be appropriate.

Use **Analyze file** to open your own training JSONL. Use one format throughout, one object per answer.

```json
{"step":42,"input":"What is 7 + 8?","output":"14","score":0}
{"step":42,"input":"What is 7 + 8?","output":"15","score":1}
```

Yoomi reads the [verl generation fields](https://github.com/verl-project/verl/blob/main/verl/trainer/ppo/v1/trainer_base.py) shown above. It also accepts `step`, `prompt`, `completion` and `reward`. Select **training** samples only. A validation export can have the same shape. Keep final test questions out of tuning.

- **Same reward** groups received one score across all answers. Check a few against an independent rubric. A tie can mean every answer is right, every answer is wrong or the scorer missed a meaningful difference.
- **Identical answers** groups contain a single distinct response. Check sampling seeds, caching and duplicate records before increasing the number of generations.
- **Conflicting scores** groups contain identical text with different scores. Replay the scorer under controlled conditions. Different tool states or a stochastic judge may explain the difference.

Prompts must match exactly within one step. Yoomi counts repeated groups separately from single answers. The filters overlap. Group IDs reflect file order. The suggested group appears first. The overview contains no prompt or response text. Opening a group checks the file again and returns only that group's prompt, answers and scores. **Copy review plan** copies aggregate observations and a proposed check without raw examples. No training data is removed or sent to a provider.

Use a local UTF-8 JSONL file with at most 20,000 rows and 500 MB. Each record and each opened group's combined text must fit within 4 MiB. See the [rollout API](api.md#inspect-training-rollouts).

### Use a TRL completion table

The [TRL GRPO trainer](https://github.com/huggingface/trl/blob/main/trl/trainer/grpo_trainer.py) can log completions as Parquet with one column per reward function. With PyArrow in the Yoomi runtime, [open the table directly and compare two rewards](training-integrations.md#compare-trl-reward-functions). For a JSONL export, run the optional [export helper](../examples/trl-rollouts/export.py) in the source tree. Choose one logged reward column, such as `accuracy_reward`. Replace the sample path and column name with your own. Run this once per component to audit a multi-reward setup.

```sh
uv run --no-project --with pyarrow python examples/trl-rollouts/export.py \
  output/completions/completions_00042.parquet rollouts.jsonl \
  --reward-column accuracy_reward
```

Only use trusted files. The helper writes a new local file containing step, prompt, completion and the selected score. Structured chats become JSON text with roles preserved. The exported file contains private examples. The helper refuses to overwrite files, substitute advantages for rewards or silently drop missing scores. The helper needs PyArrow in the conversion environment. To exercise the export with a temporary fixture from a checkout with Yoomi installed in `.venv`, run `uv run --no-project --python .venv/bin/python --with pyarrow python examples/trl-rollouts/check.py`.

### Interpret live signals

Open **Analyze training** with an existing log. Yoomi looks for three consecutive readings at distinct steps before raising these warnings. Yoomi defines these review thresholds locally. They never change settings automatically.

| Logged training metric | Review threshold | Check next |
| --- | --- | --- |
| [TRL](https://huggingface.co/docs/trl/main/en/grpo_trainer) `frac_reward_zero_std` | ≥80% | Check how rewards are normalized. Inspect same-prompt groups to see whether the signal reflects ties or duplicates. Batch-level normalization can change the interpretation. |
| [TRL](https://github.com/huggingface/trl/blob/main/trl/trainer/grpo_trainer.py) `completions/clipped_ratio` | ≥20% | Check stop tokens and truncated answers. Test a larger completion budget on fixed prompts and compare task quality and token use. |
| [verl](https://github.com/verl-project/verl/blob/main/verl/trainer/ppo/metric_utils.py) `response_length/clip_ratio` | ≥20% | Check finish reasons. A response can end naturally at the length cap. |

The log and the rollout file are independent inputs. Confirm that you select the same experiment and step before drawing conclusions. These checks do not launch a GRPO trainer.

### What to check before the next run

| Training question | Open-source reference | What to do in Yoomi |
| --- | --- | --- |
| Is the model learning the right tokens? | [Axolotl dataset formats](https://docs.axolotl.ai/docs/dataset-formats/) shows how training masks control supervision. | Check split overlap and label conflicts here. Inspect rendered chat templates and token labels in the trainer before committing GPU time. |
| Do preferred answers earn higher rewards? | [TRL DPO metrics](https://huggingface.co/docs/trl/main/en/dpo_trainer) track reward margin and preference accuracy. | Inspect both metrics under **Train**. Check the chosen and rejected pair for label reversals or truncation. |
| Which groups deserve review before filtering? | [OpenRLHF](https://github.com/OpenRLHF/OpenRLHF) supports dynamic filtering based on generated scores. | Inspect ties and conflicting scores first. Yoomi leaves filtering decisions to the training pipeline. |
| Does a candidate preserve correct answers? | [Unsloth Studio](https://unsloth.ai/docs) supports side-by-side model comparison. | Compare matched practice answers. Review every regression even when the overall score improves. |

## Check data before training

For your first run, open **Post-training → Runs → Dataset files**. Choose **SFT** for one target answer per prompt or **DPO** for a preferred and a rejected answer. Drop a dataset with at least eight distinct prompts, choose a file or enter a local path. Yoomi prepares the splits and opens **New run** for review.

If you already have runs, open **Post-training → New run** directly. On native Windows, choose **Prepare data**. Under **Data source**, choose where the examples already live.

- **File path** reads a file on the machine running Yoomi, including mounted storage. **Local file** accepts a file from your browser.
- **Dataset folder** reads [split files or numbered shards](training-sources.md) together. **Previous run** reuses the saved splits for a comparable experiment.
- **Hugging Face** and **SSH computer** [copy one selected file](training-fetch.md) into this project when you approve the copy. The training computer is a separate choice. For a dataset that must stay on its host, keep your existing trainer and use **Watch** to analyze its logs.

For one pool of examples, let Yoomi split it. For existing splits, choose **Use separate files** before importing. Assign each file to **Training**, **Practice** or the optional **Test**. Keep validation questions in Practice and reserve Test for final verification.

Use unique column names in CSV and TSV files. If two columns have the same name, Yoomi stops before selecting an answer or assigning a split. Check which column you intended to use, rename or remove the other one, then import the file again.

**Training method** applies to this run. **Auto-detect** recommends SFT for reference answers and DPO for chosen and rejected pairs. With separate files it uses only training rows to infer the method. For DPO, supply `chosen` and `rejected` for training and practice, and a reference answer for the final test. Data from Eval or a saved run carries its original method.

If automatic detection finds mixed examples, separate the data or choose a method explicitly. When splitting a single file, SFT uses the chosen answer from a pair and DPO leaves out examples without pairs. Check the conversion notes and counts before continuing. For existing splits, fix any incompatible rows before training.

- Fix invalid rows, duplicate IDs, contradictory labels and questions that cross split boundaries. Matching uses the training engine's question keys. Review paraphrases separately.
- Review warnings about repeated questions, ignored columns, small evaluation splits or an answer covering at least 80% of ten or more examples. Warnings allow you to continue.
- Expand **Prompt and answer statistics** to inspect lengths and answer concentration. P95 is the length at or below which 95% of the rows fall. Lengths are in characters. Test rows stay hidden.
- **Check again** reads the files shown for the run. If you updated a source after copying, splitting or converting it, import it again. Yoomi rechecks the audited inputs before preparing the job.

Checks run locally. The final audit accepts up to 20,000 rows and 500 MB per split, with a 4 MiB record limit. Folder and Parquet imports have a 128 MiB limit. Remote copies have a 64 MiB limit per file. You can also use JSON arrays or TSV for individual splits. See [training examples from an agent](eval.md#send-corrections-to-train) to start with reviewed corrections.

### Compare data distributions

Open **Compare data distributions** after a successful check. Switch between prompts, answers and, for DPO, rejected answers. Each bar shows the share of that split in a character band, with upper limits of 64, 256, 1,024 and 4,096, plus a final band for longer text. The gap is half the sum of absolute differences in those shares. Treat a gap on a small practice set as a reason to inspect coverage. Actual token limits depend on your tokenizer and template.

For DPO, check how often chosen answers are longer, shorter or the same length. A skew can warrant a [length bias check](https://arxiv.org/abs/2403.19159). Yoomi flags pairs with at least 90% Jaccard overlap between sets of three-character sequences after case folding and whitespace normalization. It lists up to five row numbers per split for local review. The similarity scan skips answers over 4,096 characters and uses a budget of four million characters per split. Length statistics still cover all valid pairs. A single changed number or negation may explain the preference. The check never removes pairs.

**Ask about data** previews the aggregate statistics for an optional agent review. Approve the exact summary to request an observation, an inspection, an experiment and a rejection criterion. File paths, row numbers, examples and test measurements stay out of the request. A change to any split invalidates the preview.

## Open your own run

- Under **Train → Watch**, open a training folder, log or recipe. Watch follows TensorBoard, MLflow, Trackio, `trainer_state.json`, and JSON Lines or CSV metrics with a step number. For multiple runs, choose **Analyze** beside one run. The charts can show up to five together. **Keep as a run** needs a loss series and retains supported extra metrics at their original steps. Keep the source log for fields the explorer does not recognize.
- For a Yoomi job, open **Train → Runs** and select the run. **Remote mirror** uses progress already copied from the training computer. Opening the report starts no SSH connection or training job.

**Data** shows available split sizes. **Recipe** shows saved job settings or hints from nearby files. **Train** and **Validate** summarize recorded measurements. **Verify** shows available practice scores. A recipe alone cannot establish that training ran.

For external logs, keep the recipe in the run folder. Yoomi checks common files such as `train.py`, `config.yaml`, `training_args.json` and `adapter_config.json`. It reads literal settings without executing scripts. It skips recipe detection for MLflow and Trackio logs. The recipe scan checks up to 2,048 directory entries and reads up to 16 files (256 KiB each, 1 MiB total). Open one recipe directly if hints conflict. A recipe in the project root is shown separately when it cannot be linked to a nested log. Its settings stay out of the recommendations.

## Investigate a training pattern

In **Metric diagnosis**, select a finding and inspect the aligned steps. For example, the receipt assistant reports five validation checks. The two checks after its minimum exceed that low by more than 2% as training loss falls. The divergence check can flag that pattern without computing a correlation on five points.

Yoomi also checks supported combinations such as gradient norm and loss, preference accuracy and margin, reward and KL divergence, completion length and reward, and step time and throughput. Missing readings stay empty. Automatic checks match steps before reducing the data for display. Conflicting aliases for one field are excluded from automatic checks. Use **Compare metrics** for other pairs within the most recent 120 readings per series.

[Ask your agent to investigate](workflows.md#investigate-with-your-agent) or watch for the next new finding. On a supported local run, use **Review suggested change** or **Review trial**. You can edit the value before creating a draft. For an external trainer, copy the proposed change and verification criteria. The outcome bar in **Practice results** separates regressions, fixes, remaining failures and retained successes among paired cases. Capped and unverified responses appear separately.

## Pick one experiment

| Observed pattern | What to check |
| --- | --- |
| Validation loss rises after a low | Compare an earlier stopping point on fixed practice examples. |
| Preference margin or accuracy is low | Check chosen and rejected completions for reversed labels or truncation. |
| KL rises or entropy falls without a reward gain | Compare multiple answers to identical prompts and inspect the reward components. |

When the evidence supports a specific trial, Yoomi proposes one change and explains what to measure. For example, if validation loss stays above an earlier low through the last two checks of a completed schedule, try the step count at that low. After an out-of-memory stop, try half the original batch size if the batch had at least two rows. A non-finite loss stop can suggest a lower initial learning rate. A timeout can suggest a smaller step budget.

Use **Copy experiment plan** to take the measurements, proposed value, known fixed settings and success criteria to an external trainer or remote GPU. Keep the final test separate from tuning.

Choose **Plan a trial** on an eligible run, or **Review trial** to start from a suggested change. Edit the step budget, initial learning rate or batch size. Review the old and new values and select **Create draft**. Changing batch size preserves the step budget, so the total number of examples seen can change. All other settings stay fixed. Yoomi checks the original job, dependencies and data before drafting. Choose **Start training** separately. Once both linked runs finish, the report compares available practice scores and loss if the model revision, data, method, tool version, device and other settings match.

Drafts require a finished, failed or stopped local job created in Yoomi with a supported trainer version. External logs, remote runs and the example cannot create local drafts. For multiple jobs, **Train → Plan runs → Plan and train** starts training within your run and time limits using a fixed plan or your agent.

## Auto training

Open a finished Yoomi run and select **Auto training**, or go to **Post-training → Plan runs → Auto training**. Keep at least 30 distinct practice questions for verification. Use a completed schedule with the original job files, template, pinned model revision and trainer dependencies. Resolve capped answers and previously released test sets before starting. For third-party logs, start in **Watch**. The loop needs a reproducible job to train.

1. Choose the baseline and training computer. Local training uses the installed trainer and model. For a remote GPU, first [connect your Linux computer over SSH](remote-gpu.md#train-over-ssh). It needs an NVIDIA GPU and uv. Choose a downloadable model. MLX-LM remains local.
2. Select **Practice accuracy**, **GPU memory** or **Token throughput**. Leave **Trial parameter** on **Suggested changes** for an adaptive plan. To bound the search further, choose learning rate, steps or rows per step and optionally supply up to eight values. For example, a four-row batch can be compared with two and one.
3. Set a trial limit of 1–8 and a wall-clock budget of 1–1,440 minutes. The default is three trials within one hour. Choose **Local planner** to use the built-in rules or **Use agent** to select a configured planner such as Codex or Claude Code.
4. Select **Preview training loop**. Inspect the GPU, proposed changes, data transfer and optional agent message. Preview uses the saved GPU inventory. It starts no jobs. After approval, **Start auto training** can install the trainer on the selected host, download model weights there, train and score each trial. Compute and provider charges may apply.
5. Follow the plan in **Plan runs**. Open the run to see its metrics. Expand **Training configuration diff** for the generated patch or **Agent assessment** for the hypothesis and check. Use **Compare practice answers** to examine individual fixes and regressions. **Review in Code** hands the result to a separate code review where you can attach files and approve broader changes.

### What the loop runs

Each trial gets a new job and changes one logical parameter from the same reference. Yoomi regenerates the trainer configuration, checks the job inputs and records the actual changes in `improve/<session>/round-<n>/config.patch`. A single batch-size setting may change both training and evaluation batches. Total examples seen can change with batch size or steps. The original files and adapters stay intact.

When moving a run to a GPU or using an older run without a recorded GPU identity, Yoomi first measures a new reference with the baseline settings on that GPU. This is one additional job **inside the time budget**, separate from the trial count. The SSH address, card index, model and reported memory are checked against the reviewed destination. Identical replacement cards at the same index cannot be distinguished. Training data, practice questions, the system prompt and trainer files go to that computer. Model weights are downloaded there if needed. Final test questions stay local.

With an agent, each round sends at most one request containing aggregate measurements, settings, previous outcomes and numbered candidates. The first measured GPU reference can change the initial suggestions. The agent can select a candidate or stop. Yoomi validates the choice and generates the configuration. The automatic path accepts no model-written shell commands or Python. Inspect the exact messages and responses from the session. The local planner uses the same evidence without a model call.

### How results are verified

- **Practice accuracy** requires at least five newly correct answers and no previously correct answer turning wrong. With one to four, luck alone could explain the gain, so the trial is a **candidate**. This is the rule of `yoomi compare`: for one trial, at most a 5% chance of luck. More trials give luck more chances. If a scored baseline has one to four wrong answers left, the preview says that only a candidate is possible. You can still start. The comparison uses every practice case and checks the adapter, prompt, token limit and answer grouping.
- **GPU memory** requires at least a 2% reduction in sampled peak usage. **Token throughput** requires at least a 2% increase in median token rate. Both need three or more matched readings or intervals and no practice regressions. Incomplete measurements remain inconclusive. The 2% threshold is a practical filter. Repeat the trial under comparable load before interpreting small gains.
- A regression, a flat result or a candidate feeds the next round. The planner avoids earlier matching attempts. After an out-of-memory failure it can only try an eligible smaller batch. The loop stops on a verified gain, a candidate with every practice answer right, insufficient evidence, no eligible change, an agent stop, a nonrecoverable failure or an exhausted budget. Without a verified gain, the result names the strongest candidate. It never deploys the adapter or consumes the final test. Compare a candidate with the baseline on fresh questions before adopting it. **Use the test questions** cannot settle this, because it compares the run with its own base model.

**Stop** cancels the active work. **Carry on** resumes an eligible interrupted plan using the same deadline, account, destination and saved rounds. Reopening the app never resets the budget. An interrupted agent request without a saved decision needs a new preview to avoid duplicate charges. The remote worker also enforces its own remaining time during training and practice scoring. Network delays, setup, shutdown and copying results can delay the status update. A time limit is not a billing cap. Check the host directly if a disconnection prevents confirmation.

## Plan a parameter sweep

On an eligible local baseline, select **Plan sweep**. Choose a goal and use suggested values or enter up to eight values for one parameter. For example, set **Rows per step** to `2, 4, 8`. If the baseline uses four and you previously tried two, only eight remains. Check the planned steps and batch size before creating drafts. Every candidate changes one parameter from the same baseline, so the total number of training rows seen can change.

Like an [Optuna grid](https://optuna.readthedocs.io/en/stable/reference/samplers/generated/optuna.samplers.GridSampler.html), the values are explicit. Yoomi tests one variable at a time and reserves prior attempts, including failures and unfinished trials. A different system prompt or chat template makes a separate experiment. This planner runs locally without Optuna.

Choose **Ask agent to choose** to review exactly what the selected agent will receive. When available, the summary includes paired hardware readings from comparable runs. The agent can recommend a listed candidate or defer until there is more evidence. Compare its hypothesis with the stated check and rejection criteria. Use **Select agent pick** or check the candidates yourself. **Create selected drafts** creates jobs without launching them. Open a draft to start it. The source job, history and evidence are checked again before drafting. Refresh the plan if they change.

Use **Experiment memory** to track outcomes. Compare practice fixes and regressions against the same baseline. For speed or memory, compare on the same device with similar sequence lengths and warmup. A smaller batch may reduce memory while slowing training. Reserve the final test for verification.

For an external log or remote mirror, **Ask my agent → Review in Code** carries the reviewed investigation into a code task. Select the relevant files and review the next request before sending it. Re-run the external trainer separately and compare the candidate log with the baseline.

## Compare practice answers

Suppose a candidate goes from 30 to 34 exact matches on 40 receipts. It fixed five and broke one. A developer who only sees the net gain might miss a previously correct refund.

1. Open the finished run and select **Ask the practice questions**. To compare against its original model, also select **Ask the model before training**. To compare two trained runs, collect practice answers for each.
2. On a linked trial choose **Review paired answers** to compare with the original run. You can also choose **Compare runs** from the run or the Runs list. Home and the run page prefer a linked trial’s source when that source has saved practice answers. Change the baseline or swap two runs to inspect another pair.
3. Check the setting differences and exact matches. **Regressed** puts newly broken answers first. Expand an ID to see the question, expected answer and both responses. DPO comparisons use the reference answer, usually the chosen completion. Exact match cannot establish a general preference win.
4. Check the recommendation. Choose **Revise**, **Keep baseline** or **Advance to held-out**. Add a note and **Save review**. Find it in **Experiments → Post-training**. Open the candidate to plan the next trial or explicitly request a final test.

Advancing requires at least 30 fully paired, distinct questions, one or more fixes, no regressions and no recorded use of the same held-out set. The final test also checks for overlap with previously released questions. Capped answers and pairs with different input lengths or grouping are excluded. A changed model revision, trainer, prompt, template, practice set, device or incompatible answer settings can prevent comparison. Missing evidence is shown separately. A lower loss alone cannot qualify a candidate.

### Review a follow-up

When the new run fixes some answers and breaks others, Yoomi keeps the baseline as the reference. If both runs completed their full schedules and only one supported setting changed, Yoomi can suggest an intermediate value.

- For a shorter schedule, try the midpoint in whole steps.
- For a learning rate change, try the geometric mean rounded to two significant digits.

The value must fall strictly between the two tested settings. These are experiments to check on the same practice cases. The midpoint carries no guarantee of improvement. Incomplete or incompatible evidence, several changes at once, and candidates with no fixes produce no automatic follow-up.

On eligible local comparisons, choose **Review follow-up** and confirm **Create draft**. Yoomi rechecks both runs and the practice evidence. It copies the original baseline, changes the proposed setting and leaves training stopped. After training, compare against that same baseline again. No review is saved automatically.

### Saved evidence

The comparison reads local job files and recorded practice answers. The review saves aggregate results, setting changes and your note. Opening a saved review rechecks its sources and hides case links if the evidence changed. Yoomi now records a checksum when it saves practice answers. For older answer files without an original checksum, edits made before the first comparison that preserve provenance and exact-match counts may go undetected.

Saving a decision leaves weights and test questions untouched. **Use the test questions** checks the candidate against its own base model, even when the practice baseline was another trained run. Use a separate independent evaluation to compare two trained adapters. Test the full agent again if its behavior is what matters.

## Optional agent review

**Ask my agent** previews the method, tuning, numeric settings, counts, practice scores, metric summaries and finding codes. **Suggest an experiment** sends that summary to the selected assistant. It excludes raw examples, source files, paths, model names and final test results. Advice changes no settings. On native Windows, use [WSL 2](desktop.md#train-with-wsl-2) for agent reviews and training.

See the [Python API](api.md#post-training-workflows) to automate report collection.
