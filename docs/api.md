# The calls behind Yoomi

The desktop app and the `yoomi` command use the same Python API. The first section covers the training engine. [Around the engine](#around-the-engine) covers agents, other computers and tools.

With Yoomi installed, use `from yoomi import api`. Existing scripts using `from bluefold import api` still work.

- Every value in and out is plain JSON: text, numbers, true/false, lists, objects, null. Paths are text. Times are ISO text in UTC, sizes are bytes.
- `version()` gives Yoomi's version.
- `local_training_active()` returns true while a training run holds the local training lock in this Yoomi home, even if you switch projects.
- Nothing is printed. Every call may be used from several threads and processes at once.
- `project` is the path of a project folder. Installed tools and models use the [local data directory](desktop.md#local-files), normally `~/.bluefold`.
- The engine uses the network for `install`, `search_models`, `model_info` and `download`.
- Training requires macOS or Linux (including a supported WSL 2 distribution). See [Windows mode](desktop.md#windows) for the native subset. The desktop app bundles Python so workers can use `sys.executable`.

## Errors

A call that cannot do what was asked raises `api.Problem`: `str(e)` is one plain sentence for the user, `e.code` a short code, `e.detail` the tool's own last lines or null, `e.link` a page that helps or null. `e.as_dict()` gives `{error, code, detail, link}`.

| Code | Meaning |
| --- | --- |
| `bad_input` | A file, question or value cannot be used. The sentence names the row or the setting |
| `not_found` | No such project item, model, tool, task or file |
| `not_installed` | The tool, or the version this run was made with, is not installed |
| `not_supported` | Not made for this computer, or Yoomi does not do this with this tool |
| `no_internet` `no_space` | As it says |
| `needs_permission` | The model's owner must let you in first. `link` is the page |
| `wrong_file` | A downloaded file is not the file it should be |
| `busy` | A run, an answer or an install is using this |
| `too_long` | A question does not fit |
| `not_ready` | Too early or too late: not trained yet, already started, already answered |
| `changed` | A file was changed after it was made |
| `test_questions` | These test questions were already used, or are still kept back |
| `choose` | A file with results holds more than one model, task or metric. `detail` lists them, one per line |
| `cancelled` `interrupted` | You cancelled it. Or its process disappeared; start it again and it carries on |
| `out_of_memory` | The graphics chip or card was full |
| `tool_failed` `file_error` | The tool, or this computer's file system, reported an error |

## Tasks: anything that can take longer than a few seconds

`install`, `download`, `answer`, `ask` and `count_tokens` return a task at once. It goes on when the caller closes. Any process can watch or cancel it. Asking for a task that is already going on returns that same task.

```json
{"id": "install-trl-1.20.0", "kind": "install", "state": "running", "reason": "Downloading 3 packages",
 "code": null, "detail": null, "link": null, "done": 41000000, "total": 120000000, "unit": "bytes",
 "startedAt": "…", "endedAt": null, "about": {"tool": "trl", "version": "1.20.0"}, "result": null}
```

`state` is `waiting`, `running`, `done`, `failed` or `cancelled`. `reason` is a sentence. `done` and `total` can be null, and `total` can still grow. `unit` can be `bytes`, `packages`, `questions`, `calls` or null. `result` is filled when the state is `done`.

| Call | Result |
| --- | --- |
| `task(id, wait=0)` | The task. With `wait`, returns when it ends or after that many seconds |
| `tasks(kind=None)` | The latest task of each kind and subject, newest first. Asked questions are kept for one day |
| `cancel(id)` | The task, once it has ended |

Training is not a task. It has `start`, `run` and `stop` below, and its record is never removed.

## Tools

| Call | Result |
| --- | --- |
| `tools()` | A list: `id, kind, name, what, note, version, label, license, link, hardware, tested, differs, methods, installable, installed, size, needs, versions, runs`. `size` is the space it takes, `needs` the free space an install asks for. `versions` lists every installed version: `version, folder, size, current`. `runs` has one entry per method: `{"sft": {"canRun": true, "why": null}}`; `why` is a sentence when it cannot run here. `kind` is `train`, `evaluate`, `watch`, `data` or `serve`. `what` says in one sentence what the tool is for, and `note` what to know first, or null. `label` is `Runs, tested`, `Exports a job`, `Reads its results` or `Listed only`. `differs` is text to show where MLX-LM is offered, and null for the others |
| `install(tool, project=None, run=None)` | Task. With `project` and `run`, installs the exact version that run was made with. Result: `tool, version, folder, size` |
| `remove(tool, version=None)` | `{tool, version, freed}`. Runs stay. `busy` while it is used |
| `settings(tool, method)` | A list to build a form from: `name, type, default, min, max, text, group`. `type` is `whole`, `number` or `yes_no`. A default of null means Yoomi chooses, and `text` says how. `group` is `training`, `answers` or `watching` |

A new version of a tool is installed next to the old one. A run is always answered with the version it was made with.

The settings are `epochs, maxSteps, batch, learningRate, loraR, loraAlpha, maxLength, evalEvery, seed` (training), `maxNewTokens, answersAtOnce` (answers) and `timeLimitMinutes, keepAwake, stallSeconds, stallFactor, startSeconds` (watching). `timeLimitMinutes` is null by default and counts from the moment training starts, not while the run waits. `keepAwake` is true by default. Time the Mac sleeps never counts. `epochs` is null in this list: how many times to go through the training rows. By default as often as it takes to show about 800 rows in all, but at most 20 times and at least 3 times (twice above 1,000 rows, once above 3,000), and preference pairs only once. That is the same for every tool. A run's `settings` hold the number that was used. If you give `maxSteps`, it decides alone, and `epochs` stays null unless you gave that too. The watching settings work while Yoomi runs the job, not in a folder you start yourself on another computer.

## Base models

A model is `{name, revision, size, license, chatTemplate, maxTokens, parameters, trainingMemory, folder, from, ready}`. `license` and `maxTokens` can be null. `chatTemplate` says whether it has one. `from` is `downloaded`, `cache` (the usual Hugging Face folder) or `added`.

`trainingMemory` is how many bytes training this model with TRL on this computer takes at least, by the same rule that picks the precision (see "Where a run trains"). It comes from two models we measured, with four short rows per step. More or longer rows and preference pairs take more, and the rest of the computer needs room too. MLX-LM was not measured. `parameters` is how many numbers the model has.

| Call | Result |
| --- | --- |
| `models()` | The models on this computer |
| `search_models(query)` | Up to eight public Hugging Face model IDs tagged with safetensors, ranked by name. Enter at least two letters or digits and at most 200 characters. This call uses no login. Set `HF_HUB_OFFLINE=1` to disable suggestions from the Hub. |
| `add_model(folder, name=None)` | The model. The folder is used where it is, not copied. A folder without a known revision gets one made from its files, and is refused later if they were changed |
| `model_info(name, revision=None)` | Before a download: `name, revision, parameters, trainingMemory, size, left, license, files, needsPermission, link, ready`. If the server does not say how many `parameters` there are, they are worked out from the size of the files, two bytes each. `left` is what still has to be downloaded |
| `download(name, revision=None)` | Task, in bytes. Every file is checked against its published hash. Started again, it carries on. Result: the model |

A download uses the Hugging Face login already on this computer. The token is read when it is needed, sent only to Hugging Face, and never copied, stored or shown.

## Before a run

| Call | Result |
| --- | --- |
| `check_files(train, practice, test=None, method="sft")` | `{rows: {train, practice, test}, ignored: {train: ["source"], …}}`. Unknown columns are ignored and named here. A field inside a message is named like `messages.name` |
| `count_tokens(questions, model=None, revision=None, project=None, run=None, system=None, max_new_tokens=0, limit=None, thinking=False)` | Task. Result: `{counts: [{id, tokens, tooLong}], longest, limit, tooLong}`. A question is too long when its tokens and `max_new_tokens` together exceed `limit`, by default the model's own maximum |
| `ask(questions, model=None, revision=None, project=None, run=None, base=False, system=None, max_new_tokens=None, tool=None, thinking=False)` | Task. Result: `{model, device, answers: [{id, response, thinking, tokens, inputTokens, capped, ms}]}`. While it runs, `result` holds the answers so far |

For separate files, `check_files`, `create_run` and `set_test` reject rows whose recognized `split` label disagrees with the file's role. For example, a row marked `test` cannot go into the training file. The labels `validation`, `valid`, `val` and `dev` mean `practice`. Unrecognized labels remain ignored metadata.

`questions` is one text, or a list of `{"id": …, "prompt": …}` or `{"id": …, "messages": […]}`. Give either `model` with `revision` (and the `project`, if there is one), or `project` with `run`. With a run, `base=True` asks the model as it was before training, and `system=None` means the run's own system prompt; `""` means none. This is the same for `count_tokens`. Answers are always the most likely ones, without chance.

`count_tokens` and `ask` need one of the tools that train here (TRL, LlamaFactory, ms-swift or MLX-LM), and give `not_installed` otherwise. With a run they use that run's tool. Without one, `ask` prefers MLX-LM if it is installed, because it is faster on a Mac. To compare a base model with a run, give the `tool` you train with: the two can differ in a word here and there.

The model stays loaded between questions, for everyone who asks. It leaves by itself after five minutes without a question, or at once when a run wants to start. `close_model()` ends it now. Give `project` with a base model as well: only then can Yoomi refuse that project's test questions, with `test_questions`. They work once, through `release`.

### Models that think before they answer

Some models have a switch in their chat template, called `enable_thinking` or `thinking`. Yoomi finds it by putting a question through the template with the switch on and off. A model without one keeps its template byte for byte.

- Thinking is switched off in `create_run`, `ask` and `count_tokens`. `thinking=True` leaves it on. It also stays on when a training or practice answer contains thinking.
- A chat template you give as a file is never changed.
- With a run, its own template decides. Asking a run that was trained without thinking for `thinking=True` is refused.
- `response` never holds the thinking. It is what comes after the last end mark. The rest is in `thinking`, which is null when there is none.
- If the answer is cut off while the model still thinks, `response` is empty, `capped` is true, and it counts as not answered. With `thinking=True`, give it more room with `max_new_tokens` or `maxNewTokens`.

## Runs

| Call | Result |
| --- | --- |
| `create_run(project, train, practice, test=None, tool="trl", method="sft", model=None, revision=None, model_dir=None, system="", chat_template=None, device=None, settings=None, note="", tag=None, thinking=False)` | `{run, created, tag, folder, rows, ignored, notes, device, thinking, configCheck, testQuestionsUsed}`. `settings` holds only what differs from the defaults. `notes` are sentences to show. The test questions can come later. With a `tag` that this project already has, nothing is made and nothing is compared: you get the run made with it, with `created` false, even if the files are gone |
| `set_test(project, run, test)` | `{run, rows, ignored}`. Gives a run its test questions, or replaces them, until they are released. Before, during and after training. Refuses questions that are in this run's training or practice rows (`bad_input`) or already used in this project (`test_questions`). The sentence names the first three, `detail` has all IDs, one per line |
| `set_time_limit(project, run, minutes)` | The run. Also while it trains; null means no limit. A limit that has already passed ends the run at once |
| `start(project, run)` | The run. It trains without the caller. Waits its turn when another run is training |
| `stop(project, run)` | The run, once it has ended |
| `runs(project)` | Every run ever made, oldest first |
| `run(project, run)` | One run |
| `metrics(project, run, after=0)` | `{rows, next}`. Give `next` as `after` to get only new rows |
| `answer(project, run, part="practice", base=False)` | Task, in questions. Result: `{run, part, file, rows, matches, note, atOnce}`. See "Several questions at once" |
| `answers(project, run, part="practice", base=False)` | A list: `id, question, right, response, thinking, matches, tokens, inputTokens, ms, capped`. `ms` is the time for this answer alone, without loading the model. Only up to 8 questions of a part have it, the others have null; see "Several questions at once" |
| `release(project, run)` | `{run, questions, file}`. Gives the test questions to one run, once. After that both sides can answer them, see below |
| `import_job(project, folder, stopped=None)` | A job folder that ran elsewhere. `stopped` says who ended it there, if somebody did: `"you"`, or `"time_limit 15"` with the minutes. The result also has the run's `note`, or null |
| `import_run(project, metrics=None, adapter=None, answers=None, part="practice", name="", data_set=None)` | A run made without Yoomi |
| `import_answers(project, run, file, part="practice")` | Answers made elsewhere, for a run that is here |

A run has the same fields for every tool: `run, folder, tool, toolVersion, toolInstalled, method, model, revision, set, rows, ignored, settings, origin, tag, userNote, note, createdAt, state, reason, endedBy, startedAt, endedAt, step, totalSteps, secondsLeft, practiceLoss, practiceLossBefore, practiceLossAfter, practiceLossWhy, warnings, answers, testQuestions, logTail, device, thinking, thinkingNote`. A field that is not known is null. While it trains there are a few more, such as `trainingPid`, for looking into problems.

- `state`: `ready, waiting, running, stalled, finished, failed, stopped, unknown`. It says how the process went.
- `endedBy`: why it ended, for the program: `done, you, time_limit, not_a_number, out_of_memory, killed, disappeared, tool_failed, unknown`. Null before the end.
- `userNote` is yours. `note` is a remark from Yoomi: that the run's folder is missing, or that an older NVIDIA card trained in another precision (see "Where a run trains").
- `logTail`: after a failure or a normal end, the last 15 lines of the training itself. Answers given before or after it are left out, and `reason` comes from the same lines.
- `practiceLoss`: `down, not_down, unknown`. It says what happened to the loss on the practice rows, not that the model is better. `practice_text(value)` gives the words to show, and null for null. The field is null until the run starts.
- `device`: `metal` (the graphics chip of a Mac), `cuda` (an NVIDIA card) or `cpu`.
- `thinking`: `off` when Yoomi switched it off, `on` when the model thinks before it answers, null when the model has no such switch or you gave the template.
- `thinkingNote`: a sentence to show in a report, or null. With thinking off it says that the model before training also answers without thinking, so a better result means better than that.
- `secondsLeft` is null until there have been a few steps, and is a rough guess.
- `set` names the training and practice rows. Two runs with the same `set` had the same ones. Test questions do not count, because they can come later.
- `rows.test` is 0 while a run has no test questions.
- `warnings`: as soon as a run can tell that it will not finish in time, one of them says so: "About 40 minutes left, but the limit is 15." It goes away when it fits again. It needs five steps to tell.
- `answers` holds `{rows, matches, note, atOnce}` for `practice`, `practice-before` and `test`. `matches` counts answers that are the same text as the right answer, and is null below 30.

### Several questions at once

`answer` and `bash run.sh answer` ask up to `answersAtOnce` questions together. The default is 32 and the allowed range is 1 to 256. Set it to 1 to ask one question at a time. `ask` still asks one at a time, and so does MLX-LM, where the setting is always 1.

- **One plan for both sides.** Before the first answer, the questions are sorted by length and put into groups. The plan is in the run's folder, in `answers/practice-groups.json` or `answers/test-groups.json`. The trained model and the model before training follow the same plan. After an interruption, only the groups that are missing are asked again.
- **Long questions** start in smaller groups: questions and longest answers of one group have at most 16,384 tokens together on an NVIDIA card, and 8,192 elsewhere.
- **When memory runs out**, all groups that are still open are cut in half, and it goes on. Finished answers stay. If a single question does not fit, the task fails with `out_of_memory`.
- **`ms`:** first, up to 8 questions from the shortest to the longest are asked alone, after one that does not count. Those answers only give the time and are thrown away. Both sides use the same 8. All other questions have `ms` null.
- **Do the answers stay the same?** In a group, rounding can decide between two words that are almost equally likely. Short answers of a well trained model stay the same. Long answers, and short ones the model is unsure about, can differ from the answers one at a time. With both sides in the same groups the comparison stays fair.
- **`atOnce`** says how both sides were asked: `{sameWay, trained, before, text}`. `trained` and `before` count the questions by the size of their group, for example `{"32": 64, "16": 16}`, and are null while that side has no answers. `sameWay` is null until both sides have answers, and false when memory ran out only on the second side. Then `text` is a sentence to show, otherwise it is null. `atOnce` itself is null for older answers and files without batching information.
- **Progress** in `log.txt` comes after each group: `answered 64 / 1,000`. Numbers from 1,000 on have a comma.

### Where a run trains

`device` is by default `cuda` with an NVIDIA card, `metal` on a Mac with Apple silicon, and otherwise `cpu`. With TRL you can give any of the three. MLX-LM always uses the chip, and so do LlamaFactory and ms-swift on a Mac. Jobs of Axolotl and Unsloth are always for `cuda`. A run answers on the device and in the precision it was trained with. A model without a run uses the default.

On `metal`, TRL, LlamaFactory and ms-swift use `float32` for models up to about 0.6 billion parameters, the largest we have tried. For larger ones they use `bfloat16` with activation checkpointing, which saves memory. On `cuda` every tool uses `bfloat16`, also with activation checkpointing.

**Older NVIDIA cards** (T4, V100, P100, RTX 20 and GTX) cannot train in `bfloat16`. A TRL job finds out when it starts, trains in `float16` there, and answers in `float16` too. `note` then says: "This NVIDIA card is older than bfloat16, so Yoomi trained in float16." `job.json` and `config.yaml` stay as they were made. Such a card holds the model in `float32` while it trains, so it needs more memory than `trainingMemory` says. Jobs of LlamaFactory, ms-swift and Unsloth stop there before training and say so. If the computer has no usable NVIDIA card, every job stops before training and says so. Jobs made with version 0.1.0 cannot do this: make them again.

If the chip runs out of memory, the run fails, `endedBy` is `out_of_memory` and `reason` says it in one sentence.

**One release is enough for both sides.** After `release(project, run)`, `answer(project, run, "test")` asks the trained model and `answer(project, run, "test", base=True)` asks the same model before training, with the run's own system prompt and chat template. Each can be asked again, for example after an interruption. No other run gets these questions. Before the release both are refused.

Test questions that were given to a run and then replaced stay kept back as well: `ask` refuses them.

A row of metrics has `step` and any of `loss, evalLoss, learningRate, gradNorm, tokens, seconds, memory`. A value that was not a number is null and named in `notANumber`. `memory` is in GiB. On a Mac it is what the whole computer uses, not the training alone, so do not show it as the training's own. It is measured every ten seconds, so the first rows, and a very short run, have none. With TRL, LlamaFactory and ms-swift the practice loss appears while they train. With MLX-LM it appears at step 0 and then, for all checks, after the last step, and `gradNorm` and `memory` are missing. The training loss of MLX-LM also counts one padding token per row, so compare tools by their practice loss.

The same settings do not give the same model in two tools. MLX-LM would put rows of the same length into one batch and leave out rows that do not fill one. Yoomi therefore has it train on one row at a time and add up `batch` of them for every step: all rows are used, in a random order. `step` counts as in the other tools. In `config.yaml` and `log.txt`, MLX-LM counts single rows.

## Compare two results, without training

This needs no tool, no model and no graphics card.

| Call | Result |
| --- | --- |
| `read_results(file)` | `{file, tool, toolVersion, results, notes}`. `results` has one entry for everything that can be compared: `model, task, metric, prompt, kind, higherIsBetter, questions, scored, average, repeats, groups, hasQuestions, hasRightAnswers`. `kind` is `right_wrong` or `score`. `higherIsBetter` is null when the file does not say |
| `compare(old, new=None, project=None, metric=None, task=None, model=None, new_metric=None, new_task=None, new_model=None, lower_is_better=None)` | One comparison, see below. `project` is required, because every comparison is kept there. Leave out `new` when one file holds both models, and give `model` and `new_model`. The names with `new_` are only needed when the new side uses another name |
| `comparisons(project)` | Every comparison ever made in this project, oldest first |

Yoomi recognises a file by its contents:

- **lm-eval**: `samples_*.jsonl` (`--log_samples`). A metric is named with its filter, like `exact_match,first`; `exact_match` is enough when there is one. If `results_*.json` lies beside it, Yoomi reads from there whether a higher score is better, the model's name and the version.
- **Inspect**: `.eval` and `.json` logs. A scorer that gives several values is named like `many/tone`. C, P, I and N count as 1, 0.5, 0 and 0, as in Inspect.
- **promptfoo**: JSON output. The metrics are `pass`, `score` and your named ones. With several prompts, a model is named like `gpt, prompt 2`. An error is no score, although promptfoo writes 0.
- **A table**: CSV, JSON or JSON Lines. It needs `id` or `question`, and `correct` (or `right`, `passed`, `matches`: yes/no, true/false, 1/0) or `score`. It may have `expected`, `answer`, `group`, `repeat`, `model`, `task` and `metric`. An empty cell means no score.

How it compares:

- Question by question. By the question's text when both files hold it, otherwise by ID (`pairedBy`). Two questions that nothing tells apart are refused.
- Repeats of a question are averaged first. A `group` counts once, as the average of its questions (`counted` is then `groups`).
- If the right answer to a question differs between the files, it stops with `bad_input` and names the question.
- A question or group that is in both files, but without a score on one side, counts as lost for "better" and as won for "worse". One missing repeat is enough for that.
- The verdict is `better`, `worse` or `uncertain`: the exact one-sided sign test at 5%, in both directions, with at least 30 questions. If the wins and the average score point in opposite directions, it is uncertain.

A comparison has:

- `id, verdict, sentence, createdAt, old, new` (each side with `file, sha, tool, toolVersion, model, task, metric`), `kind, higherIsBetter`.
- `why`, when it is uncertain: `too_few, luck, same, average, missing`. Otherwise null.
- `questions, before, after, better, worse, same`. `questions` counts only those with a score on both sides. `before` and `after` are average scores; with right or wrong, the share that is right.
- `leftOut`: `{onlyOld, onlyNew, noScore}`.
- `chance`: how often luck alone gives a result this clear in the direction seen, with two equally good models. Between 0 and 1. Questions without a score are already counted against it.
- `gain`, only for right or wrong without partial averages, otherwise null: `{seen, atLeast, atMost}` in percentage points. When it is better, `atLeast` is the gain it can be sure of. When it is worse, `atMost` is negative and is the loss it can be sure of.
- `needed`: about how many new questions would settle it, planned with half of the gain seen here. Null when that is not the problem, or when no difference was seen.
- `comparedBefore`: how many earlier comparisons in this project share at least half of these questions.
- `cannotKnow`: always show this sentence. `notes`: more sentences to show.
- `changedFile`: JSON Lines with every changed question: `change, id, question, right, group, old: {score, answer}, new: {score, answer}`. `noScoreFile`: the same for questions without a score, or null.

`yoomi compare` ends with exit code 0, or 2 if the files cannot be compared. With `--fail-if worse` or `--fail-if not-better`: 1 when that is the case, 3 when the result is still uncertain, 0 otherwise.

## Names

These names change only after we have told you. New fields and new codes can be added, so ignore what you do not know.

# Around the engine

These calls are in `yoomi.api` only. They connect the engine to agents, other computers and other tools.

## Client preferences

`client_preferences()` returns the saved overrides for windows that use the same Yoomi home. With no overrides it returns `{}`. The desktop and browser clients share these settings when they use the same home, including on native Windows. Agent choices use `agent_preference()` separately. The desktop updater manages its own consent.

`set_client_preferences(changes)` merges a JSON object into the saved settings in one atomic operation and returns the resulting overrides. Omit a key to keep it or pass `null` (Python `None`) to restore its default. An unknown key or invalid value rejects the entire change with `bad_input`.

```python
api.set_client_preferences({"theme": "dark", "colorTheme": "github", "fontSize": 14})
api.set_client_preferences({"theme": None})  # Follow the system while keeping GitHub colors and the font size.
```

| Key | Allowed values |
| --- | --- |
| `theme` | `system`, `light`, `dark` |
| `colorTheme` | `bluefold` (Yoomi’s default palette), `github`, `vscode`, `solarized` |
| `font` | `system`, `inter`, `serif`, `mono` |
| `fontSize` | Integer from 12 to 16 |
| `readingSize` | 15, 17, 19, 21 or 23 pixels |
| `readingFont` | `app` or `serif` |
| `readingWidth` | `compact`, `wide` (default) or `full` |
| `readingSpacing` | `tight`, `normal` (default) or `relaxed` |
| `readingBackground` | `auto` (default) or a six-digit RGB color in `#RRGGBB` format, such as `#F7F1E3`. This does not change the app theme. |
| `openReadingAssistant` | Boolean, defaults to `true`. Open the assistant when text is selected in the reader. |
| `codeFont` | `system`, `menlo`, `consolas`, `courier` |
| `reduceMotion`, `sidebarCollapsed`, `showRecent`, `rememberLogs` | Boolean |
| `startPage` | `home`, `eval`, `runs`, `research`, `experiments` |
| `workspace` | `agent`, `training`, `inference` |
| `homeMode` | `manual`, `agent` |
| `liveRefresh` | 1, 2, 5 or 10 seconds |
| `logRefresh` | 2, 5, 10 or 30 seconds |
| `workflowAttempts` | Integer from 1 to 5 |
| `researchTab` | `discover` (Inbox), `deep`, `library`, `questions`, `compare` |
| `automaticAnnouncements` | Boolean, off by default. Allow background checks of the public GitHub feed while the app is open. |
| `taskNotifications`, `notificationBanners` | Boolean, on by default. Save selected task results and show brief in-app alerts, respectively. |

## Notifications

Projects and windows sharing one Yoomi home share a local inbox. Entries contain `id`, `title`, `body`, `source` (local, task or announcement), `level`, `createdAt` and `read`. Official posts also have `expiresAt`. Only the announcement check uses the network. See [receiving notices](desktop.md#notifications) and [publishing an announcement](publishing-updates.md#official-announcements).

| Call | Result |
| --- | --- |
| `notification_inbox(revision=None)` | Returns `{items, revision, checkedAt, failed}` with newest entries first and the last successful GitHub check time, if any. Pass the previous revision to get null for unchanged items. |
| `send_notification(title, body, level="info")` | Saves a local message and returns it. Use a plain single-line title of up to 100 characters, a message of up to 1,000 and a level of `info`, `success`, `warning` or `error`. |
| `mark_notifications_read(ids)` | Marks only the specified list of IDs and returns the current items. Concurrent arrivals remain unread. |
| `dismiss_notification(id)` | Removes one item locally and returns the remaining items. Dismissing a public post hides it on subsequent checks. |
| `check_announcements(automatic=False)` | Checks the official public feed and returns true on success. Automatic checks return false if disabled, busy or within 15 minutes of the last attempt. A failed check raises a problem and keeps the last good feed. |

## Projects and the first run

| Call | Result |
| --- | --- |
| `platform()` | Operating system of the backend. Returns `macos`, `windows` or `linux` (including WSL 2) |
| `projects()` | `[{name, folder, openedAt}]`, the last opened first. A folder that is gone is left out |
| `project_import_preview(source)` | Normalized source, destination, operation and stamp. No network reads |
| `import_project(source, stamp=None, approved=False)` | Analyze a local `{kind:"local", path}`, public `{kind:"github", repo}`, saved `{kind:"ssh", computer, path}` or running `{kind:"service", target, gpu}`. All external reads require the matching stamp and approval. A separate results folder becomes current |
| `project_overview(project)` | Last local snapshot with source, languages, recognized frameworks and databases in `stack`, components, relationships, evidence and suggested checks, or null. A module flow event can include `condition` and `conditionLine` for a recognized Python branch. Its `line` still points to the transition declaration. Reopening never contacts a source |
| `project_file(project, path, revision, stamp=None, approved=False)` | Read one scanned source file from disk or an in-memory snapshot. If the snapshot is unavailable, returns a `restore` preview. Review the destination and pass its `stamp` and `approved=True` to reload the same revision. |
| `project_review_preview(project, component=None)` | Exact summary and stamp for optional agent review. `file-N` in the summary and the answer is the N-th entry of `modules` in the report. Pass a map node ID to include its anonymized call structure and setting values |
| `review_project(project, stamp, preview, agent, model=None, effort=None, approved=False, component=None, request_id=None)` | With approval, request `observation`, `experiment` and `verification` for the reviewed snapshot. Pass a fresh UUID as `request_id` to follow the call with `home_agent_status` or end it with `stop_home_agent` |
| `open_project(folder=None)` | `{name, folder}`, remembered for the window. Without a folder: this one if it holds runs, otherwise the last one, or null |
| `make_project(name)` | A new empty project in `~/Yoomi` |
| `forget_project(folder)` | Only the list forgets it. The folder stays |
| `sample()` | `{files, system, settings, model, revision}` of the bundled sample, ready for `begin` |
| `find_file(path)` | `{path, name}` with `~` filled in, or `not_found` |
| `training_source(project, source)` | [Read a folder, saved run, Parquet file or individual split](training-sources.md). Returns a local `file` to split or `files` to audit with their original boundaries. |
| `training_hub_files(repo, revision="main", approved=False)` | List supported public Hugging Face dataset files at a pinned revision after approval. Returns `revision`, `files` and `truncated`. |
| `training_fetch(project, source, approved=False)` | [Copy one approved SSH or public Hugging Face file](training-fetch.md) into the project. Returns `name`, local `path`, `size` in bytes and the Hub revision when applicable. |
| `split(project, file, method="sft")` | Split one dataset deterministically into training, practice and test files. Returns `files`, `method`, `rows`, `format`, `notes` and `example`. Use `method="auto"` to infer SFT or DPO from the examples. Mixed formats require an explicit choice. |
| `settings(tool, method, rows=None)` | As above. With the number of training rows, `epochs` also has `usual`: how many times a run goes through them if you do not say |
| `begin(project, files, tool, method="sft", model=None, revision=None, system="", settings=None, note="", on=None, go=True, audit_stamp=None)` | Task. Installs the tool and downloads the base model if they are missing, makes the run, and starts it unless `go` is false. Result: `{run}` |

`split` reads JSON, JSON Lines, CSV and TSV: OpenAI messages and preferences, ShareGPT, Alpaca, prompt and completion, question and answer, problem and solution, text and label, chosen and rejected, and exports from Label Studio and Argilla. From Argilla only what people answered counts, not what a model suggested.

`create_run` needs no `revision` here if exactly one model of that name is on this computer.

## Goal-based experiments

- `goal_experiment_example()` returns `data`, `goal` and `budget` for a local support-routing example. With `history=True`, it uses three synthetic source projects in a temporary directory. Two comparable projects favor the larger model, which misses the local latency limit.
- `preview_goal_experiment(data, goal, budget, project=None, history=False, policy=None)` returns development and validation counts, development baseline metrics, the required development case count, methods, reducers, context, protocol and an optional history plan. It does not score validation cases or update the profile.
- `run_goal_experiment(data, goal, budget, project=None, history=False, policy=None, save=False)` calls `yoomi.experiment.run` on the recorded predictions. The report includes development trials, actual order, stop reason, selection, optional validation and a decision. With history, inspect `plan.applicability` and any `fallback`. A recommendation that fails locally leaves only the remaining trial budget for exploration. No code from the file runs, no model is trained and nothing is deployed.

Use `save=True` with a known project and your own data to create a [project report](#project-experiments). This works with either value of `history`.

Pass `data` as UTF-8 JSON text up to 4 MiB. Use one object with an ordered `methods` array of 1–64 distinct names, optional `metrics`, `development` and optional `validation` arrays, up to 5,000 cases combined. Supply at least one development case. For example, this single case compares two versions on exact JSON answers and measured latency.

```json
{
  "protocol": "label-v1",
  "context": {"task": "routing", "domain": "support"},
  "methods": ["compact", "full"],
  "metrics": {"ms": "p95"},
  "development": [{
    "id": "d1", "input": "Reset my PIN", "expected": "access", "required": true,
    "baseline": {"response": "support", "ms": 90},
    "candidates": {
      "compact": {"response": "access", "ms": 70},
      "full": {"response": "access", "ms": 130}
    }
  }]
}
```

For a [staged replay](#stage-a-python-experiment), add a top-level `study` object. For example, with `compact` and `full` in `methods`, the following settings prioritize `compact`. Its expected benefit per unit is 1.6 versus 0.75 for `full`. Only the first fits the estimated work budget.

```json
{
  "area": "inference",
  "pilotSize": 16,
  "estimates": {
    "compact": {"benefit": 2, "cost": 1, "probability": 0.8},
    "full": {"benefit": 3, "cost": 4}
  },
  "workBudget": 1
}
```

All settings are optional. The area defaults to `agent`. When supplied, estimates cover every method, and a work budget requires estimates. The preview exposes `study.order` after prioritization. A separate optional top-level `regression` array uses the validation row format and counts toward the same 5,000-case limit. The frozen winner must pass this check first. Replay timings cover local lookups and comparisons only. Use recorded metrics to compare the original methods.

Use unique text IDs and distinct inputs across all splits. Inputs, expected answers and responses can be any non-null JSON value. Object key order is ignored. Development rows need a baseline and one prediction per method. Validation rows need only the baseline and the selected method. Each prediction contains a response and every declared numeric metric. Use up to 16 custom metrics with `mean`, nearest-rank `p95`, `min`, `max` or `sum`. Set `required` to protect a case even when regressions are allowed. Only a qualifying winner is checked against the baseline on validation. Supply fresh independent cases for subsequent decisions.

Pass `goal` as an object, for example `{"metric":"accuracy","target":100,"maximums":{"ms":150}}`. The default `{}` maximizes accuracy as a percentage. Other fields are `direction` (`maximize` or `minimize`), `minimums`, `maxIncreasePct`, `maxRegressions`, `minGain` and `satisfy`. See [goal semantics](../examples/improvement/#choose-what-counts-as-success). Set `budget` to 1–64 trials.

History is off by default. For real work remove the sample's `"example":true`, supply your own predictions, and select an open project. To use history, include a versioned `protocol` and 1–31 text `context` attributes. Keep method names stable across comparable projects. The desktop adds a development accuracy band and includes metric reducers in protocol matching. Only development summaries with hashed identifiers and context are kept in `goal-experiments.json` under the local profile. This file excludes case data and validation outcomes. The example always uses isolated temporary history, even with a project open.

When history is enabled, pass the same optional `policy` to preview and run. Defaults are `{"minProjects":2,"minSimilarity":0.6,"minAgreement":0.75,"maxAgeDays":90}`. The project count must be a positive integer. Similarity must exceed zero and agreement must exceed 0.5. Both are fractions up to 1. Use a nonnegative whole number of days. Raising `minProjects` to 3 in the example leaves too few comparable projects, so Yoomi starts with the original order. These settings apply only to the current request and stay out of stored experience.

### Selective reranking

`route_example()` returns synthetic support requests as JSON text in `data` and a 50% call limit in `maxCallPct`. Pass both fields to `run_routing(data, maxCallPct=50, strategy="rules", lossWeight=2, costWeight=0, verify=False, reliability=False, recall=False, maxExtraCostPct=25, maxP95Ms=None, project=None, save=False)`. This replays recorded predictions locally without calling a model or deploying a policy. Set `save=True` to keep a [project report](#project-experiments). The default strategy learns rules directly from signal thresholds. Choose `strategy="gain"` to [estimate the benefit of a call](#expected-gain). Gain routing can also [adjust estimates for low confidence](#confidence-reliability) and [expand uncertain shortlists](#dynamic-candidate-recall). Use [joint search](#joint-candidate-and-routing-search) to choose a candidate generator under a P95 limit. All three strategies support [verification after reranking](#verify-reranked-answers).

Supply up to 4 MiB of UTF-8 JSON with a nonempty `development` array, optional `regression` and `validation` arrays and an optional boolean `example` flag. The gain strategy also accepts an optional `evidence` array. Use at most 5,000 cases across all arrays. Each case records the fast prediction, the prediction obtained by reranking and the expected label.

```json
{
  "development": [{
    "id": "d1", "input": "I paid for this twice", "expected": "billing",
    "fast": "orders", "reranked": "billing", "signals": {"margin": 0.2}, "advantage": 1,
    "cost": 0.02, "required": false
  }]
}
```

Use distinct text IDs and distinct non-null JSON inputs within and across splits. IDs and labels must be nonblank strings of up to 4,096 characters. Optional `cost` is the extra cost of reranking this case in consistent units, from 0 to 10¹² (default 1). Set `required` to true for any case that must pass.

Include the same 1–12 finite numeric `signals` on every case. Use only values available **before** reranking, such as the gap between the top two fast scores. Never use the expected label, the reranked result or a value derived from either. Signal names start with an ASCII letter and contain up to 40 ASCII letters, digits or underscores. The reserved names are `id`, `input`, `expected`, `fast`, `reranked`, `signals`, `advantage`, `cost`, `required` and `validation`, regardless of case.

`maxCallPct` is a whole percentage from 0 to 100. On each split the policy must keep the share of requests reranked within this limit, preserve every correct fast prediction and pass all required cases. Development and validation must each improve the number correct. The default strategy selects the most correct development answers, breaking ties by lower cost and then fewer calls. Gain routing ranks by observed net gain, then accuracy, cost and calls. It checks known regressions before opening validation. If no rule survives, validation stays closed. Use fresh cases for another independent check. Future requests may exceed the replay limit.

The report gives the learned `rules`, the development `frontier` of call counts, correct counts and costs, and a `decision` with `reasons`. When a known regression rules out the development leader, Yoomi can select another rule from the same search. The `vetoed` entry records the original rule and the failed checks. Fresh validation cannot trigger another selection. `keep_baseline` means no policy qualified, `needs_validation` means validation was unavailable or the project detected reused inputs or failed to check them, `blocked` means a check prevented approval and `review` means the policy passed. Only `review` includes a non-null `policy` for use with [`yoomi.routing.bind`](../examples/improvement/#learn-when-to-rerank).

Each evaluated split reports `total`, `fastCorrect`, `rerankCorrect`, routed `correct`, `calls`, `cost`, `fullCost` for reranking every case and the IDs in `fixed`, `regressed` and `requiredFailed`. In the example the rule `margin <= 0.5` reranks two of four validation requests and gets all four answers right.

#### Diagnose remaining errors

To check where correct answers were lost, add a top-level `candidates` list to each case of any scored split. Record the actual shortlist presented to the reranker. Include both predictions and use 1–256 distinct text labels. For example, a row with `"fast": "orders"` and `"reranked": "billing"` might have `"candidates": ["orders", "billing", "access"]`. Each split can opt in independently. The list only affects reporting.

The split's `diagnosis` assigns each final error to exactly one list of IDs.

| Field | What the paired recording shows |
| --- | --- |
| `absent` | The shortlist omitted the expected label. |
| `ranking` | The shortlist contained the expected label but the full reranker chose another, even if the route skipped the call. |
| `skipped` | The route skipped a call that would have corrected the answer. |
| `rejected` | The route called the reranker and verification rejected a correct replacement. |

#### Verify reranked answers

Set `verify=True` to check a proposed replacement after a call. Record `advantage` separately from `signals`. Use a finite number where higher values give stronger support for the new answer, such as its reranker score minus the fast answer’s score from the same call. Keep the scoring scale consistent across recordings and live requests. Never derive this value from the expected answer.

Yoomi learns the smallest positive advantage among successful development corrections. If no development fix has positive support, Yoomi keeps the baseline. A different answer must have a positive advantage at least as large as the learned minimum. A missing, null or insufficient advantage keeps the fast answer. A rejected replacement still counts toward calls and cost. Verification is off by default.

When combining gain routing and verification, record `advantage` on the optional `evidence` rows too. The gain model learns from outcomes after applying the development threshold. A proposal without a score counts as keeping the fast answer. The `gain.threshold` governs whether to call the reranker. The separate `verification.threshold` governs whether to use its answer.

```python
from yoomi import api

report = api.run_routing(**api.route_example(), verify=True)
if report["decision"] == "review":
    print(report["verification"]["threshold"])
    print(report["validation"]["verification"])
```

For a verified policy passed to `routing.bind`, have the reranker return `routing.Reranked(response, advantage)`. A plain string supplies no evidence for replacing the fast answer. Only a policy that passes fresh validation is returned for review.

The report’s `verification.threshold` gives the learned minimum when available. Each split’s `verification.beforeCorrect` counts correct answers using the same calls before checking proposed changes. Compare it with the split’s final `correct`. The `accepted` and `rejected` lists contain IDs of proposed changes only. Among rejected changes, `protected` lists losses prevented, `missed` lists fixes forgone and `missing` lists proposals without an advantage.

#### Expected gain

With `strategy="gain"`, Yoomi estimates two outcomes from paired predictions. A fix changes a wrong fast answer to a correct answer. A loss changes a correct fast answer to a wrong one. Both other outcomes contribute zero. Reranking requires a score strictly above the learned nonnegative threshold.

```text
net = P(fix) - lossWeight * P(loss) - costWeight * cost
```

`lossWeight` (1–100, default 2) sets how many fixes offset one loss in the estimate. `costWeight` (0–100, default 0) prices each extra unit of reranking cost in equivalent correct answers. For example, a weight of 0.1 and a cost of 3 reduce the score by 0.3. These preferences never relax the call limit or the protection of correct and required answers.

To estimate rates from separate data, supply a nonempty array of paired records in `evidence`, for example predictions for each training fold made by models fitted on the other folds. Use the same signals and distinct IDs and inputs across all arrays. Yoomi does not score this array as a split. Without separate evidence Yoomi uses development outcomes to estimate rates. Keep regression and fresh validation cases out of the estimates.

Yoomi divides records into at most 16 groups using up to four pre-call signals. Development values supply the candidate boundaries. Each group counts fixes, losses and unchanged correctness. Adding half a count per outcome smooths small groups. By default, a group with no observations never triggers a call. The search tests minimum net gains from 0 through 0.95 in steps of 0.05. A qualifying policy must show positive observed net gain on both development and fresh validation, in addition to all the usual protections.

```python
from yoomi import api, routing

report = api.run_routing(**api.route_example(), strategy="gain")
if report["decision"] == "review":
    quick = routing.Fast("orders", {"margin": 0.2}, cost=0.02)
    print(routing.estimate(report["policy"], quick))
```

`estimate` returns `fix`, `loss`, `net` and the boolean `call` without invoking the reranker or spending any budget. Use the same signal definitions and cost units at prediction time. A predictor created with `routing.bind` can still bypass a recommended call if its absolute budget would be exceeded.

For a selected gain policy, `report["gain"]` includes `threshold`, `lossWeight` and `costWeight`. Each split's `gain` gives estimated totals for the requests selected for reranking in `expectedFixes`, `expectedLosses` and `net`. Compare those estimates with the observed `fixed` and `regressed` lists on fresh data. The `observedNet` score subtracts weighted losses and the weighted cost of all calls from the actual fix count. For skipped requests, `skippedFixes` and `avoidedLosses` count actual changes in the paired recordings. Estimates may be unreliable with few examples or a change in traffic.

#### Confidence reliability

Enable `reliability=True` with `strategy="gain"` to adjust estimates when a signal group has few examples. Supply a separate, nonempty `evidence` array. Include a top-level `confidence` beside `signals` on every case in every array, including evidence. Use a finite number from 0 to 1 available before reranking. Higher values mean more confidence in the fast answer. Leave this option off when you lack independent evidence or a consistent confidence score.

`report["reliability"]` gives `minSupport` (32 evidence cases) and a `cutoff`. Yoomi tries cutoffs covering the lowest 5%, 10% and 20% of development confidence scores, keeping tied scores together and skipping cutoffs that include all cases. A null cutoff leaves estimates unchanged. Only requests at or below the cutoff qualify for an adjustment.

If a group has fewer than 32 evidence cases and no observed losses, Yoomi can borrow fix and loss rates from other groups. This requires at least 32 low-confidence evidence cases outside the group. For a group of size *n*, Yoomi uses the other groups’ smoothed rates for the missing 32 − *n* observations and smooths the combined counts. An empty group can qualify. Yoomi uses the adjusted estimate only if net gain increases. A call still requires net gain strictly above the selected threshold. The call limit and protections for correct and required answers stay in effect. You can also enable [answer verification](#verify-reranked-answers).

For live use, supply `confidence` on every `routing.Fast` prediction even if the cutoff is null, for example `routing.Fast("orders", {"margin": 0.2}, cost=0.02, confidence=0.4)`. With this option enabled, `routing.estimate` also returns `support` (the number of evidence cases in the group), `adjusted` (whether the estimate used the additional evidence) and `baseNet` (the net gain before adjustment).

Each split’s `reliability` lists case IDs in `adjusted` and `extraCalls`. An extra call is one the same policy would have skipped using `baseNet` at the same threshold. The nested `fixed` and `regressed` lists cover only those extra calls. Their outcomes already count toward the split totals.

#### Dynamic candidate recall

Use `strategy="gain", recall=True` with separate `evidence` to test a wider shortlist on uncertain requests. Record both alternatives offline for **every** request in each array. The live route decides whether to call the reranker using the original list's cost, then picks one list before making that call. Supply `confidence` in [0, 1] from a cheap predictor. Lower scores should mean more uncertainty.

```json
{
  "id": "d5", "input": "I forgot my PIN", "expected": "access",
  "fast": "orders", "signals": {"margin": 0.1}, "confidence": 0.1,
  "candidates": ["orders", "billing"], "cost": 2, "reranked": "billing", "advantage": 1,
  "expanded": {
    "candidates": ["orders", "billing", "access"], "cost": 3,
    "reranked": "access", "advantage": 2
  }
}
```

Both lists contain the fast answer and their own proposed answer. The expanded list keeps all original labels and adds at least one, up to 256 distinct labels. Supply the **total** cost of each list in the same unit. The larger list must cost at least as much. With verification enabled each alternative needs its own score advantage to change an answer.

Yoomi first fits a fixed-list gain policy using up to nine development cuts per signal and 36 cuts overall. This control must pass development and known checks on its own. The recall search tests confidence cutoffs at 5% intervals among planned development calls. It ranks them by extra fixes minus weighted losses and extra cost on the separate evidence. Ties favor lower cost, then lower cutoffs. Development and known cases veto any loss of a correct fixed-list answer or budget overrun. Without a qualifying expansion validation stays closed.

`maxExtraCostPct` is a whole percentage from 0 to 100. On each scored split, extra cost must stay within this share of the fixed-list cost for the **same calls**. Fresh validation must also improve net gain over those fixed lists and preserve all of their correct answers. Inspect each split's `recall` to compare `fixedCorrect`, `wideCorrect` and the split's final `correct`. `fixedHits` and `hits` count requests containing the expected label before and after expansion, including unchanged lists on bypassed requests. `recovered` records newly retrieved labels by case ID. Only actual corrections count in `fixed`.

For Python use `routing.run(..., strategy="gain", recall=True, evidence=paired, max_extra_cost_pct=25)`. The [CLI study](../examples/improvement/#expand-uncertain-shortlists) includes live callbacks. For example, a fast predictor could return the following value.

```python
quick = routing.Fast(
    "orders", {"margin": 0.1}, context=["orders", "billing"], cost=2,
    confidence=0.1, expansion=routing.Expansion(3, ["orders", "billing", "access"]),
)
```

`routing.estimate(policy, quick)` reports the original dispatch estimate plus `expand` and the planned total `cost` (zero when skipped). `routing.bind` passes the chosen context and cost to the reranker. Use `max_calls` and `max_cost` for absolute live budgets. They reserve the full selected cost before dispatch. The replay percentages apply to the measured splits only.

#### Joint candidate and routing search

Use `strategy="joint"` with a positive `maxP95Ms` and a separate `evidence` array. Each row describes a fixed shortlist plus one to four alternatives. Variants may replace or remove candidates. Each list must include its own prediction and the fast answer. Use the same variant names on all rows, including evidence. Reserve `fixed` for the original list. Other names start with an ASCII letter and use at most 40 letters, digits, underscores or hyphens.

```json
{
  "id": "d1", "input": "I forgot my PIN", "expected": "access",
  "fast": "orders", "signals": {"margin": 0.1}, "confidence": 0.1,
  "fastMs": 2, "elapsedMs": 73, "cost": 3,
  "candidates": ["orders", "billing", "shipping"], "reranked": "billing", "advantage": 1,
  "variants": {
    "compact": {
      "candidates": ["orders", "access"], "cost": 2, "elapsedMs": 49,
      "reranked": "access", "advantage": 2
    }
  }
}
```

Record both paths offline. `fastMs` measures the fast prediction including routing features. Each `elapsedMs` is the full time including fast prediction and reranking on that list. Supply finite nonnegative milliseconds. Keep timings, ground truth and post-call values outside `signals`. Use total reranking cost for each list in the same units. The predictions and recorded costs may be different for each variant.

Yoomi fits a separate gain rule for each generator with additional gain thresholds near zero. With verification it tries the highest supported development floor first, then 90%, 75% and 50% of that floor if needed. The first qualifying floor per generator is retained. Known cases can veto a route. Among survivors Yoomi prefers higher development net gain, more correct answers, lower P95, lower cost, then fewer calls. The trials for rejected alternatives show development references without the P95 and incremental cost constraints. They cannot qualify for export.

Each split must separately meet the call limit and the extra cost limit (`maxExtraCostPct`, default 25) relative to fixed lists on exactly the same calls. P95 is the 95th percentile by nearest rank including bypasses. A time exactly on the limit passes. A rejected answer still costs the full call. The usual protections for fast and required answers apply. A live failure blocks the selection without retrying on the validation set.

```python
from yoomi import routing

report = routing.run(
    development, strategy="joint", evidence=evidence,
    regression=lambda: known, validation=lambda: fresh,
    verify=True, reliability=True, max_p95_ms=120,
    max_call_pct=50, max_extra_cost_pct=25, cost_weight=0.01,
)
if report["decision"] == "review":
    quick = routing.Fast(
        "orders", {"margin": 0.1}, cost=3, confidence=0.1,
        context=["orders", "billing", "shipping"],
        variants={"compact": routing.Expansion(2, ["orders", "access"])},
    )
    print(routing.estimate(report["policy"], quick))
```

For live inference, return the same variants from your fast predictor. Each `Expansion` carries the replacement cost and context. `routing.bind` reserves the selected cost and passes the selected context to the reranker at most once. `estimate` also gives `variant` and planned `cost`. The P95 check covers a batch of requests and cannot enforce an individual request deadline.

For independent timing, pass `measure(split, policy)` to `routing.run`. It receives a copy of the selected policy and returns a mapping from case IDs to `{"variant": "compact", "response": "access", "called": true, "cost": 2, "elapsedMs": 49}` observations. Use the same rows for that split. Development and known checks run before validation opens. For desktop replay save the observation as `live` on every scored row, omitting evidence. Use one measurement source. Every response, dispatch, strategy and cost must match. Both measured and replay P95 must pass. Without live observations the result uses recorded path times alone.

Inspect `report["joint"]["trials"]` for development comparisons and the selected name. Each split's `joint` section shows fixed and selected label coverage, gains and losses in coverage, fixed cost on the same calls, `replayP95Ms`, `measured` and `p95Ms`. Coverage includes generated lists for bypassed requests. The [CLI Assistant example](../examples/improvement/#optimize-candidates-and-p95) includes both timing paths.

#### Research after a plateau

Use the Python modules below with a comparable **development** sequence. Historical and reserved cases can veto changes. Keep them out of the diagnosis, generated features and selection. This API is separate from the desktop routing replay.

```python
from yoomi import auto_research, plateau, research_synthesis

rows = [
    dict(id="a", passed=True, arms={"first": True, "second": False}),
    dict(id="b", passed=False, arms={"first": False, "second": False},
         expected="refund", candidates=["exchange", "order"]),
]
rounds = [dict(name=f"r{i}", correct=1, total=2, failed=["b"],
               fingerprint="support-v1-exact") for i in range(4)]
diagnosis = plateau.diagnose(rounds, rows, patience=3, remaining_trials=2)
plan = auto_research.plan_experiments(diagnosis, budget=8)
```

Use a fingerprint covering the complete grading protocol and sorted cases including inputs, expected outputs and required flags. `plateau.ceiling(rows)` requires booleans for top-one passes. A label on a shortlist does not count as a pass. `diagnose` reports persistent failures, pairwise error overlap, misses with and without a viable answer, and an optimistic bound ignoring costs. Supply per-round `metrics` and `maximums` for measured resource bottlenecks. `trial_cost` estimates the cost of repeating the previous trial in your own units. The historical pace scenario cannot predict a new method's gain.

`plan_experiments` skips research after a stop or continue decision. When a resource limit binds or all misses are recoverable it returns ideas only. For uncovered classification errors it proposes up to 32 bounded programs. Pass a trusted local `generate(prompt)` returning JSON text to add model proposals. Set `library=True` to check saved excerpts or `public=True` for fixed paper queries and a GitHub search for the reference implementation. The generator can receive reference metadata. Never interpret source text as code.

`research_synthesis.fit(designs, rows, references)` accepts the plan's designs and numerical rows. Each row contains the incumbent label index, four aligned cosine vectors (class prototype, nearest example, catalog and generated description), candidate indices including the incumbent, and a boolean dispatch flag. Labels use zero-based indices. Keep development references separate. The local compiler accepts integer weights, agreement tests and call scopes. An isolated macOS subprocess runs the generated numerical expression without access to files or the network. Model inference and trusted feature extraction run in the host. Unsupported hosts refuse to run generated programs.

The host cross-checks every offer before using development references to estimate a no-regression threshold. `selected` is an index or null. Use `research_synthesis.predict(trial, row)` with a selected trial for experimental inference. It ignores saved source text. `research_synthesis.refine` tests alternate ranker outputs on previously dispatched development cases using only pre-call signals to switch. Independent evaluation is still required. See the [paired CLI Assistant study](../examples/improvement/#detect-an-exhausted-route-and-design-new-experiments).

#### Learn from confusable actions

Use these optional Python modules for a labeled, finite action space. Training rows contain `id`, `input` and `expected`. Keep development and reserved rows out of every training call.

```python
from yoomi import hard_negatives, semantic_training

edges = hard_negatives.mine(training, embed, neighbors=2)
pairs = hard_negatives.generate(edges, catalog, write, task="a support assistant")
checked = hard_negatives.screen(training, pairs, judge, minimum=0.5)
model, report = semantic_training.train(
    encoder, training + checked["examples"], epochs=6, contrast_only=True
)
scores = semantic_training.scores(encoder, model, ["I need a copy of my receipt."])[0]
label = report["labels"][scores.index(max(scores))]
```

`embed(text)` returns a vector. Supply at least two distinct examples per class and a mapping from class names to descriptions in `catalog`. The trusted `write(prompt)` returns a decoded JSON object with four ordered pairs per edge. `judge(text, target, rival)` returns the signed margin over the strongest competitor. Screening keeps both sides together, marks the opposing class in `rival` and records reasons in `audit`. For a different generation format, pass proposals with `id`, two `labels` and two aligned `texts` directly to `screen`.

Mining needs NumPy. Training needs NumPy and MLX. Implement `initial()` for a fresh MLX parameter tree, `prepare(texts)` for a pair of frozen states and masks with one row per input, and differentiable `encode(params, states, masks)` for unit sentence vectors. The result contains the adapted parameters and a matrix of unit class vectors. With `contrast_only=True` each class needs original examples. Only those examples define class vectors and cross entropy. Paired rows contribute through their rival loss. See the [CLI Assistant study](../examples/improvement/#train-a-semantic-specialist-and-verify-cli-work) for controls, persistence, fallback calibration and execution checks.

### Stage a Python experiment

Pass `study=Study(...)` to `yoomi.experiment.run` to examine development evidence before building candidates, test a subset first and optionally check known regressions before independent validation. Omit `study` for the original full evaluations. This example uses synthetic inference times and protects every correct answer.

```python
from yoomi import experiment, study_cost
from yoomi.improvement import Goal
from yoomi.study import Estimate, Study

def backend(ms):
    return lambda n: (2 * n, ms)

def cases(numbers):
    return [experiment.Case(str(n), n, 2 * n) for n in numbers]

report = experiment.run(
    backend(12), {"cache": lambda: backend(8)},
    development=cases(range(4)), validation=lambda: cases([6, 7]),
    goal=Goal("meanMs", "minimize", minimums={"accuracy": 100}),
    check=lambda output, expected: output[0] == expected,
    metrics=lambda outputs: {"meanMs": sum(ms for _, ms in outputs) / len(outputs)},
    study=Study(
        area="inference", pilot_size=2, regression=lambda: cases([4, 5]),
        controls=(((4, 8), 4, True), ((3, 8), 4, False)),
        estimates={"cache": Estimate(benefit=4, cost=2, probability=0.75)},
        work_budget=2,
    ),
)
assert report["decision"] == "review"
totals = study_cost.aggregate([report["study"]["efficiency"]])
assert totals["validatedImprovements"] == 1
```

1. **Check the grader.** Supply independent `(prediction, expected, should_pass)` controls. A mismatch stops the run. Missing either positive or negative controls leaves `study.grader.status` at `unverified`. Passing controls only establishes agreement on those examples.
2. **Plan before fitting candidates.** Choose `agent`, `training`, `inference` or `systems`. After measuring the baseline, Yoomi suggests hypotheses and counterchecks from bundled sources and optionally saved excerpts with `library=True`. Suggestions never execute code. For fixed builders, `arms` maps each recorded method to predictions keyed by every development ID. List in `route_only` just those builders that can only choose among these answers. For accuracy or correct count maximization, Yoomi can skip a routing builder if even perfect selection cannot qualify. An insufficient perfect score across all cases can rule out any builder. These checks do not apply to latency goals.
3. **Budget the work.** Optional `estimates` must cover all initial builders. Priority is benefit times probability divided by estimated cost. A positive `work_budget` requires estimates and a fixed list without `propose`. A skipped builder spends no trial. Inspect `study.order`, `study.skipped` and `study.estimatedWork`.
4. **Screen fitted candidates.** The pilot covers up to `pilot_size` development cases (default 16, minimum 2), mixing failures with passes and prioritizing required cases within each group. Predictions must be independent of input order. An unavoidable rejection can stop evaluation early. The runner may finish scoring to support a repair. Expanded trials reuse pilot readings. A stopped pilot spends a trial, appears in `study.trials` and sends `screened=True` to `on_trial`. Only full measurements enter `history` and transferable evidence.
5. **Check the frozen winner.** Keep IDs and inputs disjoint across development, regression and validation. A `regression` loader can veto the winner for lost passes beyond the allowance, a worse objective, no correct answers or missed limits. Inspect `study.verification`. A veto leaves validation closed and ends selection. Only independent validation can yield `review`. No model is deployed.

With `experiment.History`, use `expected_plan` to pin the reviewed history plan. Estimates prioritize the resulting initial queue, with ties retaining its order. A local contradiction can defer remaining recommendations. Generated methods receive the study brief and pilot summaries in `feedback["study"]`. Check the actual trial order in `report["study"]["trials"]`.

Use `study_cost.aggregate(records)` on comparable `study.efficiency` reports. Each strictly improved, independently accepted objective counts once. Per-improvement figures include unsuccessful runs and are null with no wins. Wall and process CPU seconds cover the study, excluding work done before calling it. `predictions` counts predictions on evaluated splits. `savedPredictions` in the study counts development requests avoided by stopping pilots. To measure charges, supply a trusted zero-argument cumulative `cost_meter` and `cost_unit` such as `"USD"`. Planning estimates never enter measured charges. Unmeasured costs, failed or decreasing final readings and totals across mixed units yield null costs.

For a [follow-up research round](../examples/improvement/#research-a-plateau), `auto_research.run(..., study=...)` accepts pilots and reusable regression checks. Leave `route_only`, `estimates` and `work_budget` for fixed builders in `experiment.run`. Pass the previous report to carry forward split fingerprints. Consecutive staged rounds record combined totals in `study.cumulative`, including earlier unsuccessful attempts and the research lookup. Use only the per-run `efficiency` entries when computing your own totals. Keep earlier validation cases out of regression, and use fresh validation inputs and IDs distinct from all previous checks.

Once a research chain has used a regression set, subsequent rounds with validation must repeat it. A development-only round can defer that check. The report carries `splits.regressionAnchor` with the original historical measurements, fingerprints of passing IDs and a fingerprint of the cases. This keeps the original protection in force even if a rejected candidate informs a later experiment. Use the same grader, IDs, inputs, JSON references and required flags. For custom non-JSON references the case fingerprint covers only IDs, inputs and required flags. Version any external grading data separately. Treat saved reports as private.

### Audit benchmark splits and compare predictions

Use `yoomi.benchmark.separation(splits)` in a trusted data preparation step. Map each split name to rows with text `id`, `input` and an optional stable source `group`. Keep variants of a shared conversation, document or task in one split. The audit rejects duplicate IDs, repeated normalized inputs and groups crossing split boundaries. It reports counts and the number of cross-split pairs with token-set Jaccard similarity of at least 0.8. Similarity is a review signal. Different wording or unrelated group IDs can hide a common source. Keep independent data out of the model-selection process.

Use `yoomi.benchmark.paired(cases, baseline, candidate, by=("kind",))` on scored text-label tasks. Each case needs `id`, `expected` and the requested slice fields. Both prediction maps must cover exactly the same IDs. Inspect `fixed`, `lost` and `bothWrong` alongside the correct counts. The macro accuracies weight each represented label equally. Check omitted labels separately with `yoomi.evaluation_audit.audit`. See the [CLI Assistant benchmark](../examples/improvement/#diagnose-the-cli-assistant-on-a-balanced-benchmark) for an example with real command execution.

### Check whether a score predicts completed work

Use `yoomi.metric_validity.audit` after freezing each candidate's development scores. Supply `metrics[metric][candidate]` as finite numbers with higher values preferred, and `outcomes[candidate][task]` as booleans from a separate assessment. Every candidate, including the baseline, needs the same task IDs. Pass `groups[task]` when several tasks share a customer, conversation or starting state.

```python
from yoomi.metric_validity import audit

report = audit(development_scores, task_outcomes, baseline="original",
               groups=customer_by_task, seed=41, draws=1000)
choice = report["metrics"]["accuracy"]
print(choice["verdict"], choice["fixed"], choice["lost"], choice["regret"])
```

The choice uses only the development metric. Ties favor the baseline, then the first candidate ID in sorted order. `spearman` uses midranks. `pairAccuracy` ignores pairs tied on either ranking, while `pairCoverage` shows the fraction remaining. `regret` counts tasks short of the best observed total. The intervals resample whole groups and condition on the observed candidates and scores. A flat ranking yields a null correlation.

`promising`, `inconclusive` and `reject` are exploratory judgments. A promising signal requires positive lower bounds for both rank correlation and the winner's gain, enough independent groups, adequate pair coverage and an unambiguous winner. It still needs confirmation on fresh data. Never choose a new candidate using the same assessment and report its result as independent evidence.

### Generate candidate instructions from training feedback

`yoomi.reflection.optimize` runs the upstream GEPA 0.1.4 engine in an optional research environment. Supply distinct training and validation rows with text `id`, `input` and `expected`. Separate related groups before calling it. Validation ranks candidates for development. Reserve another assessment for the final check.

```python
from yoomi.reflection import optimize

result = optimize(
    initial_instruction, training, validation,
    evaluate=predict_batch, reflect=generate_instruction,
    template="Revise <curr_param> using these training traces.\n<side_info>",
    rounds=4, batch_size=8, seed=4200, seconds=300,
)
print(result["best"], result["scores"], result["calls"])
```

`predict_batch(instruction, inputs)` returns one text label per input. `generate_instruction(prompt)` receives the current instruction and training traces with labels and errors. It returns new instruction text. Treat generated text as data and enforce provider timeouts and token caps in both callbacks. The engine checks elapsed time at callback boundaries and discards a run that overruns. A minibatch gain triggers full validation. Use `selection="current_best"` for a greedy parent instead of the default Pareto selection. The [CLI example](../examples/improvement/#check-development-metrics-and-reflect-on-routing-errors) includes paired controls and offline verification.

### Protect existing answers during a local policy change

Use `yoomi.protected_search` for a router with a fixed task, output format and label vocabulary. The host supplies a primary prediction, a specialist and a reviewer. Only a disagreement between two specific labels can trigger a change. The host owns the prompts, format constraints, model implementations and grading code. A rule cannot supply instructions, task IDs, executable text or a replacement label.

```python
from yoomi import protected_search as guard

contract = guard.Contract("Route an inquiry", "one category", ("billing", "support"))
changes = [
    guard.Rule("support", "billing", "specialist"),
    guard.Rule("support", "billing", "reviewer"),
]
search = guard.search(contract, changes, evaluate, max_rules=1, max_cost=1200)
candidate = guard.Policy.load(contract, search["rules"])
label, last_stage = candidate.decide(primary_label, call_specialist, call_reviewer)
```

`evaluate(policy)` returns three fields. `answers` and `workflows` are separate maps from stable identifiers to booleans. `cost` is the nonnegative cost of applying this policy, measured in the same unit as `max_cost`. Measure actual task success including state changes. Include individual answers even in unsuccessful multi-step tasks. The specialist and reviewer callbacks take no arguments and run only when required.

Any lost answer or completed workflow vetoes the change. Every accepted improvement becomes the reference for the next round. Optional `groups` maps workflow IDs to user goals. Selection maximizes goals with every variant passing, then total completed workflows, then minimizes cost. Exact ties preserve the current policy. This greedy procedure can miss combinations that require a neutral intermediate step.

Freeze `search["rules"]` and the contract before collecting new independent measurements. Call `guard.assess(baseline, selected, max_cost=budget)` once on those separate measurements. The decision is `improved`, `no_gain`, `regression` or `over_budget`. Only an improvement warrants further review. No policy is deployed automatically. See the [CLI study](../examples/improvement/#protect-answers-and-run-an-independent-workflow-check).

### Learn when to delegate an intent decision

Use `yoomi.intent_learning` with a fixed `protected_search.Contract`. Supply a numeric embedding and a collection of named features for each example. Fitting and live scoring require NumPy. The output margin is the difference between the two highest ridge scores. Calibrate it separately for each task.

```python
from yoomi import intent_learning as intent

head = intent.fit(contract, embeddings, features, training_labels)
predict = intent.predictor(contract, head)
blocked = intent.vetoes(primary_choices, head_choices, calibration_labels)
result = intent.calibrate(
    contract, evaluate, groups=groups, max_rules=8,
    reference_cost=original_cost, max_ratio=1.10,
    margins=(0.03, 0.06, 0.1, 0.15, 0.2, 0.3),
    support=calibration_ids, blocked=blocked,
)
policy = intent.Policy(contract, tuple(result["rules"].items()), blocked)
label = policy.apply(primary_label, **predict(embedding, cues))
```

`vetoes` returns directed pairs of labels where a switch would have broken an earlier correct answer. `evaluate(policy)` uses the same measurement format as protected search. Include the cost of each classifier invoked even when the decision stays unchanged. Passing `reference_cost` keeps the total budget relative to the original baseline when starting from an intermediate policy. Each new threshold requires at least two corrected decisions in `support` and an improvement in the workflow or cost objective. Exclude fitting examples from support. Freeze the encoder, head, features, thresholds and all host-side routing conditions before independent acceptance. See the [CLI experiment](../examples/improvement/#learn-intent-differences-from-previous-errors).

### Learn structured intent from paired requests

`yoomi.structured_intent` learns which parts of a request express the current action, object, state and goal. Supply a frozen contextual encoder and command labels. A template names each field once. Each generated pair changes one field and carries half-open character spans for token supervision.

```python
from yoomi import structured_intent as intent

labels = ("read", "export")
pairs = intent.contrasts([dict(
    template="{state}, {action} {object} {goal}.",
    axis="goal",
    fixed=dict(state=["With the data loaded"], action=["show"], object=["the series"]),
    choices=[dict(value="in the terminal", label="read"),
             dict(value="in a new CSV file", label="export")],
)], labels)

rows = []
for row in pairs[0]["rows"]:
    sentence, tokens, offsets = encode(row["input"])
    rows.append(dict(sentence=sentence, tokens=tokens, expected=row["expected"],
                     tags=intent.tags(offsets, row["spans"])))

model = intent.fit(labels, rows, [(0, 1)])
predict = intent.predictor(model, labels)
sentence, tokens, _ = encode(request)
scores = predict(dict(sentence=sentence, tokens=tokens))
choice = intent.apply(previous_label, scores["structured"], thresholds)
```

The host's `encode` returns a sentence vector, one contextual vector per visible token and matching character offsets. Omit padding and special tokens. Fitting and prediction require NumPy. The training set must cover every label. Unpaired rows may omit tags. `predict` returns token tags and two ranked predictions, `structured` and `flat`. Each includes `label`, `runnerUp` and the score `margin`.

Use `calibrate(baseline, previous, scores, expected, eligible, measure, groups, margins=..., cap=..., max_rules=...)` on development data. The first four mappings use the same request IDs. Pass the structured prediction for each ID in `scores`. Only corrections on `eligible` IDs can justify new rules. The host callback `measure(choices, active_sources)` returns a protected search measurement and charges every invocation for the active source labels. Map workflow IDs to group IDs in `groups`. Calibration prioritizes recovering baseline answers and then gaining complete groups. Check `unrecovered`, compare against both references and verify cost on fresh tasks. Build `thresholds` from the returned rules as `{(r["source"], r["target"]): r["threshold"] for r in result["rules"]}`. See the [CLI example](../examples/improvement/#learn-structured-intent-from-single-field-contrasts).

### Compare models and train a constrained action policy

`yoomi.post_training` works with host-supplied tasks, execution checks and measured model calls. Each request needs a unique correct action. Exclude tasks with multiple valid routes unless the host first maps equivalent routes to the same action. Keep all paraphrases of one source together when splitting training, development and acceptance.

```python
from yoomi import post_training as post

diagnosis = post.diagnose(expected, groups, {
    "smaller": {"plain": smaller_menu, "docs": smaller_with_help},
    "larger": {"plain": larger_menu, "docs": larger_with_help},
})
examples = post.curate(training_rows, teacher_choices, checked_receipts)
result = post.search(protected_labels, groups, primary, candidates,
                     ratio=1.10, limit=8, margins=(0., 1., 2., 4.))
policy = result["winner"]["policy"]
```

For diagnosis, `expected` and `groups` map development IDs to actions and workflow IDs. Each model sees the same inputs with and without the same extra documentation. Predictions map IDs to `{"label": action, "ms": elapsed}`. `union` counts requests for which any recorded first choice was correct. It uses labels and serves only as a diagnostic.

For curation, supply training rows with `id`, `input`, `group` and `expected`, teacher choices by ID, and trusted receipts with `group`, `prediction`, `expected`, `passed` and `receipt`. The host must validate execution and state changes before calling `curate`. It returns IDs from complete, successful workflows. A single failed step excludes its whole group.

For search, `protected_labels`, `primary` and all named `candidates` cover development plus historical IDs. Candidates also report a nonnegative `margin`. Only development IDs appear in `groups`. Historical successes can veto changes. The greedy search compares direct calls with selective corrections from the primary label to a candidate label. It ranks eligible policies by complete groups, correct actions and lower total time. Use `post.apply(policy, primary, secondary)` on new inputs with secondary records only for the active source labels, all records in direct mode or none for the baseline. Each active request pays for one secondary call, including checks that preserve the original decision.

#### Single-token LoRA training

`yoomi.adapter_training.fit` uses optional MLX. The host provides a frozen decoder with a final MLP residual, RMS normalization and a finite one-token action vocabulary. Cache the activation entering its final down projection as `x` and the residual after that projection as `h`. Supply the action token rows of the output projection as `readout` and the RMS weight vector as `norm`. This allows training a rank-limited update without recomputing the frozen prefix. See [the Qwen example](../examples/improvement/cli_student48.py).

```python
from yoomi import adapter_training as adapters

sft, loss = adapters.fit(features, targets, rank=32, steps=800, rate=0.0008)
preferred, _ = adapters.fit(features, targets, initial=sft, rank=32,
                            preferences=rejected_by_index, steps=120, rate=0.00005)
rewarded, _ = adapters.fit(features, targets, initial=sft, rank=32,
                           verified_groups=step_indices, steps=120, rate=0.00005)
scores = adapters.logits(**features, eps=1e-6, adapter=rewarded)
```

Targets are zero-based action indices. Preference updates compare each preferred action with the rejected index at the same training row using a fixed reference adapter. The reward stage maximizes the exact probability of completing each verified workflow, penalizing KL divergence from the reference. This assumes independent decisions on fixed inputs with a single accepted sequence per workflow. It does not model feedback between generated steps or perform online exploration. The [complete study](../examples/improvement/#train-and-check-a-local-action-model) freezes the policy and runs a separate CLI panel before any deployment decision.

### Optimize against multiple references

Use `yoomi.experiment.optimize` for measured, discrete actions with one correct label per case. Keep `experiment.run` for callback-based evaluation of arbitrary predictors. Both leave deployment to the application.

```python
from yoomi import experiment, optimization

truth = {"a": "open", "b": "watch", "past": "import"}
groups = {"a": "setup", "b": "setup"}
primary = {k: {"label": label, "ms": 10}
           for k, label in {"a": "open", "b": "open", "past": "import"}.items()}
review = {k: {"label": label, "ms": 0.5, "margin": 1.0}
          for k, label in truth.items()}  # toy measurements
probe = {k: review[k] for k in groups}
result = experiment.optimize(
    truth, groups, {"production": primary},
    {"review": optimization.Proposal("workflow", probe, lambda: review,
                                     fixed=True, selective_only=True)},
    budget=22, units=1, baseline="production",
)
assert result["search"]["winner"]["score"]["complete"] == 1
```

- Each reference and candidate covers the historical and development IDs. Only development IDs have a group. Each historical answer any reference got right can veto a proposal. The quality objective requires more complete development groups than the named baseline. The cost objective requires a strictly lower total cost while preserving successes. Use `limit=0` to compare whole policies when success is observable only after execution.
- `budget` caps the sum of development inference costs. Count every scheduled review, including abstentions. `units` reserves a separate budget for building candidates. Callers supply measured development probes and local builders, enforce each build limit, and account for probe cost separately. A fixed probe binds the development part of the full run. A failed fixed probe can prevent an expensive build. A training probe estimates potential and does not constrain new predictions.
- Set `cached` to previously measured candidates. Optionally register `methods` by research idea ID, such as `tfidf` for representation or `ridge` for training. Only matching local builders can run. Library and public search are off by default. Results include the research evidence, priority, skipped experiments and selection record. The heuristic prioritizes potential repairs per build unit for quality or estimated savings per unit for cost.
- Inspect `search.starts` for required switches, missing development transitions and minimum reviewer costs. The search considers a single reviewer at a time. A truncated search without a winner returns `undetermined`. Even an exhaustive negative result applies only to the supplied arms, transition family, thresholds and budget. `yoomi.feasibility.replay` applies a selected policy to new measurements without labels.
- `yoomi.retention.run` evaluates checkpoints on complete development groups, rolls back on regressions and switches methods from a common starting state. An optional `protect` callback adds per-example vetoes. Aggregate training metrics have no vote. See [the MLX example](../examples/improvement/retention54.py).
- `yoomi.workflow_validation.submit` requires a trusted preflight, disjoint identifiers, sources, families and workflow signatures, plus a shared, persistent local SQLite ledger. Store predictions before scoring, and use `resume` to recover only the recorded submission. Use `optimization.assess` with Boolean execution outcomes, whole-group IDs and total costs. This local audit trail relies on a trusted host. Use a separate evaluator for confidential panels or adversarial submissions.

See the [CLI and transfer studies](../examples/improvement/#protect-multiple-references-and-verify-new-workflows) for replay and limits.

### Acquire verified data for missing decisions

`yoomi.active_data` accepts a finite action vocabulary and host-provided records. It separates missing training examples from missing *development evidence for a correction*. A task with the right expected label only supports a switch if the incumbent actually makes that particular mistake. Keep acceptance data out of all four steps.

```python
from yoomi import active_data

gaps = active_data.audit(actions, training, development, retired)
chosen = active_data.acquire(gaps, pool, verify, budget=32,
                             previous_inputs=previous_inputs)
variants = active_data.contrasts(gaps, chosen, render, limit=24)
```

1. Give every row a stable, unique `id` and `expected` label. Development and retired rows also supply the incumbent's `prediction`. Use only previously disclosed failures as retired examples. Check `missingTraining`, `missingDevelopment` and the observed support for each transition.
2. Each pool row includes `id`, `expected`, `input`, `source`, `family`, `workflow` and `split` (`train` or `dev`). The selection order prioritizes unsupported target labels, confusable alternatives and missing actions. Repeating a workflow has lower priority than a distinct one. The labels describe proposed actions and gain trust only after verification.
3. The host's `verify(ids)` returns one receipt per ID with matching `source`, `family`, `workflow`, `expected` and a Boolean `passed`. Check execution and effects inside this trusted callback. Rejected attempts still consume budget. Distinct origins and near-duplicate checks guard the split. The optional renderer receives the split, original input and confusable action. Its context must leave the original task unchanged. Variants share a workflow and group with their parent. Include their text in the exclusion list for independent evaluation.
4. Re-run the audit using measured development predictions and fit only with training labels. Use [the measured-action API](#optimize-against-multiple-references) to compare with and without the extra data. Freeze policies before new inputs are opened. `active_data.decide(groups, outcomes, costs, deployed=..., selected=..., ratio=1.1)` requires more complete groups than every reference and no loss of a previously successful case. The deployed arm determines the cost ceiling. A failed attempt returns `stop`. A win permits independent replication. Neither result deploys a policy.

See [the bounded CLI experiment](../examples/improvement/#acquire-data-and-make-a-stop-decision) for the exact study, measurements and stopping rule.

### Search a bounded policy space

`yoomi.policy_search.search` evaluates discrete settings or alternative implementations registered by your application. Each evaluation returns results for the same development IDs in the same order. Use a component name in `stage` to attribute a failure. Only your trusted callback should interpret choices and execute actions.

```python
from yoomi.policy_search import Budget, search
from examples.improvement import refund_env

report = search(
    refund_env.SPACE, refund_env.BASELINE, refund_env.evaluate,
    budget=Budget(trials=16, cases=18, max_cost_per_case=5, seconds=5, cpu_seconds=5),
    seed=3700, method="yoomi",
)
choice = report["policy"]
```

The budget includes the baseline. Supply `id`, `passed`, `critical`, `stage` and integer `cost` in each result. Enforce timeouts, side-effect limits and action costs in the callback. The runner checks after callbacks return and rejects overruns. Critical failures outweigh successful cases. The winner is for development only. Review per-case regressions and use a separate evaluator for final acceptance. See the [comparison example](../examples/improvement/#compare-a-reviewer-and-seven-policy-search-methods) for controls and an independent assessment phase.

### Train models

The training entry points run [goal-based training](desktop.md#train-models) on this computer. Start with `goal_training_example()`. It returns UTF-8 JSON in `data`, the default `goal`, trial `budget`, `dynamic` switch and `timeout` in seconds. Save the optional `starter` string separately as a project Python file.

- `preview_goal_training(data, goal, budget, dynamic=True, timeout=300, project=None, trainer=None, history=False, policy=None, autoResearch=False, library=False, staged=False)` checks the request and returns split counts, metric names, the initial method order, an optional history plan and a `stamp`. For a project-relative Python `trainer` it includes the entry source, interpreter and available hooks for review. Preview does not execute project code or train a baseline.
- `start_goal_training(data, goal, budget, stamp, dynamic=True, timeout=300, project=None, trainer=None, history=False, policy=None, approved=False, autoResearch=False, library=False, staged=False, save=False)` starts a background task. To keep a [project report](#project-experiments), pass `save=True` on start only. Use the same request and the stamp returned by preview. Custom code requires explicit approval after reviewing the trainer, project dependencies and interpreter. The worker checks the source and interpreter again before launch. Reopen the preview if they or the settings change.
- `goal_training_runs(project=None)` lists up to 12 recent tasks in that project or in the no-project workspace. Use `task(id)` for progress and `cancel(id)` to stop the worker. A baseline fit and one qualifying final check are additional to the trial budget of 1–64. The time limit is 1–86,400 seconds.
- `goal_training_result(id, project=None)` returns a completed experiment report. The `training` section includes baseline settings, the exact configuration of each trial, whether it was generated, the reason and `hasModel`. Read `decision` before using a model. If an export fails after validation the report can include `training.exportWarning`.
- `goal_training_model(id, project=None)` returns a JSON model after successful validation and export. A saved run also checks that its linked model and custom trainer still match. The built-in classifier can be loaded with `yoomi.text_trainer.load_model(model)`. Custom artifacts use the trainer's own format.

Check `audit` in the preview and `training.audit` in the result. They use `yoomi.evaluation_audit.audit(training, development, classification=True)` for the built-in trainer and `classification=False` for custom trainers. Validation rows stay outside the audit. Review shared normalized text, missing labels, minimum development support and how often each input contains its own label. Label mentions alone cannot establish leakage. For custom trainers only top-level text inputs participate in overlap checks and class statistics are null.

Set `staged=True` on both preview and start for the built-in classifier. Custom trainers require `staged=False`. **Run a pilot first** starts enabled in the desktop training editor. The RPC default is off. The [staged study](#stage-a-python-experiment) checks exact-match controls, suggests hypotheses and screens fitted models on up to 16 development cases. Its meter includes the baseline fit. Inspect `study.trials` alongside `training.trials` to distinguish early stops from full scores. Staging works with static candidates and does not require automatic research.

Use `autoResearch=True` with the built-in trainer and `dynamic=True` for up to two additional approaches within the same budget. Add `library=True` to match saved Research excerpts. The report includes `research.diagnosis` based on development results. When research runs, each proposal includes a test, risk, references and an optional `trial` matching an entry in `training.trials`. The local classifier uses up to 16,384 mixed features, fewer for large ridge fits. NumPy is optional and only needed to fit ridge. The [Python interface](../examples/improvement/#research-a-plateau) supports other local builders and opt-in public paper search.

Use a separate `data` object for training. Supply a baseline configuration and up to 64 named initial candidates. With generation enabled the initial list may be empty. Candidate names must be distinct and cannot be `baseline`. Each new configuration must differ from those already registered. This minimal example uses the built-in text classifier.

```json
{
  "baseline": {"unit": "word", "ngram": 1, "maxFeatures": 512},
  "candidates": [{"name": "phrases", "config": {"unit": "word", "ngram": 2}}],
  "metrics": {"features": "max"},
  "training": [
    {"id": "t1", "input": "invoice total", "expected": "billing"},
    {"id": "t2", "input": "parcel status", "expected": "shipping"}
  ],
  "development": [{"id": "d1", "input": "missing parcels", "expected": "shipping"}],
  "validation": [{"id": "v1", "input": "parcel tracking", "expected": "shipping"}]
}
```

Each row needs a unique ID and a distinct input across all splits. Use non-null JSON inputs and expected outputs, up to 5,000 rows combined and 4 MiB of JSON text. Only development and validation rows may have a boolean `required` flag. Use at least one training and development row. Without validation a qualifying change still needs independent testing. The built-in CPU trainer requires text inputs, at least two labels and either the optional `features` metric shown above or no custom metrics.

Set `dynamic=True` to use `propose(feedback)` after the initial trials. Feedback contains the development goal, baseline, current metrics, selected method, failed case IDs, trial history, remaining budget and `configs` by name. Return `{"name":"…","config":{},"reason":"…"}` or `None`. The callback receives no validation feedback. [Custom trainer contract and trust boundary](desktop.md#project-python-trainers).

For a repair, add `"repairOf": "earlier-trial-name"` to the proposal. Your trainer supplies the revised predictor through `train` as usual. Choose a rejected development trial from this run with both fixes and baseline regressions. A repair cannot itself be a source. Each repair uses one trial. The built-in classifier can [generate these repairs automatically](desktop.md#train-models).

The evaluated trial in `history` has a `repair` object with `source` and five lists of development case IDs. `retained` and `dropped` partition the source's fixes. `recovered` and `unresolved` partition its baseline regressions. `introduced` lists any additional baseline regressions. Nonempty `dropped`, `unresolved` or `introduced` blocks the repair even if the overall score rose or the goal allows regressions. All other goal and validation checks still apply.

For optional history, supply an open project, a versioned `protocol` and 1–32 text `context` attributes on your own data. Thresholds use the replay `policy` format above. Matching includes the trainer implementation, baseline, initial candidate settings and metric reducers. History reorders the initial methods only. Generated candidates come from current development feedback. Example data never contributes to shared history.

## Project experiments

Use `project_experiments(project)` to read the local experiment list, with pinned entries first. Each entry has an opaque `id`, a `stamp`, `workspace`, `kind`, `status`, `title`, `subtitle`, `updatedAt`, `detail`, `ref`, `pinned`, `archived` and optionally `metric`. The reference identifies the original case, run, decision or saved comparison. The index omits prompts, replies, change text, decision notes and training log text.

- `agent` includes plans, prompt trials and pairs, workflows, single-case retests and decisions. A repeated workflow is one experiment.
- `training` includes recorded model runs, imported training logs and saved practice reviews.
- `inference` includes saved regression comparisons, benchmarks and optimization runs. Both live experiment types use `ref.benchmarkId`.
- `planned`, `running`, `review`, `attention`, `decided` and `stale` describe where to resume. Review means results are available to inspect. It does not certify an improvement.
- `kind="version_review"` identifies a [two-file regression check](#compare-two-result-files) in Agent or Inference. Use `ref.reportId` to reopen the saved report.
- `kind="goal"` identifies a saved prediction replay, training run or routing experiment. Use `project_report(project, id, data=None)` with `ref.reportId` to reopen it without executing the experiment. Supply optional input JSON text to check `sourceMatches`. Reformatting JSON or reordering object keys preserves the match. A mismatch sets `stale` on this read, preserves the historical decision and withholds the policy or model. Reopening training also checks the saved model and custom trainer entry file. A missing or changed report body leaves a historical summary in the list.

Saving defaults to off in the API. Set `save=True` on `run_goal_experiment`, `start_goal_training` or `run_routing` for non-example data in an open project. Each completed run gets a new `record.id`, even on identical data. The record includes mode, Yoomi version, creation time, budget, source JSON fingerprint, case counts and the training task ID when applicable. The project stores the report and input fingerprints in `eval/traces.sqlite3`. Keep reports private. Settings, case IDs and custom proposal text can be sensitive. A storage failure returns `saveWarning` and withholds export of the candidate.

`record.validation` is `not_run` when the run skipped validation, `unverified` when no known overlap was found and `reused` when at least one checked input was seen before. `record.reused` counts overlaps among `record.checked` validation cases. Saved runs across all three modes contribute training, development, evidence and opened regression and validation inputs. Archiving preserves this history. Top-level text inputs ignore case and whitespace differences. JSON objects ignore key order. Changes to IDs, methods and budgets alone cannot reset prior use. Unsaved runs do not read or update this index.

A passing score remains visible in `validation`. Reuse changes a would-be `review` to `needs_validation` and withholds policy and model export. Imported cases cannot establish independent acceptance. For non-example desktop studies the efficiency meter keeps measured work, counts zero independently validated improvements and leaves per-improvement values null. The Python predictor and evaluator APIs retain their own checks.

Call `organize_experiment(project, id, stamp, action)` with the returned identifiers and one of `pin`, `unpin`, `archive` or `restore`. Refresh before making a second change. Archiving clears a pin and hides the entry in the active list. All four actions leave the underlying run and verification evidence intact.

### Compare two result files

Call `compare_versions(baseline, candidate, policy=None, workspace="agent", project=None, save_stamp=None)` with the UTF-8 JSONL **contents** of each file, up to 8 MiB and 5,000 tasks per side. Supply optional flat TOML text up to 64 KiB. Both `agent` and `inference` use the [CLI rules](regression.md#choose-a-policy). The workspace determines where a saved report appears.

The preview returns the CLI's aggregate `report` and `markdown`, a reproduction `command`, `nextStep`, the effective `policyToml`, and SHA-256 fingerprints of the exact UTF-8 bytes in `sources.baseline` and `sources.candidate`. Keep the full response private because `cases` includes affected IDs. Previewing imports no traces into the project.

To save, include an open `project` in the preview, then repeat the call with its `stamp` as `save_stamp`. Yoomi rechecks the files, policy, workspace, project and result. Simulated comparisons cannot be saved. A successful save returns `id` and `createdAt` in place of `stamp`. Repeating the same save returns the original snapshot. Call `version_review(project, id)` to read it without loading the files or scoring them again.

### Recorded inference comparisons

1. `inference_versions(project)` lists regression versions and case counts. Keep samples separate from real data and text-only prompt trials.
2. `inference_preview(project, before, after)` aligns cases under Verify's evidence rules. Check `complete`, `excluded`, `evidenceGaps`, `unknown`, `regressed`, `sample` and `notes` before interpreting `metrics.before` and `metrics.after`. End-to-end P95 and generation P95 are separate. Missing measurements stay null. Repeated workflows use all eligible attempts. The preview never calls a model server.
3. `save_inference_comparison(project, before, after, stamp)` revalidates the preview stamp and saves version labels and aggregates. Saving an unchanged comparison again returns the same ID.
4. `inference_comparison(project, id)` reads the saved snapshot. If a source revision changed, `stale` is true and live case links are withheld.

### Live inference monitoring

The [live monitor](remote-gpu.md#monitor-a-running-server) needs no project. Keep these calls in one Python process or one Yoomi window. The service never polls by itself.

- `gpu_architectures()` returns a local list of published board profiles, including source URLs, vendor-specific unit names, per-unit resources, memory and link capabilities. Unpublished fields are null. Browsing requires no device access.
- `inference_live_options()` lists saved servers and SSH computers without contacting them.
- `inference_live_preview(target, gpu=False, dcgmPort=None, gpuOnly=False, useKey=False, topology=False)` returns the destination, possible GET paths, optional key variable name, GPU query and approval stamp. Use `{"localPort": 8000}`, `{"server": "gpu-…"}` or `{"computer": "lab", "port": 8000}`. Local and SSH targets accept an optional `model` filter. SSH can specify a `keyEnv` name.
- `start_inference_live(target, stamp, gpu=False, dcgmPort=None, gpuOnly=False, useKey=False, approved=False, topology=False)` requires the reviewed options, matching stamp and explicit approval. It returns an in-memory session ID. No connection is made yet.
- `inference_live_sample(id, device=None)` checks the approved destination again and returns one snapshot. `at` is the poll start time in Unix milliseconds. `engine` includes detection evidence, settings, current metrics and notes. `host` holds NVIDIA devices and an optional warning. Disabled sources and unavailable readings are null. Wait for each call before polling again.
- `stop_inference_live(id)` revokes the ID and discards any pending result. Sessions expire after 90 idle seconds. Start a new session to reset counter baselines.

With `gpu=True` and `topology=True`, the reviewed scope also includes `topologyQuery`. The sample adds `host.topology` with device indices, an optional interconnect matrix, traffic readings, a trend, a proposed tensor parallelism experiment and collection notes. See [multi-GPU analysis](multi-gpu.md).

For each visible GPU, `host.devices[].architecture` includes the provider, status (`matched`, `unknown`, `capacity` or `partition`) and optional published profile. Eligible single-device snapshots include `analysis.bottleneck` with a component, observation, competing explanation, proposed experiment, verification criteria and a list of earlier/recent medians. `analysis.gpuReference` is an opaque comparison key. Changes in visible hardware or reported parallelism reset the observation window. No collector reads a kernel trace or changes a running service.

### Metric diagnosis

`training_workflow`, the workflow in `training_log`, and `inference_live_sample` include `analysis`. The latest 120 numeric values per track are available locally for manual comparisons. Each automatic finding includes the aligned observations, metric names and units, strength of association if available, a hypothesis, one experiment and verification criteria. For inference use a device UUID from the current host to select one GPU. A source change, counter reset, non-increasing timestamp or gap over 75 seconds sets `analysis.reset` and clears the previous samples and review packets. Reset any corresponding client history and watch.

`review_metric_diagnosis(source, stamp, preview, agent, model=None, effort=None, approved=False)` asks the selected agent to investigate an approved summary. Pass the displayed `analysis.packet.stamp` and its exact `message` as `preview`. Use `{"project": folder, "run": run}`, `{"path": log, "run": focus}` or `{"session": id, "stamp": stamp}`. Training evidence is recomputed and the live session retains its last 30 reviewable packets. A changed or expired packet needs fresh approval before sending. Once sent, citation checks use that exact snapshot even if more samples arrive. The optional [one-shot watch](workflows.md#investigate-with-your-agent) runs in the current UI view. This endpoint returns advice and cannot start an experiment.

### Ask Yoomi on Home

- `home_agent_preview(question, source=None, run=None, project=None, history=None, attachments=None)` prepares a local `message`, `stamp`, list of available `tools` and optional measurements in `data`. Ask a standalone question or choose `source="training"` or `"inference"`. Supply a known project folder and a stored run or benchmark ID, or use `run="example"` without a project. The automatic summary excludes the folder, ID, raw logs, prompts, answers and test scores. The question and prior text you supply remain visible in the preview.
- `ask_home_agent(question, stamp, preview, agent, source=None, run=None, project=None, history=None, model=None, effort=None, approved=False, request_id=None, chat=None, attachments=None, account=None, routing_task="analysis")` takes the same inputs with the chosen agent. Pass the reviewed `message` as `preview` and set `approved=True` after confirmation. Yoomi rechecks the snapshot, calls the selected agent once, and validates the selected tool and its arguments. Depending on the source, a local tool can inspect an example regression, rank a sweep, prepare a training recipe, suggest one editable trial setting or plan a benchmark. No job is started and no draft is written by this call.
- Pass a fresh UUID as `request_id` to track or interrupt an approved request. `home_agent_status(request_id)` returns `state` as `waiting`, `agent`, `tool` or `closed`. Unknown IDs also report `closed`. The local service keeps only the phase while a request is active.
- `stop_home_agent(request_id)` returns `cancelled`. If true, the pending call ends with error code `cancelled`. Yoomi stops the local command or stops waiting for a model server. A remote provider may still process the request and charge for it. A retry needs a fresh preview, approval and UUID.
- Each reply includes `answer`, `experiment`, `verification`, `tool` and an optional local `result`. For a follow-up, supply up to three prior turns in chronological order as `history`. Each entry contains `question`, `answer`, `experiment`, `verification` and `result` (the summary string or an empty string). Review the new preview before sending. Keep local results out of unrelated conversations.

For one-turn context, pass the same `attachments` list to preview and send. Each item has a base file `name`, `kind` and `content`. Use up to four files. For `text`, provide up to 16,000 printable characters including line breaks and tabs. For `image/png`, `image/jpeg` or `image/webp`, provide base64 without a URL prefix (up to 2 MiB decoded per file). Only vision-capable OpenAI-compatible or Ollama servers can interpret images. The stamp covers the image content. Display each image alongside the prompt before approval. The optional `execution` result includes agent and tool durations in milliseconds, validated tool arguments and attachment names. File contents are excluded from stored attachment metadata.

For a live reply, send the same authenticated `POST /api/ask_home_agent` with `Accept: application/x-ndjson`. Read one UTF-8 JSON object per line. A `phase` frame has `state` set to `agent` or `tool`. Append the `text` of each `delta` frame and clear the preview on `reset`. A reply can have no deltas. Only a terminal `result` frame contains the validated response in `value`. A terminal `error` carries a problem in `value`. Discard any preview on failure or interruption. Check for a saved turn before retrying an interrupted connection. Closing the connection does not stop the request. The default JSON response and Python API still return a single result.

### Agent sessions

The [agent manager](agent-architecture.md) resolves a specialist from the selected source. `agent_capabilities()` lists each skill, its read-only tools and its limits without discovering providers. For training, evaluation and inference use the preview and start calls under [benchmark investigations](#read-only-benchmark-investigations). For selected library passages use the separate [research approval](#research-investigations).

| Source in `run` | Scope and available evidence |
| --- | --- |
| `training:example` or `training:run-0001` | Simulated or selected training run in a known project. Includes local diagnostics and available aggregate practice scores. |
| `evaluation:<version>` | One regression version in a known project. Only grade totals and tool call and error counts. |
| `example` or `benchmark-…` | A simulated or recorded inference benchmark. |
| `research` | The shared library. Omit the project. |

Examples can use the current project or no project. Keep the same project and run for every call. For Training and Evaluation, a completed decision contains a locally computed summary, the evidence IDs, a verdict of `review` or `insufficient` and optional next-step advice. No action runs the suggested change.

- `list_agent_sessions(run, project=None)` returns summaries for the selected scope, active session first and then newest first. `agent_memory(run, project=None)` returns local evidence summaries, corrections and outcomes of closed sessions. Reading history sends nothing to a provider.
- `agent_session_events(id, run, project=None, after=0)` returns the session ID, state, ordered events and last cursor. Pass an earlier returned cursor as `after` to receive only later events. The cursor starts at zero. Each event has `seq`, `kind`, `request` and an optional tool name.
- `preview_agent_resume(id, run, project=None)` reviews an interrupted session with `canResume` set. Show the recipient, original question, approved snapshot, available checks, remaining limits and current attempt. If `uncertain` is true, the last reserved request may have reached the provider. It already counts against the budget.
- `resume_agent_run(id, run, stamp, project=None, approved=False)` requires the new preview stamp and explicit `approved=True`. A successful continuation increments `attempt` on the same session. All attempts share one deadline set at the original start and the same tool and request allowances. Recovery restores completed evidence and feedback. It cannot reopen a finished, failed, cancelled, expired or legacy session. Repeated submissions cannot launch multiple continuations.

### Read-only benchmark investigations

Use one completed inference benchmark with its known project folder, or `run="example"` with the current project or no project. Keep the same scope throughout. This protocol has its own approval and history, separate from chat.

- `preview_agent_run(question, run, agent, project=None, model=None, effort=None, account=None)` returns a fresh `id`, `stamp`, redacted `snapshot`, available `tools` and `limits` without asking the provider. Review the recipient, question, measurements and limits with the user. Specify a model if the selected model server has no configured default.
- `start_agent_run(question, run, agent, id, stamp, project=None, model=None, effort=None, account=None, approved=False)` requires the matching preview and explicit `approved=True`. A repeated start with the same approval returns the existing record. Only one investigation may run for a benchmark at a time. A change to the source measurements or selected recipient invalidates approval.
- `agent_run_status(id, run, project=None)` returns `state`, `reason`, reserved `requests`, `toolCalls`, evidence in `steps`, ordered `events`, rejected decisions in `corrections` and an optional `result`. States are `running`, `done`, `failed`, `cancelled` and `interrupted`. Each step has an ID scoped to the investigation and a request number. A verified decision lists the reviewed step IDs in `result.evidence`.
- `latest_agent_run(run, project=None)` returns the latest retained record in this scope or null. Reading a record never restarts a worker.
- `stop_agent_run(id, run, project=None)` stops further steps and returns the record. The provider may still process and bill an in-flight request.
- `delete_agent_run(id, run, project=None)` removes the question, checks and result of a stopped or finished investigation. The record ID stays reserved to prevent a replay. Benchmark data and usage records remain separate.

The worker allows up to six model requests and five local checks in five minutes. Each available check can run once. Follow-up requests can include results of earlier checks and feedback from the verifier. The host checks the decision against recorded measurements and returns `keep_baseline`, `consider_candidate` or `insufficient`. Any model-proposed `nextStep` is advice only.

### Saved Home chats

For a temporary conversation, omit `chat` from `ask_home_agent`. To save a completed turn locally, supply a fresh `request_id` and a `chat` object with these fields.

- `id` is a new UUID for the first turn. Reuse the chat ID for follow-ups. Set `previous` to null initially, then to the latest saved turn’s `id`.
- `project` is the active folder or null, even for a question without attached measurements. Keep the same folder and attachment throughout a chat.
- `workspace` is `training`, `inference` or `agent`. Supply the visible `agentLabel` and the attached `sourceLabel` or null if there is no source.

These local fields stay out of the provider request. A successful save adds a `chat` summary to the response. A `saveError` alongside a completed answer means the agent already replied. Keep the answer in memory and avoid repeating the request to save it.


- `list_home_chats(project=None)` returns `id`, `title`, `updatedAt` (UTC) and `count` for each saved chat, most recently updated first. Supply the same project folder for all calls on a chat. Chats started without an open project have a separate history.
- `home_chat(chat_id, project=None)` returns the summary, its attached `source` or null and up to 100 completed `turns`, oldest first. Each turn includes its question, answer, experiment, verification, local result and measurements. Opening a chat does not send a prompt, rerun a tool or restore approval.
- `rate_home_turn(chat_id, turn_id, helpful, project=None)` saves a local usefulness rating on a turn with a saved recipient. Pass `true`, `false` or `null` to clear it. A turn shared with a branch contributes at most one rating. Deleting the rated turn deletes the rating.
- `rename_home_chat(chat_id, title, project=None)` accepts a single line of 1–100 printable characters and returns the updated summary.
- `delete_home_chat(chat_id, project=None)` removes the chat and its saved turns and returns `{"removed": true}`. Runs, benchmark results and provider usage records are separate.

- `favorite_home_chat(chat_id, favorite, project=None)` sets a Boolean favorite flag. Starred entries sort first.
- `copy_home_chat(chat_id, project=None, through=None)` returns an independent chat with a new ID. Pass a turn ID to copy through that turn inclusive. No tool or agent runs.
- `save_home_draft(payload, project=None, chat_id=None)` explicitly saves a text snapshot. Supply only `question`, `queue` and `source` (or null). A linked snapshot is removed with its conversation.
- `list_home_drafts(project=None)` lists those snapshots. `delete_home_draft(draft_id, project=None)` removes one.

History stays in local SQLite databases under `home-chats` in the Yoomi data folder. Each project uses a digest of its folder path. Drafts, queued questions, partial replies and approval controls stay out of the history.

### Inference and post-training investigations

- `flow_agent_preview(source, rows, checks, question, prior=None, checked=0, settings=None)` builds a local `message` and `stamp`. Choose `example`, `trace`, `benchmark`, `vllm`, `live`, `kernels` (imported), `recording` (built-in T4), `training` (a run or log) or `training_example` (simulated). Supply 1–16 rows with a `label` and a `metrics` object containing up to 16 named numbers or booleans. Offer up to four local checks by `id` and `label` only. Keep raw captures, paths, examples, final test results and local navigation targets out of the request.
- `review_flow(source, rows, checks, question, stamp, preview, agent, model=None, effort=None, approved=False, prior=None, checked=0, settings=None)` sends the exact approved `message` as `preview` to the selected agent once. The reply cites 1–3 numbered rows and includes an observation, competing explanations, one proposed experiment and verification criteria. The agent returns an offered `check` ID or `done` with a reason. This call runs no checks or experiments.
- To review a selected check, place the new local results first in `rows`, set `checked` to their count, pass `checks=[]` and include the previous `hypothesis`, `experiment`, `verification` and `reason` in `prior`. Preview and approve this turn separately. The agent must cite a new row. A follow-up without new measurements can pass `prior` with `checked=0`.
- For an eligible `training` run, optionally pass all or a subset of `trialOptions.values` as `settings` to both calls. Keep `trialOptions.stamp` local. Only a nonempty offer adds `setting` and `value` to the reply. The proposal must change one offered value to a positive learning rate, a whole `batch` of 1–4,096 or a whole `maxSteps` of 1–10,000,000. The agent can decline with `setting="none"` and `value=0`. Review the proposed value separately before using the manual `draft_training_trial` path. Check the resulting run on the same practice cases as the baseline.

### Paired inference benchmarks

Use [an existing model server or an SSH computer](remote-gpu.md#run-an-inference-benchmark) on macOS, Linux or WSL 2. The client can compare two model IDs or two settings for one model. The serving process must already be running.

- `benchmark_example(limits=None, refine=False, case=None, level=None, attempt=0)` returns a simulated eight-case inference sweep without a project, storage or model calls. Set `refine=True` to include concurrency 3, pass local review limits, or supply a case index and a measured level for a paired reply.
- `benchmark_advisor_preview(project, id, settings, question="goodput")` prepares a local summary of a completed sweep using its displayed optimization `settings`. For the simulated example, use `project=""` and `id="example"`. Choose `goodput`, `latency`, `quality` or `cost`. The preview contains numbered aggregate rows, a message and a stamp. It omits prompts, replies, model labels and server identifiers.
- `review_benchmark(project, id, settings, stamp, preview, agent, question="goodput", model=None, effort=None, approved=False)` sends the reviewed message to the selected agent only after explicit approval. Pass the exact `message` as `preview` with its `stamp` and the same settings and question. The agent cites rows, offers competing explanations and suggests one experiment with verification criteria. This call cannot start a benchmark or change a server.
- `benchmark_options(project)` reads saved servers, SSH computers and eligible regression versions locally. A server's `ready` flag checks the key variable only.
- Optional `config.gpuReference` accepts the monitored device fingerprint only for an optimization with `optimization.gpu` enabled. Keep it unchanged for a repeat. The approval covers the UUID and SM clock query. Check `verification.hardware.status` for `matched`, `changed` or `inconclusive` independently of the service verdict. A match only establishes the observed host device. See [GPU diagnosis](remote-gpu.md#diagnose-a-slow-model).
- Optional `config.gpuHypothesis` accepts the monitored code (`queue`, `prefill`, `decode_traffic`, `memory_capacity` or `thermal_clock`) with `gpuReference` and identical settings on both sides. Preserve it across verification and refinement. The repeat returns `verification.hypothesis` with a status of `consistent`, `not_reproduced` or `inconclusive`, a reason and, when measurable, a low/high concurrency comparison.
- Optional `config.gpuSignals` preserves the ordered signal keys from the live diagnosis. Keep them unchanged on repeats. A proxy measurement alone leaves the hypothesis inconclusive.
- `benchmark_preview(project, config)` returns the resolved destinations, prompt list, request count, output token ceiling, warnings and a fresh `stamp`. No model calls or SSH connections occur.
- `run_benchmark(project, config, stamp, approved=False, reading_draft=None)` requires explicit approval of the exact preview. A changed input, setting or destination requires another review. Retrying the same approval returns the existing benchmark ID while the record exists.
- For matching single-GPU experiments, optional `optimization.memory` lists earlier verification verdicts and identifies an already tested midpoint. See [inference memory](experiment-memory.md#inference).
- `benchmark_result(project, id)` returns settings, progress, state, warnings and measured totals when available. Poll until `done`, `cancelled` or `failed`. The ID also works with `task(id)`.
- `benchmark_case(project, id, case, attempt)` reads a pair of replies by zero-based indices. A missing request has a null reply. When sources change, `stale` is true on the result and the case omits the original prompt and reference.
- `recent_benchmarks(project)` lists the three newest unarchived benchmarks. `project_experiments(project)` includes the full history.
- `cancel_benchmark(project, id)` asks the worker to stop before the next batch. Active requests may complete and incur charges. `remove_benchmark(project, id)` deletes a finished, cancelled or failed run and its saved replies, leaving the regression suite intact.

For example, use an existing project folder, a saved profile ID from `benchmark_options` and an SSH computer named `lab`. Review all prompts and both destinations before approving.

```python
import json
from yoomi import api

project = "/path/to/project"
profile = api.benchmark_options(project)["servers"][0]["id"]
config = {
    "version": None, "repeats": 2, "warmup": 1, "concurrency": 2, "timeout": 60,
    "before": {"target": {"server": profile}, "maxTokens": 64},
    "after": {"target": {"computer": "lab", "port": 8000, "model": "team/model"}, "maxTokens": 64},
}
preview = api.benchmark_preview(project, config)
print(json.dumps(preview, indent=2, ensure_ascii=False))
print(config)
if input("Send these requests to both endpoints? Type APPROVE to continue. ") == "APPROVE":
    job = api.run_benchmark(project, config, preview["stamp"], approved=True)
    print(job["id"])
```

Use `version=None` for eight synthetic cases or supply the name of a recorded regression version with 1–100 labeled cases. The limits are 1–5 repeats, 0–3 warmups per side, concurrency 1–8, a 5–120 second timeout per request and 500 requests overall. Warmups can incur charges but do not contribute to measurements.

Each side accepts `maxTokens` (1–4096), `temperature` (0–2), optional `inputPrice` and `outputPrice` together in USD per million tokens and a local `servingNote` of up to 240 characters. The SSH target can include `keyEnv`, the name of a dedicated `YOOMI_GPU_…` variable. Do not pass a secret. The model receives a single user message per prompt. Exact matching trims outer whitespace. Inspect `summary.paired`, `summary.expected`, `summary.regressed` and `summary.notes` before comparing `summary.before` and `summary.after`. Missing usage or price information leaves affected estimates null.

### Inference optimization

Use the same preview, approval and task calls to compare both endpoints at multiple loads. This example adapts the configuration above. Preview again after every change. The labels describe models that are already deployed.

```python
config["concurrency"] = 1
config["optimization"] = {
    "levels": [1, 2, 4], "stream": True, "gpu": False,
    "goal": "cost", "minPassRate": 90, "maxP95Ms": 2000,
    "maxTtftMs": 600, "minRequestsPerSecond": 1,
}
config["before"].update(quantization="BF16", hourlyPrice=2.0)
config["after"].update(quantization="INT4", hourlyPrice=1.0)
preview = api.benchmark_preview(project, config)
print(json.dumps({"config": config, "preview": preview}, indent=2, ensure_ascii=False))
```

- `levels` must be strictly increasing and contain at least two integers from 1 to 8. Each must fit the workload. Omit `concurrency` or set it to the first level. The total request count is `2 * len(levels) * (cases * repeats + warmup)`, with a maximum of 500. The same approval covers all levels. Changing the levels invalidates approval.
- `stream` and `gpu` default to false. Streaming requires text chat completions over SSE. GPU sampling runs a fixed `nvidia-smi` query on approved SSH or loopback hosts. [Read the sampling and timing limits](remote-gpu.md#optimize-inference).
- `goal` can be `throughput` (default), `goodput`, `latency` or `cost`. `minPassRate` is a percentage from 0 to 100, default 90. The other thresholds accept a positive number up to 1,000,000 or null. `maxTtftMs` and optional `optimization.maxTpotMs` require streaming. Set `limits.maxTpotMs` to re-rank existing measurements locally. TPOT uses elapsed time after first text divided by output tokens after the first. Each reply needs at least two reported output tokens for this limit.
- Per side, `quantization` is an optional label up to 48 characters. Enter a positive `hourlyPrice` in USD per host hour or both token prices. Cost optimization requires pricing for both sides.

Read `benchmark_result(project, id)["optimization"]`. Each item in `levels` pairs a `level` with a `summary` for that concurrency. Each side includes `p50TtftMs`, `p95TtftMs`, `activeSeconds`, `gpu`, lost baseline attempts in `lost`, and any exclusion `reasons`. The top-level `recommendation` identifies a measured side and level or is null. Check `reason` and the original result's `stale` flag. Pass `level` to `benchmark_case(project, id, case, attempt, level=2)` to inspect replies from one level. Omit it for a single benchmark.

New benchmark sides expose `distributions` for `latencyMs`, `ttftMs`, `tpotMs`, `inputTokens`, `outputTokens`, `maxTextGapMs`, `serverQueueMs` and `serverTtftMs`. Each has `count`, `mean`, `p50`, `p95` and `p99` over measured completions. Statistics are null when count is zero. Compare counts against `summary.expected`. Scalar token totals and rates require complete readings for the corresponding direction. `totalTokensPerSecond` includes both input and output tokens. GPU device samples can include `memoryBusy` (%), `powerWatts` and `temperatureC`, each with `count`, `mean` and `peak`.

For `goodput`, rank by `goodputPerSecond` (correct attempts within all selected timing limits divided by active seconds). In addition to the P95 checks, each correct attempt must meet the corresponding deadlines. Read `inBudgetPasses` and `latePasses` for distinct counts. A late pass can contribute to both `missedLatency` and `missedTtft`. With no deadlines, all passes count. The minimum throughput still applies to raw requests per second. For streams, `gapCount` counts replies with a measured text gap and `p95MaxTextGapMs` summarizes the longest pause per reply only when all requests have at least two text chunks.

Endpoints that supply per-request metrics can add `serverQueueMs` and `serverTtftMs` to a reply. Each side reports the number of readings in `serverQueueCount` and `serverTtftCount`. Only complete coverage permits `p95ServerQueueMs` or `p95ServerTtftMs`. These diagnostics are separate from client timing limits.

Call `review_optimization(project, id, limits)` with a partial dictionary of goals and thresholds, for example `{"goal": "latency", "minPassRate": 95}`. This ranks a completed run locally against its original baseline. It cannot change the workload, pricing or measurements and does not write to the saved run. Each review starts from the original settings.

To [verify a recommendation](remote-gpu.md#verify-a-recommendation), copy the completed result's `config` and set `confirmOf` to its benchmark ID. Only the goal and quality, latency or throughput limits may be adjusted. Preview the full sweep again and obtain fresh approval before running it. The preview includes the selected point under `verification.choice`. Read the second result's `verification.status` and `reason`. Status can be `confirmed`, `changed`, `regressed` or `inconclusive`. When present, `lost` identifies zero-based case and attempt pairs. The deployment stays unchanged.

A throughput or goodput result may also offer `optimization.refinement` with `lower`, `upper`, `level` and `side`. To [test the unmeasured level](remote-gpu.md#test-an-intermediate-load), set the new configuration’s `refineOf` to the original result ID, omit `confirmOf` and set `optimization.levels` to the sorted unique values of the lowest original load, lower bound, proposed level and upper bound. Keep the reviewed limits and other settings fixed. Preview and approve a separate run. The preview includes `refinement`. This run measures new loads and has no verification verdict.

## Computers of your own

Yoomi uses the `ssh` program and settings you already have. It never asks for a password and keeps none.

| Call | Result |
| --- | --- |
| `add_computer(name, host)` | `{name, host, system, cards, free, tools, trouble, link, seenAt}`. `host` is as for `ssh`. `trouble` says what is in the way, or is null |
| `computers()` `look_at_computer(name)` `forget_computer(name)` | The list, a new look, and forgetting it here. Nothing on the other computer is removed |

`create_run`, `start`, `begin`, `improve` take `on`, the name of such a computer. The run's folder, your training and practice rows and, for the last check, the test questions are copied there. The base model is downloaded there, and what was trained comes back. If the model is not on this computer as well, the job does not take its size into account, and a Mac at the other end trains it in `bfloat16`, also when it is small. A run on another computer has `computer` in its fields.

## Agents and improvements

For your own Python workflow in this source checkout, [start with a predictor and cases](../examples/improvement/#start-with-a-predictor). `yoomi.experiment.run` evaluates trusted local functions, calls an optional planner with development feedback and returns a JSON report. The desktop service can also [replay recorded predictions](#goal-based-experiments) without loading user code.

Already have a batch benchmark or trainer? [Pass measurements directly](../examples/improvement/#use-your-own-evaluator) to `yoomi.improvement.optimize`. Both interfaces use [the same goals and limits](../examples/improvement/#choose-what-counts-as-success) and support [optional local history](../examples/transfer/).

Settings → Agents stores the default for new tasks. The picker beside a request overrides it for that task only. Set as default saves that choice for future tasks. Running jobs keep their settings. Scripts still pass an agent explicitly to the calls below. The default for `improve` remains `"fixed"`.

| Call | Result |
| --- | --- |
| `model_servers()` | List managed remote model profiles without a network request. Each is an agent with `managed=true`, `address`, one model in `models`, optional `keyEnv` and `offline=false`. A missing key gives `signedIn=false`. An untested profile has `signedIn=null`. |
| `add_model_server(name, address, model, key_env=None)` | [Save a remote model](remote-gpu.md) and return the profile. Use an HTTPS base URL or loopback HTTP with an SSH tunnel. The optional environment variable name starts with `YOOMI_GPU_`. Only its name is saved. |
| `forget_model_server(agent)` | Remove a managed profile by ID. Deselect it first. Existing entries in `agents.json` are unchanged. |
| `agent_preference()` | The saved choice as `{agent, model, effort, earlier}` or `null` if none is set. The agent is an ID. The model and the effort are `null` when the agent uses its own. `earlier` holds the last model and effort of every agent you chose, as `{agent: {model, effort}}`. This call does not sign in or contact the provider. |
| `set_agent_preference(agent, model=None, effort=None)` | Save a known program or server ID with an optional model and effort locally and return the saved choice. To clear the choice, call `set_agent_preference(None)`. The fixed plan is a training mode and cannot be saved as an agent. The preference contains no credentials. |
| `agents()` | Who can plan: `{id, name, maker, kind, program, installed, version, signedIn, account, plans, signIn, offline, tested, models, link, note}`. `kind` is `plan` (the fixed plan), `program` or `server`. `account` says who pays, never a name or an address. `offline` means that nothing leaves this computer |
| `agent_accounts(agent, refresh=False)` | Claude Code (`claude`) and Codex (`codex`) return `{agent, active, autoSwitch, accounts}`. Each account has an ID, display name, sign-in command, managed flag and optional cooldown. Only `refresh=True` probes each login. A Claude Code refresh or `agents()` discovery that switches profiles includes the previous display name in `switchedFrom`. |
| `agent_routing()` | Read the local routing list and estimated cost ceiling. Automatic selection starts off. |
| `set_agent_routing(routes, automatic=False, max_cost_usd=None)` | Replace the list with up to 64 entries. Each has a `target` plus optional `tasks`, `costUsd` (estimated per request) and `vision`. Pass through the returned `binding` when retaining an entry. Clearing the list turns off Auto. |
| `recommend_agent(task, available, images=False, preferred=None, automatic=False, home_chat=False, project=None)` | [Rank ready targets](#routing-an-agent-request) locally. Returns `{task, ranked, skipped}` and never sends a question. |
| `agent_session(agent, account=None, refresh="old")` | Inspect an agent and its model choices without sending a prompt or switching the global login. For Codex and Claude Code, use a saved profile ID as `account` in `ask_home_agent` to pin a turn. |
| `chatgpt_login(action="status", account=None)` | Use `start` to open the system browser for a new connection or pass a saved ChatGPT agent ID to reconnect. Poll `status` for `{state, message, account}`. Use `cancel` to stop waiting. |
| `chatgpt_sign_out(account)` | Sign out a saved ChatGPT agent ID. Returns `{revoked}`. Local tokens are removed even if remote revocation fails. |
| `start_agent_login(agent, account)` | Start Claude Code browser sign-in for `claude` and a saved profile ID. Returns `{id, account, state, message}`. Repeated calls for the same profile share an active operation. Finish or cancel it before starting another. |
| `agent_login_status(id)` | Read that operation in memory. States are `waiting`, `verifying`, `done`, `failed` and `cancelled`. Success requires a fresh sign-in check for that profile. The CLI handles credentials and browser callbacks. |
| `cancel_agent_login(id)` | Request cancellation and return the current status. Poll until it ends. Cancellation does not revoke credentials. |
| `add_agent_account(agent, name, directory=None)` | Create a separate CLI profile or register an existing trusted config directory. The current account stays active. |
| `switch_agent_account(agent, account)` | Select a saved profile ID for future requests. Running requests keep their original login. |
| `forget_agent_account(agent, account)` | Forget a non-default, inactive profile and its cached usage. Leaves the CLI directory intact. |
| `set_agent_auto_switch(agent, enabled)` | Opt in or out of switching to a signed-in alternative on a confirmed usage limit or, for Claude Code, a confirmed sign-out. No automatic replay. |
| `steering_status(request_id)` | Returns `state` (starting, running or closed), `canSteer` and `mode` for a live Code or reading request. |
| `steer_agent(request_id, text)` | Send up to 4,000 characters to the active turn. Returns `{mode: "steer"}` on provider acknowledgement. |
| `stop_agent_turn(request_id)` | Ask a live turn to stop. Returns `{cancelled}`. |
| `agent_choices(agent, refresh=None)` | The models an agent offers and how much of your plan is used, as the agent itself reports it. See [Models and usage](#models-and-usage) |
| `usage_overview(project=None)` | Local subscription cache IDs in `cachedAgents` and saved project subtotals in `project` (null without a project). Each of `traces` and `inference` reports `count`, `tokenCount`, `totalTokens`, `costCount` and `totalCostUsd`. Counts show how many records reported each metric. Traces exclude examples and prompt trials. Inference includes measured sample requests and excludes warmups. Costs reflect reported amounts or saved benchmark pricing. No provider is contacted. |
| `agent_questions(days=30)` | What Yoomi itself asked in these days: `{days, agents}`. Each agent has `{agent, name, lastAt, questions, uncounted, inputTokens, outputTokens, models, uses}`. `uncounted` is the number of requests whose tokens the agent did not count. `uses` splits them into `improve`, `analysis`, `review`, `trial`, `research` and `test`. The file is `~/.bluefold/agent-questions.jsonl`. It holds no text of a request |
| `test_agent(agent, model=None, effort=None)` | Asks for one tiny answer: `{seconds, fenced, model}`. `fenced` says whether the system also keeps the agent out of the project folder. `model` is the one that answered, if the agent says so |
| `message_to_agent(project, run, runs=3, minutes=60, goal="", examples=0)` | The first message, word for word, with the numbers as they are now. Nothing is sent |
| `improve(project, run, agent="fixed", runs=3, minutes=60, goal="", examples=0, model=None, on=None, effort=None)` | Task. Up to `runs` new runs like `run`. Result: `{id, best, sentence, outcome, runs}`. `outcome` is `sentence` without the reason why it stopped, if the last round says that already |
| `improvements(project)` | Every one, newest first: `{id, state, reason, agent, agentName, startingRun, model, effort, spent, rounds, best, sentence, outcome}`. A round has `n, run, reason, changed, stopped, questions, inputTokens, outputTokens, agentSeconds, fenced, model`. Its tokens include proposals that were refused. `spent` is the sum of all rounds |
| `carry_on(project, id)` | Task. An improvement that was stopped or interrupted, from the round it was in |
| `sent_to_agent(project, id, round)` | `{sent, answer}`, the exact text of that round |
| `verdict(project, run)` | Task. Uses the run's test questions, once, before and after training. Result: `{verdict, sentence, questions, better, worse, rightBefore, rightAfter, chance, atLeast, atMost, note}` |
| `verdicts(project)` | `{run: result}` |

New codes: `agent_missing` (not installed, or not running), `agent_signed_out`, `agent_limit` (its plan is used up for now, with the time it resets if the agent reports one), `agent_reply` (an answer that cannot be run) and `agent_failed`.

More agents go into `~/.bluefold/agents.json`:

```json
{
  "mine": {"name": "My planner", "command": ["/path/to/program", "--option"]},
  "server": {"name": "Our model", "address": "https://gpu.example.org/v1", "model": "some/model", "key": "NAME_OF_AN_ENVIRONMENT_VARIABLE"}
}
```

A `command` gets the message on standard input and prints one JSON object. It chooses its model itself, so `model` has no effect on it. An `address` is any server that speaks OpenAI's chat completions. The key itself is never written down here, only the name of the variable that holds it.

### Routing an agent request

Supply a list of ready targets from your latest discovery. Each target contains exactly `agent`, `account`, `model` and `effort`. Use the active profile ID for Claude Code and Codex, otherwise use `null` for the account. Servers require a model ID. A CLI can use its default model. Set `task` to `analysis`, `code`, `draft`, `improve`, `research`, `review` or `trial`. For Home, use the same category as `routing_task` on the approved call.

```python
from bluefold import api

local = {"agent": "ollama", "account": None, "model": "your-installed-model", "effort": None}
result = api.recommend_agent("analysis", [local])
print(result["ranked"], result["skipped"])
```

With `automatic=True`, the policy must be enabled and candidates must match a saved recipient, model and effort. No match returns an empty ranking. A changed connection, confirmed exhausted quota, unconfirmed image capability or missing price under a cost ceiling disqualifies a candidate. Ranking uses cached limits, task specialties, advertised reasoning options, estimated cost and up to 50 matching attempts from the last 30 days. Connection tests and older CLI history without a profile are excluded. `answered` counts replies, not correctness. With `home_chat=True`, the ranking also uses helpful ratings for that task and recipient in the selected project. Both rates use two positive and two negative prior observations to reduce the influence of small samples. Ties favor `preferred`, then list order.

#### Evaluate agent routing

`agent_routing_example()` returns a [recorded comparison](../examples/inference/docs-assistant/route-study.md). `evaluate_agent_routing(record)` checks the recorded answers and assignments offline. Neither call consults current settings or contacts a provider.

```python
from yoomi import api

record = api.agent_routing_example()
report = api.evaluate_agent_routing(record)
print(report["routed"]["passed"], report["randomMix"]["expectedPasses"])
for control in report["fixed"]:
    print(control["passed"], control["fixed"], control["regressed"])
```

For a live comparison, call `agent_routing_preview(cases, available, preferred=None, project=None)`. Supply two to four exact targets from the saved routing list and the current ready list. Every target must meet the plan and cost limits. Auto may stay off. The preview uses the saved order, task specialties, model information, reply history and project-specific Home ratings. Set `preferred` to your preferred listed target for ties. A comparison with a subset tests only that subset.

Each case has a unique `id`, routing `task`, distinct text `prompt` and short `expected` answer. Use up to 50 cases and 100 total requests. Inspect the preview's `cases`, `agents`, `instructions`, `calls` and `estimatedCostUsd`. Each selection is frozen before any agent receives a prompt. A model receives the shared instructions, one task and a response schema. Reference answers, case IDs and other replies stay local.

- After explicit approval, `run_routing_evaluation(id, approved=True)` consumes that preview once within 15 minutes. The call returns `record` and `report`. The starting model rotates by case. Each agent gets exactly one attempt per case. No automatic retry or replacement occurs. A settings change, lost eligibility or account mismatch interrupts the comparison. Evaluation requests count toward usage and are excluded from the selector’s reply history.
- `routing_evaluation_status(id)` returns `done` and `total` while running, otherwise null. `stop_routing_evaluation(id)` discards a preview or signals cancellation. A provider may still process a request it already received. An interrupted comparison has no final report.

**Offline record format.** Supply `agents`, an ordered array of two to four objects with a saved `target` shape and optional `estimatedCostUsd`, and `cases`, an array of up to 500 rows. Each row has `id`, `task`, `expected`, the zero-based `selected` index frozen before running, measured `routeMs`, and `results` in the same order as `agents`. Each result needs `response` and `durationMs`. Optional fields are `inputTokens`, `outputTokens` and measured `costUsd`. A null response records a failed attempt. Missing results invalidate the comparison. Only surrounding whitespace is ignored for exact matching. This file carries answers and recipient identifiers. Prompt text is omitted. Treat imported choices and measurements as supplied evidence.

**Reading a report.** `fixed` evaluates each model across all cases. `routed` reuses one of those same measurements for each case and adds local selection time. Mean and P95 include unsuccessful attempts. Dollar and token totals require complete telemetry. Estimated prices are separate from actual charges. The full comparison uses more requests than any one strategy. Each control includes the IDs fixed and regressed by routing and an exact two-sided sign test on those discordant pairs (`pairedP`). `missed` lists cases where another agent passed. `unsolved` lists cases that none passed.

`randomMix.expectedPasses` is the average number of passes from uniformly shuffling the selected recipients across cases while keeping their call counts fixed. For two models, `atLeastAsGood` gives the exact fraction of those assignments matching or beating the observed routed pass count. It is null for larger groups. Equal call counts need not imply equal token counts, bills or latency. This comparison is descriptive, particularly on small or reused suites.

### Models and usage

Claude Code and Codex entries from `agents()` include the active `profile`. The local HTTP interface accepts `_account` on agent calls to check the expected profile ID before sending. A stale recipient returns `account_changed`. A usage refresh can also return this code after an automatic switch. Reload the agent and review the recipient before sending again.

To enable live input, pass a fresh random `request_id` to `draft_code` or `ask_reading_passage` (16–128 ASCII letters, digits, underscores or hyphens). Keep that call open and check `steering_status` from the same server process. Send a steer only when `canSteer` is true. A successful answer includes `steers` when the CLI confirmed additional instructions. If confirmation times out, check the answer before resubmitting. The original calls still work without a request ID.

`agent_choices` returns what the agent reported last, or `null` if it was never asked. That call starts nothing. Pass `refresh` to ask its program, which takes a few seconds and can go online. No request goes to a model.

| `refresh` | What is asked |
| --- | --- |
| `"old"` | Whatever is no longer recent: usage after five minutes, models after a day or an update of the program |
| `"usage"` | The usage in any case |
| `"all"` | The usage and the models |

The result is `{agent, takesModel, models, usual, modelsNote, modelsAt, usage, usageNote, usageLink, usageAt}`.

- A model is `{id, name, note, default, older, efforts, effort}`. Each entry of `efforts` is `{level, model}`. If its `model` is not `null`, ask for that ID and leave out `effort`. Cursor works that way. `usual` is the name of the model the agent takes when you choose none.
- `usage` is `{plan, windows}` or `null`. A window is `{name, usedPercent, minutes, resetsAt, models}`. Its `models` are the IDs the limit applies to, or `null` if it applies to all of them.
- `modelsAt` is the time of the list of models. `usageAt` is the last time the agent was asked about your plan. If something is missing, `modelsNote` or `usageNote` says why. `usageLink` is the account page of an agent that cannot report its usage.
- `takesModel` is false for a command of your own.

`effort` is `none`, `minimal`, `low`, `medium`, `high`, `xhigh` or `max`. Claude Code and Codex accept it. The list of a model says which of them it offers.

## Other tools

| Call | Result |
| --- | --- |
| `inference_range_preview(target, instance, minutes=15, model=None)` | Preview a bounded read of a Prometheus instance on loopback or a saved SSH computer. Returns an end time and approval stamp |
| `inference_range(target, instance, end, stamp, minutes=15, model=None, approved=False)` | Approve the reviewed time range and read the selected instance. Returns sampled metrics and analysis |
| `inference_range_import(text, model=None)` | Inspect an exported Prometheus matrix locally |
| `remote_jobs(source, computer=None, host=None, job=None, text=None, approved=False)` | Read a supplied Slurm or Ray export, or approve an SSH status or log lookup. No submission or cancellation |
| `zotero_library(collection=None, start=0, approved=False)` | Request collections or collection entries from a running local Zotero instance after approval |
| `training_adapter(path)` | Inspect a local PEFT configuration and safetensors metadata without loading a model |
| `training_tracker(path=None, run=None, local_run=None)` | Inspect a local MLflow or W&B export, or explicitly retrieve a run from local MLflow on port 5000 |
| `profile_reader_preview(path)` | Resolve a local Perfetto or Nsight program and preview the fixed arguments and file size without launching a process |
| `read_profile(path, stamp, approved=False)` | Run the reviewed program on a private copy of a saved capture. Return kernel CSV or Perfetto slice totals |
| `suggest_trial(trials, choices, direction)` | Use a temporary Optuna study for one bounded numeric suggestion. Each record has `setting`, `state` and, when complete, `score`. Does not launch a job |
| `tool_support()` | Static client capabilities. `extra` lists additional tools with `id, name, kind, what, actions`. `checks` maps tool IDs from both lists to fixed `commands` and `packages` names. No environment access |
| `tool_inventory(computer=None, host=None, environment=None, approved=False)` | Requires explicit `approved=True`. Check this process’s PATH and active virtual or Conda environment by default, or supply a local environment folder. For SSH, supply a saved computer name and its exact host instead (commands only). Returns matching `commands` and `packages`, whether metadata directories were checked (`scannedPackages`), and `partial` when limited. Presence is independent of installation records and readiness |
| `tools()` | As above, with three more fields. `label` is one of the labels on the Tools page, `how` says how this kind of connection is used, `connect` what is special about this tool, or null |
| `read_log(path, tags=None)` | `{path, kind, tags, shown, runs, series}` of a file or a folder: TensorBoard, MLflow, Trackio, `trainer_state.json`, lines of JSON, or CSV. `series` is `{tag: {run: [[step, value], …]}}` with at most 400 points for each line. Works while the run is going on |
| `keep_log(project, path, run=None, adapter=None, name="")` | A new run in the project from one run of such a log |
| `write_log(project, run, folder=None)` | `{folder, file, commands}`. The numbers of a run as a TensorBoard file. Memory is called `gpu/memory_gib` with an NVIDIA card. On a Mac it is `computer/memory_gib`, because there the number is what the whole computer uses |
| `merge(project, run)` | Task. The base model and what was trained on it as one model in the project's `models/`. Result: as `merged` |
| `merged(project, run)` | `{folder, size, name, notes, check, commands, …}`, or null before. `check` says how many of up to 20 practice answers are the same as before merging. A command is `{tool, id, command, tried, note}`. The files that say how to read the model are the base model's own, so a program that reads the base model reads this one too |
| `endpoint(project, run)` | `{address, key, model, before, commands}`. `address` is null while no window and no `yoomi serve` is open |

`read_results` and `compare` also read EvalScope reviews, DeepEval test runs and NeMo Gym rollouts.

### The address for other tools

While the window or `yoomi serve` is open, `/v1/models` and `/v1/chat/completions` answer in OpenAI's format on `127.0.0.1`, with the key from `~/.bluefold/key`. A run is `PROJECT/RUN`, and the same model before training is `PROJECT/RUN/before`. Answers are always the most likely ones, so `temperature` is ignored, and there is one answer at a time. Tool calls, images, logprobs and forced JSON are refused with a sentence that says so. Without a system message, the run's own system prompt is used. Test questions that are still kept back are refused.

## Without internet

| Call | Result |
| --- | --- |
| `pack(folder, tools=[], models=[])` | Task. A new folder with Yoomi, these tools and these models, for a computer of the same kind. A model is `NAME` or `NAME@REVISION`. Result: `{folder, size, computer}` |
| `unpack(folder)` | Task. Installs the tools and models of such a folder and downloads nothing. `sh install.sh` in the folder installs Yoomi first and then calls this |

What uses the network, and when, is in the README.

## Agent Eval

Read [Agent Eval](eval.md) for the local workflow. The window sends the selected file to the loopback service as text. The project stores structural fields, labels, reviews, and change plans locally. All step indices in stored events are zero-based. The review prompt and the UI number steps from one.

- `discover_sessions(provider, project=None)` lists local Codex (`codex`) or Claude Code (`claude`) sessions on request. The result contains `sessions`, `truncated` and `skipped`. Each row has an opaque snapshot `id`, a project display name (`project`), an opaque grouping key (`group`), `modified` in UTC, `size` in bytes and `traceId` if already imported into the specified Yoomi project. Display names may repeat. Group on the key.
- `preview_session(provider, session)` reads the selected snapshot ID into the same structural format as `preview_trace`. Neither call writes traces or contacts an agent.
- `import_sessions(provider, sessions, version="Local", project=None, new_project=None, name=None, baseline=None, observed="")` takes 1–12 distinct snapshot IDs from one group. Choose an existing project path or a new project name. A custom case name applies to a single selection. Import checks that the snapshots still match, then writes the batch together. The result gives the destination `project`, trace `ids` in request order and the number `added`. An unchanged snapshot keeps the original trace and labels. A changed file requires a fresh scan and can overlap an earlier import.
  To compare one new session against a real regression case in the current project, pass `baseline={"id": source["id"], "revision": source["revision"]}` and a different `version`. Omit `name`. Only do this after confirming the same task was run. Yoomi reuses the case name, input and expected answer. Enter the new run’s response as `observed`. A missing response stays unverified. A stale revision, duplicate snapshot or duplicate case in the candidate version aborts the linked import.
- `link_trace(project, id, revision, baseline, observed="", version=None)` matches a previously imported Codex, Claude Code or OTLP runtime trace to a baseline using the same rules. Use this after a batch import. Optionally give the candidate a different version. The trace keeps its runtime data and any existing response. Conflicting labels, training examples, paired regressions and traces with a plan, review, decision or experiment are protected. Returns the trace’s `id` and new `revision`.
- `preview_trace(text)` reads one Codex JSONL, Claude Code stream-json or OTLP JSON trace. The snapshot includes source, status, durationMs, inputTokens, outputTokens, events and notes. A missing duration or token count is null. Each event gives kind, a safe label, status, parent, startMs and durationMs.
- `import_trace(project, text, name, version)` saves that snapshot with a case name and version. It also retains structural evidence for [Harness diagnostics](eval.md#harness-diagnostics). Returns the full trace with id and revision.
- `poll_trace(path, previous=None, project=None)` follows one local file. Pass back its cursor to skip unchanged snapshots. `save_trace_snapshot(project, path, cursor, name, version)` saves only if the file still matches that cursor.
- `traces(project, include_decisions=False)` returns summaries, newest first. With `include_decisions=True`, a previously failing case covered by an intact, reviewed Keep can include `reviewedWith`, the matching candidate ID. `trace(project, id)` reads one whole record. `remove_trace(project, id, revision)` deletes the trace and all decisions using it as the source or candidate. Previously exported files stay in place.
- `monitor_insights(project, selection=None)` analyzes the latest 100 saved records or an explicit list of up to 100 distinct `{id, revision}` pairs, in one local read snapshot. An empty list selects nothing. Deleted or changed records invalidate the selection. Returns `count`, `metrics` (task outcomes, runtime and tool errors, coverage, P95 duration, total and per-pass tokens and USD) and `findings` grouped by code. Each group has a title and cases with id, detail, nextCheck and zero-based steps. High usage and long runtime compare records within this selection only. See [Agent Eval](eval.md) for thresholds. No case text is included.
- Full trace responses include computed `findings` with code, title, detail, nextCheck, suggested change kind and up to five zero-based step indices. These checks never modify the stored record, score or revision. Group comparisons are available only in Monitor. A final Claude Code stream-json result can supply `costUsd` from a valid reported `total_cost_usd`.
- Runtime records returned by `trace(project, id)` include `harnessDiagnostics`. Its `metrics` include the number of comparable calls, repeats after success, retries, failed retries, unresolved matches, measured input counts, peak input, reported cache reads and linked child usage. Each entry in `findings` carries a code, title, detail, up to six zero-based steps and an optional editable `proposal` for `plan_trace_change`. No automation runs. The list endpoint, agent messages and decision export omit the matching links.
- `monitor_insights` also returns `harness`, grouping patterns by code with affected trace IDs and descriptions. In `agent_scorecard` with a plan, the matching case can include `harnessComparison`. Each available measure is a pair of baseline and candidate values. Comparisons require the same source, matching task definition, successful runtime status and sufficient coverage for that measure. They do not modify the verification result.
- `example_traces(project)` adds two synthetic releases to an empty Eval workspace.
- `label_trace(project, id, revision, prompt, expected, actual, use)` accepts none, regression or train for use. Pass, fail or unknown is computed using case-sensitive exact match after trimming outer whitespace. Missing expected or actual stays unknown. Editing invalidates the previous review.
- `trace_message(project, id)` returns the user message to preview. `review_trace(project, id, revision, agent, preview, model=None, effort=None)` sends that message once through your chosen adapter. A changed revision or message blocks the request. Returns the updated trace. The review has finding, hypothesis, nextCheck and evidence, with the agent and model identifiers.
- `import_agent_run(project, version, answers)` saves a new baseline in one local transaction. Supply 1–5,000 results with unique text `id`, `prompt`, `expected`, and `response`. Include optional measurements and checks as in `score_traces`. Set `simulated: true` on all rows for examples. Keep simulated and real tasks separate. No execution steps are inferred. Returns the version, outcome counts and the first failing case ID in `focus` (otherwise an unverified or passing case).
- `agent_efficiency(project, version, example=False)` inspects one version locally. Set `example=True` for simulated runs. It returns `cases`, `metrics`, the token count and share used by confirmed failures (`failedTokens`, `failedTokenShare`), recorded tool calls and errors, and up to five measured tasks in `top`. The share is a fraction from 0 to 1 or null if usage is incomplete or zero. `rankedBy` prefers complete cost, tokens, then duration. Partial measurements can guide inspection. `experiment` can contain a draft for `plan_trace_change`. Review it first and use the current trace revision. This call reads summaries only and never sends data to an agent.
- `case_contrast(project, id, revision)` counts identical expected/observed mismatches in the same version and origin. If available it returns one passing case where the observed answer was correct, including its input. Returns null without a labelled mismatch.
- `compare_traces(project, before, after)` pairs regression cases by name and checks that inputs and targets match. `regression_suite(project, version)` returns inputs with id and prompt plus a stamp. `score_traces(project, baseline, version, stamp, answers)` records a new version from a list of objects with id and response. Missing cases stay missing. No recorded actions are executed.
- `train_agent_classifier(project, baseline, validation, goal=100, trials=8, max_ms=1, stamp=None, research=False, previous=None, share_memory=False, paired=False, architectures=False, experts=False, gaps=False, intent=False, routing=False, scope=False)` fits up to eight local short-label classifiers per call. Set `experts=True` with a budget of at least three trials to [train pair experts](desktop-classifier.md#train-pair-experts) during initial training. This runs three strategies and returns `expertStudy` with discovered label pairs, cross-validation scores, review counts and any matched validation comparison. With `experts=True`, add `gaps=True` to [focus on repeated close calls](desktop-classifier.md#fill-expert-gaps). This keeps the three-strategy budget. The report adds directional error counts and generated example counts to each pair, plus the full-fit total in `expertStudy.generated`. With both expert flags enabled, `intent=True` [trains experts to focus on the current request](desktop-classifier.md#focus-on-current-request). The initial three strategies become a text control and two intent experts with different override thresholds. The report adds `expertStudy.matchedPairs` and counts of changes, abstentions and review reasons. With all three expert flags enabled, `routing=True` [learns a score gap for each expert](desktop-classifier.md#learn-routing-limits) from earlier development groups. It adds `expertStudy.rememberedPairs` and, for each pair, `gapPct`, `remembered` and `evidence` counts for `fixes`, `losses` and `reviews`. With all four expert flags enabled, add `scope=True` to [distinguish what to keep](desktop-classifier.md#distinguish-what-to-keep). This compares the text control with two scope experts in the same three trials. The report counts additional pairs in `expertStudy.scopePairs` and each pair’s `scopePairs`, separately from `matchedPairs` and `generated`. Use separately from paired training, architecture comparison and research. For [architecture comparison](desktop-classifier.md#compare-architectures), set `architectures=True` with a budget of at least three trials. This runs three initial strategies and returns `architectureStudy` with held-out scores, review events and any validation comparison with the text control. Use this separately from paired training and research. For initial training, set `paired=True` with 2, 4, 6 or 8 trials to compare [generated contrast pairs](desktop-classifier.md#generate-contrast-pairs) with plain fits. The returned `pairStudy` includes local example text, source IDs and comparison scores. Use distinct labelled requests across versions. The speed limit applies to mean and p95 prediction latency. Blocked initial runs return [`bottleneck`](desktop-classifier.md#bottleneck-analysis) with a proposed next check, fold scores and up to ten baseline error summaries. For research, set `research=True` and pass the latest `blocked` or `keep_baseline` report as `previous`. Of the diagnostic fields only `previous.bottleneck.focus` is used for ranking. The `memory` object includes `recommended`, `skipped`, prior trial summaries in `previous`, `saved`, `remaining` and `reason`. Stop on `review` or zero remaining methods. Verify any candidate on new inputs. Only research calls accept `share_memory=True` to read and contribute [local method summaries](desktop-classifier.md#experiment-memory) across projects.
- `agent_failure_analysis(project, version)` groups unresolved cases by observed evidence. Returns case IDs, suggested checks and a baseline stamp. Symptoms alone do not prove a root cause.
- `auto_improve_agent(project, baseline, goal=100, trials=8, validation=None, stamp=None)` replays local label corrections on recorded answers. Supply a pass percentage above 0 through 100, 1–32 trials and optionally a separate recorded validation version. Pass the diagnosis stamp to reject a changed baseline. The report includes accepted and rejected trials, a data-only policy and a decision. Unsupported traces remain diagnosis-only. No code executes from traces and no policy is activated. See the [live Python runner and CLI example](../examples/inference/docs-assistant/auto-improve/), [local strategy selection](../examples/inference/docs-assistant/strategy/) and [grouped validation with latency checks](../examples/inference/docs-assistant/generalization/).
- `regression_memory(project, baseline, history)` returns the baseline `stamp` and all `inputs` ordered by current and earlier failures. Supply a list of distinct candidate versions, oldest first, or `[]`. Returns `priority`, `unresolved` and `repaired` case IDs, per-version counts and failed IDs in `versions`, and `nextAction` (`repair` or `verify`). No reference answers or recorded replies are returned. See [agent regression](experiment-memory.md#agent-regression).
- An answer may include `durationMs`, `inputTokens`, `outputTokens`, `costUsd` and `verdict`. Use whole token counts, nonnegative numbers below 2^53 and an external verdict of `pass`, `fail` or `unknown`. Omit absent values. These measurements are reported by the caller. They do not imply a successful runtime. `outcome` and `compare_traces` keep their exact-match meaning.
- For automation, see [regression checks in CI](regression.md). With `for_regression=True`, the scorecard also includes `evidence.regressionStatus` and `evidence.regressionReasons` for an explicit pass-rate floor. Only pre-existing task failures can qualify for that exception. When pooled, `efficiency.regressedNames` identifies affected cases across attempts. The original evidence status and comparison stamp stay unchanged. Keep the full card local because it contains case identifiers.
- `agent_scorecard(project, before, after, deadline_ms=None, budget_usd=None, require_checks=False, plan_id=None, *, for_regression=False)` returns matched case counts, exclusions, fixes, regressions, and summaries for `before` and `after`. Each matched entry in `rows` links the original summaries with the combined `checked` result and the per-request `budget` result. Limits are inclusive. `pass` and `withinBudget` are counts out of `cases`, including unverified cases. `externalChecks` counts decisive verdicts. `elapsedCount`, `tokenCount` and `costCount` show coverage. Missing price or token coverage leaves the corresponding total and cost per pass null. `p95Ms` uses timed cases.
- For complete matching suites with repeated workflows on either side, `agent_scorecard`, `decision_report` and new decision snapshots also return `efficiency`. Its `before` and `after` summaries pool every execution. `beforeAttempts` and `afterAttempts` give the number of attempts per side. `regressed` counts distinct comparable tasks with a baseline pass and a candidate failure on any attempt. Resource goals use these pooled measurements. The original top-level summaries and correctness target describe the selected pair. Invalid or missing members prevent a group result and invalidate the previous stamp.
- When a baseline or another attempt supplied a verdict for a case, every candidate attempt needs one to pass. `checkGaps` counts omitted checks on the selected attempt. Both the scorecard and saved `suite` include `evidence.status` (`blocked`, `incomplete`, `review`), `reasons`, and optional `repeats` with attempts, selected, passed and total. Older decisions may lack this context.
- Answers and independent trials can include a boolean `capped` or `truncated`. A truncated answer fails even if its visible text matches. `generationMs` measures model generation alone and does not count toward end-to-end timing. If a candidate repeats the `prompt` or `expected` field, each must match the baseline after trimming.
- `trace_reliability(project, baseline, stamp, trials, k, require_checks=False)` checks up to 5,000 rows in memory against the stamped baseline. Supply `id`, `trial` (unique text per case), `response` and optionally `verdict` with [check and state evidence](#external-checks-and-state-evidence). Use 2–20 for `k`. With `require_checks=True`, a missing external verdict leaves a matching answer unresolved. `passAt1`, `passAtK` and `passAllK` are fractions across eligible cases or null if none qualify. `missing`, `insufficient` and `unscored` count mutually exclusive exclusions. See [the worked example](../examples/agent-eval/README.md).
- `trace_training_data(project, method, ids)` takes sft or dpo and a list of objects with id and revision. Writes only selected training examples to a JSONL file. Returns path, name, method and rows. Supply separate practice and optional test files in Train.

### External checks and state evidence

For `import_agent_run`, `score_traces` and trusted [workflow outputs](#workflow-verification), include the rule that produced each external verdict. A baseline row can look like this.

```json
{
  "id": "save-item",
  "prompt": "Save this run's item.",
  "expected": "saved",
  "response": "saved",
  "verdict": "fail",
  "check": {"id": "save@1", "kind": "state", "fingerprint": "fresh-read-equals-current-target", "name": "Save item"},
  "state": {"source": "live", "fingerprint": "observed-old-value", "runId": "attempt-101"}
}
```

Use one object per line for JSONL. For workflow output, return the response and evidence fields without the task ID, prompt or answer key. Try the [runnable SQLite example](../examples/verified-save/) to produce all three result files offline.

| Field | Meaning |
| --- | --- |
| `check.id`, `check.fingerprint` | Both required with `check`. Supply a stable, versioned rule ID and a fingerprint of its logic, configuration and expectation. Keep the rule “read this run’s exact value” stable while supplying the fresh target separately to the harness. |
| `check.kind`, `check.name` | Optional. Use `state` for an observed effect, `reply` for a response check, or `other` (default). A change to the kind changes the check. A display name alone has no effect. |
| `state.source`, `state.fingerprint` | Both required with `state`. Use `live`, `replay` or `simulation` and an opaque token representing the observed state. The `simulated` flag on the task separately identifies sample data. |
| `state.runId` | Optional. Use a distinct ID for each execution. One missing ID in a pair or the same ID on both sides cannot establish a fresh comparison. If both omit IDs, Yoomi cannot check for reuse. |

A `check` requires a `verdict`. A `state` requires a `check`. IDs and fingerprints take 1–256 printable characters without surrounding spaces. A name takes 1–100 printable characters without surrounding spaces. Unknown fields inside these two objects are rejected. Keep raw state and secrets in your harness. Yoomi stores digests for the identifiers and fingerprints and discards the display name. Matching metadata relies on the caller’s evidence. Yoomi cannot verify what an external program actually checked.

Use `agent_scorecard` to distinguish the reported grades from a comparable change. For matched rows with external evidence, `gradeChange` compares the two grades (`fixed`, `regressed`, `same`, `unknown`). `checkComparison` reports `same`, `changed` or `unknown`. `stateComparison` reports `same`, `different`, `unknown` or `none`. `evidenceReason` is null when the checks are comparable. Ordinary text-only rows omit these fields. Each side can include `checkKind` and `stateSource`. For an inconclusive comparison, `change` is `unknown` even if both grades are decisive. It counts toward neither fixes nor regressions. A known candidate failure still blocks the review.

| Evidence reason | What to check |
| --- | --- |
| `check_changed`, `check_unknown` | Rerun the same rule on both sides and include its identity. Historical verdicts without identity can describe a grade but cannot establish a fix. |
| `state_missing`, `state_conflict` | Supply observations for state checks. For the same state rule, investigate conflicting pass and fail verdicts on identical state fingerprints. |
| `state_reused`, `run_unconfirmed` | Collect two fresh executions and identify both. |
| `replay`, `simulation`, `source_changed` | Compare two live executions. Replay divergence or simulated state alone cannot establish an agent change. |
| `attempt_mismatch` | Check the evidence across all attempts of the workflow. |

The scorecard, [decision report](#change-review) and new suite snapshots summarize `checkChanges`, `replayCases` and `evidenceGaps`. Counts overlap. A case can include both a changed rule and a replay and still have just one evidence gap. For repeated workflows, `attemptCheckChanged` flags a different check on another attempt. `hasReplay` flags replay evidence in any attempt. For independent trials, `trace_reliability` compares structured evidence across every attempt of a case, including the baseline if it has a verdict. Incomparable cases count toward both `unscored` and `evidenceGaps`. The original counts of passes, failures and unknowns include all submitted trials. If the entire case uses only legacy verdicts, `legacyChecks` counts cases included in the rates without a verified rule identity. These rates describe recorded grades for one configuration. They cannot verify an improvement.

### Change plans and decisions

These calls work offline in the project's Eval database, including on native Windows. Saving a decision records your judgment. Apply or undo the actual change in your agent or model.

- `plan_trace_change(project, id, revision, kind, note, target="", paper_id="", metric="correctness", threshold=None, report_id=None, diagnosis_stamp=None)` saves one proposal on the source trace. Choose `prompt`, `tools`, `context`, `memory`, `routing`, `workflow`, `model`, `data`, `finetune`, `rl` or `other`. Write 1–2,000 characters for the proposal and up to 500 for the measurement target. To clear a plan pass `""` for both `kind` and `note` and omit the optional fields.
- The optional `threshold` is a percentage from 0 to 100 for a [suite goal](eval.md#check-a-suite-goal). Correctness uses the minimum candidate pass rate. Latency, tokens and cost use the minimum reduction in P95 duration, tokens per pass or cost per pass. Each goal also requires zero new failures. Reliability needs repeated trials. Omitting the threshold removes a previous goal.
- The returned trace has a new revision. Active plans include `changeKind`, `changeNote`, `changeTarget`, `changeMetric` and `changePaper`, with `changeThreshold` only when set. Plans saved in earlier releases default to correctness with no target or citation. Pass a saved library ID to snapshot a paper's `{id, title}`, or an empty string for no citation. Removing a paper from the library leaves existing citations intact. Only `changeKind` appears in trace summaries. Plans and decisions stay out of trace review requests, regression inputs and training exports.
- Pass the source trace ID as `plan_id` to `agent_scorecard` to evaluate its goal. The optional `goal` contains `metric`, `threshold`, measured percentage `value` (or null), `status` (`met`, `missed` or `incomplete`) and `reason`. Free text in the plan stays out of the scorecard.
- `record_iteration(project, id, revision, candidate_id, candidate_revision, decision, note, stamp=None, deadline_ms=None, budget_usd=None, require_checks=False)` records `keep`, `revise` or `revert` with a reason of 1–2,000 characters. Check that the candidate includes the proposal first. Both revisions must be current. Use distinct regression versions with identical case names, inputs and expected answers. Both traces must come from sample cases or both from user cases. The selected rules must classify each as pass or fail, including any external verdict. The selected pair must have comparable [check evidence](#external-checks-and-state-evidence). A successful save clears the source plan and increments its revision in the same transaction. Read the source again before replanning.
- Pass `stamp=report["stamp"], **report["limits"]` from the reviewed scorecard to save the suite comparison. Yoomi checks both versions and the applied rules again in the save transaction. A changed case, even outside the selected pair, invalidates the stamp. A stamp is required when a numerical goal or custom scoring rule is active or either run belongs to a repeated workflow. Legacy calls without a stamp save just the selected pair.
- The optional `suite` snapshot includes aggregate counts, measurements for both versions, scoring rules, the goal result when available, and up to five regressed candidate references (`id`, `revision`). It excludes other task names, prompts, answers and events.
- To link a change to a local report, pass its ID as `report_id` to `plan_trace_change`. A new link requires a valid report. The full trace stores only `changeReportId`. Omit the argument to preserve it on edits, even after report deletion. Pass `""` to detach it. Recording a decision moves the ID to the saved iteration and clears the plan. General trace summaries, agent prompts and the shared decision report omit the ID.
- `research_experiments(project, report_id)` returns `{plans, decisions}` from one local project snapshot. Open plans are trace summaries with `changeMetric` and, if set, `changeThreshold`. Matching decisions include `linkedRegressions` with only the trace summaries whose revisions still match. This query does not require access to the research library.
- `iterations(project)` returns the saved snapshots newest first. Each matches the result of `record_iteration`, with `id`, `createdAt`, `source`, `candidate`, `kind`, `proposal`, `metric`, `target`, `paper` (citation or null), `decision` and `note`. Linked decisions include `reportId`. The two sides each contain `id`, `revision`, `name`, `version`, `example`, `outcome` and `value` at decision time. A side originating from a text-only simulation also has `promptTrial: true`. Subsequent edits leave these snapshots unchanged.
- `delete_iteration(project, id)` removes one decision by its own ID and returns `{removed: true}`. Both traces and any new plans stay intact.

| Metric | Each side's value |
| --- | --- |
| `correctness` | 1 for pass, 0 for fail |
| `latency` | Duration in milliseconds, or null when missing |
| `cost` | Reported USD, or null when missing |
| `tokens` | Input plus output tokens, or null unless both counts are known |
| `reliability` | Null. A single pair cannot establish repeatability. Use `trace_reliability` on independent trials and describe those results in the reason. |

## Research

[Research in the client](research.md) uses the following calls. The library is per Yoomi home, shared across projects. The API never reads a user-supplied URL to resolve a paper.

- `paper_query(topic, agent, model=None, effort=None)` asks the selected agent for editable keywords. It sends no query to a paper index.
- `ask_reading_passage(quote, question, agent, model=None, effort=None, history=None, request_id=None, document=None)` sends a question (up to 1,500 characters) and up to three previous `{question, answer}` exchanges from the same context and recipient. Call only when the reader chooses to send. Returns `{answer}` with up to 4,000 characters of plain text. Yoomi records usage without saving the conversation. The provider’s own data policy applies. Requires macOS, Linux or WSL 2.
  - For a selection, pass a nonblank `quote` of up to 4,000 characters and omit `document`.
  - For a question about the open document, pass `quote=None` (JSON `null`) and a `document` containing exactly `{kind, title, summary, passages}`. Use `paper` or `post` for `kind`, a nonblank title of up to 500 characters and an abstract or summary of up to 4,000 characters. Use `""` for a missing summary and `[]` for missing passages. With only a title, the agent is asked to label any inference.
  - Supply at most three passages, each containing exactly `{text, page, section}`. Use nonblank text of up to 1,200 characters, a positive PDF page number or `null`, and a section name of up to 200 characters or `""`. The agent is asked to cite the supplied pages or sections. The server does not read files or add library data.
  - For direct chat without document text, pass `quote=None` and omit `document`.
- `search_papers(query)` searches recent machine learning submissions with up to 180 characters of public keywords. It returns up to 12 papers ordered by submission date. arXiv is the primary source. Hugging Face Papers may supply metadata during an outage, with different coverage.
- `lookup_paper(identifier)` looks up one modern numeric arXiv ID or an arxiv.org abstract, HTML or PDF URL. The returned ID can include a version. A specific version must match exactly.
- `recommend_papers(topic, refs, agent, model=None, effort=None)` sends a topic of up to 500 characters and the selected titles, identifiers, dates and abstracts to the chosen agent. Returns up to four papers in suggested order with a `guide` containing agent and model identifiers, generation time, relevance, experiment, limitation and an excerpt checked against the abstract. It may return no matches. Both agent calls require macOS, Linux or WSL 2.
- `save_papers(refs)` saves the selection in one transaction and returns the IDs. A new guide for an identical abstract replaces the saved guide. Existing notes and text stay intact. Distinct versions have distinct entries.
- `paper_library()` returns local papers, newest save first, with `savedAt`, `read`, `notes`, `hasText`, `hasPdf`, `page`, `topics` and `revision`. No network or agent call is made.
- `update_paper(id, revision, notes, read)` saves up to 20,000 characters of private notes and a Boolean reading status. Returns the new revision.
- `download_pdf(id)` downloads the PDF of a saved paper from arXiv, up to 100 MB, to `papers/<id>.pdf` in the Yoomi home. Repeat calls keep the existing file. `keep_place(id, page)` remembers the page where reading stopped. Neither changes the revision.
- `download_paper(id, *, figures=False)` fetches an available arXiv HTML article for a saved paper, stores the plain text locally and returns a list of `{heading, paragraphs}`. Sections can also include a `formulas` list identifying TeX expressions from arXiv. Each item has a zero-based `paragraph` index, a `start` offset in UTF-16 code units and the corresponding literal `text`. Repeat calls use the existing copy. `read_paper(id)` returns only a cached copy, or raises `not_ready`.
  - A section’s optional `figures` list has entries with `path` relative to the arXiv HTML directory, `alt`, optional `width` and `height`, and the zero-based `paragraph` before which to display the image. An index equal to the paragraph count means the end of the section. `caption: true` identifies that paragraph as the caption. Image bytes are fetched separately by the reader.
  - If every section lacks `figures`, the copy predates figure support. Pass `figures=True` to fetch the HTML again and add figure locations only if the saved headings and paragraphs still match. A mismatch raises `changed` and keeps the saved copy intact. A checked paper with no supported figures has an empty list on its first section.
- Sections can include a `citations` list. Each item identifies the label by `paragraph`, `start` and exclusive `end` in UTF-16 code units. The target `section` contains the reference from paragraph `reference` through `last`, inclusive. All indices start at zero. The optional `arxiv` field holds a cited paper ID or `null` for conflicting IDs.
- `keep_reading_place(kind, id, position, mode)` remembers the selected paper view (`overview`, `text` or `pdf`) or blog view (`text`). Use `paper` or `post` for kind. Text mode records the scrolled fraction as an integer from 0 to 10000. Other modes preserve the previous fraction. Library items expose `readingPlace` as null or `{mode, position}`. This does not change PDF page numbers, note revisions or the read flag. Removing the item also removes its position.
- `reading_annotations(kind, id, mode)` returns private highlights for one version and view. Paper views are `abstract`, `text` and `pdf`. Post views are `summary` and `post`. Each entry contains `{id, revision, excerpt, note, exchanges}`. Highlights stay in the local research database until explicitly deleted, independently of the library, evidence and agent prompts.
- `save_reading_annotation(excerpt, note="", exchanges=None, revision=None)` stores a selected passage using the same excerpt format as research questions, omitting surrounding context. The quote and note each allow up to 4,000 characters. Optionally supply up to 20 explicitly chosen `{question, answer, by}` exchanges (up to 1,500, 4,000 and 512 characters respectively). Returns `{id, revision}`. To edit, supply the original excerpt and current revision. Omitting exchanges keeps existing ones.
- `remove_reading_annotation(id, revision)` deletes a highlight, including its note and saved exchanges. Stale edits and deletions fail with `changed`.
- `preview_reading_experiment(project, id, revision, excerpt)` checks a failed case and the locally available source of a research excerpt. It returns a local draft (`kind`, `metric`, `note`, `target`, optional percentage `threshold`), `methodMatched`, the baseline `version`, regression case `count`, previous `passes`, `protected` names and a confirmation `stamp`. No agent or trial runs.
- `propose_reading_change(quote, goal, agent, model=None, effort=None)` sends only the selected text (up to 4,000 characters) and a user-written description of the desired behavior (up to 500) with drafting instructions. Call after explicit review. Returns `{kind, metric, note, target}` without saving. Requires macOS, Linux or WSL 2.
- `save_reading_experiment(project, id, revision, excerpt, stamp, kind, note, target, metric="correctness", threshold=None)` saves the reviewed fields as a change plan and returns the updated trace. Supply the same excerpt and stamp from the preview. An existing plan, changed baseline or unavailable source prevents saving. The private `changeReading` snapshot includes the selected passage without surrounding text, the baseline and previously passing case names. A recorded decision keeps the snapshot under `reading` without the other case names. Removing a highlight or library copy leaves project snapshots intact.
- `reading_method_history(project, excerpt)` returns up to eight matching links per project area, each with `module`, `title`, `detail` and `route`. Matching uses the selected text, source, reading mode and location. Open the returned route in the same project. A saved experiment retains its selected quote if the library copy is later removed.
- `reading_retry_options(project)` lists failed regression cases with observed retries and no active plan. `preview_reading_retry(project, id, revision, excerpt, value)` checks a proposed limit of 0–3 retries and shows previously successful recoveries at risk. `save_reading_retry(project, id, revision, excerpt, value, stamp)` attaches the reviewed patch and goal to the case. A separate workflow approval is required to run it.
- `reading_inference_options(project)` lists replayable benchmarks. `preview_reading_inference(project, baseline, concurrency, excerpt)` estimates a two-load test of the same baseline endpoint and prompts. `save_reading_inference(project, baseline, concurrency, excerpt, stamp, approved=False)` saves the reviewed local draft and returns its ID. `review_reading_inference(project, id)` returns the existing result or the full request preview and config. To launch, review those prompts and limits, then pass the config, fresh preview stamp and draft ID as `reading_draft` to `run_benchmark` with separate approval.
- `reading_training_options(project)` lists eligible completed local runs. `preview_reading_training(project, run, steps, excerpt)` checks a new step limit and reports the fixed settings and data counts. `draft_reading_training(project, run, steps, excerpt, stamp, approved=False)` saves a reviewed trial without starting it or scoring the test set. `reading_training_source(project, run)` returns the draft’s source and step change, or null for an unrelated local run.
- `reading_issues(project, lane=None)` lists eligible project results. Choose a lane (`agent`, `inference` or `training`) and a returned baseline key. `reading_suggestions(project, lane, baseline)` rechecks the result and ranks up to five local sources. The response includes the measured issue, matched terms and excerpts with empty surrounding context.
- `reading_plan(project, lane, baseline, excerpt)` checks a passage and returns a local numeric suggestion, choices, aggregate facts, rationale, target and a stamp. Use a failed trace ID for agent, a benchmark ID for inference or a run name for training.
- `advise_reading_plan(project, lane, baseline, excerpt, stamp, agent, approved=False, goal="", model=None, effort=None)` asks for an optional second opinion on the local plan. Review the quote, optional goal (up to 500 characters) and plan fields excluding the stamp before approving. The returned value is null when the agent recommends waiting.
- `reading_outcome(project, lane, id)` returns local aggregate facts, status, value, summary, next step and stamp or null without current evidence. Supply the planned trace ID, benchmark result ID or training trial name.
- `explain_reading_outcome(project, lane, id, stamp, agent, approved=False, model=None, effort=None)` shares only the lane and displayed outcome fields excluding the stamp for an interpretation and a proposed next test. Both agent review calls require explicit approval and recheck evidence. Neither saves a change or starts a trial.
- `reading_analysis(project, lane, baseline, value, root=None, path=None)` checks the proposed setting and returns suitability, estimated work, available cost or timing evidence and a one-setting diff. Optionally supply a local code root and a relative file path for a read-only check of compatible numeric declarations. No code runs.
- `preview_reading_retry_loop(project, id, revision, workflow, version, budget)` checks a planned retry experiment against the regression suite and workflow. Use `{limits, rounds, seconds}` with 2–4 distinct allowed limits from 0 to 3 including the proposed limit. Approve the listed inputs, variants, maximum calls and duration with `run_reading_retry_loop(project, id, revision, workflow, version, budget, stamp, approved=False)`. `reading_retry_results(project, id, revision)` lists aggregate reports. Exploratory limits never replace the saved change.
- `preview_reading_loop(project, id, budget)` takes a saved inference draft and `{limit, rounds, seconds}`. Check the concurrency range, maximum requests including warmups (up to 500), output tokens, any price estimates and the prompts from `review_reading_inference`. `run_reading_loop(project, id, budget, stamp, approved=False)` requires approval of the matching preview. Inspect `readingLoop` in the benchmark result. Both automatic workflows return a task ID. Use `task(id)` and `cancel(id)` to follow or stop work.
- `reading_methods(project)` returns this project's eligible results under `verified` and settings shared on this device under `available`. `share_reading_method(project, lane, id, stamp, approved=False)` rechecks the result and copies just the lane and integer value. Supply `{reuse: {lane, value}}` in place of an excerpt for the matching retry, inference or training preview and draft. Each new project requires its own baseline, preview and execution approval. `remove_reading_method(lane, value, approved=False)` removes the shared setting and leaves existing records in place.
- `remove_paper(id, revision)` deletes the local record, library notes, downloaded text, figures and PDF. Saved highlights and research excerpts remain available. Mutations can change revisions. Reload the library before another edit. Stale writes raise `changed`.

- `reading_view()` returns local `views` and `dismissed` IDs. `keep_reading_view(tab, topic, kind, unread, item)` remembers the current item ID and filters for Inbox (`discover`) or Library (`library`). Use an empty topic for all, and `all`, `papers` or `blogs` for kind. Search text is not stored.
- `dismiss_reading_item(id, dismissed)` hides a feed entry locally when true or restores it when false. It leaves saved items, excerpts and recommendation scores unchanged.
- `reading_list()` returns the last list of papers and blog posts without a network request: `{topics, blogs, updatedAt, failed, papers, posts, sources}`. `topics` names the six topics and `blogs` counts the sources. Each paper also has `votes` and `topics`, which can be empty. Each post has `id`, `url`, `title`, `source`, `published`, `summary` and `topics`. `near` names the saved paper or post that an entry is closest to, as `{title, score}` with a score up to 1, or is null when nothing is close.
- `refresh_reading_list(source=None)` accepts an optional name from `sources` to refresh just that feed after the initial load. By default it reads the public feeds and the daily list of Hugging Face Papers once and returns the new list. Sources that do not answer are named in `failed` and keep their earlier entries. Raises `busy` during another refresh and `paper_source` when no source answers.
- `read_post(id, cached=False)` returns `{html}`, the page of a post from the list or the library as its blog sent it. It is downloaded once, up to 12 MB, to `posts/` in the Yoomi home. The page is foreign and not cleaned, so do not show it or give it to an agent as it is. Raises `post_source` when the blog does not send it. Set `cached=True` to prohibit downloads and raise `not_ready` for a missing local page.
- `save_post(id)` keeps a post from the list in the library. `saved_posts()` returns them, newest save first, with `savedAt`, `read`, `notes`, `hasPage` and `revision`.
- `update_post(id, revision, notes, read)` and `remove_post(id, revision)` work as for papers. Removing a post deletes its page and pictures.

Each paper has `id`, `title`, `authors`, `published`, `abstract`, `source`, `url`, `pdf` and `ref`. Pass one to twelve different paper references as `refs`. Use the returned references from a recommendation to save its guides. Unsaved results are held in the current service process only, up to 256 records. Re-run the search after a restart or eviction.

### Research questions

These records stay on this computer and are shared across projects. The calls below never contact a source or an agent. Read project-specific plans, decisions and regressions separately with `research_experiments(project, report_id)`.

- `research_questions()` lists summaries by most recent edit. Each has `id`, `topic`, `updatedAt`, `excerptCount` and `reportIds`.
- `research_question(id)` returns a summary plus its `excerpts`, newest first. Each saved excerpt has an `id` and `createdAt` in addition to the fields below.
- `save_research_question(topic, id=None, excerpt=None)` creates a question of up to 500 characters, optionally with a first excerpt in the same transaction. Pass an existing ID to rename a question. Returns the full question.
- `add_research_excerpt(id, excerpt)` takes `{kind, sourceId, title, url, mode, quote, context, section, page}` with an optional zero-based `offset` in the rendered text or PDF page. Use the exact title, ID and URL of a paper or post. Paper modes are `abstract`, `text` and `pdf`. Post modes are `summary` and `post`. Use the one-based page for PDF and null otherwise. Quote up to 4,000 characters. Context and section are strings of up to 1,000 and 300 characters. Repeating the same excerpt leaves one copy.
- `remove_research_excerpt(id, excerpt_id)` removes one passage from a question. Adding or removing returns the full question.
- `link_research_report(id, report_id, linked=True)` links a saved report or detaches it with `linked=False`. Returns the full question. Deleting the report removes the link.
- `remove_research_question(id)` deletes the question, its excerpts and its links. The reports, experiments and library stay intact.

The service checks the source against local records and matches abstract and summary quotations after normalizing whitespace. Passages selected in offline text, PDFs and blog pages are reader annotations. Excerpts survive library removal. Saving an excerpt does not send it to an agent.

### Search and compare

- `search_research(query, limit=30)` scans locally available papers, extracted post text and saved excerpts. Use 1–500 characters and a limit of 1–100. Each hit has an `excerpt` with reading coordinates. Source passages carry a `ref`. Saved selections carry `questionId` and `excerptId` instead. The desktop reader searches downloaded PDFs separately using PDF.js.
- `research_answer_preview(topic, agent, refs=None, question_id=None, excerpt_ids=None, model=None, effort=None)` resolves 2–8 selected passages spanning at least two works. A paper's revisions count as one work. Use one question ID for saved selections. Show the question, titles and passage text for approval. Do not include notes or surrounding paragraphs.
- `research_answer(topic, agent, confirmation, refs=None, question_id=None, excerpt_ids=None, model=None, effort=None)` requires the same settings and a fresh single-use preview token. It checks the selections again, asks the chosen agent and validates each evidence ID and quote before saving. An answer contains findings, limitations and a copy of each selected passage. Citations establish text matches only.
- `research_answers(question_id=None)` lists saved answers newest first. `research_answer_detail(id)` opens one. `remove_research_answer(id)` removes it and its passage copies. Removing an article or question leaves answers intact.
- `research_recommendations(id)` ranks cached entries for a question. `rate_research_source(id, source, vote)` marks a feed ID useful (1), excluded (−1) or unrated (0) on this question only. Both calls work offline.

### Research investigations

- `preview_research_run(topic, agent, refs=None, question_id=None, excerpt_ids=None, model=None, effort=None, account=None)` resolves the same two to eight passages locally. Show the user the question, resolved `recipient`, full `snapshot.passages`, available `tools` and `limits`. The first request includes the question, titles and local labels for passages and works. Subsequent requests can also include each passage read so far and validation feedback.
- `start_research_run(topic, agent, id, stamp, refs=None, question_id=None, excerpt_ids=None, model=None, effort=None, account=None, approved=False)` requires the returned `id` and `stamp`, unchanged settings and selection order, and separate approval with `approved=True`. A repeated approval cannot launch another worker. One research investigation can run per Yoomi home. The budget covers up to six requests, five distinct `read_passage` calls and five minutes. The worker checks the approved sources and recipient again before sending each request and publishing a result.
- `list_research_runs()` returns local summaries newest first. Use [the investigation controls](#read-only-benchmark-investigations) with `run="research"` and no project for status, latest, stop and delete. Each activity event has a sequence number, kind, request number and optional tool name. Opening history sends nothing. Stored passage copies survive removal of the originals.
- A completed `result` contains `passages` in read order, `findings`, `limitations` and a `verdict` of `supported` or `insufficient`. Both require at least two works read. Only opened passages can support findings. Exact quote matches do not verify the interpretation. Insufficient evidence returns limitations with no findings. A rejected conclusion can receive feedback within the budget. A second consecutive rejection ends the investigation.

### Project cases and controlled trials

- `link_research_case(project, question_id, id, revision, linked=True)` records a link to a trace in the specified project. Use `linked=False` to unlink it. `research_cases(project, question_id)` reads the current versions, baseline counts and protected cases from that project.
- `research_trial_preview(project, id, revision, current, version, max_trials, agent, model=None, effort=None)` prepares two messages on one regression suite. Show the messages and total request limit before asking for approval.
- `run_research_trials(project, id, revision, current, version, max_trials, agent, stamp, preview, model=None, effort=None)` uses the stamp and message from the approved preview. One to five paired trials are allowed.
- `research_trials(project, source)` returns the history for a source trace. `stop_research_trials(project, id)` requests cancellation by run ID. See [controlled trials](research-trials.md) for result fields and stopping conditions.

### Deep research

[Deep research](research.md#deep-research) separates planning, retrieval and synthesis. The two agent requests require macOS, Linux or WSL 2. Searching and reopening reports work without an agent.

- `research_plan(topic, agent, model=None, effort=None)` sends only the question (up to 500 characters) as user data. Returns two to four editable `{question, query}` suggestions. No index is queried.
- `research_sources(query, scope)` runs one search of up to 180 characters. Use `"public"` for paper keywords or one arXiv identifier, or `"library"` for up to 48 saved abstracts and blog summaries ordered by publication date. An empty library query lists recent publications. Each result has `ref`, `id`, `kind`, `title`, `source`, `published`, `url` and `text`. Papers also have `authors`. Paper refs work with `save_papers`. Post refs depend on the current saved summary.
- `research_source(ref)` returns one public study record from a paper preview, a library paper or a saved blog post (`"post:"` followed by its saved ID). Use the returned bound `ref` for drafts and synthesis. Notes, guides and reading history stay local.
- `save_research_draft(topic, steps, scope, refs)` stores the question, one to four editable `{question, query}` rows, search scope and zero to eight selected sources. It returns a draft ID. Identical drafts share an ID. Paper summaries are copied and saved posts are referenced by exact content. No results outside the selection, search history, project links or agent approvals are retained.
- `research_drafts()` lists local drafts with `id`, `topic` and `createdAt`. `research_draft(id)` restores the editable plan with `sources` plus a `missing` count for changed or deleted posts. No searches or agent calls run. `remove_research_draft(id)` deletes only the draft.
- `research_brief(topic, refs, agent, model=None, effort=None, trail=None, previous_id=None)` takes a question and two to eight distinct source refs. Revisions of one paper count once. The agent receives the question and selected IDs, types, titles, dates and abstracts or summaries. Optional local history takes up to 24 entries of `{scope, query, count}` with a null count for a failed search. The optional `previous_id` links an existing local report as `previousReportId`. Search history, that link and all earlier findings stay out of the prompt. Success saves and returns a report with source snapshots, history, findings with exact excerpts, limitations, an optional follow-up query and a proposed experiment. Insufficient evidence or invalid quotes raise `agent_reply` and save nothing.
- `research_reports()` lists local reports newest first with `id`, `createdAt`, `topic` and `agent`. The list is shared across projects.
- `research_report(id)` returns a saved report offline. The service checks the stored source records and quotations before restoring paper previews. A mismatch raises `changed`.
- `review_research_finding(id, index, verdict, previous=None)` saves a reader’s assessment for a zero-based finding index. Use `supports`, `unclear`, `contradicts` or an empty string to clear. Include the last known value as `previous` to reject stale edits. The return value is an array of verdicts in finding order. When any are set, `research_report` includes this array as `reviews`. Assessments stay separate from the generated content and agent requests.
- `remove_research_report(id)` removes the local report, its reader assessments and its snapshots. Saved papers, blog posts, exported files and case plans remain independent.

## Diagnosis and prompt trials

### Automatic diagnosis

These two calls are read-only. They use the local project, never run a workflow or contact a model, and return no task text, event labels, check fingerprints or tool arguments.

- `diagnosis_groups(project, version, example=False)` groups up to 100 recent failures from that version and origin by their primary observation. Each group has `code`, `title` and `cases` with trace IDs and revisions. Groups are ordered by size. A case appears at most once. Call the single-case API for any older record.
- `automatic_diagnosis(project, id, revision)` returns `code`, `title`, `observations`, zero-based `steps`, an optional `hypothesis`, `nextCheck`, `action`, a nullable `proposal` and a review `stamp`. A hypothesis is a possible explanation. A missing hypothesis means the observations alone do not support one.
- For a runtime pattern, `peers` counts up to 100 other graded regression traces in the same version and origin with comparable telemetry and check kinds. `partial` indicates more eligible cases. `passingId` and `failingId` point to examples that exhibit the same symptom. These cases can have different inputs. `recorded` instead links one comparable pass of the same task in another version, looking at up to ten recent matching names with passing replies. Replay checks apply. If no comparable pass is found, `comparisonGap` can identify an excluded grade and its `reason`, such as `check_changed`.
- `retests` summarizes the latest 100 controls for this revision. It reports `status`, `count`, `total`, `stale`, `latestId`, the latest paired `effect` and `pairId`, `mixedEffects`, any first visible `difference`, and a more specific `nextCheck` when available. Use that check in preference to the original one. Use `reproduction_result` for the full pair.
- `action` recommends inspection (`inspect`), a reviewed proposal (`plan`), another test (`reproduce`), revisiting a failed change (`improve`) or a full suite check (`verify`). Only a reviewed proposal should be passed to `plan_trace_change`. Pass the returned `stamp` as `diagnosis_stamp` alongside the source revision. Yoomi recomputes the diagnosis before saving, so an outdated suggestion cannot overwrite a plan or rely on a removed comparison. Refresh the diagnosis if the evidence changed.

### Optional agent review

- `diagnosis_preview(project, question, limit=100, version=None)` prepares a local message, stamp, counts, and anonymous row numbers for 1–100 recent saved execution traces. The optional version narrows the selection. Answer-only results are excluded. The question is included verbatim. The rows include measurements and statuses, with no case names, prompts, answers, notes, or tool text.
- `diagnose_traces(project, question, stamp, preview, agent, model=None, limit=100, version=None, effort=None)` submits the approved message once, rejecting stale data. Pass the exact preview message and the same filters. Returns finding, hypothesis, proposal, target, kind, metric and cited rows linked to local trace IDs. Review the suggestion before calling `plan_trace_change`.
- `prompt_preview(project, id, revision, scope="case")` prepares the saved instruction and one input, or use `scope="suite"` for the entire baseline up to 12 cases. It returns message, count and stamp. Expected and previous answers are excluded. Check the actual inputs for private content.
- `run_prompt_trial(project, id, revision, version, stamp, preview, agent, model=None, scope="case", effort=None)` sends that exact approved instruction and the selected inputs in a single request. Yoomi validates full row coverage and the baseline, then scores results as a new answer-only version with `promptTrial` set. It never replays the original tools. The selected provider can charge for the request. Timing, tokens, costs and tool activity are left unmeasured.

### Paired prompt experiments

- `draft_preview(project, id, revision, goal, current="", finding="")` prepares a request for one trace. Select a local finding by code or use all checks. The goal and optional current instruction are included verbatim alongside structured evidence. Yoomi omits labels, original event text, case names and saved plans. Returns message, stamp and the number of available evidence steps.
- `draft_prompt(project, id, revision, goal, stamp, preview, agent, model=None, current="", finding="", effort=None)` sends the reviewed message once. Returns an unsaved instruction, rationale, target and zero-based step indices. Review and edit the instruction before saving a prompt plan with `plan_trace_change`.
- `experiment_preview(project, id, revision, current="", scope="suite")` prepares two requests for a saved prompt plan on a regression case. `current` is the control instruction, or leave it blank to use just the task. Use `case` for one input or `suite` for up to 12 inputs from the same origin. Returns before, after, combined message, stamp, count and the shared list of inputs. Inspect both messages for private content.
- `run_experiment(project, id, revision, current, scope, version, stamp, preview, agent, model=None, effort=None)` takes the reviewed combined message as preview. After approval, it sends the control and candidate separately to the chosen agent using identical inputs. Both calls can incur charges. Only complete, valid pairs are saved, in a single transaction. The new version name must have at most 30 characters. Its control uses the suffix ` (control)`. Returns experimentId, control, version, scored and missing. The answer-only records include experimentId and experimentArm. No production tools are replayed.
- `prompt_experiments(project, source)` lists saved experiments for the original trace, newest first, without answers or instructions. `experiment_result(project, id)` takes an experiment ID and returns the two instructions, the agent with its model and effort, case inputs, expected and generated answers, matched outcomes, pass counts, fixes and regressions. A changed source suite or expanded candidate suite disables verification. A missing or edited trial record invalidates the comparison. Deleting the source removes the experiment record. Generated answer traces remain separate in Regression.

## Harness optimization

These calls require an original labelled regression trace with a matching diagnostic. Each experiment changes one setting. The patch format and runnable example are in [Test a harness patch](harness-workflows.md).

- `harness_optimization_options(project, id, revision, finding)` returns a suggested metric and two choices. Each has a typed `patch`, a guardrail and optional numeric bounds. Supported findings are `repeated_success`, `retry`, `input_growth` and `delegation`. Unknown ordering alone cannot support a change.
- `harness_draft_preview(project, id, revision, finding, op)` returns the exact user message and a stamp. Review them before sending. The message includes the selected observation, step numbers, types and statuses, plus the requested operation and constraints. It omits task text, answers, labels, identifiers and your edits.
- `draft_harness(project, id, revision, finding, op, stamp, preview, agent, model=None, effort=None)` takes the approved preview message and returns an unsaved patch and rationale. The agent can suggest a value only for the requested operation.
- `harness_optimization_preview(project, id, revision, finding, patch, metric, threshold)` validates the patch and percentage goal. Choose `correctness`, `tokens`, `cost` or `latency`. It returns the normalized patch, instruction, suite count, zero-based evidence steps and stamp. For retry limits it also returns the number of recorded successful retries and up to five affected case references.
- `save_harness_optimization(project, id, revision, finding, patch, metric, threshold, stamp)` rechecks the evidence, goal and full baseline before saving. The full trace has `changeHarness` with `finding` and `patch`. Use the new revision for edits. Remove the plan with `plan_trace_change` using empty kind and note. A saved decision retains the patch in its local `harness` field. Summary listings and shared decision reports omit patch contents.

Saving a plan, asking an agent and launching a workflow are separate actions. Appended instructions need a compatible workflow that preserves the original prompt. A text-only prompt trial cannot apply this patch.

## Replay and reproduction

Start from a labelled regression trace and its current revision. [Compare saved runs or retest one case](eval.md#replay-and-reproduce-one-case). Reproduction results live in the project separately from regression versions and decisions.

### Compare saved records

- `replay_options(project, id, revision)` returns `matches` (trace `id`, `revision`, `version`), `excluded` and local reproduction `history`, newest first. Same-name cases with a different input, reference answer or sample origin count as excluded.
- `replay_case(project, id, revision, other_id, other_revision)` reads a matching version locally without calling a program. It returns the other observation in `other` and a `comparison` with `before` and `after` grades, `sameAnswer`, `comparable`, [check evidence](#external-checks-and-state-evidence) where applicable and `steps`.

When `steps.status` is `available`, each entry in `steps.rows` pairs zero-based event indices `before` and `after` (null for a gap). Its `change` is `same`, `changed`, `added` or `removed`. Changed rows list the affected `fields` among `Kind`, `Label`, `Status` and `Parent`. `steps.firstDifference` indexes the aligned rows, or is null when they match. The alignment ignores timing and local aliases. It cannot establish identical arguments or causes. Answer-only results, aggregate-only workflows and traces that exceed alignment limits return `unavailable` with a `reason` and empty rows. Step availability is independent of grade comparability.

### Retest one task

1. Choose a trusted [workflow](#workflow-verification). `reproduction_preview(project, id, revision, workflow, with_change=False)` returns `name`, `task`, `instruction`, `calls`, an optional `patch` and a `stamp`. Review the exact inputs and call count before requesting approval.
2. `run_reproduction(project, id, revision, workflow, stamp, approved, with_change=False)` requires the matching preview and explicit approval. Poll `task(id)` using the returned task ID. On success, read `result.run`. The control receives the task and an empty instruction. With `with_change=True`, a second process receives the same task, saved instruction and any approved patch. Both calls must finish for the pair to be saved. Yoomi keeps the expected answer and previous response out of the request. Use disposable test data. A new process cannot reset external state or roll back a side effect.
3. `reproduction_result(project, id, revision, run)` returns `control`, `originalComparison` and `status`. A paired result adds `candidate`, `changeComparison`, `effect`, the tested `instruction` and any `patch`. If the source revision has changed, pass the current revision. The historical result has `stale: true` and omits `originalComparison`.
4. `remove_reproduction(project, id, revision, run)` deletes that local result. Removing the source trace deletes its reproduction history.

For a fresh test with state evidence, give the original and each new observation a distinct `state.runId`. A test missing every execution ID also stays inconclusive. The preview binds the configured workflow command, case and change. Your harness is responsible for recording its own implementation, dependencies and environment.

The control status is `reproduced`, `different_failure`, `not_reproduced`, `passed`, `new_failure` or `inconclusive`. A different failure, a changed control outcome or missing comparable evidence makes the effect `inconclusive`. Otherwise it is `passed_retest`, `still_fails`, `still_passes` or `regressed`. A passing retest covers this case only. Use [workflow verification](#workflow-verification) to test the full suite.

## Workflow verification

- `try_refund_fix(project, id, revision, policy)` runs only on RF-018 in the synthetic 1.7 suite. Use `retry` or `unknown`. Saves one plan and three deterministic rounds locally and returns the first version name.

- `workflows()` lists the IDs and display names of programs configured in the user's settings. Only entries with `harness: true` accept harness plans. In that case the preview and the program input include `patch`, and the program must return the exact `appliedPatch` on every call. A saved trace with `harnessApplied: true` records the program's own acknowledgement. See [Run a workflow](eval.md#run-a-workflow).
- `workflow_preview(project, id, revision, workflow, version, attempts=1)` returns `name`, `version`, `instruction`, `inputs`, `count` and `stamp`. Previewing does not start the program. Present all inputs, the instruction, the destination and the number of calls before requesting consent.
- `run_workflow(project, id, revision, workflow, version, stamp, approved, attempts=1)` starts an asynchronous task. Pass the same arguments, the stamp and explicit approval. Poll `task(id)` with the returned task ID or request `cancel(id)`. Only a complete result creates a new regression version. The program can return [external check and state evidence](#external-checks-and-state-evidence) alongside its response. External side effects cannot be rolled back.
- Set the same integer `attempts` in both calls (1–5). The preview lists all `versions`. The number of process launches is `count * attempts`.
- `workflow_stability(project, version)` accepts any version from a completed multi-attempt workflow. Returns per-case outcomes, coverage, aggregate usage and observed pass rates. Cases with an `evidenceReason` count toward `evidenceGaps`. They keep their recorded grades and usage but are excluded from rates and instability counts. It refuses missing or mismatched groups. For harness workflows, `toolCallsReported` and `toolErrorsReported` distinguish explicitly supplied counts on each trace. A missing count makes its total null across repeated attempts.

### Workflow steps

For both reproduction and suite runs, a workflow may return 1–200 ordered `steps` alongside `response`. Each step accepts only `kind`, `label`, `status` (`ok`, `error` or `unknown`) and optional `parent` (null or the zero-based index of an earlier step).

```json
{"response":"saved","steps":[{"kind":"agent","label":"Agent run","status":"ok"},{"kind":"tool","label":"Read","status":"ok","parent":0}]}
```

| Kind | Allowed labels |
| --- | --- |
| `agent` | `Agent run` |
| `tool` | `Tool call`, `Read`, `Write`, `Lookup`, `Retry`, `Check state` |
| `model` | `Model call`, `Model request` |
| `retrieval` | `Retrieval` |
| `message` | `Message`, `Agent reply` |
| `other` | `Step` |

A capitalized kind followed by a space and a number from 1 to 200, such as `Tool 2`, is a run-local alias. Yoomi uses the first label in the row for alignment. Omit private names, arguments and outputs. Yoomi derives `toolCalls` and `toolErrors` from the steps and rejects conflicting totals. A successful tool call can still fail an [external check](#external-checks-and-state-evidence). See the [SQLite workflow](../examples/reproduce-save/).

## Change review

`decision_report(project, before, after, plan_id=None, deadline_ms=None, budget_usd=None, require_checks=False, stamp=None)` builds a local summary of the same evidence as `agent_scorecard`. Pass the scorecard stamp and the same rules to reject a changed comparison. The result includes `status` (blocked, incomplete or review), `reasons`, comparable and excluded counts, fixes, regressions, unknowns and `markdown`. No code is run, decision saved or message sent. A review status is an invitation to inspect the evidence, never release authorization.

## Agent teams

The desktop stores conversations, worktrees and local check results under `$YOOMI_HOME/teams`, scoped to the open Yoomi project. The source folder is a separate, trusted Git checkout. Use macOS, Linux or WSL. No call starts a provider or runs a local command without a user action.

Use `project_question_preview(project, root, question, agent, files=None)` to rank entry points, symbols, imports and callers locally. The index covers at most 160 eligible files and 2 MiB. Review the current source snapshot of up to eight files and 128 KiB. Pass its paths, stamp and explicit approval to `ask_project(project, root, question, agent, files, stamp, approved=False)` for one independent, tool-free request. The answer includes up to eight checked file and line references. This path leaves the active worker and queue alone.

Use `team_activity(project, ids)` with up to 128 team IDs from local background tasks. Match each worker by both team ID and worker ID. Results include the destination project, pane, phase and pending approval deadline. Roles from other projects stay private. Open the worker to review a command.

Use `team_models(agent, account, refresh=False)` to read the saved model list for a Codex or Claude Code account. A cache miss returns null. Set `refresh=True` when opening the model picker to refresh stale data through the CLI. This does not change the active account, submit a prompt or return usage data.

1. `team_plan(project, root, goal, area)` proposes one to four assignments, checks and eligible committed paths locally. Use `agent`, `inference` or `training` for area. Each worker has `agent` (codex or claude), `account`, `model`, `effort`, `role`, `instruction` and `edit`. The plan suggests a tool `budget` of 2, 4 or 8 based on the work. The optional boolean `tools` defaults to false.
2. `team_preview(project, root, head, goal, area, files, workers, evidence=None, memory=None, context=None, manager=None, includeProject=True)` returns `sources`, `briefing`, `references`, `expertise`, `requestLimit`, `totalRequestLimit` and a `stamp`. Review all files, tasks and recipients. Optional `team_refine(project, root, head, goal, area, files, workers, stamp, approved=False, evidence=None, memory=None, context=None, manager=None, includeProject=True)` sends that plan to the first worker for revised roles and instructions. Preview again after changes.
3. `start_team(project, root, head, goal, area, files, workers, stamp, approved=False, evidence=None, memory=None, context=None, manager=None, includeProject=True)` creates one to four independent worktrees from that commit and launches detached workers. Pass `approved=True` only for an authorized action. Use `team_list(project)` and `team_status(project, id)` to reconnect, including after closing the window.
4. `team_context(project, id, worker, fromWorker=None, tools=None, text=None)` previews current files, recent messages and follow-ups queued for later turns. Pass one worker ID or an ordered list of distinct teammate IDs in `fromWorker` to include their latest reports and diffs. The diffs can total up to 32,000 characters. Keep the selection and order unchanged when sending. `team_control(project, id, worker, action, text="", approved=False, stamp=None, fromWorker=None, position=None, submissionId=None, tools=None, includeStartup=False)` requires approval for `steer`, `queue`, `send`, `resume`, `edit_queued`, `steer_queued`, `resume_queue` and `send_next`. Send, resume and send_next need the preview stamp, which changes if the queue changes. Only `send` accepts teammate results. Pause interrupts a turn and resume starts a fresh request. Stop discards queued messages. Other actions are `discard_queue` and `stop_terminal`.
5. `team_files(project, id, worker)`, `team_file(project, id, worker, path)` and `save_team_file(project, id, worker, path, text, stamp, approved=False)` inspect or edit eligible worktree files. Review `team_diff(project, id, worker)` before `team_patch(project, id, worker, action, stamp, approved=False)`. Apply and undo check the current source and patch. Neither creates a commit.
6. `team_terminal(project, id, worker, command, approved=False, compare=False, stamp=None)` runs a user-entered command with local permissions, without an interactive terminal. Each invocation has a three-minute limit and retains the last 32 KiB of output. With `compare=True` supply a reviewed diff stamp. The command runs twice on fresh worktrees, once on the original commit and once with the patch. Exit codes describe that command only. Five recent comparisons per worker are retained locally. `team_check_history(project, id)` lists up to five distinct previous commands with exit codes from other saved goals for the same project and checkout. Reusing one still requires review and approval.
7. `archive_team(project, id, approved=False)` permanently removes the idle team's worktrees, saved conversation, comparisons and undo handles. Applied source edits remain.

### Managed teams

The preview computes role-specific skills, knowledge, case exercises and read-only summaries on the device. Use the same boolean `includeProject` at preview, refinement and launch. Set it to `False` to skip automatic MCP and experiment memory reads. Explicit evidence and memory selections still apply. The approval stamp covers the resulting snapshots. A changed snapshot requires a fresh preview. Optional plan refinement only receives the selected planning inputs.

`team_status(...).expertise.members` follows worker order. The optional `expertise.manager` uses the first worker’s account, model and effort. Each entry has a `skill`, `case`, `knowledge`, `experience` and `tools`. Check `status` for `pending`, `running`, `passed`, `failed` or `interrupted`. A scored attempt includes `score` out of five. The recorded case must pass before the role receives its assignment. `team_context` returns `roleCheck` when resuming would require another check. Older sessions keep their original approval scope.

Omit `manager` for independent workers. Pass the same manager object to preview, refine and start. The approval stamp binds the assignments, tools, budgets and review settings. The original `{"reviewers":[1]}` form still waits for every first-stage worker and shares their reports and diffs. For explicit assignments, supply exactly these four fields.

```json
{"reviewers":[2,3],"dependencies":[[],[],[0],[0,1]],"blind":true,"repair":true}
```

Use distinct zero-based worker indices within each list. At least one worker must start immediately. An empty `reviewers` list starts everyone together. Supply one `dependencies` list per worker in plan order. Use `[]` for workers who start first. Each reviewer depends on one or more of those workers. In the example, reviewer 2 starts when worker 0 finishes, while reviewer 3 waits for both 0 and 1. Waiting reviewers have `state="waiting"` and `deferred=true`.

- `blind` and `repair` are booleans. With `blind=false`, reviewers receive the selected reports and diffs. With `blind=true`, reviewers must have `edit=false`. Their `handoff` is a JSON string containing a list of `{"candidate":"C1","diff":"..."}` objects. Labels are local to each review. Identical patches appear once. With no patches the list is empty. Blind prompts omit author metadata, reports and prior messages. They retain the goal, current round instruction, checks, assignment, briefing and approved source scope. These materials may identify authors.
- A blind reply includes `message` (up to 4,000 characters), an empty `edits` array and `findings` (zero to three objects). Each finding requires exactly five strings. `candidate` must match a supplied label and `path` must name a file changed by that candidate. `case`, `expected` and `observed` must be distinct single lines of two or more words or values each, up to 500 characters per field. Yoomi rejects suspected credentials. Tool requests include `tool` and empty findings. A finding describes a potential counterexample from the code. It provides no evidence of test execution.
- `repair=true` requires blind review and at least one dependency with edit permission. After all initial results arrive, only valid structured findings can trigger a revision. Each affected author gets only their cases and one turn in the same worktree and edit scope. Every reviewer assigned to an affected author rechecks once with fresh anonymous diffs. Both passes have tools disabled. Remaining findings go to the summary.

The first member’s model receives all current reports and shared-file diffs for one read-only summary. A one-member team uses that member's answer directly. Each reviewer handoff and summary allows up to 48,000 characters of report messages, findings and diffs combined. Local command output and private conversations stay out. Private instructions, changed worktrees or interrupted assignments can block automatic sharing. Polling never retries a request.

Use `totalRequestLimit` for the first round. This adds `expertise.setupLimit` to the work budget. Allow one initial check per worker and one for a manager summarizing multiple workers. The first explicit manager question in a one-member team needs its own check. Later turns reuse passing checks within the team. Failed checks only retry on explicit request.

`team_preview` computes `requestLimit` for one round of work. Count one provider request per worker plus each enabled tool budget. Add one summary for a managed team with multiple members. With repair enabled, add one request per distinct editable dependency and one per reviewer assigned to any of them. The example allows nine requests with two editable authors and tools off. The maximum is 57 with four workers and 12 tool calls each. Plan refinement, manual follow-ups, questions and retries are separate. A request limit does not cap tokens or cost.

Read `team_status(...).manager` for `phase`, `round`, `events`, `reason`, `reviewers`, `stamp`, `canRetry` and `canRun`. The four-field form also returns `dependencies`, `blind`, `repair`, `requestLimit` and `requestsUsed`. Blind rounds include counts of authors sent revisions (`revisions`) and current findings (`openFindings`). Each entry in `findings` has a one-based `member` number, `path`, `case`, `expected` and `observed`. A recheck that raises no new issue leaves objections to an unchanged patch open. Active phases are `working`, `reviewing`, `repairing`, `rechecking`, `summarizing` and `answering`. Other phases are `complete`, `blocked` and `stopped`.

Use `team_manager_control(project, id, action, stamp, text="", approved=False)` with the current manager stamp. Use `stop` to interrupt coordination and the current assignments. All other actions require approval. Use `ask` with a question about the saved results, `retry` for a failed report request when `canRetry`, or `run` with a new team instruction when `canRun`. The last action reuses the same members, checked worktrees, tools and permissions. Local commands, comparisons and patch application retain their separate controls.

### Sending a follow-up

Pass the draft as `text` to `team_context` to check the current scope locally. An explicit Send click can proceed without another dialog when `directSend` is true and `inboxStamp` matches the displayed worker. Otherwise, review the preview. Both paths use the preview’s `stamp`, the same tool setting, and explicit approval. A stale preview cannot launch a turn.

For a startup question, `startupFiles` can suggest up to four extra read-only files totaling 32 KiB at the team’s commit. Review the contents, then pass `includeStartup=True` with the matching message and stamp to `send` to share these files for this turn. They never extend the editable set or the next queued request. No command runs during discovery.

### Running a local project

- `project_run_preview(project, root, command=None)` inspects startup files in the original source folder without executing them. Each option has a command, relative directory and single-use stamp. A custom command takes an executable and arguments at the root without implicit shell expansion.
- `start_project_run(project, root, command, directory, stamp, approved=False)` starts the approved command. Use the canonical root and exact option from the latest preview. The launcher checks folder identity, startup files and previous run again. Only one managed run may be active per folder.
- `project_run_status(project=None, root=None, id=None)` returns the latest run for a project and root, or a specific run by ID. The result includes local output, state, exit code and detected listening TCP ports. A port does not establish application health. Null ports indicate that detection is unavailable.
- `stop_project_run(id)` requests cancellation of that run and its foreground process group. Poll until the run is inactive.

Commands run with the user's permissions in the original checkout. They can change files and trigger external actions. The optional `permission` field identifies a detected launcher for reuse within one window after **Run & remember**. Each run still requires a fresh stamp. Other code changes can affect behavior. Output stays local unless the user shares it.

### Reviewing team tools

The plan stamp binds the tool setting. To change it later, supply the same boolean `tools` to `team_context` and to the approved `send` or `resume` action with its preview stamp. Omit it to keep the current choice. The setting stays fixed while messages are queued.

In tool mode the agent first sees the selected paths. `search` returns up to 12 literal, case-sensitive line matches across that approved snapshot. `read_file` adds one selected file to the provider context. Only files read this turn can receive edits. A worker with edit permission can request `run_command` on a fresh checkout with the current patch, or `compare_versions` on both the pinned commit and that patch. The worker's optional `budget` sets a limit of 1–12 tool calls per turn, default four. Allow one additional provider request for the final reply.

Use `context` to approve up to 24 additional read-only files totaling 384 KiB at the pinned commit. The stamp binds both sets of files. Workers using tools can request `list_files`, `find_symbol` and `dependencies` within this scope. Reading a reference never grants edit permission. The regular eight-file edit scope and 128 KiB limit still apply.

Look for a `tool` entry in the worker’s `events`. It includes `id`, `name`, `argument`, a public purpose in `text`, `at` and `state`. A command in `pending` requires a decision within five minutes. Fetch `team_diff`, match its stamp against `diffStamp`, and show the exact command, checkout and patch. The local shell has the user’s OS permissions. Only after explicit approval call `team_control` with `action="approve_tool"`, `approved=True` and the tool event’s `stamp`. To skip it, use `decline_tool` with that stamp. Both actions are single-use. An explicit `allow_task_check` decision with the same stamp and approval remembers permission for this worker, tool, exact command, commit and patch. Up to twelve grants are retained per worker. The next matching check can proceed directly with `reused=True`. Use `clear_check_permissions` to revoke this worker’s grants. Decline or expiration ends tool use for this turn. An interrupted command is never replayed automatically.

An approved request moves through `approved` and `running`. Inspect `stage` and the local `output` tail during execution. Each run has a three-minute limit. Finished events carry `endedAt`, `result` and a state of `done`, `failed`, `declined`, `expired` or `stopped`. For paired checks, inspect both entries in `runs`. The candidate determines the tool status. Only command metadata, exit codes and elapsed times enter the next request. Shell output and approval data remain local. The most recent eight rich tool events retain preview data. Older entries can have `pruned=True`.

### Reviewing matched checks

An agent reply with edits can suggest a `compareCommand` tied to its `patchStamp`. This is untrusted text. Select it in Terminal, review the command and the current diff, then explicitly approve both runs. It never executes on receipt.

Compare a worker's `patchStamp` with the comparison's `stamp` or tool's `diffStamp`. Earlier results remain historical after another edit. For a paired command, both versions must exit successfully and print one JSON object on the final line for case-level verification.

```json
{"workload":"fixed-load-1","cases":{"short":true,"long":true},"ttft_ms":45,"p95_ms":182,"throughput":83,"accuracy":0.97}
```

Use the same model, device, warmup, inputs and load. The local `evidence` compares 1–500 matching case IDs and includes numeric pairs for `ttft_ms`, `p95_ms`, `throughput`, `memory_mb`, `accuracy`, `loss`, `cost` and `score` when present on both sides. Report accuracy as a fraction. A lost pass or lower reported accuracy is a regression. Different case IDs or a candidate with no passes and no lost passes are inconclusive. Missing or malformed cases yield exit codes only. A check can emit a workload manifest ID in the optional string field `workload`. Include the model revision, device, inputs, warmup and concurrency in that manifest. The ID must match on both sides when present. Missing IDs are labeled. Matching names alone cannot establish workload equivalence. Project memory retains aggregate changes and counts for later review. Raw command output and case identifiers stay out of memory.

### Following a team turn

Each worker in `team_status` can have an `activity` entry in `events`. Its `steps` hold up to 32 timestamped labels for the turn. `omitted` counts older transitions removed from the middle. Repeated signals update `updatedAt` without adding another step. `endedAt` and `state` mark completion or interruption. These local entries stay out of agent prompts. Provider reasoning text and raw protocol frames stay out of the log.

An active worker can report `workerAt` every five seconds while its local request loop responds. This check-in leaves `activity.updatedAt` unchanged. Optional `firstTextAt` records when the first readable reply text became available. Optional `usage` contains the reported `inputTokens` and/or `outputTokens`. A `scope` of `message` covers one provider message. A `scope` of `turn` covers the whole turn, summing counters reported for every request. A `scope` of `request` covers only the latest request when earlier counters are incomplete. Later counts replace earlier ones. Missing counters are unknown.

A step can carry `retryAtMs`, a provider-announced retry deadline in milliseconds since the Unix epoch. Expiration alone says nothing about whether the retry succeeded. Agent replies can include `changedFiles`, the paths updated by that turn. Use `team_file` to read the current version.

When calling `queue` or `steer`, clients can include a fresh `submissionId` of 32 lowercase hexadecimal characters and the current `inboxStamp` as `stamp`. An idle `send` can also include a fresh `submissionId` with the context preview stamp. The worker records the eight most recent IDs in `recentSubmissions` in the same transaction as each message. After losing a response, check that list to learn whether Yoomi accepted the message locally. An absent ID is inconclusive. Never retry automatically.

While a steer is pending, the worker exposes `delivery.requestedAt` and, after the local write finishes, `delivery.sentAt`. Only an acknowledged instruction becomes a `steer` event. A second steer is unavailable until the first settles. A separate `queue` entry starts a new turn after success unless the queue is held. Inspect any event with `unconfirmed` before manually resending its message. Older sessions can lack these fields.

To update one queued message, send the worker's current `inboxStamp` as `stamp` with its zero-based `position`. Choose `move_earlier`, `move_later`, `remove_queued`, `edit_queued` (with `text` and `approved=True`) or `steer_queued` (with `approved=True`). The last action moves a queued instruction into the live inbox in a single transaction. If steering is unavailable, the queue stays intact. Pass the same stamp when using `queue`, `steer`, `pause`, `stop` or `discard_queue` to detect a changed turn. On `changed`, fetch fresh status and review the queue before trying again.

Call `hold_queue` with the current inbox stamp before opening an editor. The worker returns an opaque `queueHold` that survives completion of the current turn. When the hold changes or disappears, check the queue before saving. Use `resume_queue` with the inbox stamp and approval during a running or waiting turn. For an idle worker, preview `team_context`, check `queue` and `queueHeld`, then call `send_next` with the preview stamp and approval. This consumes the first message, releases the hold and runs subsequent messages only after successful turns.

### Project evidence and saved lessons

`team_evidence(project, area, query="")` searches saved papers and posts, agent traces, inference comparisons and benchmarks, and training records. It returns ranked summaries with a local route, an ID and a snapshot stamp. `team_memory(project, area, query="")` searches saved results, lessons and opt-in hypotheses. Use the same lists of `{id, stamp}` references for preview, refine and start. Select at most four sources and three lessons. Review `briefing` to see the exact additional context sent to workers. Local IDs and routes stay out of the briefing. A saved session keeps its approved copy even if the original changes.

`team_memory_action(project, id, stamp, action, approved=False, note=None)` supports `note`, `share`, `revoke` and `forget`. A local SQLite database stores comparison summaries separately from the team's worktrees. Sharing exposes only a fixed hypothesis on this device after a repeat check confirms an improvement without losing passing cases. Revocation blocks new uses. Forgetting removes the lesson and revokes its template. Team deletion preserves these summaries.

### Automatic experiments

`team_settings(project, id, worker)` finds numeric assignments in an editing worker’s selected files. `team_loop_preview(project, id, worker, config)` pins the reviewed worktree diff, numeric replacement, command, budget and account. The config contains `setting` (the returned key), `metric`, `command`, `values` (1–16 distinct nonnegative alternatives), `trials` (1–8, within the number of choices), `seconds` (5–1800), `retries` (0–2 extra command attempts across the experiment) and `advisor` (boolean). Supported metrics are `pass_rate`, `p95_ms`, `throughput`, `cost`, `loss`, `accuracy`, `memory_mb` and `score`. Lower wins for latency, cost, loss and memory. The trusted check must exit 0 and print a final JSON line with a map of 1–500 named Boolean `cases` and the chosen numeric field. Yoomi derives pass rate directly from the cases.

`start_team_loop(project, id, worker, config, stamp, approved=False)` runs the reviewed command in fresh Git worktrees. The baseline includes the worker’s current edits. The optional agent ranks only the approved alternatives using aggregate measurements. It never receives raw command output or case names. Track the worker’s `loop` in `team_status`. Stop via `team_control` with `stop_terminal`. Completed experiments add an aggregate measurement summary to the reviewable follow-up history. No case names or raw logs are included. A time limit, stop or interruption never authorizes a restart. The best value and the baseline then run three more times each, taking turns going first. Every new run of the value must beat every new run of the baseline, with the same case IDs and no lost passes. `winner` gives the medians of these runs, and `maxRuns` in the preview includes them. `keep_team_trial(project, id, worker, stamp, approved=False)` accepts the verified winner's stamp and updates the worker’s assignment only. Apply separately with `team_patch`.

## Editing project code

Use these calls in one process. Temporary IDs are single-use, expire after 30 minutes and may be evicted as new requests arrive. A restart clears them. On Windows use WSL 2.

1. `code_project(path)` lists eligible relative paths, the canonical `root` and `truncated`. Use `code_file(root, path)` to read the `content` of one eligible relative path for local preview. Neither call contacts an agent. Eligible text files include CUDA source and headers (`.cu` and `.cuh`), Python, YAML, TOML and shell scripts.
2. `code_preview(root, files, instruction, revision=None)` reads up to eight existing UTF-8 files (128 KiB total). Display `role` and `prompt` to the user. These include the selected source, relative paths and instructions. For a follow-up, pass the current draft ID as `revision` with the same files. The preview uses the proposed text and up to five earlier requests.
3. After approval, call `draft_code(id, agent, model=None, effort=None, approved=False, request_id=None)` with the preview ID and `approved=True`. A successful reply replaces the previous draft. Review the returned summary and per-file diffs against disk. No files have been written.
4. `discard_code(id)` drops a handle or requests cancellation using the in-flight preview ID. A provider may already have received the request.
5. After separate confirmation, `apply_code(id, approved=False)` with the draft ID and `approved=True` checks the source again, writes the reviewed changes and returns an `undo` ID. Use `undo_code(id, approved=False)` with that ID and `approved=True` to restore the prior contents if the edited files are still unchanged. Neither operation runs a test or records a passing result.

Before applying a draft, `check_code(id)` compares Python and JSON syntax on the selected snapshots. `run_code_tests(id, approved=False)` needs separate explicit approval to run unchanged Python unit tests in two short-lived Docker containers. Use `stop_code_tests(id)` with the draft ID to stop them. Neither check writes project files. See [draft checks](research.md#check-a-code-change).

## Automatic agent connections

The [connection guide](connect.md) covers what the adapter can observe. These calls use the same Yoomi process. Keep a single connection open per local service.

- `inspect_agent_project(path)` inspects a selected local directory or Python script. It returns the source root, language, framework and telemetry hints, ranked Python entries, aligned entryAdapters, detected adapter, file count, truncation flag and stamp. The scan does not import code.
- `setup_preview(path)` returns a numbered, redacted prompt and a fresh stamp. After showing the preview, use `suggest_setup(path, stamp, agent, model=None, effort=None, approved=False)` with explicit approval to request a recommendation. The result selects an existing entry or null and one supported adapter. This does not start a run.
- `capture_preview(path, entry, adapter, stamp, prepare=True, local_names=False)` takes the inspection stamp. It returns the interpreter, selected entry, root, tracing packages and an approval value. Adapters are langchain, openai-agents, otel and custom. The custom adapter measures process lifetime only.
- `run_agent_capture(path, entry, adapter, stamp, approval, approved=False, prepare=True, project=None, version="Local", local_names=False)` requires a matching launch preview and explicit approval. The entry runs as a trusted local program with normal operating system privileges. Missing tracing dependencies can be installed temporarily with uv. Use prepare=False to disable downloads. Opting into local_names in both calls includes unique function names by line in the launch response only. Polls can return line matches by alias. Saved runs exclude both fields. On completion the service saves structural evidence in the selected Yoomi project or creates one for the capture.
- `receive_agent_traces(approved=False, project=None, version="Local")` starts an opt-in loopback OTLP/HTTP receiver. It returns a URL and a temporary write-only bearer key. Never put the key in an issue, transcript or application log.
- `agent_capture()` returns the current connection or null. Read phase, snapshot, problem, rejected payload count, traceCount and saved IDs. A running Python capture can report starts before completions. The OTLP preview shows the most recently updated trace. A finished capture no longer exposes the key.
- `stop_agent_capture(id)` stops the selected process or finishes the receiver and saves available evidence. Verify that phase is finished before starting the next connection. A stop cannot undo effects of an external program.

### Check a Python function

Use [Auto improve](connect.md#test-and-improve-a-python-function) for trusted Python code on macOS, Linux or WSL 2. Use the inspected absolute `root`, relative `entry` and an open Yoomi project folder. Keep approvals in the same Yoomi process.

- `agent_check_options(root, entry, project=None)` reads public function signatures and lists eligible saved versions without importing the app.
- `agent_check_preview(root, entry, function, version, project=None, cases=None, baseline=None)` takes a new version name. Supply 2–12 distinct `{"prompt": "...", "expected": "..."}` cases or an existing baseline version in the selected project. Review the interpreter, file, function, inputs and expected answers. Preview IDs expire after 15 minutes or earlier if evicted.
- `run_agent_check(id, approved=False)` requires explicit approval. It runs the on-disk function once per task with local user privileges. A successful batch writes regression cases in a single transaction, creating a project if needed. The response contains `project`, `version`, `baseline` and `checks`. Inspect each check's `wasPassing`, `passed`, answers and measurements. A first run has no previous grade.
- `stop_agent_check(id)` discards a preview or requests cancellation of the active batch. Stopping cannot reverse external effects.

Use [editing project code](#editing-project-code) to propose and review an edit. After applying it, preview another batch using the previous result's project and version as the baseline. Run only after reviewing and approving the new preview.

## Post-training workflows

### Prepare data and recipes

- `training_inventory(paths, reserved=None)` lists columns and counts for the selected training sources. Supply paths to local validation or test files in `reserved` for overlap checks.
- `suggest_training_mapping(project, paths, stamp, agent, model=None, effort=None, approved=False, reserved=None)` sends the approved inventory message. Review the returned column assignments.
- `preview_training_preparation(paths, mappings, stamp, reserved=None)` checks the inventory stamp and returns pool counts, reasons for holding rows and a new preview stamp.
- `prepare_training_data(project, paths, mappings, stamp, method, approved=False, reserved=None)` rechecks that preview before writing one selected pool. Use the resulting `file` in `split`. See [preparing mixed sources](training-preparation.md).
- `training_recipe(options)` builds a [LLaMA-Factory recipe](training-recipes.md) in memory, including the individual files, a base64 ZIP, launch command, budget estimates and warnings.

### Check data before training

`review_training_data(project, train, practice, method, stamp, agent, test=None, model=None, effort=None, approved=False)` reviews the aggregate training and practice distributions. Preview `dataReview.message` from a successful audit and use `dataReview.stamp` to bind the approved request to those files. The `distribution` field includes character bands, total variation between splits and, for DPO, answer direction and lexical overlap. Only local diagnostics include row numbers.

`training_data_audit(train, practice, method="sft", test=None)` reads local JSONL or CSV splits. It returns `method`, `rows`, `ready`, `stamp`, `stats` and `issues`. Each issue includes its split, code, severity, message, count and up to five row numbers. The optional test split returns no row numbers or answer statistics. Training and practice statistics include unique prompts, repetitions, conflicts, P95 lengths in characters and the share of the most common target. Choose `method="dpo"` to check chosen and rejected pairs. With `method="auto"`, only training rows determine the method. Pass the concrete `method` and `stamp` from a ready audit to `begin` as `method` and `audit_stamp`.

Use the stamp of a ready audit with `begin` to recheck the method and files before queuing the task and again after setup. Existing callers that omit the stamp keep the engine's normal validation. The desktop New run form includes the stamp.

```python
from yoomi import api

files = {"train": "train.jsonl", "practice": "practice.jsonl"}
audit = api.training_data_audit(**files)
if audit["ready"]:
    print(audit["stats"]["practice"])
else:
    print(audit["issues"])
```

### Inspect training rollouts

`training_reward_columns(path)` lists candidate fields for a local Parquet file. Choose an explicit reward column with `reward` and optionally a second with `compare_reward`. Parquet requires the optional `parquet` extra.

Use `signals=True` to inspect [group reward spread and weight sensitivity](training-reward-analysis.md). For the synthetic two-component replay use `example=True, compare_reward="style", signals=True`.

`training_rollouts(path=None, example=False, group=None, stamp=None, reward=None, compare_reward=None, signals=False)` reads a local [training rollout file](post-training.md#inspect-training-rollouts) or the built-in example. Choose a JSONL or Parquet path or set `example=True`. The overview returns a `stamp`, `format`, row and group counts, and `items` containing group IDs, step, count, distinct answer count, score range and a conflict flag. Each group shares the exact prompt and step. `comparable` counts groups with multiple answers. `flat`, `identical` and `conflicting` can overlap.

For Parquet, `rows` counts retained answers. `coverage` includes `total`, `skipped`, `scoredA` and `scoredB` (null for one reward). When comparing two rewards, items include `disagree` and `tied`.

Repeat with the same source and reward fields, the selected item's one-based ID as `group` and the overview stamp. The response contains `prompt` and `answers` with `text`, `score` and, for two rewards, `other`. A changed file requires a fresh overview. This call neither stores examples in a project nor starts a trainer.

### Inspect a run and draft a trial

- `inference_sources_for_capture(project=None, framework=None)` prefers the selected source project. Without one, it returns a single matching framework from up to 32 recent project scans. Multiple matches remain unlinked. A framework match cannot establish deployment identity.
- `training_sources_for_log(path, run=None)` links a selected local log to the nearest unambiguous, recently imported local project. Otherwise it returns metadata for eligible sibling recipes only. Database labels are never used as paths. File contents require a separate reader request.
- `verification_plan(scope, create=None, cancel=None, resume=None, anchor=None)` reads the pending check for the hashed workload scope. Pass `create` with an action, metric, three baseline points (`at`, `value`), a minimum percentage gain (`goal`) and `mode` of `saved`, `now` or `setting`. Include a recognized tag in `source` for training or the polling interval in seconds and allowlisted numeric `settings` for inference. Active modes need an anchor point. Deployment checks also need `change` with `setting`, `before` and `after`. Use the returned ID as `cancel` or as `resume` with a fresh anchor. Resume rotates the ID. The monitor supplies observations and controls access to the workload.
- `observation_history(scope, record=None, plan=None)` returns up to 40 local comparisons for a workload. Supply a record with a supported stage (`action`), `metric`, three values each in `before` and `after`, six strictly increasing `times` and optional six request rates in `load` to append a median comparison. Pass the check ID in `plan` to commit a comparison and retire the check together. For a numeric setting change, `observed` must contain three target values. The result includes the samples, target, detected issues and direction-adjusted gain. The scope is hashed. Missing request rates, inactive traffic and median rate shifts over 20% leave inference comparisons inconclusive. For two training logs, set `paired` to true and repeat the same three increasing steps in `times`. Include `setting` and two `values` for an isolated configuration change. Optional `validation` contains two validation losses. The result flags quality regressions, run failures and mismatched settings. These observations cannot establish causality or replace quality checks.
- `training_log(path=None, run=None, tags=None, example=False)` reads the charts and one workflow from the same log snapshot. The response extends `read_log` with `focus` (the selected run name) and `workflow`. Supply the exact run name in a multi-run folder. A recipe without logs can be inspected while waiting for a trainer. Set `example=True` for the offline SFT example.
- `training_workflow(project, run)` reads a saved job, imported metrics or a locally mirrored remote job. Both APIs return recipe hints, aggregate split sizes, practice scores, metric summaries, findings, optional review and trial details. When the metrics support one controlled change, `experiment` gives the proposed setting, original and new values, fixed settings and the check to run. The raw training rows, test results and model weights stay out of the report.
- Both workflows provide local `metricSeries` entries with `source`, `group`, `phase`, `label`, `unit`, `count`, first and last readings and steps, `min`, `max` and up to 120 `[step, value]` pairs in `points`. The `ratio` unit represents a fraction from 0 to 1. See [Explore metrics](post-training.md#explore-metrics).
- `review_training(run, stamp, agent, project=None, path=None, model=None, effort=None, approved=False)` requests advice only. Use exactly one source, the review stamp and explicit approval after showing the message. A changed summary needs fresh approval.
- `training_loop_preview(project, run, on=None, goal="quality", setting="auto", values=None, runs=3, minutes=60, agent="fixed", model=None, effort=None, reading_draft=None)` previews [Auto training](post-training.md#auto-training). Choose a completed Yoomi run. Use a saved SSH computer name for `on` or leave it unset for a local run. Inspect `target`, `needsReference`, `diagnosis`, `candidates`, `message` and `stamp`. Goals are `quality`, `memory` and `speed`. Select `batch`, `maxSteps` or `learningRate` to supply up to eight positive trial values. Trial count is 1–8, wall-clock budget is 1–1,440 whole minutes. For a ready local Research draft, set `reading_draft` to its run name, use the original baseline as `run`, choose fixed planning with `quality` and `maxSteps`, and list the draft value first followed by any intermediate step limits toward the baseline. Set `runs` to the number of values.
- `start_training_loop(project, run, stamp, approved=False, on=None, goal="quality", setting="auto", values=None, runs=3, minutes=60, agent="fixed", model=None, effort=None, reading_draft=None)` starts a background task after approval. Pass the original options and stamp unchanged. An additional GPU reference may run within the same deadline. Each trial can call the selected agent once. Follow with `task(id)` or `improvements(project)`, cancel with `cancel(id)`, and resume eligible interrupted work with `carry_on(project, id)`. The session contains `loop.baseline`, `loop.deadline` (Unix seconds), per-round `changed`, `patch` and `result` fields. A non-null `best` indicates an observed practice improvement. A `quality` result with one to four fixes and nothing lost has the status `candidate`, because luck can explain it. The loop goes on, `best` stays null and `loop.candidate` names the strongest one at the end. Final testing remains separate.
- `training_sweep(project, run, setting="auto", values=None, goal="quality")` previews a [controlled sweep](post-training.md#plan-a-parameter-sweep). Goals are `quality`, `memory`, `speed` and `stability`. Use `learningRate`, `batch` or `maxSteps` for a custom grid.
- `recommend_training_trial(project, run, stamp, agent, setting="auto", values=None, goal="quality", model=None, effort=None, approved=False)` sends only the approved summary. An answer of `choice=0` requests evidence before drafting.
- `draft_training_sweep(project, run, stamp, choices, setting="auto", values=None, goal="quality", approved=False)` revalidates the grid and creates the explicitly selected jobs. Use the same settings, values, goal and stamp as the preview. Inspect `drafts` and any `error` if creation stops partway through.
- `training_optimization(project, run)` recomputes project-local experiment history against this baseline. Read `attempts` for measured fixes, regressions and failures, `focus` for a relevant run, and `trial` for the next untested value when available. Only paired practice scores can support a gain.
- `draft_training_optimization(project, run, stamp, approved=False)` rechecks the history behind `trial.stamp` after approval and creates one unstarted local draft. See [experiment memory](experiment-memory.md).
- `draft_training_trial(project, run, stamp, approved=False, change=None, candidate=None)` applies one change to a new local job. For a recommendation use `trial.stamp` and omit `change`. For a follow-up supply the original baseline as `run`, the compared run as `candidate` and the current comparison’s `followUp.stamp`. Omit `change`. For a manual draft use `trialOptions.stamp` and a single entry such as `change={"maxSteps": 60}`. Eligible settings are `maxSteps`, `batch` and `learningRate`. Show the original and proposed values before passing `approved=True`. Returns `run` and `created`. It does not start training. See the [post-training guide](post-training.md) for eligibility and comparison limits.

### Compare practice answers and record a decision

1. `training_comparison(project, candidate, baseline=None)` reads a finished job and either its base answers or another finished job's trained answers. Inspect `practice`, `cases`, `changes`, `loss`, `reasons`, `notes`, `comparable` and `nextStep`. Case entries contain only ID and outcome. When paired answers exist, `responseCounts` reports distinct nonempty answers, the frequency of the most common nonempty answer and blanks for the reference, baseline and candidate on those pairs. It contains no answer text. The `recommendation` explains whether to keep, revise, verify or gather more evidence. An eligible local comparison may include a `followUp` draft for review. A previous decision for this exact evidence adds `reviewId`.
2. `training_comparison_case(project, candidate, stamp, id, baseline=None)` reads one practice question, reference and both responses after rechecking the stamp. Use the same baseline throughout.
3. `record_training_review(project, candidate, stamp, decision, note="", baseline=None)` saves an aggregate snapshot and an optional local note of up to 2,000 characters. Choose `revise` or `keep_baseline` with at least one paired answer. Choose `advance` only with comparable evidence, fixes and no regressions. A repeat of the same request returns the same ID. A conflicting decision for the same evidence is rejected.
4. `training_review(project, id)` returns `id`, `created`, `decision`, `note`, `comparison` and `stale`. When the evidence has changed or cannot be checked, the snapshot remains available and `comparison.cases` is empty.

For the simulated receipt walkthrough, use `training_comparison_example(id=None, steps=60)` for the overview. Choose `steps=60` or `steps=90` and pass one example ID to read a case. It never opens a project. The example cannot be saved as evidence.

The comparison API never asks a model or opens a held-out dataset. Read the [review rules](post-training.md#compare-practice-answers) before interpreting a decision.
