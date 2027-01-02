# Why Yoomi works the way it does

The decisions that shape the code, and what they cost.

## Nothing passes through us

Yoomi runs on your computer without a Yoomi account or usage reporting. Project data stays in your project folder. Client preferences live in the Yoomi home, normally `~/.bluefold`. The desktop app keeps update consent and packages in its own profile. It contacts GitHub for updates when you ask or enable automatic checks. Watch may keep recent log paths in local browser storage. You can clear them in **Settings → Privacy**.

This is also why it works without internet. A tool, a model or a kit is brought here once. After that, a run needs only this computer.

The cost: we do not hear about crashes. You have to tell us.

## One environment for each tool

TRL, LlamaFactory, ms-swift, MLX-LM and the others want different versions of the same packages. Yoomi gives each an environment of its own, made by `uv` from a lock file with hashes, so everybody gets the same packages. A new version stands next to the old one, and a run is always answered with the version it was trained with.

The cost: disk space.

## Every tool sees the same text

A chat template turns a question and an answer into the text a model really reads. Most training tools bring templates of their own, and a model that was trained on one text and is asked with another answers worse, without any error. Yoomi uses none of them. The model's own chat template is written into the job, and training and asking both go by it.

- TRL, MLX-LM and Axolotl get this template and apply it themselves.
- LlamaFactory, ms-swift and Unsloth get the tokens ready-made, from the same lines of code that ask the questions (`answer.py` in every run). `train.py` is all there is between Yoomi and them.
- Before the first step, every job checks row by row that a question reads the same with and without its answer. `checks/real.py` then compares what a tool really trained on.

The cost: the special templates that a tool brings for some models are not used.

## A run is a folder, and history is only added to

`runs/run-0001` holds the job, its rows, its settings and what came out. You can copy it to another computer and start it there without Yoomi. `history.jsonl` gets a line for everything that matters and never loses one, also for runs that failed. "The best of 12 runs" means something else than "the best of 2", so failed and abandoned runs count.

## Test questions work once

If you look at the test result, change something and look again, you start to fit the test. Yoomi keeps the test questions back, refuses them everywhere, and gives them to one run, once. Then it asks the model before and after training the same questions.

The rule was fixed before anybody saw a result: at least 30 questions, and an exact one-sided sign test at 5% on the questions where the two differ. If luck could do it, the answer is uncertain. Yoomi then says about how many new questions would settle it.

The practice questions are there to choose with. The best run on them looks a little better than it is, and Yoomi says so.

## Agents propose, Yoomi decides

An agent gets a message and answers with numbers and a reason. It starts nothing, reads no file and sees no test question.

- The numbers have to be inside of fixed limits, and settings that were already tried are refused.
- You set how many runs and how many minutes there are at most.
- Each question is one short run of the agent's own program in an empty folder, with its tools switched off as far as it allows. On a Mac, the system also closes the project folder to it. On Linux there is no such command, and `yoomi agents test` says so.
- The exact text of every message, and of every answer, is kept in `improve/`.

Yoomi starts the unmodified program that you installed and signed in to yourself. It does not read the login, copy it, or offer one of its own. That is what the makers of these agents allow, and it is what we would want for our own accounts.

The models an agent offers and how much of your plan is used come from that same program. Other apps read the login from the keychain and ask the maker's servers themselves, which would show more, such as Cursor's monthly usage. Yoomi does not, so there it says that it does not know, and links to your account page. What the programs answer also holds names and account numbers. Yoomi keeps the few fields it shows and nothing else (`bluefold/choices.py`), and asks only when you do something that needs the answer.

A plan without AI is the default. It changes one setting at a time and follows rules you can read in `bluefold/plan.py`. It is the measure for the agents: one that does not beat it is not worth its tokens.

## What a team conversation can confirm

Consider a correction sent during a long Claude Code response. The window can lose its connection just as the worker records that correction. Retrying automatically could send the instruction twice. A local receipt lets the window reconcile its draft after reconnecting. Only a provider acknowledgement marks the correction **Confirmed**. If neither arrives, the user can inspect the queue and conversation before deciding what to do.

We compared [T3 Code's composer](https://t3.codes/docs/composer) and the [Orca chat implementation](https://github.com/stablyai/orca/blob/34e061a61fdfaa938970736c90505843a44fb505/docs/site/content/docs/agents/native-chat.mdx) with the detached workers in Yoomi.

| Decision | Reference | Yoomi behavior and cost |
| --- | --- | --- |
| Protecting the current draft | [T3 Code keeps the draft during a queue edit](https://t3.codes/docs/composer) | The queue editor and the follow-up field keep separate text. Both remain visible during editing, which leaves less room for the transcript on small screens. |
| Editing a pending message | [Renew an edit lease](https://github.com/stablyai/orca/blob/34e061a61fdfaa938970736c90505843a44fb505/src/shared/native-chat/input/queued-messages/queued-message-edit-lease.ts) | Hold automatic dispatch for the worker's queue under the same lock that starts the next turn. Closing the window cannot release a half-edited request. Other messages in that queue also wait for an explicit resume. |
| Explaining a delay | [Interpret retry events](https://github.com/stablyai/orca/blob/34e061a61fdfaa938970736c90505843a44fb505/src/main/native-chat/agent-session-wire/providers/provider-retry-activity.ts) | Store a fixed reason and bounded counters. Display a countdown only when the provider supplies a delay. This limits diagnostic detail and keeps arbitrary error text out of the transcript. |
| Reading changes | [Summarize a completed turn](https://github.com/stablyai/orca/blob/34e061a61fdfaa938970736c90505843a44fb505/docs/site/content/docs/agents/native-chat.mdx#L156) | Record the paths Yoomi actually changed in that turn. Opening one shows the current worktree file. A later edit can change what you see because the conversation stores no extra copy of the file. |

**Tool execution.** Codex and Claude Code each produce a structured request. Yoomi validates the complete request, records it in the conversation and executes only the selected operation. File tools use a checked snapshot. Shell tools wait for one user decision bound to the worker, request, command, revision and patch. A disposable checkout keeps ordinary test artifacts out of the worker’s files. It provides no OS sandbox. Only exit codes and timings travel back from the shell. This allows the same approval and stop controls across providers at the cost of an additional model request per tool and less diagnostic context for failed checks.

See [team controls](api.md#following-a-team-turn) for the fields behind these decisions.

## The window is a page on this computer

The command line opens your browser. The desktop app shows the same page in a sandboxed Electron window. It receives a local URL over a private pipe and sets the session cookie in memory before loading the page. The server listens on `127.0.0.1` only. Each start makes a new key, which the browser gets once and keeps as a cookie that no script can read. Requests from other pages and for other host names are refused, and the page may load nothing from anywhere else.

Other programs get a second door, `/v1`, with a key of their own. A web page cannot use it, because a browser always says where a request comes from.

## Other computers are reached with your own SSH

Yoomi uses the `ssh` you have, with your settings and keys. It opens no port, installs no service, and asks for no password. On the other side a small script (`bluefold/there.py`) starts the run and writes down what happens, so training goes on when the connection is gone.

## Reading other tools' files instead of asking for theirs

Every evaluation tool and every trainer writes its own format. Yoomi reads the files they already write, without installing those tools and without a plugin in them. A new reader is one function and one real file as a test.

## Not here yet

GRPO and other training with rewards, models that see or hear, more than one graphics card, and training directly on Windows.
