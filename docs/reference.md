# Yoomi setup and compatibility

[Yoomi](../README.md) · [Desktop setup](desktop.md) · [Walkthroughs](workflows.md)

- [Train from the command line](#command-line)
- [Connect an assistant](#your-agent-your-own-sign-in) and [check usage](#choose-a-model-and-check-your-usage)
- [Work offline and review network access](#without-internet)
- [Train on another computer](#a-graphics-card-of-your-own)
- [Supported tools](#tools) and [tested configurations](#tested-and-not-tested)
- [Find project files and settings](#where-things-are)

## Command line

[Install the CLI](desktop.md#command-line). Running `yoomi` opens the local interface in your browser. To train from the terminal, run these commands in a new project folder on a training-capable system. Wait for each run to finish and replace `RUN` with the ID you choose for the final check.

```sh
yoomi sample --start
yoomi watch run-0001
yoomi improve run-0001 --runs 3
yoomi verdict RUN --yes             # uses the held-out test questions once
```

To split a file of your own examples, run the command below. Supported formats include OpenAI messages, ShareGPT, Alpaca, CSV, Label Studio, and Argilla.

```sh
yoomi split examples.jsonl          # makes the three files and prints the next command
```

Every command after it prints the next one, too, up to the last check.

To read numbers written by another training tool without changing the log, try `yoomi log`. Run this from the repository root after [setup](../CONTRIBUTING.md#set-up):

```sh
d=$(mktemp -d)
printf 'step,loss,accuracy\n1,2.5,0.4\n2,1.5,0.7\n' > "$d/run.csv"
yoomi log "$d/run.csv"
yoomi log "$d/run.csv" --number loss
```

The first `yoomi log` prints the two numbers in the CSV:

```text
Table, 1 run
Run  Number    Steps  From first to last
run  loss      2      █▁  2.5 to 1.5
run  accuracy  2      ▁█  0.4 to 0.7
```

With `--number loss`, only `loss` is shown, and `accuracy` is listed so you can choose it. It reads TensorBoard event files, MLflow databases and `mlruns` folders, Trackio databases, `trainer_state.json`, JSON Lines, CSV or TSV tables, and DeepSpeed or Megatron-LM console logs (run `yoomi log --help` for the options). You can also pass a folder. Yoomi then looks for logs with their usual names, such as `metrics.csv`, `metrics.jsonl` and `trainer_state.json`.

Table and JSON Lines rows need a step column; `step`, `global_step` and `iteration` work, along with the [other names in the code](https://github.com/yoomi-labs/yoomi/blob/d3c929e77f04a6ac53b5a5080bfe455afe738f30/bluefold/logs.py#L37). Upper and lower case both work.

## Your agent, your own sign-in

**Connect an agent** lets you import local sessions or [capture a new run](connect.md) for evaluation. Choose the reviewer separately from the agent being evaluated. You can inspect a Codex session yourself or ask Claude Code to review a summary.

Sign in through your agent’s own program. In **Settings → Agents**, choose a default program or model server, model and reasoning effort. Choose **No agent** to clear the default. You can also start without a default and choose a reviewer when you need one.

The picker beside a request changes the recipient for that task. Choose **Set as default** to save the selection locally for new tasks. Running jobs keep their original settings.

After a local training run finishes, **Post-training → Plan runs** starts with **Fixed plan**. Choose **Use agent** to have the selected agent propose the next run. In **Research**, choose **Use agent** to ask for keywords or a [reading guide](research.md).

For [trace analysis](eval.md#ask-your-own-agent), preview your question and the redacted summary of up to 100 recent executions. Sign-in and model discovery may contact your configured providers.

Write a prompt locally or [ask an agent for a draft](eval.md#compare-two-prompts). A draft request includes your goal, optional current instruction and structural evidence from the case. Running the experiment needs separate approval. Yoomi sends the same inputs twice, once per instruction, for up to 12 cases. [Test prompt](eval.md#test-a-prompt) sends only the proposed instruction and inputs in one request. Yoomi keeps reference answers and prior responses out of both tests.

| Agent | You need | Sign in with | Tested for training plans |
| --- | --- | --- | --- |
| Fixed plan | nothing | | yes |
| Claude Code | a Claude Pro, Max or Team plan, or an API key | **Agents → Claude Code → Sign in** or `claude auth login` | yes |
| Codex | a ChatGPT plan, or an API key | `codex login` | yes |
| Cursor | a Cursor plan | `cursor-agent login` | yes |
| Antigravity | a Google account, Google AI Pro or Ultra | `agy login` | no |
| Gemini CLI | Gemini Code Assist Standard or Enterprise, or an API key | `gemini` | no |
| Ollama | a model you downloaded with it | | yes |
| llama.cpp | a model you downloaded | | yes |
| LM Studio | a model you downloaded | | no |
| Remote GPU server | [Add a model server](remote-gpu.md) in **Inference → Model servers** | Optional key from an environment variable | no |
| Any other program or OpenAI-compatible server | a line in `~/.bluefold/agents.json` | | no |

**Already signed in to Claude Desktop?** Yoomi uses Claude Code, which may have a separate sign-in. In **Agents**, choose **Sign in** beside Claude Code. Approve access in the browser within five minutes. You can keep working while Yoomi waits for the CLI to finish and verifies the same profile. **Cancel sign-in** stops waiting without signing you out.

**Sign-in unconfirmed** means Yoomi could not verify the account. Yoomi retries automatically. Choose **Check sign-in** to check sooner. These checks send no prompts. If the browser fails to open, cancel the attempt and expand **Use Terminal instead**. The default profile uses `~/.claude` unless Yoomi started with `CLAUDE_CONFIG_DIR` set.

```sh
yoomi agents                        # which ones are here, and who pays
yoomi agents test claude
yoomi agents models claude          # its models, and the effort each one offers
yoomi agents usage claude           # how much of your plan is used
yoomi improve run-0001 --agent claude --goal "It mixes up billing and account questions"
yoomi improve run-0001 --agent claude --model claude-haiku-5-5 --effort low
```

[Training loss chart](pictures/run.png) · [Fixed-plan results](pictures/improve.png) from an earlier desktop build.

In this example, the offline fixed plan trained for a second epoch. The practice score rose from 29/40 to 40/40. The held-out test questions were untouched.

Yoomi starts the program you installed, exactly as its maker ships it, and that program uses the sign-in you made there. The agent switcher does not ask for or store a password or access token. The questions count towards your own plan, and the terms of that plan apply. For a team or a service that runs without you, use an API key.

**For training plans, the agent gets** the settings, the losses, how many answers were right, how the runs ended, the names of the tool and the base model, and the goal you typed. Practice questions with their answers and your system prompt only when you allow a number of them. Test questions never. When a tool fails, the agent learns what kind of error it was, and the words of the error stay with you, because they can hold a path or a piece of a row. The window shows the first message before anything is sent, and the exact text of every message is kept in your project.

**Code edits.** The selected provider receives your approved instructions, relative filenames and full text of the selected files. Review the preview for secrets. Yoomi computes the diff and writes files only after you choose **Apply changes**.

### Switch accounts

In **Workspace → Agents**, expand **Claude Code** or **Codex** and choose **Add account → New sign-in**. Name the account. For Claude Code, choose **Add and sign in** and approve access in your browser. For Codex, run the displayed command in Terminal and return to check the result. You can also choose **Existing folder** to register a trusted CLI configuration directory. A CLI profile can change provider settings. Use only folders you control.

Choose **Switch** or use the account selector next to a request. The active login applies to new requests across Yoomi. Running requests and training plans keep their original profile. Reader history stays with the account that received it. Each profile has its own model list and plan usage.

Automatic switching is off by default. For Claude Code, enable **Switch accounts automatically** to use another signed-in profile after a confirmed sign-out or usage limit. An inconclusive check does not trigger a switch. For Codex, **Switch automatically at usage limits** only covers limits. Yoomi skips accounts still cooling down and never automatically resends a failed request. Check the recipient before retrying.

Your CLI manages the sign-in. Yoomi sets `CLAUDE_CONFIG_DIR` or `CODEX_HOME` for the child process. New profiles live beside the Yoomi data directory, normally in `~/.bluefold-accounts`. Additional Codex profiles use the CLI’s file-based credential store. **Forget** leaves the CLI directory and its credentials on disk.

### Steer a running request

In **Code** or the **Research** reading assistant, enter a follow-up while the agent is working. **Steer** (⌘/Ctrl + Enter) sends it to that request when the CLI supports live input. Codex targets the active turn. Claude Code can process a late instruction in the next step of the same session. Acknowledgement confirms receipt. Review the answer or diff to see how the agent used it.

**Queue** (Enter) keeps the message local. Edit it, remove it or steer it while the request runs. With an empty input, ⌘/Ctrl + Enter steers the first queued message. Remaining messages become your next draft for review. Shift + Enter inserts a line break. If delivery is uncertain, check the answer before trying again.

**Agent access.** Yoomi starts each CLI session in an empty folder and disables tools where the program allows. On macOS it also tries to block access to your project. Use only programs you trust. For training, the agent proposes numbers within fixed limits and Yoomi starts the runs. You set how many runs and how many minutes at most.

### Choose a model and check your usage

The task picker lists supported models and effort levels. Click the **Usage** icon beside **Settings** to check saved plan limits and reset times without leaving your work. Switching accounts in the popover leaves your task and default agent unchanged. If the list is empty, choose **Find agents**. Refresh the selected account for a new reading.

| Agent | Models | Effort | Plan usage |
| --- | --- | --- | --- |
| Claude Code, Codex | listed | yes | yes |
| Cursor | listed | part of the model | not reported by its CLI. Yoomi links to your account page |
| Antigravity | listed, not tested | part of the model | from version 1.5.22, not tested |
| Gemini CLI | type the ID | no | not reported |
| Ollama, LM Studio, llama.cpp | listed | no | no plan to use up |

Yoomi never reads your sign-in to get these numbers, and no request goes to a model. It keeps the last answer on this computer and shows it at once. It asks again when you choose an agent or open a form for a request, but only if the usage is older than five minutes or the models are older than a day. After each request it checks the usage. It does not ask when you start the app.

Plan limits include other apps on the account. In the same popover, open [**Project usage**](desktop.md#usage) for token and cost totals with reporting coverage, or **Request history** for assistant calls across projects on this computer over 7, 30 or 90 days. Yoomi does not infer a provider bill from token counts.

## Without internet

Once you have the tools and models, you can train, monitor runs, compare results, and run a final check offline. Use a fixed plan or a local model for planning. The table lists operations that can contact external services.

| When | Where to | What is sent |
| --- | --- | --- |
| You check for desktop updates or enable automatic checks | GitHub and GitHub Pages | Requests for the full release, the patch index on supported desktops and the signed manifest for an available update. Selecting **Download** (or **Update** in earlier versions) requests the appropriate file. If you turn on automatic downloads, Yoomi requests small application updates without asking each time. |
| You check [official announcements](desktop.md#notifications) or enable automatic checks | GitHub (`raw.githubusercontent.com`) | A request for the same public JSON file for everyone. GitHub receives ordinary network information including the IP address. The inbox, project data and read status stay local. |
| You install a tool | PyPI, and GitHub if a matching Python is missing | the names of the packages |
| You [run a local app](connect.md) | Your package index and services the app uses | Missing tracing package names if downloads are enabled. Your app controls its own outbound requests. |
| You type in the Hugging Face model field in Models or New run | Hugging Face, or the address in `HF_ENDPOINT` | the search terms after a brief pause, without a login. Set `HF_HUB_OFFLINE=1` to disable these suggestions. The local models filter stays on this computer |
| You look up a specific model or download it | Hugging Face, or the address in `HF_ENDPOINT` | the model's name, and the Hugging Face login of this computer if there is one |
| You test or use a remote GPU profile | Your model endpoint, including through an SSH tunnel | A connection test or the prompt and inputs for the requested task. The paper recorder sends the questions and a worked example. |
| You start an agent that runs in the cloud | its maker, through its own program | [approved Home questions](desktop.md#save-and-reopen-a-conversation) with up to three recent exchanges and selected measurements, training summaries for plans or [post-training reviews](post-training.md#optional-agent-review), setup summaries, trace analyses, prompt tests with task inputs, or research questions and selected [public paper or blog summaries](research.md#deep-research) |
| You approve or resume an [agent investigation](agent-architecture.md) for a run or version | Your chosen agent or model server | The question and selected measurement groups, including saved checks and validation feedback. Training uses diagnostics and practice totals. Evaluation uses grade and tool totals. |
| You approve or resume a [research investigation](research.md#investigate-selected-passages) | Your chosen agent or model server | The question, titles and anonymous labels, then opened passage text and validation feedback over up to six requests |
| You search or look up a paper | arXiv, with Hugging Face Papers as a fallback | the search keywords or arXiv ID |
| You load or refresh the latest papers and posts | Hugging Face Papers and [the public feeds of 23 blogs](research.md#follow-papers-and-blogs) | the version of Yoomi |
| You read a paper’s PDF or a blog post, or follow an original link | arXiv, or the blog and the servers of its pictures | the arXiv ID or the address of the post, through Yoomi for reading or your browser for a link |
| You check available assistants in Settings, a task picker or **Usage → Find agents** | your programs and configured model servers | sign-in and model availability requests |
| You choose an agent, open a form for a request, send the request, refresh the usage, or run `yoomi agents models` or `usage` | its maker, through its own program | a request for its list of models and the usage of your plan. Nothing from your project |
| You train on a computer of your own | that computer, with SSH | the run's folder with your training and practice rows, and the test questions for the last check. That computer then gets the tool and the model itself |

Yoomi asks its training and evaluation tools to stay offline and to report nothing home. Your own apps and workflows control their network access. Commands for services such as Weights & Biases are only shown. Nothing happens until you run them yourself.

To install on a machine that stays offline, build a kit on a compatible computer with internet access.

```sh
yoomi pack /Volumes/USB/yoomi-kit --tool mlx-lm --model HuggingFaceTB/SmolLM2-135M-Instruct
```

Then copy the folder over and run `sh install.sh` in it. It needs no internet, no Python and no uv there. A drive formatted as FAT32 cannot hold files over 4 GB. exFAT can. ms-swift cannot go into a kit, because some of its packages exist only as source code. Once installed, it works without internet like the others.

## A graphics card of your own

[Connect a remote model for inference](remote-gpu.md) in **Inference → Model servers**. For training, use **Resources → Computers** and select the SSH host when you create a run.

```sh
yoomi computers add mybox me@192.168.1.20
yoomi new --train train.jsonl --practice practice.jsonl --test test.jsonl --model NAME --on mybox
yoomi run run-0001 --on mybox
```

That computer is a Mac, or runs Linux and has an NVIDIA card. It needs uv, and an SSH key that works without a password. Yoomi copies the job there, trains it with the tool you chose, and brings back what was trained. If the connection breaks, the training goes on, and Yoomi picks it up again.

Cards from before the RTX 30 and A10, such as the T4, V100 and RTX 20, train in float16, and the run says so. They need more memory for the same model, and only TRL jobs do this. Jobs of LlamaFactory, ms-swift and Unsloth stop there before the first step and tell you.

## Tools

Yoomi runs TRL, LlamaFactory, ms-swift, and MLX-LM in separate environments with pinned packages. For Axolotl and Unsloth, export a job to run on an NVIDIA computer. After training, merge the adapter into a model for local use or [serve it to evaluation tools](api.md#the-address-for-other-tools).

In a source build, the [desktop tool catalog](tools.md) also checks local and remote environments, opens profiler and benchmark exports, and starts focused code reviews. [Watch](trainer-console.md) can follow DeepSpeed and Megatron-LM console logs.

The table covers all platforms combined. Available actions depend on your operating system and hardware. See **Resources → Tools** or run `yoomi tools show NAME` for details.

| | Train | Evaluate | Watch | Data | Serve |
| --- | --- | --- | --- | --- | --- |
| **Runs** | TRL, LlamaFactory, ms-swift, MLX-LM | | | | |
| **Exports a job** | Axolotl, Unsloth | | | | |
| **Tests your runs** | | lm-eval, Inspect, promptfoo, EvalScope | | | |
| **Reads its results** | | DeepEval, NeMo Gym | | | |
| **Reads its logs** | verl, OpenRLHF, NeMo RL, Grad | | TensorBoard, MLflow, Trackio | | |
| **Shows your runs** | | | Weights & Biases, Aim, SwanLab | | |
| **Reads its files** | | | | Label Studio, Argilla, distilabel | |
| **Serves your runs** | | | | | Ollama, llama.cpp, LM Studio, vLLM, SGLang |
| **Listed only** | verifiers | lighteval | | | |

All training tools support supervised fine-tuning (SFT) with LoRA. TRL, LlamaFactory and ms-swift also support DPO with LoRA. Run reinforcement learning, including GRPO, outside Yoomi. You can plan the experiment here and import results for comparison.

On Apple silicon with macOS 15 or later, MLX-LM takes the least space and is the quickest to install. Our team has the most experience with TRL, including on NVIDIA cards. In our tests on the same examples and settings, LlamaFactory and ms-swift produced nearly the same loss as TRL, with at most two of 40 answers differing.

## Tested and not tested

### M4 Pro Mac running macOS 15.5

- Training with TRL, LlamaFactory, ms-swift and MLX-LM, up to a model with 0.6 billion parameters. `checks/real.py` compares what each of them trained on with the text that is used for answers. It is the same.
- The steps of an Unsloth job, on the Mac's processor. That shows they work, and nothing about its speed on a card.
- Offline installation from a kit, training, planning, evaluation, local assistant requests, merging, and launching the interface with MLX-LM and LlamaFactory. See [the offline check](../checks/offline.py).
- Questioning a run with lm-eval, Inspect, promptfoo and EvalScope. All four counted the same number of right answers as Yoomi.
- TRL, LlamaFactory and ms-swift over SSH to the same Mac, including recovery from a dropped connection. See [the SSH check](../checks/ssh.py).
- Serving a run of SmolLM2 135M in Ollama, llama.cpp and MLX-LM. All 40 practice answers were the same as in Yoomi. `checks/serving.py` repeats it.
- Planning runs with a small model in Ollama and in llama.cpp.
- Planning with Claude Code, Codex and Cursor. Each was given a first run that was far too short, with 9 of 40 practice answers right, and each needed one run of its own to reach 39 or 40.
- Logs written by TensorBoard, MLflow and Trackio, results written by DeepEval, and records written by Argilla.

### Linux with NVIDIA GPUs

We copied job folders for a 135-million-parameter model to the GPU hosts and started them with `bash run.sh`. These tests covered the training jobs. Yoomi itself was installed only on the originating computer.

- On an A10, TRL and Axolotl with SFT. Each then answered 33 of 33 practice questions and 160 of 160 test questions right.
- On a T4, which has to train in float16, TRL with SFT. The result was the same.
- On an A10, TRL with DPO. It trained to its end, and its answers were still wrong after 66 steps.

### Configurations still to test

- **A connected computer with an NVIDIA card.** The way over SSH was only tried with a Mac at the other end.
- **LlamaFactory, ms-swift and Unsloth on an NVIDIA card**, and Axolotl on cards from before the RTX 30 and A10.
- **Training that Yoomi starts on Linux.** It installs there, and its own test suite passes with Python 3.11 and 3.14.
- **Models over 0.6 billion parameters.**
- Antigravity, Gemini CLI and LM Studio as planners, and vLLM, SGLang and LM Studio with a finished model. The commands come from their documentation.
- Logs of verl, OpenRLHF and NeMo RL from a real run. We read the formats in their source code.
- **GPU training inside WSL 2.** The Windows app can start the Linux backend, but GPU access depends on your distribution and drivers.

If something here does not work for you, please open an issue. The output of the command with `--json` helps, and it holds no examples of yours unless you asked for them.

## Where things are

- **Your project** is a normal folder. `history.jsonl` holds what happened and is only ever added to, `runs/` has a folder for each run, `improve/` messages about training improvements, `models/` the whole models you made.
- **`~/.bluefold`** holds [saved Home conversations](desktop.md#save-and-reopen-a-conversation) under `home-chats/`, your research library, drafts, reports and reading progress, your agent preference, what each agent last reported about its models and your plan, the count of Yoomi’s requests, the tools, the models you downloaded, and the key for other programs on this computer. Set `YOOMI_HOME` to put it elsewhere. If both variables are set, `BLUEFOLD_HOME` takes precedence.
- **The interface** connects to a service on this computer only. The desktop app requests a free local port. The browser interface started by the CLI defaults to port 4680. Each new service generates a fresh session key.

Uninstall the desktop app with your operating system, or use `uv tool uninstall yoomi` for a CLI installation. Keep your projects and `~/.bluefold` if you plan to use them again. See [where the desktop app stores files](desktop.md#local-files).
