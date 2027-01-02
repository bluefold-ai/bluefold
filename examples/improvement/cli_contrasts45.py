"""English intervention templates grounded in the CLI's supported operations.

Each family holds three fields constant and varies one. The two choices are
mutually exclusive instructions. Put paraphrases in separate families so an
expanded request never becomes the shared half of several different pairs.
Each label describes an intended operation. Expansion runs no commands.
"""


def _family(template, **slots):
    # A mapping gives the changing field. Lists supply the shared context.
    (axis,) = (k for k, v in slots.items() if isinstance(v, dict))
    return dict(
        template=template,
        axis=axis,
        fixed={k: v for k, v in slots.items() if k != axis},
        choices=[dict(value=text, label=label) for label, text in slots[axis].items()],
    )


def templates():
    """Return fresh, ordered families. Only the rendered text goes to a router."""
    return [
        _family(
            "{state}. For {goal}, please {action} {object}.",
            state=[
                "I kept the Trackio database after adding its run to Yoomi",
                "This MLflow experiment is in my project and I still have its log",
                "I kept the original TensorBoard events and the imported job",
                "My trainer state file is on disk and its run is in Yoomi",
            ],
            goal=["the handover", "our weekly review"],
            action={
                "log": "read the original log for",
                "curves": "write a new TensorBoard event file from",
            },
            object=["the recorded loss values", "the training metrics"],
        ),
        _family(
            "I have {object}. {state}. Could you {action} so I can {goal}?",
            object=[
                "two evaluation reports",
                "a pair of benchmark exports",
                "the old and new score files",
            ],
            state=[
                "There are earlier comparisons in the project",
                "We saved past matchups here",
            ],
            action={
                "compare": "compute the difference between these files",
                "comparisons": "list our previous comparisons",
            },
            goal=["update my notes", "brief the team"],
        ),
        _family(
            "{state}. Please {action} {object} for {goal}.",
            state=[
                "I finished scoring both models",
                "We have a new result and a baseline",
                "I have both benchmark exports",
            ],
            action={
                "results": "summarize only",
                "compare": "measure the change from the old scores to",
            },
            object=["the new evaluation scores", "the latest accuracy scores"],
            goal=["my presentation", "a second opinion"],
        ),
        _family(
            "{object} {state}. Could you {action} for {goal}?",
            object=["The training job", "This fine-tune", "The current run"],
            state=["is still running", "has just entered its second epoch"],
            action={
                "watch": "show its progress without changing it",
                "stop": "end it early",
            },
            goal=["a maintenance check", "the operator on duty"],
        ),
        _family(
            "{state}. With {object}, please {action} so we can {goal}.",
            state=[
                "We've already reviewed the practice results",
                "The test questions are attached and still sealed",
            ],
            object=[
                "our chosen checkpoint",
                "the selected run",
                "the winning training job",
            ],
            action={
                "release": "unlock just the test questions without answering them",
                "verdict": "score the final test against the original model",
            },
            goal=["finish the evaluation", "move on to the last review"],
        ),
        _family(
            "{state}. Could you {action} {object} for {goal}?",
            state=[
                "The export finished earlier",
                "We've stopped training for today",
                "Both artifacts are on disk",
            ],
            action=["inspect", "summarize"],
            object={
                "log": "the training steps in my MLflow directory",
                "results": "the scores in my Inspect evaluation archive",
            },
            goal=["tomorrow's review", "the project notes"],
        ),
        _family(
            "{state}. Please {action} {object} before I {goal}.",
            state=[
                "I know how to start a new search",
                "We tried several optimization plans",
                "Training has stopped for now",
            ],
            action=["list", "show me the history of"],
            object={
                "runs": "training jobs in this project",
                "improvements": "automatic tuning campaigns in this project",
            },
            goal=["choose what to revisit", "archive the work"],
        ),
        _family(
            "I'm {goal}. {state}. {action} {object}.",
            goal=["preparing to train offline", "making an inventory"],
            state=[
                "The downloads finished",
                "This machine is disconnected now",
                "The installer has exited",
            ],
            action=["List", "Show me"],
            object={
                "models": "the local base weights on disk",
                "tools": "the installed training tools",
            },
        ),
        _family(
            "To {goal}, please {action} {object}. {state}.",
            goal=[
                "review our setup",
                "update the lab inventory",
                "check our connections",
            ],
            action=["list", "show me"],
            object={
                "servers": "the model API addresses we registered",
                "computers": "the SSH hosts we registered for training",
            },
            state=[
                "No new connections today",
                "The old configuration is still in place",
            ],
        ),
        _family(
            "{state}. For {goal}, {action} {object}.",
            state=[
                "Our team has collected scores for months",
                "I can see the training history",
                "My colleague already ran the benchmarks",
            ],
            goal=["the appendix", "the audit"],
            action=["show me", "bring up"],
            object={
                "comparisons": "the project's saved score matchups",
                "results": "the contents of this single lm-eval output file",
            },
        ),
        _family(
            "{object} {state}. Please {action} so I can {goal}.",
            object=["The training job", "The LoRA run", "Our fine-tune"],
            state={
                "run": "is ready but nobody has started it yet",
                "watch": "is already running in another terminal",
            },
            action=[
                "get training going if necessary and follow it live",
                "start it only if needed and monitor its progress",
            ],
            goal=["track the loss", "check each update"],
        ),
        _family(
            "I need {goal}. {object} {state}. {action}.",
            goal=["a quick progress check", "to review the training metrics"],
            object=["The training job", "The experiment"],
            state={
                "log": "exists only in an external TensorBoard event folder",
                "watch": "is active in Yoomi right now",
            },
            action=[
                "Show the recorded steps once",
                "Print the current metrics once",
                "Give me a snapshot of the loss so far",
            ],
        ),
        _family(
            "{state}. To {goal}, please {action} {object}.",
            state={
                "improve": "There is a finished baseline job but no optimization session yet",
                "carry-on": "The existing optimization session was interrupted halfway through",
            },
            goal=[
                "improve the scores",
                "find a better training recipe",
                "reduce errors",
            ],
            action=["have the planner work through", "let the assistant train"],
            object=[
                "the next trials, continuing the same search if one exists",
                "more candidates, resuming any paused search first",
            ],
        ),
        _family(
            "I have {object}. {state}. Please {action} so I can {goal}.",
            object=[
                "the annotated questions",
                "the training examples",
                "our collected dataset",
            ],
            state={
                "split": "Everything is still in a single unsplit file",
                "check": "The training, practice and test files are separate already",
            },
            action=[
                "partition the data if needed, otherwise just validate the files",
                "split a single file or sanity-check an existing split",
            ],
            goal=["prepare for training", "get ready for the next run"],
        ),
        _family(
            "I need {goal}. {object} {state}. Please {action}.",
            goal=["an offline setup", "to equip the disconnected workstation"],
            object=["The transfer drive", "The portable disk"],
            state={
                "pack": "is still empty",
                "unpack": "already contains the finished installation kit",
            },
            action=[
                "take the next step, packaging or installing as appropriate",
                "build the kit if missing or install it here if ready",
            ],
        ),
        _family(
            "{state}. Please {action} {object}. I want {goal}.",
            state=[
                "I have the original Trackio file as well as the imported job",
                "We've kept both the external MLflow log and its copy in the project",
                "I copied the TensorBoard trace into Yoomi and kept the source",
            ],
            action=["work with", "use"],
            object=["the recorded metrics", "the training loss history"],
            goal={
                "log": "a terminal reading from the original log",
                "curves": "a fresh TensorBoard export from the project run",
            },
        ),
        _family(
            "{state}. Can you {action} {object} so I can {goal}?",
            state=[
                "I have last week's scores too",
                "Both versions have finished evaluation",
                "The baseline export is also available",
            ],
            action=["look at", "check"],
            object=["the latest benchmark output", "the new score file"],
            goal={
                "results": "see which metrics this file alone contains",
                "compare": "see what got better or worse against the baseline",
            },
        ),
        _family(
            "I have {object}. {state}. Please {action} for {goal}.",
            object=[
                "baseline and candidate agent traces",
                "the two agent result files",
            ],
            state=[
                "Both JSONL files contain scores and per-task verdicts",
                "The agent replies are graded and the scores are saved",
            ],
            action=["check the two versions", "evaluate the change"],
            goal={
                "compare": "a simple difference in average scores without a build gate",
                "regression": "a CI gate that fails on any newly broken case",
            },
        ),
        _family(
            "{state}. Please {action} {object}. My goal is {goal}.",
            state=[
                "I've selected the base model",
                "The model is already downloaded",
                "We have the weights locally",
            ],
            action=["process", "look at"],
            object=["this prompt", "my question"],
            goal={
                "tokens": "to count the input tokens without generating anything",
                "ask": "to get the model's reply",
            },
        ),
        _family(
            "{object} {state}. Please {action} for {goal}.",
            object=[
                "The training, practice and test files",
                "My three input datasets",
                "The three data partitions",
            ],
            state=["are ready", "are already on disk"],
            action=["use these inputs", "take the next step"],
            goal={
                "check": "a validation pass without creating a job",
                "new": "a new job directory ready for training tomorrow",
            },
        ),
        _family(
            "{state}. For {goal}, {action} {object}.",
            state=[
                "The job is active and has logged several steps",
                "My training run is underway",
            ],
            goal=["the next stand-up", "a quick check"],
            action={
                "curves": "create a TensorBoard copy of",
                "watch": "show me a live feed of",
            },
            object=[
                "the run's metrics",
                "the loss numbers",
                "the recorded steps and measurements",
            ],
        ),
        _family(
            "{state}. Please {action} {object} so I can {goal}.",
            state=[
                "I've already made the plots",
                "The TensorBoard export can wait",
                "The graphs are for later",
            ],
            action=["show me", "print"],
            object={
                "watch": "the latest status of the active training job",
                "log": "the loss values from this external Trackio log",
            },
            goal=["review the numbers", "check the last step"],
        ),
        _family(
            "{object} {state}. {action} for {goal}.",
            object=["These results", "The scores", "The evaluation metrics"],
            state={
                "compare": "are in two files that have never been compared",
                "comparisons": "are in the comparison history and I no longer have the source files",
            },
            action=[
                "Show the old-versus-new difference, reusing saved comparisons if available",
                "Use existing matchups if possible or compute a fresh comparison",
            ],
            goal=["the weekly report", "my review"],
        ),
        _family(
            "{state}. Could you {action} {object} so I can {goal}?",
            state=[
                "I've set up the test data already",
                "The practice questions are loaded",
                "Our training run just finished",
            ],
            action=["use", "work with"],
            object=["the trained checkpoint", "the finished model"],
            goal={
                "answer": "collect its answers to all the practice questions",
                "ask": "try one unrelated question in my terminal",
            },
        ),
    ]
