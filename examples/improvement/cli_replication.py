"""Alternate English requests for the 34 public offline CLI workflows.

A separate authoring agent used the public task specifications and fixtures,
without seeing item-level predictions. These are synthetic wording variants. Each ID
identifies the same clause, action, and project state as in the original task.
Pair or cluster by workflow when analyzing both versions. They cannot establish
generalization to new workflows, customers, or independent production data.
"""

_CLAUSES = (
    (
        "work-01-0",
        "I'm running a workshop. Copy Yoomi's starter data into tutorial for me.",
    ),
    (
        "work-01-1",
        "Will the loader accept this trio of files as is? Leave the trainer idle.",
    ),
    (
        "work-02-0",
        "How many items did we grade in new.jsonl and what fraction came out right?",
    ),
    (
        "work-03-0",
        "Add yesterday's offsite training job to my project records from this metrics dump.",
    ),
    ("work-03-1", "What training jobs are on the books here now?"),
    (
        "work-04-0",
        "I have chosen and rejected replies for DPO in one file. Make a training set, a dry run set and a holdout.",
    ),
    (
        "work-04-1",
        "Are the paired replies in these three data files in a format our DPO trainer can use?",
    ),
    (
        "work-05-0",
        "Have the build fail on any agent case we used to get right, with the details in JUnit XML.",
    ),
    (
        "work-06-0",
        "Audit my train, practice and test files for prompts that turn up in more than one place.",
    ),
    (
        "work-07-0",
        "Which questions flipped from right to wrong or vice versa between these two scorecards?",
    ),
    ("work-07-1", "Show me the head-to-head evaluations we've filed so far."),
    (
        "work-08-0",
        "Can I see loss by step from this trainer dump without adding a job to the project?",
    ),
    (
        "work-09-0",
        "From this one CSV, make three pools for fitting, practice and final testing with duplicate prompts removed.",
    ),
    ("work-09-1", "Do those three files pass preflight for supervised fine-tuning?"),
    (
        "work-10-0",
        "I'd like the built-in demo data in tutorial. Don't overwrite anything that's there.",
    ),
    (
        "work-11-0",
        "Register this finished job locally using the measurements I copied from the training box.",
    ),
    (
        "work-11-1",
        "Take one snapshot of that job's progress and return to the terminal.",
    ),
    (
        "work-11-2",
        "Write out the job's recorded losses in the event format TensorBoard expects.",
    ),
    (
        "work-12-0",
        "Make training, practice and holdout sets from this handful of rows if it meets the minimum size.",
    ),
    (
        "work-13-0",
        "Test the updated agent against the old one in CI and leave a JUnit file for the build dashboard.",
    ),
    ("work-14-0", "What's the overall mark on the latest batch of graded questions?"),
    (
        "work-14-1",
        "Use these two existing grade files to work out whether the newer model did better on the same items.",
    ),
    (
        "work-14-2",
        "Where do we stand on all the model matchups saved here? Show me the history.",
    ),
    (
        "work-15-0",
        "Deal these examples into train, practice and test files. Bail out if any were earmarked for the final exam.",
    ),
    (
        "work-16-0",
        "Tell me who won from these two score sheets. If no question appears on both, don't call a winner.",
    ),
    (
        "wf-01",
        "List this project's training jobs with the last step seen and the planned step count for each.",
    ),
    (
        "wf-02",
        "Some rows in eval.csv are still awaiting review. What's the mean so far and how many rows contributed?",
    ),
    (
        "wf-03",
        "From the records on this laptop, break down the last 30 days of calls and token consumption by planner.",
    ),
    (
        "wf-04",
        "Set up Yoomi from the kit on this drive, but abort if any required piece is missing.",
    ),
    (
        "wf-05",
        "If I leave TRL's DPO knobs untouched, what batch size, learning rate and LoRA rank will it use?",
    ),
    (
        "wf-06",
        "Write the sealed exam prompts for run-0001 out to a file for the lab. Keep the grading key here.",
    ),
    (
        "wf-07",
        "Show my saved SSH destinations and the graphics cards on file for each. No need to reconnect.",
    ),
    (
        "wf-08",
        "List our automatic optimization sessions from latest to earliest and the winning job for each one.",
    ),
    (
        "wf-09",
        "Give me the pass rate in eval.csv. I want an error if a question identifier occurs more than once.",
    ),
    (
        "wf-10",
        "Can we have run-0001 respond to the practice prompts on this laptop? All we copied over was its training history.",
    ),
    (
        "wf-11",
        "Look up the saved inference profile for me. I need the service address, model name and environment variable for credentials.",
    ),
    (
        "wf-12",
        "How many test items would a final evaluation of run-0001 spend? Just give me a dry run.",
    ),
    (
        "wf-13",
        "Show the archived model matchups and the counts of better, worse and unchanged scores in each.",
    ),
    (
        "wf-14",
        "Start a fresh automated parameter search with the fixed planner using run-0001 as the starting point. The training instructions are missing here.",
    ),
    (
        "wf-15",
        "File the practice replies from the lab under run-0001 and tell me how many matched the references.",
    ),
    (
        "wf-16",
        "Register Iris as a remote model API. Refuse the address if the connection would be unencrypted.",
    ),
    (
        "wf-17",
        "Show both sides of the planner conversation in the second iteration of improve-a100, word for word.",
    ),
    (
        "wf-18",
        "Can we get another copy of the sealed test prompts for run-0001? Respect the one-time access rule.",
    ),
)


def requests():
    """Return fresh, answer-free records in the original workflow clause order."""
    return [dict(id=key, input=text) for key, text in _CLAUSES]
