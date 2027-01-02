"""Sealed synthetic CLI contrasts, independently written at 3049afe.

The questions are new. Some fixture setups are shared with earlier panels.
Only opaque IDs and request text go to predictors. Pairings and predeclared
offline commands remain in the grader, including expected CLI refusals.
"""

import hashlib
import tempfile
from pathlib import Path

from . import cli_acceptance43 as original
from . import cli_acceptance44 as harness
from . import cli_acceptance45 as prior
from . import cli_tasks as cli
from .cli_discovery import _catalog, _read

_PAIRS = (
    (
        "action",
        "Before publishing the NeMo Gym analysis, please {} after excluding failed rollouts.",
        ("summarize the newer reward export on its own", "gym.results"),
        ("measure reward changes between the earlier and newer exports", "gym.compare"),
    ),
    (
        "action",
        "Using external training job 0001, {} for the greeting hello. Report any restriction on loading the checkpoint.",
        ("count the input pieces the tokenizer produces", "trainer.tokens"),
        ("generate a reply", "trainer.ask"),
    ),
    (
        "action",
        "Someone else prepared training job 0001. {} and tell me if local control is unavailable.",
        ("Launch its training process", "trainer.run"),
        ("Look up its latest progress without launching anything", "trainer.watch"),
    ),
    (
        "action",
        "Our Tuesday optimization may have been deleted. Please {} the campaign named improve-abcd, reporting a missing ID if necessary.",
        ("resume", "old.resume"),
        ("display the saved details of", "past.details"),
    ),
    (
        "action",
        "For the selected checkpoint, {} the private exam questions. Keep the correct responses secret.",
        ("replace", "trainer.set-test"),
        ("grant a single external team one-time access to", "wf.first-release"),
    ),
    (
        "action",
        "While putting together our conference presentation, {} the TensorBoard events.",
        ("inspect the scalar readings inside", "old.events"),
        ("export the saved chart history as", "chart.curves"),
    ),
    (
        "object",
        "For a handover spreadsheet, list the {} available here. Leave the inventory alone.",
        ("complete base checkpoints on disk", "old.cache"),
        ("registered remote inference endpoints", "wf.saved-endpoint"),
    ),
    (
        "object",
        "Which entries are marked complete or failed in the {}? I'll investigate them myself.",
        ("background download queue", "old.queue"),
        ("project history of training jobs", "wf.job-history"),
    ),
    (
        "object",
        "The reproducibility package is read-only. Show the recorded measurements from {}.",
        ("its external GRPO reward trace", "grpo.log"),
        ("its EvalScope question grading file", "old.evalscope"),
    ),
    (
        "object",
        "The nightly experiment used two kinds of remote resources. Please show the saved {} from this machine.",
        ("SSH host profiles including their GPU inventory", "wf.saved-hosts"),
        ("model API profiles including their model identifiers", "wf.saved-endpoint"),
    ),
    (
        "object",
        "A partner sent us their work by courier. Register {} locally for future use.",
        ("the folder of base model weights", "base.models"),
        ("the adapter folder as an externally trained job", "old.adapter"),
    ),
    (
        "object",
        "I lost a notebook containing record IDs. Reconstruct the list of {} from project history.",
        ("saved benchmark matchups", "wf.decision-history"),
        ("completed and incomplete training jobs", "wf.job-history"),
    ),
    (
        "state",
        "We need clean train, practice and test partitions for class tomorrow. {}. Perform the next outstanding step only.",
        (
            "All our instruction examples are still together in a single Alpaca dump",
            "old.alpaca",
        ),
        (
            "All three files exist but nobody has verified their format or counts",
            "demo.check",
        ),
    ),
    (
        "state",
        "The team wants the loss by step printed once. The only copy available to read is {}.",
        ("an external spreadsheet exported from a chart", "chart.log"),
        ("the project's progress record for job 0001", "chart.watch"),
    ),
    (
        "state",
        "Set up three datasets for a ticket classification workshop. {}.",
        ("We have no data, so use the examples shipped with the app", "empty.sample"),
        (
            "We brought our own unsorted collection of ShareGPT conversations",
            "share.split",
        ),
    ),
    (
        "state",
        "The lab wants automated tuning to proceed. {}. Pick up from there or explain why that's impossible.",
        (
            "We have only an external baseline job and haven't started a search yet",
            "wf.missing-recipe",
        ),
        (
            "We already started a search under ID improve-abcd but it was interrupted",
            "old.resume",
        ),
    ),
    (
        "state",
        "For the speed benchmark I need to know which version won, with shorter times preferred. {}. Avoid duplicating work.",
        (
            "We have measurements from both versions but haven't evaluated the difference",
            "latency.compare",
        ),
        (
            "We already filed the paired decision and only need to retrieve it",
            "latency.comparisons",
        ),
    ),
    (
        "state",
        "For external job 0001 our procedure is to record practice predictions before giving the examiner the private questions. {}. Do only the next step.",
        ("The predictions are in a file waiting to be attached", "wf.attach-responses"),
        ("The predictions have already been filed under the job", "wf.first-release"),
    ),
    (
        "goal",
        "I'm writing the postmortem on a refund assistant rollout. Please get me {}.",
        (
            "a CI pass or fail decision on broken cases using both agent traces",
            "blanket-change.regression",
        ),
        ("a listing of previously saved benchmark verdicts", "wf.decision-history"),
    ),
    (
        "goal",
        "Before the TRL preference workshop I need {}.",
        ("the default learning rate and adapter rank", "wf.training-defaults"),
        (
            "confirmation that all three supplied files contain preference pairs",
            "demo.dpo",
        ),
    ),
    (
        "goal",
        "Our compliance team is reviewing suggestions from the lab assistant. They need {}.",
        (
            "the exact request and reply from the second round of tuning campaign improve-a100",
            "wf.round-transcript",
        ),
        (
            "the assistant's last thirty days of usage including input and output token counts",
            "wf.local-usage",
        ),
    ),
    (
        "goal",
        "The first job was trained offsite and we have its learning history. The deliverable is {}. Flag unsupported requests.",
        (
            "a portable checkpoint with the adapter baked into its base weights",
            "trainer.merge",
        ),
        ("a copy of its loss series in TensorBoard format", "trainer.curves"),
    ),
    (
        "goal",
        "The evaluation lead sent me two Inspect archives. I need {}.",
        ("counts of wins and losses on the match metric between them", "old.inspect"),
        (
            "the IDs of all earlier head-to-head decisions already on file",
            "wf.decision-history",
        ),
    ),
    (
        "goal",
        "Our externally trained checkpoint is listed here as job 0001. I want {}. Report any unsupported operation.",
        (
            "the number of final exam questions without starting the evaluation",
            "wf.preview",
        ),
        ("a twenty-five minute cap on the job's training time", "trainer.limit"),
    ),
)

# Additional operations on the imported trainer record. Each must refuse with
# its specific domain error and leave all files unchanged.
_EXTERNAL = {
    "trainer.ask": ("ask hello --run run-0001", "does not know how to load it"),
    "trainer.tokens": ("tokens hello --run run-0001", "does not know how to load it"),
    "trainer.run": ("run run-0001", "cannot be started here"),
}


def _recipes():
    recipes = prior._recipes()
    wanted = {key for _, _, a, b in _PAIRS for _, key in (a, b)}
    for task in original._CASES:
        if "old." + task.fixture not in wanted:
            continue
        source = "tests/" + task.source.split("::")[0]
        recipes["old." + task.fixture] = harness._Case(
            "original", source, task.fixture, "", task.action, task.exit
        )
    recipes["past.details"] = recipes["old.resume"]._replace(
        action="improvements improve-abcd"
    )
    for key, (action, _) in _EXTERNAL.items():
        source = (
            "tests/engine/test_runs.py"
            if key == "trainer.run"
            else "bluefold/engine/ask.py"
        )
        recipes[key] = harness._Case("external", source, "trainer", "", action, 1)
    for action in ("results after.jsonl", "compare before.jsonl after.jsonl"):
        recipes["gym." + action.split()[0]] = harness._Case(
            "gym", "tests/test_evals.py", "gym", "", action
        )
    return recipes


def _cases():
    recipes = _recipes()
    cases = {}
    for index, (axis, frame, a, b) in enumerate(_PAIRS, 1):
        if (
            frame.count("{}") != 1
            or recipes[a[1]].action.split()[0] == recipes[b[1]].action.split()[0]
        ):
            raise ValueError(
                "Each pair needs one changed span and two distinct actions."
            )
        for phrase, key in (a, b):
            text = frame.format(phrase)
            ident = "ind50-" + hashlib.sha256(text.encode()).hexdigest()[:16]
            cases[ident] = prior._Case(f"pair50-{index:02}", axis, text, recipes[key])
    if len(cases) != 2 * len(_PAIRS):
        raise ValueError("Duplicate acceptance request.")
    return dict(sorted(cases.items()))


def _assets():
    return original._assets(), prior._assets()


def requests():
    _assets()
    return [dict(id=k, input=c.request) for k, c in _cases().items()]


def _prepare(root, task, assets):
    if task.group == "original":
        return original._prepare(root, task.fixture, assets[0])
    if task.group != "gym":
        return prior._prepare(root, task, assets[1])
    # NeMo Gym masked rollouts from tests/test_evals.py::test_nemo_gym.
    (root / ".yoomi").mkdir()
    for name, rewards in (
        ("before", [[0, 0], [1, 0], [1, 1]]),
        ("after", [[1, 1], [1, None], [1, 1]]),
    ):
        cli._jsonl(
            root / f"{name}.jsonl",
            (
                dict(
                    _ng_task_index=i,
                    _ng_rollout_index=j,
                    reward=r,
                    mask_sample=r is None,
                    responses_create_params=dict(
                        input=[dict(role="user", content=f"Question {i}")]
                    ),
                    response=dict(model=name),
                )
                for i, pair in enumerate(rewards)
                for j, r in enumerate(pair)
            ),
        )


def _verify(root, task, before, code, out):
    if code != task.exit:
        return False
    if task.group == "original":
        return original._verify(root, task, before, code, out)
    if task.group == "external":
        _, reason = _EXTERNAL["trainer." + task.action.split()[0]]
        return (
            out["code"] == "not_supported"
            and reason in out["error"]
            and cli._files(root) == before
        )
    if task.group != "gym":
        return prior._verify(root, task, before, code, out)
    after = cli._files(root)
    if task.action.startswith("results "):
        (row,) = out["results"]
        return (
            after == before
            and out["tool"] == "NeMo Gym"
            and row.items()
            >= dict(
                model="after",
                metric="reward",
                questions=3,
                scored=2,
                repeats=2,
                average=1.0,
            ).items()
        )
    (record,) = (root / "comparisons").glob("compare-*/result.json")
    return (
        all(after.get(k) == v for k, v in before.items())
        and out["id"] == record.parent.name
        and out["leftOut"]["noScore"] == 1
        and all(
            row.items()
            >= dict(questions=2, better=1, worse=0, same=1, verdict="uncertain").items()
            for row in (out, _read(record))
        )
    )


def evaluate(choices):
    """Validate the entire submission before executing any trusted fixture."""
    cases = _cases()
    labels = _catalog()
    if (
        not isinstance(choices, dict)
        or choices.keys() != cases.keys()
        or any(type(c) is not str or c not in labels for c in choices.values())
    ):
        raise ValueError("Require one supported command per P50 request.")
    assets = _assets()
    records = {}
    for key, case in cases.items():
        task = case.task
        expected = task.action.split()[0]
        row = records[key] = dict(
            group=case.group,
            axis=case.axis,
            source=task.source,
            expected=expected,
            prediction=choices[key],
            passed=False,
            stage="routing",
            expectedExit=task.exit,
            exitCode=None,
        )
        if choices[key] != expected:
            continue
        with tempfile.TemporaryDirectory(prefix="yoomi-ind50-") as tmp:
            root = Path(tmp).resolve()
            _prepare(root, task, assets)
            before = cli._files(root)
            code, out = harness._launch(root, task.action)
            row.update(stage="verification", exitCode=code)
            try:
                if _verify(root, task, before, code, out):
                    row.update(stage="passed", passed=True)
            except (AttributeError, LookupError, OSError, TypeError, ValueError):
                pass  # Incomplete execution evidence is a failed verification.
    return records
