"""Independent single-field contrasts on executable CLI tasks, authored at 2f1b673.

Each pair is one fixed request with exactly one varying span. Its axis,
paired identity, literal CLI action and evidence checks stay in the grader.
The new English utterances reuse some project setups and supplement them
with the MLflow SQLite and promptfoo echo exports from integration tests.
They are controlled synthetic contrasts, not a sample of user traffic.
"""

import hashlib
import sqlite3
import tempfile
from pathlib import Path
from typing import NamedTuple

from . import cli_acceptance44 as prior
from . import cli_tasks as cli
from . import cli_workflows as workflow
from .cli_discovery import _catalog, _read

# Each variant names an isolated fixture and a predeclared action. A request
# never supplies flags, file names or program text to the execution harness.
_PAIRS = (
    (
        "action",
        "The Trackio experiment is in our project and I still have its database. Before the TensorBoard demo, please {}.",
        ("read the loss series from that database", "track.log"),
        ("write the loss series to a new event file", "track.curves"),
    ),
    (
        "action",
        "Two exports of the same promptfoo echo test are on my desk. {} the pass scores.",
        ("Summarize the first copy's contents, including", "echo.results"),
        ("Check both copies for any difference in", "echo.compare"),
    ),
    (
        "action",
        "For the old and new latency tables, {}. Lower times win.",
        ("calculate a fresh head-to-head verdict", "latency.compare"),
        ("retrieve the archived head-to-head verdict", "latency.comparisons"),
    ),
    (
        "action",
        "We have a file of responses from another team. For external job 0001, {} the practice predictions. Explain any unsupported step.",
        ("generate a fresh set of", "wf.external-responses"),
        ("attach the file containing", "wf.attach-responses"),
    ),
    (
        "action",
        "I'm reviewing the first external training job before a meeting in 25 minutes. {}. Tell me if the project can't do that.",
        ("Show its progress once", "trainer.watch"),
        ("Set its time budget to 25 minutes", "trainer.limit"),
    ),
    (
        "action",
        "For our selected checkpoint, {} the sealed exam prompts. Don't display the reference solutions.",
        ("authorize one-time access to", "wf.first-release"),
        ("preview the final evaluation's count of", "wf.preview"),
    ),
    (
        "object",
        "Our lab uses a GPU rack for training and inference. Show me the registered {} so I can pick one.",
        ("SSH destinations", "remote.computers"),
        ("model API addresses", "remote.servers"),
    ),
    (
        "object",
        "We're auditing which jobs came from automated tuning. Give me the full inventory of {} on file here.",
        ("training jobs", "wf.job-history"),
        ("optimization sessions", "wf.tuning-history"),
    ),
    (
        "object",
        "The dashboard can wait. Read the numbers directly from {} and leave the source untouched.",
        ("the MLflow tracking database", "sql.log"),
        ("the promptfoo echo test report", "echo.results"),
    ),
    (
        "object",
        "For my postmortem, print a one-off summary of {} with the latest step reached.",
        ("every training job in the project", "chart.runs"),
        ("training job 0001 alone", "chart.watch"),
    ),
    (
        "object",
        "We're rebuilding the lab notebook after a disk move. Bring up the saved history of {} with the record IDs.",
        ("head-to-head benchmark decisions", "wf.decision-history"),
        ("automatic tuning campaigns", "wf.tuning-history"),
    ),
    (
        "object",
        "No new experiment today. Show me the numbers we have for {}.",
        (
            "the local assistants' token consumption over the past month",
            "wf.local-usage",
        ),
        (
            "default batch size and adapter rank for TRL preference training",
            "wf.training-defaults",
        ),
    ),
    (
        "state",
        "I need three verified partitions for training, practice and testing. My material is {}. Do just the first remaining step.",
        ("one unpartitioned ShareGPT collection", "share.split"),
        ("already divided into three unchecked files", "demo.check"),
    ),
    (
        "state",
        "The paired evaluation of the multiple-choice benchmark exports {}. Get me the verdict without repeating finished work.",
        ("has yet to be carried out", "lm.compare"),
        ("is already filed under this project", "lm.comparisons"),
    ),
    (
        "state",
        "The external trainer's progress record {}. Print its step and loss history once from there.",
        ("is still in the original trainer state JSON", "trainer.log"),
        ("has been copied into project job 0001", "trainer.watch"),
    ),
    (
        "state",
        "For tomorrow's rehearsal I need train, practice and test files. {}. Make the three files and leave training for later.",
        ("I have no data of my own so the built-in examples will do", "empty.sample"),
        ("I have a collection of my own ShareGPT chats to use", "share.split"),
    ),
    (
        "state",
        "I need the score of the newer model relative to the older one, pooling repeated trials. {}. Give me that decision just once.",
        ("The team has only produced the two raw spreadsheets", "repeat.compare"),
        ("The team has already saved the paired analysis here", "repeat.comparisons"),
    ),
    (
        "state",
        "Our first checkpoint was trained elsewhere. Its practice replies {}. Get them recorded under the checkpoint if possible, otherwise explain the obstacle.",
        ("exist in a ready-to-load answers file", "wf.attach-responses"),
        ("have yet to be generated", "trainer.answer"),
    ),
    (
        "goal",
        "I have the MLflow database and its first experiment is already in Yoomi. For the loss history I need {}.",
        ("the values from the original database in this terminal", "sql.log"),
        ("a new TensorBoard event file from the project copy", "sql.curves"),
    ),
    (
        "goal",
        "I've downloaded two lm-eval multiple-choice reports. For tomorrow's review all I need is {}.",
        ("the first report's absolute accuracy", "lm.results"),
        ("the paired win and loss counts between reports", "lm.compare"),
    ),
    (
        "goal",
        "The three files came from a supervised tutorial. Before trying TRL preference training I want {}.",
        (
            "a diagnosis of any missing preferred and rejected responses in those files",
            "demo.dpo",
        ),
        (
            "the supported range of training parameters for that method",
            "demo.settings",
        ),
    ),
    (
        "goal",
        "Our GRPO job has both a raw metrics file and a saved project entry. Skip the dashboard for now. What I need is {}.",
        ("the reward readings from the raw file", "grpo.log"),
        ("a single status update on the saved job", "grpo.watch"),
    ),
    (
        "goal",
        "The Hugging Face job was made elsewhere and recorded here. I need {}. If that's impossible, tell me why.",
        (
            "one deployable model combining the base weights with the adapter",
            "trainer.merge",
        ),
        ("an event file for visualizing the recorded loss", "trainer.curves"),
    ),
    (
        "goal",
        "I'm auditing the coding assistant that suggested our second trial. Get me {} from the local records.",
        ("its monthly totals for requests and token use", "wf.local-usage"),
        (
            "the exact instruction and reply for that round of session improve-a100",
            "wf.round-transcript",
        ),
    ),
)

_EXTRA = {
    "sql": (
        "tests/files/mlflow.sql",
        "2ab6abf7325961d2ff8d7adeaa405172533c0c0024dfbcb6196294026409ca12",
    ),
    "echo": (
        "tests/engine/results/promptfoo-echo.json",
        "37be04cddd4e05131a7db416ff3f25f08550a4c5bbe6d8c297db6a3f5ceed4c2",
    ),
}


def _assets():
    assets = prior._assets()
    for key, (path, digest) in _EXTRA.items():
        data = (cli._ROOT / path).read_bytes().replace(b"\r\n", b"\n")
        if hashlib.sha256(data).hexdigest() != digest:
            raise ValueError("Changed contrast fixture.")
        assets[key] = data
    return assets


class _Case(NamedTuple):
    group: str
    axis: str
    request: str
    task: prior._Case


def _recipes():
    recipes = {}
    for task in prior._CASES:
        action = (
            "dpo"
            if task.fixture == "demo" and task.action.endswith("--method dpo")
            else task.action.split()[0]
        )
        recipes[f"{task.fixture}.{action}"] = task
    recipes["chart.watch"] = recipes["chart.runs"]._replace(
        action="watch run-0001 --once"
    )
    recipes["demo.settings"] = recipes["empty.settings"]._replace(fixture="demo")
    for fixture, action in workflow._ACTIONS.items():
        recipes["wf." + fixture] = prior._Case(
            "workflow",
            "examples/improvement/cli_workflows.py",
            fixture,
            "",
            action,
            int(fixture in workflow._REJECTIONS),
        )
    for kind, action in (
        ("sql", "log source.db"),
        ("sql", "curves run-0001"),
        ("echo", "results first.json"),
        ("echo", "compare first.json second.json"),
    ):
        recipes[kind + "." + action.split()[0]] = prior._Case(
            "extra", _EXTRA[kind][0], kind, "", action
        )
    return recipes


def _cases():
    recipes = _recipes()
    cases = {}
    for i, (axis, frame, left, right) in enumerate(_PAIRS, 1):
        for span, key in (left, right):
            text = frame.format(span)
            ident = "ind45-" + hashlib.sha256(text.encode()).hexdigest()[:16]
            cases[ident] = _Case(f"contrast-{i:02}", axis, text, recipes[key])
    if len(cases) != 2 * len(_PAIRS):
        raise ValueError("Incomplete contrast pairs.")
    return dict(sorted(cases.items()))


def requests():
    _assets()
    return [dict(id=k, input=c.request) for k, c in _cases().items()]


def _prepare(root, task, assets):
    if task.group == "workflow":
        return workflow._prepare(root, task.fixture)
    if task.group != "extra":
        return prior._prepare(root, task, assets)
    (root / ".yoomi").mkdir()
    if task.fixture == "echo":
        for name in ("first.json", "second.json"):
            (root / name).write_bytes(assets["echo"])
    else:
        db = sqlite3.connect(root / "source.db")
        try:
            db.executescript(assets["sql"].decode())
        finally:
            db.close()
        prior._setup(root, "log source.db --keep --run small/first")


def _verify(root, task, before, code, out):
    if code != task.exit:
        return False
    if task.group == "workflow":
        return bool(workflow._verify(root, task.fixture, code, out, before))
    if task.group != "extra":
        return prior._verify(root, task, before, code, out)
    after = cli._files(root)
    if any(after.get(k) != v for k, v in before.items()):
        return False
    cmd = task.action.split()[0]
    if cmd == "curves":
        return after != before and prior._series(root, "sql", out, cmd)
    if cmd == "log":
        values = out["series"]["train/loss"]
        saved = cli._read(root / "runs/run-0001/metrics.jsonl")
        return (
            after == before
            and out["kind"] == "MLflow"
            and set(values) == {"small/first", "small/second"}
            and all(len(v) == 40 for v in values.values())
            and values["small/first"] == [[r["step"], r["loss"]] for r in saved]
        )
    if cmd == "results":
        (row,) = (item for item in out["results"] if item["metric"] == "pass")
        return (
            after == before
            and out["tool"] == "promptfoo"
            and row["model"] == "echo"
            and row["questions"] == row["scored"] == 31
            and row["average"] == 11 / 31
        )
    (file,) = (root / "comparisons").glob("compare-*/result.json")
    return (
        cmd == "compare"
        and out["id"] == file.parent.name
        and _read(file)["same"] == out["same"] == 31
        and out["better"] == out["worse"] == 0
        and out["why"] == "same"
    )


def evaluate(choices):
    cases = _cases()
    labels = _catalog()
    if (
        not isinstance(choices, dict)
        or choices.keys() != cases.keys()
        or any(type(v) is not str or v not in labels for v in choices.values())
    ):
        raise ValueError("Provide one supported command per contrast request.")
    records = {}
    assets = _assets()
    for key, c in cases.items():
        task = c.task
        cmd = task.action.split()[0]
        row = records[key] = dict(
            group=c.group,
            axis=c.axis,
            source=task.source,
            expected=cmd,
            prediction=choices[key],
            passed=False,
            stage="routing",
            expectedExit=task.exit,
            exitCode=None,
        )
        if choices[key] != cmd:
            continue
        with tempfile.TemporaryDirectory(prefix="yoomi-ind45-") as tmp:
            root = Path(tmp).resolve()
            _prepare(root, task, assets)
            before = cli._files(root)
            code, out = prior._launch(root, task.action)
            row.update(stage="verification", exitCode=code)
            try:
                if _verify(root, task, before, code, out):
                    row.update(stage="passed", passed=True)
            except (LookupError, OSError, TypeError, ValueError):
                # Missing files or malformed output do not establish success.
                pass
    return records
