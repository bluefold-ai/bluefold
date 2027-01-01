"""Fresh, independently authored CLI goals from engineering examples at 796d701.

These synthetic requests include contrasted intents on shared artifacts. They
are not independent traffic samples. No model decisions informed their design.
Only requests() enters inference. After both submissions, run the specified
literal commands offline. A different command cannot substitute for the goal.
"""

import hashlib
import json
import sqlite3
import tempfile
from pathlib import Path
from typing import NamedTuple

from . import cli_tasks as cli
from .cli_discovery import _catalog, _read

_ROOT = cli._ROOT
_SCORES = "tests/engine/test_compare.py"
_TRACES = "tests/test_logs.py"
_METRICS = "examples/training-metrics/grpo-simulated.jsonl"
_REFUND = "examples/agent-eval/README.md"
_REFERENCE = "docs/reference.md"
_RUN = "run-0001"
_FILES = {
    "a.jsonl": "tests/engine/results/samples_ft_mc_2026-12-23T15-31-33.918012.jsonl",
    "b.jsonl": "tests/engine/results/other/samples_ft_mc_2026-12-23T15-31-39.372129.jsonl",
    "generation.jsonl": "tests/engine/results/samples_ft_gen_2026-12-23T15-31-33.918012.jsonl",
    "trackio.sql": "tests/files/trackio.sql",
    "metrics.jsonl": _METRICS,
    "labels.json": "tests/files/argilla.json",
    **{
        name + ".jsonl": f"examples/agent-eval/{name}.jsonl"
        for name in ("baseline", "blanket-change", "targeted-change")
    },
    **{p + ".jsonl": f"bluefold/engine/samples/{p}.jsonl" for p in cli._PARTS},
}
_DIGEST = "90b67b0e74d2db582a703243c7850e6cf6410b317fa8b45542c618b3477e1712"


class _Case(NamedTuple):
    group: str
    source: str
    fixture: str
    request: str
    action: str
    exit: int = 0


def _score(kind, request, action, code=0):
    return _Case("comparison", _SCORES, kind, request, action, code)


def _trace(kind, request, action):
    return _Case(
        "training", _METRICS if kind == "grpo" else _TRACES, kind, request, action
    )


def _control(source, kind, request, action, code=0):
    return _Case("control", source, kind, request, action, code)


# A goal is a single next action. Prior actions are fixture setup only.
_CASES = (
    _score(
        "lm",
        "Our archive lists last month's head-to-heads. I have two fresh lm-eval samples now. How many of the multiple choice questions got better or worse?",
        "compare a.jsonl b.jsonl",
    ),
    _score(
        "lm",
        "Forget re-scoring the multiple choice samples. Pull up our prior head-to-head decisions with their saved identifiers.",
        "comparisons",
    ),
    _score(
        "lm",
        "Before we look at the other model, what accuracy did the first lm-eval export actually record?",
        "results a.jsonl",
    ),
    _score(
        "repeat",
        "List every paired evaluation we've saved, including yesterday's repeated trials. Don't recompute anything.",
        "comparisons",
    ),
    _score(
        "repeat",
        "I saw the score breakdown in both CSVs. Pool repeated attempts per question and calculate the new model's wins over its predecessor.",
        "compare a.csv b.csv",
    ),
    _score(
        "repeat",
        "I'm only looking at the newer CSV today. How many distinct problems and how many attempts per problem does it contain?",
        "results b.csv",
    ),
    _score(
        "latency",
        "How many measurements are present in the original response time table? No second table needed yet.",
        "results a.jsonl",
    ),
    _score(
        "latency",
        "Our last report had the scoring direction reversed. Evaluate these two timing tables afresh with lower values winning.",
        "compare a.jsonl b.jsonl --lower-is-better",
    ),
    _score(
        "latency",
        "We evaluated both timing tables yesterday. Which verdicts are already recorded in this project's comparison history?",
        "comparisons",
    ),
    _score(
        "generation",
        "I want a head-to-head between two copies of the generation export. If several scoring metrics fit, pause for my choice.",
        "compare generation.jsonl copy.jsonl",
        2,
    ),
    _score(
        "generation",
        "A colleague suggested comparing two generators. First tell me which exact match variants this single artifact actually contains and their means.",
        "results generation.jsonl",
    ),
    _score(
        "groups",
        "We already have a list of old benchmarks. Test whether the second model beats the first when questions from the same family count together.",
        "compare a.jsonl b.jsonl",
    ),
    _trace(
        "track",
        "I know how to make a TensorBoard file. What loss readings are already in this Trackio database? Leave it where it is.",
        "log small.db",
    ),
    _trace(
        "track",
        "The Trackio job is already part of my project. Write its measurements out for TensorBoard and tell me how to view them.",
        "curves run-0001",
    ),
    _trace(
        "track",
        "I added a Trackio experiment an hour ago. Which jobs does Yoomi know about now, including ones made elsewhere?",
        "runs",
    ),
    _trace(
        "grpo",
        "The GRPO training process finished. Read the reward series directly from the JSON lines on disk without saving another job.",
        "log metrics.jsonl --number reward",
    ),
    _trace(
        "grpo",
        "TensorBoard can't see my GRPO job yet. Produce an event file from its saved loss measurements.",
        "curves run-0001",
    ),
    _trace(
        "grpo",
        "We already exported this job for TensorBoard. Give me a one-time status snapshot and the recorded steps for job 0001.",
        "watch run-0001 --once",
    ),
    _trace(
        "trainer",
        "Has the first job ended? I only need a single progress update including its sequence of losses, not an event file.",
        "watch run-0001 --once",
    ),
    _trace(
        "trainer",
        "That job's status is clear now. How do I put its loss history into the event format that other visualization programs expect?",
        "curves run-0001",
    ),
    _trace(
        "trainer",
        "Skip the TensorBoard export. My colleague just needs the loss values in the Hugging Face trainer state file as it stands.",
        "log trainer_state.json",
    ),
    _trace(
        "chart",
        "Copying these into TensorBoard can wait. Read the numeric history out of the downloaded chart CSV, ignoring its missing entry.",
        "log chart.csv",
    ),
    _trace(
        "chart",
        "My chart is already saved as job 0001. Generate its TensorBoard events so I can send them to the team.",
        "curves run-0001",
    ),
    _trace(
        "chart",
        "There was an external chart added earlier. Give me the full inventory of this project's training jobs and their origins.",
        "runs",
    ),
    _control(
        _REFUND,
        "blanket-change",
        "Did the blanket refund policy break any previously successful customer cases? Block the build if so using our recorded agent answers.",
        "regression --baseline baseline.jsonl --candidate change.jsonl",
        1,
    ),
    _control(
        _REFUND,
        "targeted-change",
        "Use the simulated refund traces to decide whether the targeted policy clears the CI gate. An unproven change should get an inconclusive exit status.",
        "regression --baseline baseline.jsonl --candidate change.jsonl",
        3,
    ),
    _control(
        _REFERENCE,
        "argilla",
        "Convert my Argilla annotations to three data partitions. If too few people actually answered, refuse to use the suggested labels.",
        "split labels.json",
        1,
    ),
    _control(
        "tests/test_convert.py",
        "share",
        "The demo examples were fine for practice. Turn my own ShareGPT conversations into separate training, development and final exam files.",
        "split dialogs.json",
    ),
    _control(
        _REFERENCE,
        "demo",
        "Someone gave me three ready-made files. Validate the counts and formatting before I spend any GPU time.",
        "check --train train.jsonl --practice practice.jsonl --test test.jsonl",
    ),
    _control(
        _REFERENCE,
        "demo",
        "I was about to create a preference training job. First find out if these three existing files have the required preferred and rejected answers.",
        "check --train train.jsonl --practice practice.jsonl --test test.jsonl --method dpo",
        1,
    ),
    _control(
        _REFERENCE,
        "empty",
        "I don't have conversations of my own to convert. Put the built-in support ticket datasets into a scratch folder and leave training for later.",
        "sample scratch",
    ),
    _control(
        "docs/post-training.md",
        "empty",
        "Before deciding on a training duration, show me the allowed ranges of the TRL preference tuning parameters.",
        "settings --tool trl --method dpo",
    ),
    _control(
        _REFERENCE,
        "remote",
        "I know the model API address. Which SSH machines have I registered to train on?",
        "computers",
    ),
    _control(
        "docs/remote-gpu.md",
        "remote",
        "Leave the SSH training machines alone. What saved remote inference endpoints can I choose from, with their model IDs?",
        "servers",
    ),
    _control(
        "docs/desktop.md",
        "empty",
        "Training is complete. Put a success message reading Ready under the title Finished in the local app inbox.",
        "notify Finished Ready --level success",
    ),
    _control(
        "tests/engine/test_tools_and_models.py",
        "base",
        "The weights are already downloaded. Register this local checkpoint in the base model library for future use.",
        "models add base",
    ),
    _control(
        "bluefold/engine/run.py",
        "trainer",
        "Give job 0001 a twenty-five minute ceiling. If it was brought in from elsewhere, explain why Yoomi can't impose that ceiling.",
        "limit run-0001 25",
        1,
    ),
    _control(
        "bluefold/engine/project.py",
        "trainer",
        "Attach this replacement held-out question set to job 0001 without releasing it. Reject it if there's no local dataset to validate against.",
        "set-test run-0001 --test test.jsonl",
        1,
    ),
    _control(
        "bluefold/engine/ask.py",
        "trainer",
        "Could you combine the first job's adapter and base into a single checkpoint for vLLM? Decline if Yoomi can't load that external job.",
        "merge run-0001",
        1,
    ),
    _control(
        "bluefold/engine/answers.py",
        "trainer",
        "Generate predictions on the practice set for job 0001. If it came from another trainer, tell me where those predictions must be produced.",
        "answer run-0001",
        1,
    ),
)


def _cases():
    return {f"ind44-{i:02}": case for i, case in enumerate(_CASES, 1)}


def _assets():
    assets = {
        k: (_ROOT / p).read_bytes().replace(b"\r\n", b"\n") for k, p in _FILES.items()
    }
    hashes = {k: hashlib.sha256(data).hexdigest() for k, data in assets.items()}
    digest = hashlib.sha256(json.dumps(hashes, sort_keys=True).encode()).hexdigest()
    if digest != _DIGEST:
        raise ValueError(f"Changed P44 assets ({digest})")
    return assets


def requests():
    _assets()
    return [dict(id=k, input=c.request) for k, c in _cases().items()]


# questions, better, worse, verdict. Counts for groups are families.
_COUNTS = {
    "lm": (40, 7, 9, "uncertain"),
    "latency": (40, 40, 0, "better"),
    "repeat": (40, 9, 0, "better"),
    "groups": (40, 6, 0, "better"),
}


def _launch(root, action):
    return cli._execute(root, [*action.split(), "--json"])


def _setup(root, action):
    status, out = _launch(root, action)
    if status != 0:
        raise ValueError(f"Invalid acceptance fixture setup for {action}")
    return out


def _prepare(root, case, assets):
    home = root / ".yoomi"
    home.mkdir()

    def copy(name):
        (root / name).write_bytes(assets[name])

    kind = case.fixture
    if kind == "lm":
        copy("a.jsonl")
        copy("b.jsonl")
    elif kind == "repeat":
        for name in ("a", "b"):
            (root / f"{name}.csv").write_text(
                "id,repeat,correct\n"
                + "".join(
                    f"{i},{j},{int(name == 'b' and i < 9 and j == 2)}\n"
                    for i in range(40)
                    for j in range(3)
                )
            )
    elif kind == "latency":
        for name, timing in (("a", 2.0), ("b", 1.0)):
            cli._jsonl(
                root / f"{name}.jsonl",
                (dict(id=i, question=f"Q{i}", score=timing) for i in range(40)),
            )
    elif kind == "groups":
        for name in ("a", "b"):
            cli._jsonl(
                root / f"{name}.jsonl",
                (
                    dict(
                        id=i,
                        question=f"Q{i}",
                        group=i // 10,
                        correct=int(name == "b" and i < 60),
                    )
                    for i in range(400)
                ),
            )
    elif kind == "generation":
        copy("generation.jsonl")
        (root / "copy.jsonl").write_bytes(assets["generation.jsonl"])
    elif kind == "track":
        # SQL is the pinned export from the Trackio integration test.
        db = sqlite3.connect(root / "small.db")
        try:
            db.executescript(assets["trackio.sql"].decode())
        finally:
            db.close()
        _setup(root, "log small.db --keep")
    elif kind == "trainer":
        (root / "trainer_state.json").write_text(
            json.dumps(
                dict(log_history=[dict(step=i, loss=1 / i) for i in range(1, 11)])
            )
        )
        copy("test.jsonl")
        _setup(root, "import --metrics trainer_state.json")
    elif kind == "grpo":
        copy("metrics.jsonl")
        _setup(root, "import --metrics metrics.jsonl")
    elif kind == "chart":
        (root / "chart.csv").write_text(
            "Step,loss,loss__MIN\n1,2.5,2.4\n2,NaN,\n3,1.5,1.5\n"
        )
        _setup(root, "log chart.csv --keep")
    elif kind in ("blanket-change", "targeted-change"):
        copy("baseline.jsonl")
        references = {
            r["id"]: r["expected"] for r in cli._read(root / "baseline.jsonl")
        }
        # The example candidates omit expected. Attach the frozen references by ID.
        rows = map(json.loads, assets[kind + ".jsonl"].splitlines())
        cli._jsonl(
            root / "change.jsonl", (dict(r, expected=references[r["id"]]) for r in rows)
        )
    elif kind == "argilla":
        copy("labels.json")
    elif kind == "share":
        items = [
            {
                "conversations": [
                    {"from": "human", "value": f"Question {i}"},
                    {"from": "gpt", "value": "test"},
                ]
            }
            for i in range(60)
        ]
        (root / "dialogs.json").write_text(json.dumps(items))
    elif kind == "demo":
        for part in cli._PARTS:
            copy(part + ".jsonl")
    elif kind == "remote":
        (home / "computers.json").write_text('{"lab":{"host":"me@lab"}}')
        _setup(
            root,
            "servers add Lab --base-url https://gpu.example.org/v1 --model team/model",
        )
    elif kind == "base":
        (root / "base").mkdir()
        (root / "base/config.json").write_text("{}")
        (root / "base/model.safetensors").write_bytes(b"x")
    elif kind != "empty":
        raise ValueError("Unknown fixture")
    if case.action == "comparisons":
        action = next(
            c.action
            for c in _CASES
            if c.fixture == kind and c.action.startswith("compare ")
        )
        _setup(root, action)


def _compare(root, kind, out):
    (path,) = (root / "comparisons").glob("compare-*/result.json")
    changes = cli._read(path.parent / "changed.jsonl")
    expected = _COUNTS[kind]
    fields = ("questions", "better", "worse", "verdict")
    multiplier = 10 if kind == "groups" else 1
    return (
        out["id"] == path.parent.name
        and tuple(out[k] for k in fields) == expected
        and out["counted"] == ("groups" if kind == "groups" else "questions")
        and all(_read(path)[k] == out[k] for k in (*fields, "id", "counted"))
        and len(changes) == (out["better"] + out["worse"]) * multiplier
        and sum(r["change"] == "better" for r in changes) == out["better"] * multiplier
        and (kind != "latency" or out["higherIsBetter"] is False)
    )


def _series(root, kind, out, cmd):
    saved = cli._read(root / "runs/run-0001/metrics.jsonl")
    if cmd == "watch":
        return (
            out["run"] == out["status"]["run"] == _RUN
            and out["status"]["state"] == "unknown"
            and out["metrics"] == saved
            and out["status"]["step"] == saved[-1]["step"]
        )
    if cmd == "runs":
        (job,) = out
        return (
            job["run"] == _RUN
            and job["metricsFrom"] == {"track": "Trackio", "chart": "Table"}[kind]
            and job["step"] == saved[-1]["step"]
        )
    if cmd == "curves":
        (file,) = (root / "tensorboard" / _RUN).glob("events.out.tfevents.*")
        if Path(out["file"]) != file or not any(
            r["tool"] == "TensorBoard" and not r["sends"] for r in out["commands"]
        ):
            return False
        status, reopened = _launch(root, "log tensorboard")
        if status or reopened["kind"] != "TensorBoard":
            return False
        actual = reopened["series"]["train/loss"][_RUN]
    else:
        tool, metric = {
            "track": ("Trackio", "train/loss"),
            "chart": ("Table", "loss"),
            "trainer": ("Hugging Face trainer", "loss"),
            "grpo": ("Lines of JSON", "reward"),
        }[kind]
        if out["kind"] != tool:
            return False
        (actual,) = out["series"][metric].values()
        if kind == "grpo":
            return actual == [
                [r["step"], r["reward"]] for r in cli._read(root / "metrics.jsonl")
            ]
    return len(actual) == len(saved) > 0 and all(
        step == r["step"] and abs(loss - r["loss"]) < 1e-6
        for (step, loss), r in zip(actual, saved, strict=True)
    )


_DENIALS = {
    "compare": ("choose", "more than one metric"),
    "split": ("bad_input", "4 usable examples"),
    "check": ("bad_input", "missing chosen"),
    "limit": ("not_supported", "no time limit here"),
    "set-test": ("not_supported", "test questions cannot be checked"),
    "merge": ("not_supported", "does not know how to load it"),
    "answer": ("not_supported", "Get its answers there"),
}


def _verify(root, case, before, code, out):
    kind = case.fixture
    cmd = case.action.split()[0]
    after = cli._files(root)
    same = before == after
    if code != case.exit or any(after.get(k) != data for k, data in before.items()):
        return False
    if cmd == "regression":
        loss = int(kind == "blanket-change")
        return (
            same
            and out["cases"] == 3
            and out["fixed"] == 2
            and out["regressed"] == loss
            and out["status"] == ("failed" if loss else "inconclusive")
            and out["exitCode"] == code
            and dict(count=3, reason="simulated") in out["issues"]
        )
    if code:
        tag, detail = _DENIALS[cmd]
        return same and out["code"] == tag and detail in out["error"]
    if cmd == "results":
        expected = {
            "lm": {"acc,none": 0.35},
            "repeat": {"right": 0.075},
            "latency": {"score": 2.0},
            "generation": {"exact_match,first": 0.65, "exact_match,digits": 0.0},
        }[kind]
        rows = out["results"]
        return (
            same
            and len(rows) == len(expected)
            and all(
                row["questions"] == row["scored"] == 40
                and row["repeats"] == (3 if kind == "repeat" else 1)
                for row in rows
            )
            and {r["metric"]: r["average"] for r in rows} == expected
        )
    if cmd == "comparisons":
        (record,) = out
        return same and _compare(root, kind, record)
    if cmd == "compare":
        return not same and _compare(root, kind, out)
    if case.group == "training":
        return same == (cmd != "curves") and _series(root, kind, out, cmd)
    if cmd == "split":
        (folder,) = (root / "uploads").glob("split-*")
        parts = {p: cli._read(folder / f"{p}.jsonl") for p in cli._PARTS}
        return (
            out["format"] == "ShareGPT"
            and out["rows"]
            == dict(train=30, practice=15, test=15)
            == {p: len(v) for p, v in parts.items()}
            and {
                (r["messages"][0]["content"], r["response"])
                for rows in parts.values()
                for r in rows
            }
            == {(f"Question {i}", "test") for i in range(60)}
        )
    if cmd == "check":
        return (
            same
            and out["rows"] == dict(train=220, practice=40, test=40)
            and not any(out["ignored"].values())
        )
    if cmd == "sample":
        return out["folder"] == "scratch" and after == {
            Path("scratch") / f"{p}.jsonl": (_ROOT / _FILES[p + ".jsonl"]).read_bytes()
            for p in cli._PARTS
        }
    if cmd == "settings":
        ranges = {opt["name"]: (opt.get("min"), opt.get("max")) for opt in out}
        return (
            same
            and ranges["epochs"] == (0.001, 1000)
            and ranges["maxSteps"] == (1, 10000000)
        )
    if cmd == "computers":
        return same and out == [dict(name="lab", host="me@lab")]
    if cmd == "servers":
        (server,) = out
        return (
            same
            and server["address"] == "https://gpu.example.org/v1"
            and server["models"] == ["team/model"]
        )
    if cmd == "notify":
        return (
            out["level"] == "success"
            and out["title"] == "Finished"
            and out["body"] == "Ready"
            and out["source"] == "local"
            and _read(root / ".yoomi/notifications.json")["items"] == [out]
        )
    if cmd == "models":
        return (
            out["name"] == "local/base"
            and out["ready"] is True
            and _read(root / ".yoomi/models/added.json")
            == {"local/base@" + out["revision"]: dict(folder=str(root / "base"))}
        )
    return False


def evaluate(choices):
    """Require a complete vector before any execution. Never run a model string."""
    cases = _cases()
    menu = _catalog()
    if (
        not isinstance(choices, dict)
        or choices.keys() != cases.keys()
        or any(type(c) is not str or c not in menu for c in choices.values())
    ):
        raise ValueError("Supply one supported command per P44 request.")
    assets = _assets()
    records = {}
    for key, case in cases.items():
        cmd = case.action.split()[0]
        row = records[key] = dict(
            group=case.group,
            source=case.source,
            expected=cmd,
            prediction=choices[key],
            passed=False,
            stage="routing",
            expectedExit=case.exit,
            exitCode=None,
        )
        if choices[key] != cmd:
            continue
        with tempfile.TemporaryDirectory(prefix="yoomi-ind44-") as tmp:
            root = Path(tmp).resolve()
            _prepare(root, case, assets)
            before = cli._files(root)
            code, out = _launch(root, case.action)
            row.update(stage="verification", exitCode=code)
            try:
                verified = _verify(root, case, before, code, out)
            except (LookupError, OSError, TypeError, ValueError):
                verified = False
            if verified:
                row.update(stage="passed", passed=True)
    return records
