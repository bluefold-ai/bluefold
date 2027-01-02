"""Public selection pool for coverage experiments on the CLI Assistant.

Each prompt is authored against one test or documented CLI operation. A
source family stays entirely on one side. The actions are fixed by the
fixture, never derived from a prediction or interpolated into a shell.
"""

import json
import shutil
import tempfile
from pathlib import Path
from typing import NamedTuple

from . import workflow_panel52 as panel
from .cli_discovery import _read


class _Seed(NamedTuple):
    fixture: str
    source: str
    text: str
    action: str
    error: str = ""
    reason: str = ""


_RUN = "tests/engine/test_runs.py::"
_CHANGE = "tests/engine/test_changes_later.py::"
_TOOLS = "tests/engine/test_tools_and_models.py::"
_CATALOG = "tests/test_catalog.py::"
_CREATE = panel._FILES + " --tool trl --device cpu"
_MLX = panel._FILES + " --test test.jsonl --tool mlx-lm --device metal"
_TRAIN = (
    _Seed(
        "portable",
        _CHANGE + "test_test_questions_come_later",
        "Set up a CPU fine-tuning workspace using the training and practice sets today. We'll supply the exam next week.",
        _CREATE + " --note later",
    ),
    _Seed(
        "no-weights",
        _RUN + "test_a_model_without_weights_is_refused",
        "Prepare a training job against this model folder. I suspect the weight file is missing so explain any refusal.",
        panel._TRL,
        "bad_input",
        "safetensors",
    ),
    _Seed(
        "portable",
        "yoomi new --help#--max-steps",
        "Stage a four-step supervised trial using our three local datasets. Leave it ready for a later launch.",
        panel._TRL + " --max-steps 4",
    ),
    _Seed(
        "portable",
        _TOOLS + "test_time_limit",
        "Create a job directory for a two-thousand-step run with a strict three minute cutoff. Don't start training yet.",
        panel._TRL + " --max-steps 2000 --time-limit-minutes 3",
    ),
    _Seed(
        "incomplete-adapter",
        "yoomi import --help#--adapter",
        "An outside trainer returned only a configuration file. Try to register its incomplete adapter and explain which weights are absent.",
        "import --adapter adapter",
        "not_found",
        "adapter_model",
    ),
    _Seed(
        "metrics",
        "yoomi import --help#--metrics",
        "Bring my LlamaFactory training history into the project as a saved run so I can refer to it later.",
        "import --metrics trainer_log.jsonl",
    ),
    _Seed(
        "metric-adapter",
        "yoomi import --help#--name",
        "Save this external adapter and its training log together under one experiment with the note demo.",
        "import --metrics trainer_log.jsonl --adapter adapter --name demo",
    ),
    _Seed(
        "orphan",
        "yoomi import --help#--answers",
        "Attach a file of externally produced answers to this empty project and tell me if its question set is missing.",
        "import --answers preds.jsonl",
        "bad_input",
        "no questions yet",
    ),
    _Seed(
        "empty",
        _CATALOG + "test_every_tool_says_what_bluefold_does_with_it",
        "Which packages in the software catalog are for tracking learning curves? Include their licences.",
        "tools list --kind watch",
    ),
    _Seed(
        "empty",
        _CATALOG + "test_every_tool_says_what_bluefold_does_with_it",
        "Filter the dependency directory to programs that handle dataset annotation or preparation.",
        "tools list --kind data",
    ),
    _Seed(
        "empty",
        _TOOLS + "test_can_it_run_here",
        "I need a list of training frameworks and whether each can run on this computer.",
        "tools list --kind train",
    ),
    _Seed(
        "empty",
        _CATALOG + "test_every_tool_says_what_bluefold_does_with_it",
        "Show the inventory of evaluation software with the available testing frameworks, without scoring my model.",
        "tools list --kind evaluate",
    ),
    _Seed(
        "portable",
        _TOOLS + "test_a_folder_without_a_revision_gets_one_and_is_watched",
        "Add the local base weights directory to my model library and assign it a revision without downloading anything.",
        "models add local",
    ),
    _Seed(
        "empty",
        "yoomi settings --help#--tool",
        "Give me the adjustable hyperparameters and allowed ranges for TRL supervised fine-tuning.",
        "settings --tool trl --method sft",
    ),
    _Seed(
        "metrics",
        "yoomi log --help#path",
        "Read the per-step loss sequence directly from the LlamaFactory log and leave the project history untouched.",
        "log trainer_log.jsonl",
    ),
    _Seed(
        "portable",
        "yoomi split --help#--method",
        "Divide my single file of forty question and answer examples into three partitions for supervised learning.",
        "split train.jsonl --method sft",
    ),
    _Seed(
        "prepared",
        _CHANGE + "test_test_questions_come_later",
        "The reserved exam arrived after job preparation. Assign its thirty questions to the existing run.",
        "set-test run-0001 --test test.jsonl",
    ),
    _Seed(
        "empty",
        "yoomi tasks --help#list",
        "What installations, downloads or answer-generation jobs are active on this laptop right now?",
        "tasks list",
    ),
    _Seed(
        "prepared",
        "yoomi runs --help",
        "Bring up the local experiment inventory with the identifiers of all previously prepared jobs.",
        "runs",
    ),
    _Seed(
        "portable",
        "yoomi check --help#--test",
        "Count the rows in each of my three partitions and flag ignored columns. Leave the training directory uncreated.",
        "check --train train.jsonl --practice practice.jsonl --test test.jsonl",
    ),
)
_DEV = (
    _Seed(
        "portable",
        _TOOLS + "test_mlx_uses_every_row_for_every_batch",
        "Build an MLX job for a single epoch on Metal with batches of sixteen, including the final short batch.",
        _MLX + " --batch 16 --epochs 1",
    ),
    _Seed(
        "abandoned",
        _CHANGE + "test_a_crash_while_a_run_is_made_leaves_the_next_one_alone",
        "An abandoned directory occupies the first slot. Allocate a separate tagged job using the local data, preserving that folder.",
        panel._TRL + " --tag replacement",
    ),
    _Seed(
        "portable",
        _TOOLS + "test_settings_are_one_list",
        "Try to prepare the TRL experiment with a batch size of zero. Refuse the invalid recipe before scheduling work.",
        panel._TRL + " --batch 0",
        "bad_input",
        "batch must be between",
    ),
    _Seed(
        "instruction",
        "yoomi new --help#--system-file",
        "Package my examples as a training run with the global instruction read from our policy text file. Keep the original data as supplied.",
        panel._TRL + " --system-file policy.txt",
    ),
    _Seed(
        "returned",
        "yoomi import --help#--job",
        "The remote trainer exited with code one. Record this returned job's output files against its original project entry.",
        "import --job returned",
    ),
    _Seed(
        "foreign",
        "yoomi import --help#--job",
        "Recover an off-site training result from a copied job whose project identity has been lost. Explain whether its provenance is verifiable.",
        "import --job returned",
        "not_found",
        "not made in this project",
    ),
    _Seed(
        "answered",
        _CHANGE + "test_an_import_does_not_get_in_the_way",
        "Score an outside system's saved replies against our latest practice set and give that system its own entry.",
        "import --answers preds.jsonl",
    ),
    _Seed(
        "answered",
        _CHANGE + "test_an_import_does_not_get_in_the_way",
        "My colleague has already computed the predictions. Record them under run 0001 rather than generating another set.",
        "import --to run-0001 --answers preds.jsonl",
    ),
    _Seed(
        "empty",
        "yoomi tools --help#show",
        "Find the W&B package entry and tell me what it does with my measurements and what its license says.",
        "tools show wandb",
    ),
    _Seed(
        "empty",
        "yoomi tools --help#show",
        "Look up the supported methods, hardware requirements and installation status for Hugging Face TRL.",
        "tools show trl",
    ),
    _Seed(
        "empty",
        "yoomi tools --help#--version",
        "Clean up just version 20 of the TRL dependency if it exists. Leave other versions alone.",
        "tools remove trl --version 20",
        "not_installed",
        "not installed",
    ),
    _Seed(
        "empty",
        _TOOLS + "test_every_error_is_plain",
        "Try to install the verl training framework locally and report the unsupported operation.",
        "tools install verl",
        "not_supported",
        "does not install verl",
    ),
    _Seed(
        "portable",
        _TOOLS + "test_a_folder_name_becomes_a_name_the_libraries_accept",
        "Register these offline weights using a model alias containing consecutive dashes. Check that invalid names are rejected.",
        "models add local --as a--b",
        "bad_input",
        "model name",
    ),
    _Seed(
        "empty",
        _TOOLS + "test_every_error_is_plain",
        "Cancel the background dependency installation identified by task-77 even if it has disappeared from the queue.",
        "tasks cancel task-77",
        "not_found",
        "No task called task-77",
    ),
    _Seed(
        "empty",
        "yoomi servers --help#--base-url",
        "Save the address of a compatible remote inference API under the name lab without contacting the provider.",
        "servers add lab --base-url https://example.org/v1 --model small",
    ),
    _Seed(
        "prepared",
        "yoomi watch --help#--once",
        "Give me one snapshot of the pending training job and whatever metrics it has so far.",
        "watch run-0001 --once",
    ),
    _Seed(
        "empty",
        "yoomi sample --help#folder",
        "Populate the lesson directory with the built-in tutorial files. Do not initiate a training run.",
        "sample lesson",
    ),
    _Seed(
        "prepared",
        "yoomi stop --help",
        "Attempt to cancel training for job 0001 before it has even started and surface its status.",
        "stop run-0001",
        "not_ready",
        "has not started",
    ),
    _Seed(
        "prepared",
        _RUN + "test_from_files_to_test_answers",
        "Unlock final evaluation questions for the pending checkpoint. Explain why access may still be unavailable.",
        "release run-0001",
        "not_ready",
        "not finished training",
    ),
    _Seed(
        "empty",
        _TOOLS + "test_every_error_is_plain",
        "I need the supported configuration knobs for GRPO with TRL, or an explanation if that method is unavailable.",
        "settings --tool trl --method grpo",
        "not_supported",
        "choose from",
    ),
)


def _cases():
    result = {}
    for split, rows in (("train", _TRAIN), ("dev", _DEV)):
        for row in rows:
            key = "pool56-" + panel._digest(row.text)[:16]
            if key in result:
                raise ValueError("Duplicate coverage request.")
            result[key] = (split, row)
    return result


def pool():
    """Metadata is public. Verification is deferred until IDs have been selected."""
    return [
        dict(
            panel._metadata(k, case.source, case.source, case.fixture, case.action),
            split=split,
            input=case.text,
            expected=case.action.split()[0],
        )
        for k, (split, case) in _cases().items()
    ]


def _setup(root, kind):
    (root / ".yoomi").mkdir()
    if kind in {"empty", "orphan", "metrics", "incomplete-adapter", "metric-adapter"}:
        if kind == "orphan":
            panel.cli._jsonl(root / "preds.jsonl", [dict(id="1", response="yes")])
        if kind in {"incomplete-adapter", "metric-adapter"}:
            folder = root / "adapter"
            folder.mkdir()
            (folder / "adapter_config.json").write_text(
                '{"base_model_name_or_path":"local/dummy"}'
            )
            if kind == "metric-adapter":
                (folder / "adapter_model.safetensors").write_bytes(b"weights")
        if kind in {"metrics", "metric-adapter"}:
            panel.cli._jsonl(
                root / "trainer_log.jsonl",
                [
                    dict(
                        current_steps=i,
                        total_steps=4,
                        loss=4 - i,
                        elapsed_time="0:00:01",
                    )
                    for i in range(1, 5)
                ],
            )
        return
    panel._job(root, "portable")
    job = root / "runs/run-0001"
    if kind == "no-weights":
        (root / "local/model.safetensors").unlink()
    elif kind == "abandoned":
        (job / "data").mkdir(parents=True)
        (job / "data/marker").write_text("preserve me")
    elif kind == "instruction":
        (root / "policy.txt").write_text("Use compact responses.")
    elif kind in {"prepared", "answered", "returned", "foreign"}:
        panel._setup(root, _CREATE)
        if kind == "answered":
            prompts = panel.cli._read(job / "questions/practice.jsonl")
            panel.cli._jsonl(
                root / "preds.jsonl",
                [dict(id=r["id"], response="yes") for r in prompts],
            )
        elif kind in {"returned", "foreign"}:
            remote = shutil.copytree(job, root / "returned")
            (remote / "out").mkdir()
            (remote / "out/started").write_text("1700000000")
            (remote / "out/exit.json").write_text(
                json.dumps(dict(exitCode=1, started=1700000000, ended=1700000060))
            )
            if kind == "foreign":
                (remote / "job.json").write_text("{}")
    elif kind != "portable":
        raise ValueError("Unknown CLI coverage fixture.")


def _created(root, case, out):
    run = "run-0002" if case.fixture == "abandoned" else "run-0001"
    job = root / "runs" / run
    recipe = _read(job / "job.json")
    event = panel.cli._read(root / "history.jsonl")[-1]
    args = case.action.split()
    if not (
        out["created"] is True
        and out["run"] == event["run"] == run
        and event["event"] == "created"
        and recipe["jobId"] == event["jobId"]
        and recipe["tool"]["id"] == args[args.index("--tool") + 1]
        and out["rows"]
        == event["rows"]
        == dict(train=40, practice=30, test=30 if "--test" in args else 0)
        and not (job / "out").exists()
        and not (job / "questions/test.jsonl").exists()
        and (job / "config.yaml").is_file()
        and (job / "run.sh").is_file()
    ):
        return False
    limits = recipe["limits"]
    if case.fixture == "abandoned":
        return out["tag"] == "replacement"
    if case.fixture == "instruction":
        return recipe["systemPrompt"] == (root / "policy.txt").read_text()
    if "--batch" in args:
        return limits["batch"] == 16 and limits["maxSteps"] == 3
    if "--max-steps" in args:
        return limits["maxSteps"] == int(
            args[args.index("--max-steps") + 1]
        ) and limits["timeLimitMinutes"] == (
            3 if "--time-limit-minutes" in args else None
        )
    return True


def _imported(root, case, out):
    event = panel.cli._read(root / "history.jsonl")[-1]
    run = out["run"]
    job = root / "runs" / run
    if run != event["run"]:
        return False
    if case.fixture == "answered":
        separate = "--to" not in case.action
        answers = out["answers"] if separate else out
        return (
            run == ("run-0002" if separate else "run-0001")
            and event["event"] == "answered"
            and answers["matches"] == event["matches"] == 30
            and len(panel.cli._read(job / "answers/practice.jsonl")) == 30
        )
    status = _read(job / "status.json")
    if (
        event["event"] != "ended"
        or out["state"] != event["state"]
        or out["state"] != status["state"]
    ):
        return False
    if case.fixture == "returned":
        return (
            out["state"] == "failed"
            and status["exitCode"] == 1
            and (job / "out/exit.json").read_bytes()
            == (root / "returned/out/exit.json").read_bytes()
        )
    if case.fixture == "metric-adapter":
        if (
            not out["adapter"]
            or (job / "out/adapter_model.safetensors").read_bytes() != b"weights"
        ):
            return False
    return (
        out["state"] == "finished"
        and out["step"] == 4
        and [r["step"] for r in panel.cli._read(job / "metrics.jsonl")] == [1, 2, 3, 4]
    )


def _check(root, case, before, code, out):
    after = panel.cli._files(root)
    changed = {k for k in before.keys() | after.keys() if before.get(k) != after.get(k)}
    if code != int(bool(case.error)):
        return False
    if code:
        return not changed and out["code"] == case.error and case.reason in out["error"]
    cmd, *args = case.action.split()
    history = Path("history.jsonl")
    if changed & (before.keys() - {history}) or not after.get(history, b"").startswith(
        before.get(history, b"")
    ):
        return False
    if cmd == "new":
        return _created(root, case, out)
    if cmd == "import":
        return _imported(root, case, out)
    if cmd == "models":
        return (
            out["name"] == "local/local"
            and out["ready"] is True
            and out["revision"] in (root / ".yoomi/models/added.json").read_text()
        )
    if cmd == "servers":
        server = _read(root / ".yoomi/model-servers.json")[out["id"]]
        return (
            server["model"] == "small"
            and server["name"] == "lab"
            and server["address"] == "https://example.org/v1"
        )
    if cmd == "set-test":
        event = panel.cli._read(root / history)[-1]
        return (
            out["rows"] == event["rows"] == 30
            and event["event"] == "test given"
            and (root / "data/tests" / (event["testSet"] + ".jsonl")).is_file()
        )
    if cmd in {"sample", "split"}:
        files = {k for k in changed if k.suffix == ".jsonl"}
        if len(files) != 3 or {p.stem for p in files} != {"train", "practice", "test"}:
            return False
        if cmd == "sample":
            return out["folder"] == "lesson" and all(
                p.parent == Path("lesson")
                and after[p] == Path(out["files"][p.stem]).read_bytes()
                for p in files
            )
        return (
            all((root / p) == Path(out["files"][p.stem]) for p in files)
            and sum(len(panel.cli._read(root / p)) for p in files) == 40
        )
    if changed:
        return False
    if cmd == "tools":
        if args[0] == "show":
            return out["id"] == args[-1] and bool(out["license"]) and bool(out["what"])
        required = {
            "watch": "tensorboard",
            "data": "argilla",
            "evaluate": "lm-eval",
            "train": "trl",
        }
        return required[args[-1]] in {r["id"] for r in out} and all(
            r["kind"] == args[-1] for r in out
        )
    if cmd == "log":
        return list(out["series"]["loss"].values()) == [
            [[1, 3], [2, 2], [3, 1], [4, 0]]
        ]
    if cmd == "runs":
        return [r["run"] for r in out] == ["run-0001"]
    if cmd == "watch":
        return out["status"]["state"] == "ready" and out["metrics"] == []
    if cmd == "check":
        return out["rows"] == dict(train=40, practice=30, test=30) and not any(
            out["ignored"].values()
        )
    if cmd == "settings":
        return {"maxSteps", "learningRate", "batch"} <= {r["name"] for r in out}
    return cmd == "tasks" and out == []


def verify(ids):
    """Run only selected public cases, each once in its own offline project."""
    keys = list(ids)
    cases = _cases()
    if not all(isinstance(k, str) and k in cases for k in keys) or len(
        set(keys)
    ) != len(keys):
        raise ValueError("Choose distinct IDs from the public pool.")
    rows = {r["id"]: r for r in pool()}
    result = {}
    for k in keys:
        _, case = cases[k]
        row = rows[k]
        with tempfile.TemporaryDirectory(prefix="yoomi-pool56-") as tmp:
            root = Path(tmp).resolve()
            _setup(root, case.fixture)
            before = panel.cli._files(root)
            code, out = panel._launch(root, case.action)
            try:
                ok = _check(root, case, before, code, out)
            except (LookupError, TypeError, ValueError, OSError):
                ok = False
            result[k] = dict(
                expected=row["expected"],
                prediction=row["expected"],
                passed=ok,
                stage="passed" if ok else "verification",
                exitCode=code,
                expectedExit=int(bool(case.error)),
                workflow=row["workflow"],
                source=row["source"],
                family=row["family"],
                group=row["family"],
            )
    return result
