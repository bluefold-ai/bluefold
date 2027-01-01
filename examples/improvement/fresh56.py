"""One-shot CLI workflows derived from additional integration tests.

The fixed fixtures and checks are independent of the submission. The predictor
sees only the synthetic English request and an opaque identifier. Only the
registered action can execute, in a fresh, isolated offline project.
"""

import json
import shutil
import tempfile
from pathlib import Path

from . import workflow_panel52 as previous
from .cli_discovery import _catalog, _read
from .workflow_panel52 import _Case, _launch, _metadata, cli

_PASSES = "tests/engine/test_passes.py::"
_PARTS = "tests/engine/test_parts.py::"
_CHIP = "tests/engine/test_chip_and_thinking.py::"
_TRAINERS = "tests/test_trainers.py::"
_SERVERS = "tests/test_servers.py::"
_COMPARE = "tests/engine/test_compare.py::"
_GATE = "tests/test_regression_cli.py::"
_JOB = "new --train train.jsonl --practice practice.jsonl --model-dir local"
_GUARD = "regression --baseline left --candidate right"
_CASES = (
    _Case(
        "automatic-passes",
        "auto-epochs",
        _PASSES + "test_the_number_of_rows_decides",
        "Build a TRL training directory on the CPU for my eighty examples. Let the program decide how often to cycle through the data.",
        _JOB + " --tool trl --device cpu",
    ),
    _Case(
        "automatic-passes",
        "half-epoch",
        _PASSES + "test_a_given_number_counts",
        "Use my local checkpoint to prepare an unstarted job that will see just half a pass through the training examples.",
        _JOB + " --tool trl --device cpu --epochs 0.5",
    ),
    _Case(
        "automatic-passes",
        "epoch-rule",
        _PASSES + "test_the_rule_is_said_wherever_it_can_be_set",
        "Where can I read the default rule for the number of passes in supervised TRL, before preparing any training files?",
        "settings --tool trl --method sft",
    ),
    _Case(
        "adapter-parameters",
        "factory",
        _TRAINERS + "test_a_job_holds_everything_it_needs",
        "Assemble the LlamaFactory experiment files for an NVIDIA worker. Set the adapter rank to eight, with two examples in a batch.",
        _JOB
        + " --tool llamafactory --device cuda --lora-r 8 --batch 2 --learning-rate 0.003 --max-steps 10",
    ),
    _Case(
        "platform-restriction",
        "metal-unsloth",
        _TRAINERS + "test_unsloth_jobs_are_for_another_computer",
        "Try to create an Unsloth experiment folder for Metal and surface any platform restrictions at preparation time.",
        _JOB + " --tool unsloth --device metal",
        1,
        "bad_input",
        "NVIDIA",
    ),
    _Case(
        "mixed-encodings",
        "mixed-chat",
        _PARTS + "test_rows_are_read_from_json_lines_and_csv",
        "Can this two-turn JSONL practice set and the training CSV be read together as they stand? Validate both without writing a job.",
        "check --train prompts.csv --practice conversations.jsonl",
    ),
    _Case(
        "answer-group-size",
        "serial-only",
        "tests/engine/test_answers_in_groups.py::test_the_setting",
        "Find the allowed range for concurrent answers when using MLX-LM with supervised fine-tuning.",
        "settings --tool mlx-lm --method sft",
    ),
    _Case(
        "stopped-remotely",
        "remote-exit-code",
        _CHIP + "test_a_run_that_was_stopped_elsewhere",
        "My remote worker returned the project job directory with an exit receipt of 143. Record this outcome against our local job.",
        "import --job returned",
    ),
    _Case(
        "catalog-card",
        "gym-card",
        _PARTS + "test_the_list_covers_the_whole_job",
        "Look up the installation and integration notes for NeMo Gym in Yoomi's software catalog.",
        "tools show nemo-gym",
    ),
    _Case(
        "private-registry",
        "key-env",
        _SERVERS + "test_reject_arbitrary_key_names",
        "Try saving this HTTPS inference endpoint using a key variable outside the permitted namespace. Explain the configuration error.",
        "servers add Atlas --base-url https://gpu.example.org/v1 --model sample --key-env SECRET",
        1,
        "bad_input",
        "YOOMI_GPU_",
    ),
    _Case(
        "private-registry",
        "registered-profile",
        _SERVERS + "test_remote_profile_discovery_is_local",
        "Find the default planning model for the Lab connection from local configuration alone, without sending it a prompt.",
        "agents models gpu-123456789abc",
    ),
    _Case(
        "custom-planners",
        "custom-agent",
        "tests/test_agents.py::test_agents_of_your_own",
        "Our team added a custom planner named Mine. Show the whole assistant inventory so I can confirm the entry is present.",
        "agents list",
    ),
    _Case(
        "notification-stream",
        "second-item",
        "tests/test_notifications.py::test_feed_changes_preserve_read_dismissal_and_local_messages",
        "Post a project completion message to the shared inbox, leaving earlier local messages in place.",
        "notify Project Complete.",
    ),
    _Case(
        "mixed-coverage",
        "partial-overlap",
        _COMPARE + "test_questions_in_one_file_only",
        "The two score exports cover slightly different question sets. Count how many can actually be paired and how many appear on just one side.",
        "compare left.jsonl right.jsonl",
    ),
    _Case(
        "mixed-coverage",
        "group-units",
        _COMPARE + "test_repeats_are_averaged_and_groups_count_once",
        "Measure progress between releases by customer. There are ten questions for each customer and each customer should count once.",
        "compare before.jsonl after.jsonl",
    ),
    _Case(
        "yes-no-scoring",
        "response-vs-match",
        _COMPARE + "test_a_right_answer_of_yes_or_no_is_not_the_verdict",
        "In the old and updated yes/no answer dumps, how many matches did we gain? Use the match flags, not the yes/no answer keys.",
        "compare old.json new.json",
    ),
    _Case(
        "policy-limits",
        "policy-file",
        _GATE + "test_limits_in_toml_and_flags_match_and_compose",
        "Check the agent trace candidate against our CI budget policy and a separate per-success cost cap. Is the change allowed?",
        _GUARD + " --policy gate.toml --max-cost-per-pass 0.25",
    ),
    _Case(
        "policy-limits",
        "private-failure",
        _GATE + "test_private_case_ids_only_in_opted_in_stdout",
        "Block the pull request if the assistant has broken previously passing tasks. Include their IDs only on my terminal, keeping the Markdown report anonymous.",
        _GUARD + " --show-case-ids --markdown review.md",
        1,
    ),
    _Case(
        "foreign-metrics",
        "llama-callback",
        _PARTS + "test_llamafactory_log",
        "Add the LlamaFactory callback history from our other environment as a project entry with the recorded elapsed times.",
        "import --metrics trainer_log.jsonl --name factory",
    ),
    _Case(
        "foreign-metrics",
        "swift-callback",
        _PARTS + "test_swift_log",
        "Register the ms-swift training output as a separate job in this project. We only have the metrics, no adapter.",
        "import --metrics logging.jsonl --name swift",
    ),
    _Case(
        "trainer-snapshots",
        "checkpoint-series",
        "tests/test_logs.py::test_a_table_and_every_checkpoint_of_a_trainer",
        "Display the continuous loss series across both checkpoint directories, counting repeated earlier steps just once. Leave the project unchanged.",
        "log checkpoints",
    ),
    _Case(
        "broken-training-store",
        "invalid-db",
        "tests/test_logs.py::test_what_is_no_log_is_said_plainly",
        "Read the saved training curves from this damaged experiment database and tell me if the file is unreadable.",
        "log broken.db",
        1,
        "bad_input",
        "could not be read",
    ),
)


def _cases():
    cases = {"ind56-" + previous._digest(c.request)[:16]: c for c in _CASES}
    if len(cases) != len(_CASES):
        raise ValueError("Duplicate independent prompt.")
    return dict(sorted(cases.items()))


def public_metadata():
    return [
        _metadata(k, c.family, c.source, c.fixture, c.action)
        for k, c in _cases().items()
    ]


def requests():
    return [dict(id=k, input=c.request) for k, c in _cases().items()]


def _prepare(root, kind):
    home = root / ".yoomi"
    home.mkdir()
    if kind in {
        "auto-epochs",
        "half-epoch",
        "factory",
        "metal-unsloth",
        "remote-exit-code",
    }:
        if kind == "remote-exit-code":
            previous._job(root, "timed")
            remote = shutil.copytree(root / "runs/run-0001", root / "returned")
            (remote / "out").mkdir()
            (remote / "out/exit.json").write_text(
                '{"started":1,"ended":2,"exitCode":143}'
            )
        else:
            previous._job(root, "portable")
            if kind == "auto-epochs":
                cli._jsonl(
                    root / "train.jsonl",
                    (dict(prompt=f"train {i}", response="a") for i in range(80)),
                )
    elif kind == "mixed-chat":
        (root / "prompts.csv").write_text("id,prompt,response\n7,Hello?,Yes\n")
        cli._jsonl(
            root / "conversations.jsonl",
            [
                dict(
                    messages=[
                        dict(role=r, content=t)
                        for r, t in zip(
                            ["user", "assistant"] * 2,
                            ["Hi", "Yo", "Ok", "Bye"],
                            strict=True,
                        )
                    ]
                )
            ],
        )
    elif kind == "custom-agent":
        (home / "agents.json").write_text(
            json.dumps(dict(mine=dict(name="Mine", command=["offline-only"])))
        )
    elif kind == "registered-profile":
        profile = dict(
            name="Lab", address="https://lab.example.org/openai/v1", model="lab-model"
        )
        (home / "model-servers.json").write_text(
            json.dumps({"gpu-123456789abc": profile})
        )
    elif kind == "second-item":
        previous._setup(root, "notify Earlier Arrived")
    elif kind == "partial-overlap":
        for file, entries in [("left", range(50)), ("right", range(5, 60))]:
            cli._jsonl(
                root / f"{file}.jsonl",
                (dict(id=str(i), correct=file == "right" and i < 20) for i in entries),
            )
    elif kind == "group-units":
        for file in ("before", "after"):
            cli._jsonl(
                root / f"{file}.jsonl",
                (
                    dict(
                        id=str(i),
                        correct=file == "after" and i < 60,
                        group=str(i // 10),
                    )
                    for i in range(400)
                ),
            )
    elif kind == "response-vs-match":
        for file, good in [("old", 0), ("new", 20)]:
            (root / f"{file}.json").write_text(
                json.dumps(
                    [
                        dict(
                            id=str(i),
                            question=f"q{i}",
                            right="yes" if i % 2 else "no",
                            response="x",
                            matches=i < good,
                        )
                        for i in range(40)
                    ]
                )
            )
    elif kind in {"policy-file", "private-failure"}:
        task = dict(
            id="PRIVATE_CASE",
            prompt="PRIVATE_INPUT",
            expected="ok",
            response="ok",
            durationMs=100,
            costUsd=0.25,
            inputTokens=9,
            outputTokens=3,
            verdict="pass",
            check=dict(id="PRIVATE_CHECK", kind="reply", fingerprint="PRIVATE_RULE"),
        )
        cli._jsonl(root / "left", [task])
        cli._jsonl(
            root / "right",
            [
                task
                if kind == "policy-file"
                else dict(task, response="PRIVATE_FAILED", verdict="fail")
            ],
        )
        if kind == "policy-file":
            (root / "gate.toml").write_text(
                "require_checks = true\nmin_pass_rate = 100\ndeadline_ms = 100\nbudget_usd = 0.25\nmax_p95_ms = 100\nmax_tokens_per_pass = 12\n"
            )
    elif kind == "llama-callback":
        cli._jsonl(
            root / "trainer_log.jsonl",
            [
                dict(
                    current_steps=5,
                    total_steps=10,
                    loss=2.5,
                    elapsed_time="0:01:05",
                    total_tokens=900,
                ),
                dict(
                    current_steps=10,
                    total_steps=10,
                    eval_loss=1.5,
                    elapsed_time="1 day, 0:00:01",
                ),
            ],
        )
    elif kind == "swift-callback":
        cli._jsonl(
            root / "logging.jsonl",
            [
                {
                    "loss": 2.5,
                    "grad_norm": 1.0,
                    "global_step/max_steps": "1/10",
                    "elapsed_time": "1m 5s",
                    "memory(GiB)": 3.2,
                },
                {
                    "eval_loss": 1.5,
                    "global_step/max_steps": "10/10",
                    "elapsed_time": "1d 0h 0m 1s",
                },
            ],
        )
    elif kind == "checkpoint-series":
        for steps in (10, 20):
            folder = root / f"checkpoints/checkpoint-{steps}"
            folder.mkdir(parents=True)
            (folder / "trainer_state.json").write_text(
                json.dumps(
                    dict(
                        log_history=[
                            dict(step=s, loss=1 / s) for s in range(1, steps + 1)
                        ]
                    )
                )
            )
    elif kind == "invalid-db":
        (root / "broken.db").write_text("this is no database")


def _verify(root, case, before, code, out):
    if code != case.exit:
        return False
    after = cli._files(root)
    changed = {p for p in before.keys() | after.keys() if before.get(p) != after.get(p)}
    kind = case.fixture
    if kind == "private-failure":
        report = Path("review.md")
        return (
            changed == {report}
            and b"PRIVATE" not in after[report]
            and b"FAILED" in after[report]
            and out["exitCode"] == code
            and out["status"] == "failed"
            and out["issues"]
            == [dict(reason="regressed", count=1, caseIds=["PRIVATE_CASE"])]
        )
    if code:
        return not changed and case.reason in out["error"] and out["code"] == case.error
    if kind == "second-item":
        path = Path(".yoomi/notifications.json")
        return (
            changed == {path}
            and out["title"] == "Project"
            and out["source"] == "local"
            and out["body"] == "Complete."
            and out["read"] is False
            and json.loads(after[path])["items"]
            == [out, *json.loads(before[path])["items"]]
        )
    if kind == "remote-exit-code":
        status = _read(root / "runs/run-0001/status.json")
        event = cli._read(root / "history.jsonl")[-1]
        return (
            changed
            == {
                Path("history.jsonl"),
                Path("runs/run-0001/status.json"),
                Path("runs/run-0001/metrics.jsonl"),
                Path("runs/run-0001/out/exit.json"),
            }
            and after[Path("history.jsonl")].startswith(before[Path("history.jsonl")])
            and status["endedBy"] == event["endedBy"] == "killed"
            and status["exitCode"] == 143
            and out["run"] == event["run"] == "run-0001"
            and out["state"] == status["state"] == "failed"
        )
    if changed.intersection(before):
        return False
    folder = root / "runs/run-0001"
    if kind in {"auto-epochs", "half-epoch", "factory"}:
        (event,) = cli._read(root / "history.jsonl")
        settings = event["settings"]
        job = _read(folder / "job.json")
        if not (
            out["created"] is True
            and event["event"] == "created"
            and out["run"] == event["run"] == "run-0001"
            and Path(out["folder"]) == folder
            and (folder / "run.sh").is_file()
            and not (folder / "out").exists()
            and settings["maxSteps"] == job["limits"]["maxSteps"]
        ):
            return False
        if kind == "factory":
            return (
                out["device"] == "cuda"
                and job["tool"]["id"] == "llamafactory"
                and (folder / "train.py").is_file()
                and settings["batch"] == 2
                and settings["loraR"] == 8
                and settings["learningRate"] == 0.003
                and settings["maxSteps"] == 10
            )
        n, passes, steps = (80, 10, 200) if kind == "auto-epochs" else (40, 0.5, 5)
        return (
            job["tool"]["id"] == "trl"
            and out["device"] == "cpu"
            and job["epochs"] == settings["epochs"] == passes
            and settings["maxSteps"] == steps
            and len(cli._read(folder / "data/train.jsonl")) == n
        )
    if kind in {"llama-callback", "swift-callback"}:
        src = "trainer_log.jsonl" if kind == "llama-callback" else "logging.jsonl"
        a, b = cli._read(folder / "metrics.jsonl")
        status = _read(folder / "status.json")
        return (
            out["state"] == status["state"] == "finished"
            and out["run"] == "run-0001"
            and out["metricsFrom"].endswith(src)
            and out["step"] == b["step"] == 10
            and a["loss"] == 2.5
            and a["seconds"] == 65
            and b["evalLoss"] == 1.5
            and b["seconds"] == 86401
            and (folder / f"given-{src}").read_bytes() == before[Path(src)]
            and (a["tokens"] == 900 if kind == "llama-callback" else a["memory"] == 3.2)
        )
    if kind in {"group-units", "partial-overlap", "response-vs-match"}:
        n, better, unit = {
            "group-units": (40, 6, "groups"),
            "partial-overlap": (45, 15, "questions"),
            "response-vs-match": (40, 20, "questions"),
        }[kind]
        (event,) = cli._read(root / "history.jsonl")
        folder = root / "comparisons" / event["id"]
        saved = _read(folder / "result.json")
        if not (
            out["id"] == saved["id"] == event["id"]
            and out["counted"] == unit
            and out["questions"] == saved["questions"] == n
            and out["better"] == saved["better"] == better
            and out["worse"] == 0
            and out["verdict"] == "better"
        ):
            return False
        if kind == "response-vs-match":
            return cli._read(folder / "changed.jsonl")[1]["right"] == "yes"
        if kind == "partial-overlap":
            return out["leftOut"] == dict(onlyOld=5, onlyNew=10, noScore=0)
        return True
    if kind == "registered-profile":
        target = Path(".yoomi/agent-choices.json")
        return (
            changed == {target, target.with_suffix(".lock")}
            and out["usual"] == "lab-model"
            and json.loads(after[target])["gpu-123456789abc"]["models"] == out["models"]
            and [v["id"] for v in out["models"]] == ["lab-model"]
        )
    if changed:
        return False
    if kind == "policy-file":
        return (
            out["status"] == "passed"
            and out["exitCode"] == 0
            and out["policy"]["require_checks"] is True
            and out["after"]["costPerPass"] == 0.25
            and out["after"]["tokensPerPass"] == 12
            and "PRIVATE" not in json.dumps(out)
        )
    if kind == "custom-agent":
        return any(
            r["id"] == "mine" and r["name"] == "Mine" and r["program"] == "offline-only"
            for r in out
        )
    if kind == "mixed-chat":
        return out["rows"] == dict(test=0, train=1, practice=1) and not any(
            out["ignored"].values()
        )
    if kind == "gym-card":
        return (
            out["id"] == "nemo-gym"
            and out["label"] == "Reads its results"
            and "NeMo Evaluator" in out["note"]
        )
    if kind == "epoch-rule":
        return any(
            r["name"] == "epochs"
            and r["default"] is None
            and "800 rows" in r["text"]
            and "pairs" in r["text"]
            for r in out
        )
    if kind == "serial-only":
        return any(
            r["name"] == "answersAtOnce" and r["default"] == r["min"] == r["max"] == 1
            for r in out
        )
    if kind == "checkpoint-series":
        return out["series"] == {
            "loss": {"checkpoints": [[i, 1 / i] for i in range(1, 21)]}
        }
    return False


def evaluate(choices):
    """Reject malformed submissions before any setup. Wrong routes never execute."""
    cases = _cases()
    labels = _catalog()
    if (
        not isinstance(choices, dict)
        or choices.keys() != cases.keys()
        or any(type(v) is not str or v not in labels for v in choices.values())
    ):
        raise ValueError("Require one supported command per P56 request.")
    records = {}
    for meta in public_metadata():
        key = meta["id"]
        c = cases[key]
        expected = c.action.split()[0]
        row = records[key] = dict(
            group=meta["family"],
            family=meta["family"],
            source=c.source,
            workflow=meta["workflow"],
            expected=expected,
            prediction=choices[key],
            passed=False,
            stage="routing",
            exitCode=None,
            expectedExit=c.exit,
        )
        if choices[key] != expected:
            continue
        with tempfile.TemporaryDirectory(prefix="yoomi-ind56-") as tmp:
            root = Path(tmp).resolve()
            _prepare(root, c.fixture)
            before = cli._files(root)
            code, out = _launch(root, c.action)
            row.update(exitCode=code, stage="verification")
            try:
                if _verify(root, c, before, code, out):
                    row.update(passed=True, stage="passed")
            except (LookupError, TypeError, ValueError, AttributeError, OSError):
                pass
    return records
