"""P52. Independent CLI workflows reconstructed from repository integration tests.

The English requests are synthetic. The source unit is the named test, not the
entire file. Related branches of one scenario share a family (the scoring unit).
Only requests() exposes prompts. No model choice supplies flags or paths.

The history covers executable fixtures, including retired acceptance panels.
Text-only examples have no executable state and are checked separately in tests.
"""

import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import NamedTuple
from xml.etree import ElementTree

from . import (
    cli_acceptance43,
    cli_acceptance44,
    cli_acceptance45,
    cli_acceptance50,
    cli_workflows,
)
from . import cli_tasks as cli
from .cli_discovery import _catalog, _read


class _Case(NamedTuple):
    family: str
    fixture: str
    source: str
    request: str
    action: str
    exit: int = 0
    error: str = ""
    reason: str = ""


_RUNS = "tests/engine/test_runs.py::"
_LATER = "tests/engine/test_changes_later.py::"
_REPORTS = "tests/test_regression_reports.py::"
_PLAN = "tests/test_plan.py::test_it_reads_no_goal"
_FILES = "new --train train.jsonl --practice practice.jsonl --model-dir local"
_AXO = _FILES + " --test test.jsonl --tool axolotl"
_TRL = _FILES + " --test test.jsonl --tool trl --device cpu"
_TAG = _TRL + " --tag app-1"
_GATE = "regression --baseline ref --candidate next"
_REPORT = _GATE + " --markdown out/review.md --junit out/ci.xml"

_CASES = (
    _Case(
        "export-only",
        "portable",
        _RUNS + "test_axolotl_without_axolotl_is_not_checked",
        "Axolotl is absent on this laptop. Prepare the job directory from my local weights and three datasets so I can take it to an NVIDIA box.",
        _AXO,
    ),
    _Case(
        "export-only",
        "exported",
        _RUNS + "test_axolotl_without_axolotl_is_not_checked",
        "I have the exported Axolotl job in this project. Try to start its training here on the laptop.",
        "run run-0001",
        1,
        "not_supported",
        "only exported",
    ),
    _Case(
        "creation-retry",
        "tagged",
        _LATER + "test_one_tag_is_one_run",
        "The caller crashed after submitting the job definition and the training file is gone. Retry creation with the original tag without allocating a second directory.",
        _TAG,
    ),
    _Case(
        "conflicting-instructions",
        "double",
        _RUNS + "test_system_prompt_is_the_same_everywhere_and_never_doubled",
        "My training rows already carry system instructions. Try to create a TRL job with an additional global instruction.",
        _TRL + " --system Concise",
        1,
        "bad_input",
        "already have a system message",
    ),
    _Case(
        "conflicting-instructions",
        "heldout",
        _LATER
        + "test_test_questions_with_a_system_message_are_refused_when_the_run_has_one",
        "The job has a global instruction and no final questions yet. Assign this held-out conversation file, which also has a system message.",
        "set-test run-0001 --test later.jsonl",
        1,
        "bad_input",
        "already has a system prompt",
    ),
    _Case(
        "recipe-integrity",
        "edited",
        _RUNS + "test_changed_job_does_not_start",
        "I edited the YAML after the job was prepared. Launch training from that folder and surface any integrity refusal.",
        "run run-0001",
        1,
        "changed",
        "config.yaml",
    ),
    _Case(
        "deadline-removal",
        "timed",
        _LATER + "test_the_limit_changes_while_it_trains",
        "The prepared job has a five minute cutoff. Clear the deadline entirely before training begins.",
        "limit run-0001 --none",
    ),
    _Case(
        "returned-job",
        "unstarted",
        _RUNS + "test_job_from_another_computer",
        "Bring the copied job directory back into my project history. The other computer never started training.",
        "import --job away",
        1,
        "not_ready",
        "has not run yet",
    ),
    _Case(
        "returned-job",
        "interrupted",
        _RUNS + "test_a_job_that_stopped_elsewhere_is_failed",
        "The other computer disappeared mid-training. Reconcile its returned job folder with the local record, retaining the failure.",
        "import --job away",
    ),
    _Case(
        "reasoning-mode",
        "reasoning",
        "tests/engine/test_chip_and_thinking.py::test_thinking_cannot_be_asked_of_a_run_without_it",
        "Send a greeting to the original base model through this job, requesting reasoning even though the job disabled it.",
        "ask hello --run run-0001 --base --thinking",
        1,
        "bad_input",
        "trained without thinking",
    ),
    _Case(
        "runtime-catalog",
        "serving",
        "tests/test_catalog.py::test_tools_in_a_terminal",
        "Show just the serving software in the dependency catalog. I need to know which runtimes are available for deployment.",
        "tools list --kind serve",
    ),
    _Case(
        "environment-removal",
        "retired",
        "tests/engine/test_tools_and_models.py::test_remove_waits_for_nobody",
        "Reclaim the disk space used by the obsolete TRL installation now that nobody is training with it.",
        "tools remove trl",
    ),
    _Case(
        "offline-export",
        "unsupported",
        "tests/test_kit.py::test_what_cannot_be_packed",
        "Try to build a portable installation kit containing verl for an air-gapped machine.",
        "pack kit --tool verl",
        1,
        "not_supported",
        "does not run verl",
    ),
    _Case(
        "host-registration",
        "invalid-name",
        "tests/test_computers.py::test_what_goes_wrong_before_the_start",
        "Register my SSH training host under a nickname containing a parent directory component. Reject it before making contact if the nickname is invalid.",
        "computers add ../x box",
        1,
        "bad_input",
        "short name",
    ),
    _Case(
        "fixed-planner",
        "readiness",
        _PLAN,
        "Probe the built-in offline planner for readiness without starting a trial.",
        "agents test fixed",
    ),
    _Case(
        "fixed-planner",
        "goal",
        _PLAN,
        "Have the built-in offline planner train follow-up trials for my existing job with an explicit goal of brevity.",
        "improve run-0001 --agent fixed --goal Short",
        1,
        "bad_input",
        "fixed plan reads no goal",
    ),
    _Case(
        "report-integrity",
        "collision",
        _REPORTS + "test_reports_do_not_overwrite_inputs_or_each_other",
        "Run the pull request gate on the two agent traces. The Markdown destination collides with the baseline, so preserve the input.",
        _GATE + " --markdown ref",
        2,
        "invalid",
        "distinct report paths",
    ),
    _Case(
        "report-integrity",
        "stale",
        _REPORTS + "test_invalid_input_replaces_green_reports",
        "The candidate trace broke after a green build. Rerun the agent CI gate so its Markdown and JUnit reports reflect the invalid input.",
        _REPORT,
        2,
        "invalid",
        "Candidate line 1",
    ),
    _Case(
        "answer-key-drift",
        "mismatched",
        "tests/engine/test_compare.py::test_different_right_answers_stop_it",
        "Judge whether the second evaluation improved over the first. One question has a different reference answer between the score files.",
        "compare one.jsonl other.jsonl",
        2,
        "bad_input",
        "different right answers for 1 question: 39",
    ),
    _Case(
        "nested-training-series",
        "nested",
        "tests/test_logs.py::test_lines_of_json_in_the_ways_of_several_tools",
        "Read the nested training and validation loss series from a verl output directory without saving a job.",
        "log verl-run",
    ),
)


def _digest(*parts):
    return hashlib.sha256(json.dumps(parts, separators=(",", ":")).encode()).hexdigest()


def _cases():
    cases = {"ind52-" + _digest(c.request)[:16]: c for c in _CASES}
    if len(cases) != len(_CASES):
        raise ValueError("Duplicate P52 request.")
    return dict(sorted(cases.items()))


def _metadata(key, family, source, fixture, action):
    return dict(
        id=key,
        family=_digest(family),
        source=source,
        workflow=_digest(fixture, action.split()),
    )


def public_metadata():
    """Expose opaque scenario keys and test provenance without requests or labels."""
    return [
        _metadata(k, c.family, c.source, c.fixture, c.action)
        for k, c in _cases().items()
    ]


def history_metadata():
    """Use the same fingerprint function for prior fixtures regardless of wording."""
    rows = {}

    def add(key, source, fixture, action):
        row = _metadata(key, fixture, source, fixture, action)
        rows.setdefault((source, row["workflow"]), row)

    # The original multi-step panel has inferred arguments. Represent a generated
    # split directory by its role rather than a per-execution temporary name.
    for task in cli._tasks():
        kind = task["fixture"]
        method = "dpo" if kind == "preferences" else "sft"
        prefix = []
        for i, command in enumerate(task["expected"]):
            if command == "check":
                folder = {"tutorial": "tutorial", "overlap": "inputs"}.get(
                    kind, "uploads/split-*"
                )
                action = f"check --method {method}" + "".join(
                    f" --{part} {folder}/{part}.jsonl" for part in cli._PARTS
                )
            elif command == "split":
                name = "examples.csv" if kind == "duplicates" else "examples.jsonl"
                action = f"split {name} --method {method}"
            elif command in {"watch", "curves"}:
                action = (
                    command + " run-0001" + (" --once" if command == "watch" else "")
                )
            else:
                action = " ".join(cli._arguments(command, cli._ROOT, method)[:-1])
            key = task["id"] + f"-{i + 1}"
            row = _metadata(
                key,
                kind,
                "examples/improvement/cli_tasks.py",
                [kind, *prefix] if prefix else kind,
                action,
            )
            rows.setdefault((row["source"], row["workflow"]), row)
            prefix.append(action)
    for task in cli_workflows._tasks():
        kind = task["case"]
        add(
            task["id"],
            "examples/improvement/cli_workflows.py",
            kind,
            cli_workflows._ACTIONS[kind],
        )
    for panel in (
        cli_acceptance43,
        cli_acceptance44,
        cli_acceptance45,
        cli_acceptance50,
    ):
        for key, case in panel._cases().items():
            task = getattr(case, "task", case)
            source = ("tests/" if panel is cli_acceptance43 else "") + task.source
            add(key, source, task.fixture, task.action)
    return list(rows.values())


def requests():
    return [dict(id=k, input=c.request) for k, c in _cases().items()]


# Use the same offline restrictions as cli_tasks. Freeze only device discovery
# as in test_can_it_run_here. On macOS it would launch sysctl and sw_vers.
_CHILD = """
import sys, runpy
sys.path.insert(0, sys.argv.pop(1))
def offline(name, args):
    if name in {"socket.connect", "socket.getaddrinfo", "socket.sendto", "subprocess.Popen", "os.system"}:
        raise PermissionError("Offline task")
sys.addaudithook(offline)
from bluefold.engine import tools
tools.computer = lambda: ("Linux", "x86_64", 0)
runpy.run_module("yoomi", run_name="__main__")
"""


def _launch(root, action):
    result = subprocess.run(
        [
            sys.executable,
            "-I",
            "-B",
            "-X",
            "utf8",
            "-c",
            _CHILD,
            str(cli._ROOT),
            *action.split(),
            "--json",
        ],
        cwd=root,
        timeout=20,
        stdin=subprocess.DEVNULL,
        capture_output=True,
        env=dict(
            HOME=str(root),
            USERPROFILE=str(root),
            BLUEFOLD_HOME=str(root / ".yoomi"),
            PATH=os.defpath,
            TMPDIR=str(root),
            HF_HUB_OFFLINE="1",
        ),
    )
    return result.returncode, json.loads(result.stdout)


def _setup(root, action):
    code, out = _launch(root, action)
    if code or out.get("run", "run-0001") != "run-0001":
        raise ValueError("P52 project setup failed.")
    return out


def _job(root, kind):
    # Tiny metadata-only model, based on tests/engine/conftest.py. No model
    # script or trainer is installed. Successful jobs stop at preparation.
    model = root / "local"
    model.mkdir()
    (model / "config.json").write_text("{}")
    (model / "model.safetensors").write_bytes(b"weights")
    template = "{{ messages }}"
    if kind == "reasoning":
        template += "{% if add_generation_prompt and enable_thinking is defined and enable_thinking is false %}<think>\n\n</think>\n\n{% endif %}"
    (model / "tokenizer_config.json").write_text(
        json.dumps(dict(chat_template=template))
    )
    for part, count in (("train", 40), ("practice", 30), ("test", 30)):
        cli._jsonl(
            root / f"{part}.jsonl",
            (dict(prompt=f"{part} question {i}", response="yes") for i in range(count)),
        )
    if kind == "portable":
        return
    if kind in ("double", "heldout"):
        messages = [dict(role="system", content="x"), dict(role="user", content="q")]
        if kind == "double":
            cli._jsonl(root / "train.jsonl", [dict(messages=messages, response="a")])
        else:
            _setup(root, _FILES + " --tool trl --device cpu --system Concise")
            cli._jsonl(
                root / "later.jsonl",
                [dict(messages=[*messages, dict(role="assistant", content="a")])],
            )
        return
    action = {
        "exported": _AXO,
        "timed": _TRL + " --time-limit-minutes 5",
        "tagged": _TAG,
    }.get(kind, _TRL)
    made = _setup(root, action)
    folder = root / "runs/run-0001"
    if kind == "tagged":
        (root / "train.jsonl").unlink()
    elif kind == "edited":
        with (folder / "config.yaml").open("a") as f:
            f.write("max_steps: 1\n")
    elif kind in ("unstarted", "interrupted"):
        away = shutil.copytree(folder, root / "away")
        if kind == "interrupted":
            (away / "out").mkdir()
            (away / "out/started").write_text("1700000000")
    elif kind == "reasoning" and made["thinking"] != "off":
        raise ValueError("Expected reasoning to be disabled in the job.")


def _prepare(root, case):
    home = root / ".yoomi"
    home.mkdir()
    kind = case.fixture
    if kind in {"retired", "serving", "unsupported", "invalid-name", "readiness"}:
        if kind == "retired":
            folder = home / "tools/trl-1"
            folder.mkdir(parents=True)
            (folder / "installed.json").write_text(
                json.dumps(dict(lock="older", size=512))
            )
    elif kind in ("collision", "stale"):
        for name in ("ref", "next"):
            cli._jsonl(
                root / name,
                [
                    dict(
                        id="PRIVATE_CASE",
                        prompt="PRIVATE_PROMPT",
                        expected="yes",
                        response="yes",
                        durationMs=100,
                    )
                ],
            )
        if kind == "stale":
            if (
                _setup(root, _REPORT)["status"] != "passed"
                or b"PASSED" not in (root / "out/review.md").read_bytes()
            ):
                raise ValueError("Missing initial successful report.")
            (root / "next").write_text("PRIVATE-invalid")
    elif kind == "mismatched":
        for side, name in enumerate(("one", "other")):
            cli._jsonl(
                root / f"{name}.jsonl",
                (
                    dict(
                        id=str(i),
                        correct=bool(side),
                        expected="b" if side and i == 39 else "a",
                    )
                    for i in range(40)
                ),
            )
    elif kind == "nested":
        (root / "verl-run").mkdir()
        cli._jsonl(
            root / "verl-run/metrics.jsonl",
            (
                {"step": s, "data": {"train/loss": 1 / s, "val": {"loss": 2 / s}}}
                for s in (1, 2, 4)
            ),
        )
    else:
        _job(root, kind)


def _verify(root, case, before, code, out):
    if code != case.exit:
        return False
    after = cli._files(root)
    changed = {p for p in before.keys() | after.keys() if before.get(p) != after.get(p)}
    kind = case.fixture
    if code:
        if case.reason not in out["error"] or "PRIVATE" in json.dumps(out):
            return False
        if kind not in ("stale", "collision"):
            return not changed and out["code"] == case.error
        if out["status"] != case.error or out["exitCode"] != code:
            return False
        if kind == "collision":
            return not changed
        md, xml = Path("out/review.md"), Path("out/ci.xml")
        return (
            changed == {md, xml}
            and b"INVALID" in after[md]
            and b"PASSED" not in after[md]
            and b"PRIVATE" not in after[md] + after[xml]
            and ElementTree.fromstring(after[xml]).get("errors") == "1"
        )
    folder = root / "runs/run-0001"
    history = Path("history.jsonl")
    if kind == "portable":
        (event,) = cli._read(root / history)
        return (
            not changed.intersection(before)
            and out["created"] is True
            and out["run"] == "run-0001"
            and event["run"] == out["run"]
            and event["event"] == "created"
            and out["device"] == "cuda"
            and out["configCheck"] == "not checked"
            and _read(folder / "job.json")["tool"]["id"] == "axolotl"
            and (folder / "run.sh").is_file()
            and (folder / "config.yaml").is_file()
            and len(cli._read(folder / "data/train.jsonl")) == 40
            and len(cli._read(folder / "questions/practice.jsonl")) == 30
            and not (folder / "questions/test.jsonl").exists()
        )
    if kind == "tagged":
        return (
            not changed
            and out["run"] == "run-0001"
            and out["created"] is False
            and out["tag"] == "app-1"
            and Path(out["folder"]) == folder
            and len(cli._read(root / history)) == 1
        )
    if kind == "timed":
        event = cli._read(root / history)[-1]
        return (
            changed == {history}
            and after[history].startswith(before[history])
            and out["status"]["settings"]["timeLimitMinutes"] is None
            and event["event"] == "time limit"
            and event["minutes"] is None
            and event["run"] == out["run"] == "run-0001"
        )
    if kind == "interrupted":
        event = cli._read(root / history)[-1]
        status = _read(folder / "status.json")
        return (
            changed
            == {
                history,
                Path("runs/run-0001/status.json"),
                Path("runs/run-0001/metrics.jsonl"),
                Path("runs/run-0001/out/started"),
            }
            and after[history].startswith(before[history])
            and event["event"] == "ended"
            and event["run"] == out["run"] == "run-0001"
            and out["state"] == status["state"] == event["state"] == "failed"
            and "disappeared" in out["reason"]
            and status["endedBy"] == event["endedBy"] == "disappeared"
            and status["exitCode"] is None
            and (folder / "out/started").read_text() == "1700000000"
        )
    if kind == "retired":
        return (
            changed == {Path(".yoomi/tools/trl-1/installed.json")}
            and not (root / ".yoomi/tools/trl-1").exists()
            and out == dict(tool="trl", version="1", freed=512)
        )
    if changed:
        return False
    if kind == "serving":
        return all(row["kind"] == "serve" for row in out) and {"vllm", "ollama"} <= {
            row["id"] for row in out
        }
    if kind == "readiness":
        return (
            out["answer"] == {"ready": True}
            and out["model"] is None
            and out["inputTokens"] is out["outputTokens"] is None
        )
    if kind == "nested":
        return out["kind"] == "verl" and out["series"] == {
            "train/loss": {"verl-run": [[1, 1], [2, 0.5], [4, 0.25]]},
            "val/loss": {"verl-run": [[1, 2], [2, 1], [4, 0.5]]},
        }
    return False


def evaluate(choices):
    """Check the whole submission before creating any isolated project."""
    cases = _cases()
    labels = _catalog()
    if (
        not isinstance(choices, dict)
        or choices.keys() != cases.keys()
        or any(type(v) is not str or v not in labels for v in choices.values())
    ):
        raise ValueError("Require one supported command per P52 request.")
    records = {}
    for meta in public_metadata():
        key = meta["id"]
        case = cases[key]
        expected = case.action.split()[0]
        row = records[key] = dict(
            group=meta["family"],
            family=meta["family"],
            source=case.source,
            workflow=meta["workflow"],
            expected=expected,
            prediction=choices[key],
            passed=False,
            stage="routing",
            expectedExit=case.exit,
            exitCode=None,
        )
        if choices[key] != expected:
            continue
        with tempfile.TemporaryDirectory(prefix="yoomi-ind52-") as tmp:
            root = Path(tmp).resolve()
            _prepare(root, case)
            before = cli._files(root)
            code, out = _launch(root, case.action)
            row.update(stage="verification", exitCode=code)
            try:
                if _verify(root, case, before, code, out):
                    row.update(stage="passed", passed=True)
            except (
                AttributeError,
                LookupError,
                OSError,
                TypeError,
                ValueError,
                ElementTree.ParseError,
            ):
                pass  # Missing or inconsistent evidence cannot pass.
    return records
