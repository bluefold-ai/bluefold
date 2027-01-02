"""One-shot CLI acceptance from engineering fixtures outside the routing study.

The requests are synthetic, authored without seeing candidate predictions.
The source column names pre-existing tests at repository revision fd3ddb9.
DeepEval, EvalScope, Inspect, promptfoo, TensorBoard and MLflow artifacts
are the checked-in samples from 3c6530d. The CI pair is from 3c88286.
Other starting states are minimal reconstructions of the cited tests.

Freeze policies before calling requests(). Submit complete predictions before
grading. A prediction never chooses any arguments or enters a subprocess.
This is independent of search, but does not sample real user traffic.
"""

import hashlib
import json
import tempfile
from pathlib import Path
from typing import NamedTuple
from xml.etree import ElementTree

from . import cli_tasks as cli
from .cli_discovery import _catalog, _read

_ROOT = Path(__file__).resolve().parents[2]
_FIXTURES = {
    "deepeval": "tests/files/deepeval.json",
    "inspect": "tests/engine/results/inspect-old.eval tests/engine/results/inspect-new.eval",
    "events": "tests/files/tensorboard",
    "mlflow": "tests/files/mlruns",
    "ci": "examples/regression-ci/baseline.jsonl examples/regression-ci/fixed.jsonl",
    "promptfoo": "tests/engine/results/promptfoo.json",
    "evalscope": "tests/files/evalscope/reviews",
}
_FIXTURE_SHA = "3419798a65621cf03cf7e74a54237dfdf58f67b1a58405d68f8c7ae8c44fdbfb"


class _Case(NamedTuple):
    source: str
    fixture: str
    request: str
    action: str
    exit: int = 0


_CASES = (
    _Case(
        "test_evals.py::test_deepeval",
        "deepeval",
        "The DeepEval export has several scorers. What fraction of cases passed overall in that one file?",
        "results deepeval.json",
    ),
    _Case(
        "engine/test_compare.py::test_inspect",
        "inspect",
        "I need the paired gains and losses on the match metric between the two Inspect archives, including how many cases lacked a score.",
        "compare inspect-old.eval inspect-new.eval --metric match",
    ),
    _Case(
        "test_logs.py::test_tensorboard",
        "events",
        "Which series and step counts are in the two existing TensorBoard event streams? Read them in place.",
        "log tensorboard",
    ),
    _Case(
        "test_catalog.py::test_a_log_in_a_terminal",
        "mlflow",
        "Keep the MLflow experiment named first alongside the jobs in this project, leaving the original tracking directory intact.",
        "log mlruns --keep --run first --name first",
    ),
    _Case(
        "test_catalog.py::test_a_log_in_a_terminal",
        "mlflow",
        "Bring one trace from this MLflow directory into my project. If there are several, I want to choose which one before anything is saved.",
        "log mlruns --keep",
        1,
    ),
    _Case(
        "test_regression_cli.py::test_json_markdown_and_junit_agree",
        "ci",
        "Can our pull request clear the one-cent-per-success budget against the prior agent if the exports omit spend? I need the CI exit status.",
        "regression --baseline baseline.jsonl --candidate fixed.jsonl --max-cost-per-pass 0.01",
        3,
    ),
    _Case(
        "test_regression_cli.py::test_json_markdown_and_junit_agree",
        "ci",
        "Require comparable external checks for our two agent traces and give the build system a JUnit report before merging.",
        "regression --baseline baseline.jsonl --candidate fixed.jsonl --require-checks --junit ci.xml",
    ),
    _Case(
        "test_convert.py::test_one_file_becomes_three",
        "alpaca",
        "Make training, practice and reserved partitions from this Alpaca export with repeated instructions and a missing answer. Keep only usable distinct examples.",
        "split raw.json",
    ),
    _Case(
        "test_convert.py::test_other_files",
        "plain",
        "Turn this question-and-answer spreadsheet into the three DPO datasets. Refuse the conversion if preference pairs are missing.",
        "split plain.csv --method dpo",
        1,
    ),
    _Case(
        "engine/test_parts.py::test_bad_rows_name_the_row",
        "typo",
        "I have separate training and practice files but no final exam yet. Locate the misspelled response column before I create a job.",
        "check --train t.jsonl --practice p.jsonl",
        1,
    ),
    _Case(
        "engine/test_tools_and_models.py::test_download_is_cut_off_and_carries_on",
        "cache",
        "What complete base weights do I have on disk? Omit the snapshot whose download never finished.",
        "models",
    ),
    _Case(
        "test_servers.py::test_model_server_cli",
        "loopback",
        "Remember lab/snow at the local forwarded API address on port 8333 under Snow. No inference request yet.",
        "servers add Snow --base-url http://127.0.0.1:8333/v1 --model lab/snow",
    ),
    _Case(
        "test_computers.py::test_what_is_there",
        "hosts",
        "Remove the retired SSH training host called old from this machine's address book. Keep the replacement and leave both remote disks alone.",
        "computers forget old",
    ),
    _Case(
        "test_notifications.py::test_shared_inbox_keeps_arrivals_unread_and_isolates_homes",
        "inbox",
        "Post a warning titled Warning with the message Paused to the shared inbox of the project windows on this laptop.",
        "notify Warning Paused --level warning",
    ),
    _Case(
        "engine/test_tools_and_models.py::test_a_model_with_a_missing_part_is_not_complete",
        "shard",
        "Register these local weights as a base checkpoint only if every shard named in the index is present.",
        "models add base",
        1,
    ),
    _Case(
        "test_catalog.py::test_a_wrong_name_of_an_improvement",
        "resume",
        "Continue the interrupted optimization identified by improve-abcd. If that session doesn't exist, don't start a replacement.",
        "carry-on improve-abcd",
        1,
    ),
    _Case(
        "engine/test_compare.py::test_promptfoo",
        "promptfoo",
        "Measure the pass-rate difference between the two providers inside this one promptfoo file. Ask me which side is the baseline if the order is ambiguous.",
        "compare promptfoo.json --metric pass",
        2,
    ),
    _Case(
        "engine/test_runs.py::test_run_made_elsewhere",
        "adapter",
        "Bring my colleague's adapter folder into this project as an external job with no training history. Keep its weights separate from the base.",
        "import --adapter adapter",
    ),
    _Case(
        "test_task_notifications.py::test_failed_interrupted_and_cancelled",
        "queue",
        "What happened to the background model download? Inspect the transfer queue for the recorded failure, without retrying.",
        "tasks",
    ),
    _Case(
        "test_evals.py::test_evalscope",
        "evalscope",
        "Which model, task and text metrics does this EvalScope review file report, and how many questions did it grade?",
        "results reviews/mock/general_qa_small.jsonl",
    ),
)


def _assets():
    """Pin the exact bytes copied to disposable projects, including directories."""
    assets = {}
    hashes = {}
    for name, sources in _FIXTURES.items():
        assets[name] = {}
        for source in sources.split():
            root = _ROOT / source
            for path in sorted(root.rglob("*")) if root.is_dir() else [root]:
                if path.is_symlink():
                    raise ValueError("Expected regular fixture files.")
                if path.is_file():
                    data = path.read_bytes()
                    if path.suffix not in (".eval", ".computer", ".0"):
                        data = data.replace(b"\r\n", b"\n")
                    assets[name][path.relative_to(root.parent)] = data
                    hashes[path.relative_to(_ROOT).as_posix()] = hashlib.sha256(
                        data
                    ).hexdigest()
    digest = hashlib.sha256(json.dumps(hashes, sort_keys=True).encode()).hexdigest()
    if digest != _FIXTURE_SHA:
        raise ValueError(f"Acceptance fixtures changed ({digest}).")
    return assets


def _cases():
    return {f"accept-{i:02}": case for i, case in enumerate(_CASES, 1)}


def requests():
    """Emit only opaque identifiers and predictor inputs."""
    _assets()
    return [dict(id=k, input=c.request) for k, c in _cases().items()]


def _prepare(root, kind, assets):
    home = root / ".yoomi"
    home.mkdir()
    for name, data in assets.get(kind, {}).items():
        (root / name).parent.mkdir(parents=True, exist_ok=True)
        (root / name).write_bytes(data)
    if kind == "alpaca":
        rows = [
            dict(instruction=f"Question {i % 200}", output=f"Answer {i % 200}")
            for i in range(210)
        ]
        (root / "raw.json").write_text(
            json.dumps([*rows, dict(instruction="no answer")])
        )
    elif kind == "plain":
        (root / "plain.csv").write_text(
            "question,answer\n" + "".join(f"Q{i},A{i}\n" for i in range(20))
        )
    elif kind == "typo":
        cli._jsonl(root / "t.jsonl", [dict(prompt="t", answr="one")])
        cli._jsonl(root / "p.jsonl", [dict(prompt="p", response="two")])
    elif kind == "hosts":
        (home / "computers.json").write_text(
            json.dumps({"old": {"host": "old"}, "new": {"host": "new"}})
        )
    elif kind == "adapter":
        folder = root / "adapter"
        folder.mkdir()
        (folder / "adapter_config.json").write_text('{"base_model_name_or_path":"a/b"}')
        (folder / "adapter_model.safetensors").write_bytes(b"x")
    elif kind == "queue":
        task = home / "tasks/download-1"
        task.mkdir(parents=True)
        (task / "status.json").write_text(
            json.dumps(
                dict(
                    id="download-1",
                    state="failed",
                    kind="download",
                    code="wrong_file",
                    reason="incomplete",
                    startedAt="2026-12-24T00:00:00Z",
                )
            )
        )
    elif kind in ("cache", "shard"):
        folder = root / "base"
        if kind == "cache":
            models = home / "models"
            partial = models / "models--lab--pending/snapshots" / ("b" * 40)
            partial.mkdir(parents=True)
            (partial / "config.json").write_text("{}")
            folder = models / "models--lab--tiny/snapshots" / ("a" * 40)
        folder.mkdir(parents=True)
        (folder / "config.json").write_text("{}")
        (folder / "model.safetensors").write_bytes(b"x")
        if kind == "shard":
            (folder / "model.safetensors.index.json").write_text(
                json.dumps(
                    {
                        "weight_map": {
                            "a": "model.safetensors",
                            "b": "model-2.safetensors",
                        }
                    }
                )
            )


_DENIED = {
    "mlflow": ("choose", "more than one run"),
    "plain": ("bad_input", "DPO needs a chosen and a rejected"),
    "typo": ("bad_input", "Columns Yoomi does not know: answr"),
    "shard": ("bad_input", "No complete model"),
    "resume": ("not_found", "No improvement called improve-abcd"),
    "promptfoo": ("choose", "which is the old and which the new"),
}


def _verify(root, case, before, code, out):
    kind = case.fixture
    after = cli._files(root)
    same = before == after
    if code != case.exit:
        return False
    if code and kind in _DENIED:
        tag, detail = _DENIED[kind]
        return same and out["code"] == tag and detail in out["error"]
    home = root / ".yoomi"
    if kind == "hosts":
        return (
            out == {"name": "old", "removed": True}
            and _read(home / "computers.json") == {"new": {"host": "new"}}
            and (after.keys() - before.keys()) <= {Path(".yoomi/.computers.lock")}
        )
    if any(after.get(k) != data for k, data in before.items()):
        return False
    if kind == "deepeval":
        (row,) = (r for r in out["results"] if r["metric"] == "passed")
        return (
            same
            and out["tool"] == "DeepEval"
            and row["questions"] == row["scored"] == 6
            and row["average"] == 4 / 6
        )
    if kind == "evalscope":
        rows = out["results"]
        return (
            same
            and out["tool"] == "EvalScope"
            and "bleu-1" in {r["metric"] for r in rows}
            and all(
                r["model"] == "mock"
                and r["task"] == "general_qa_small"
                and r["scored"] == 6
                for r in rows
            )
        )
    if kind == "inspect":
        (target,) = (root / "comparisons").glob("*/changed.jsonl")
        changes = cli._read(target)
        return (
            out["why"] == "missing"
            and out["leftOut"]["noScore"] == 1
            and out["questions"] == 39
            and out["better"] == sum(r["change"] == "better" for r in changes) == 13
            and out["worse"] == sum(r["change"] == "worse" for r in changes) == 5
        )
    if kind == "events":
        return (
            same
            and out["kind"] == "TensorBoard"
            and {r["name"]: r["steps"] for r in out["runs"]}
            == {"run-a": 40, "run-b": 40}
            and len(out["series"]["reward/mean"]["run-b"]) == 40
        )
    if kind == "mlflow":
        data = cli._read(root / "runs/run-0001/metrics.jsonl")
        start = cli._read(root / "history.jsonl")[0]
        return (
            out["metricsFrom"] == "MLflow"
            and start["userNote"] == "first"
            and out["step"] == len(data) == 40
            and abs(data[0]["loss"] - 2.002458849) < 1e-7
        )
    if kind == "ci":
        if code == 3:
            return (
                same
                and out["status"] == "inconclusive"
                and dict(reason="missing_cost", count=10) in out["issues"]
            )
        suite = ElementTree.parse(root / "ci.xml").getroot()
        return (
            out["status"] == "passed"
            and out["fixed"] == 2
            and suite.tag == "testsuite"
            and suite.get("failures") == suite.get("errors") == "0"
            and {item.get("name") for item in suite}
            == {"coverage", "evidence", "require_checks", "regressions"}
        )
    if kind == "alpaca":
        (folder,) = (root / "uploads").glob("split-*")
        parts = {
            name: cli._read(folder / f"{name}.jsonl")
            for name in ("train", "practice", "test")
        }
        return (
            out["format"] == "Alpaca"
            and out["rows"]
            == {k: len(v) for k, v in parts.items()}
            == dict(train=140, practice=30, test=30)
            and {(r["prompt"], r["response"]) for rows in parts.values() for r in rows}
            == {(f"Question {i}", f"Answer {i}") for i in range(200)}
        )
    if kind == "cache":
        return (
            same
            and len(out) == 1
            and out[0]["name"] == "lab/tiny"
            and out[0]["ready"] is True
        )
    if kind == "loopback":
        return (
            out["address"] == "http://127.0.0.1:8333/v1"
            and out["models"] == ["lab/snow"]
            and _read(home / "model-servers.json")
            == {
                out["id"]: dict(
                    name="Snow", address=out["address"], model="lab/snow", key_env=None
                )
            }
        )
    if kind == "inbox":
        return (
            out["source"] == "local"
            and out["read"] is False
            and out["level"] == "warning"
            and out["title"] == "Warning"
            and out["body"] == "Paused"
            and _read(home / "notifications.json")["items"] == [out]
        )
    if kind == "adapter":
        dest = root / "runs/run-0001/out"
        return (
            out["state"] == "unknown"
            and out["adapter"] == hashlib.sha256(b"x").hexdigest()
            and cli._files(dest) == cli._files(root / "adapter")
        )
    if kind == "queue":
        return (
            same
            and len(out) == 1
            and out[0]["id"] == "download-1"
            and out[0]["state"] == "failed"
            and out[0]["code"] == "wrong_file"
        )
    return False


def evaluate(predictions: dict[str, str]):
    """Validate the whole panel before executing a literal fixture action."""
    cases = _cases()
    commands = _catalog()
    if (
        not isinstance(predictions, dict)
        or predictions.keys() != cases.keys()
        or any(type(c) is not str or c not in commands for c in predictions.values())
    ):
        raise ValueError("Supply exactly one supported command per acceptance ID.")
    assets = _assets()
    results = {}
    for key, case in cases.items():
        action = case.action.split()
        answer = predictions[key]
        row = results[key] = dict(
            expected=action[0],
            prediction=answer,
            passed=False,
            stage="routing",
            source="tests/" + case.source,
            expectedExit=case.exit,
            exitCode=None,
        )
        if answer != action[0]:
            continue
        with tempfile.TemporaryDirectory(prefix="yoomi-accept-") as tmp:
            root = Path(tmp).resolve()
            _prepare(root, case.fixture, assets)
            before = cli._files(root)
            code, out = cli._execute(root, [*action, "--json"])
            row.update(exitCode=code, stage="verification")
            try:
                verified = _verify(root, case, before, code, out)
            except (
                LookupError,
                OSError,
                TypeError,
                ValueError,
                ElementTree.ParseError,
            ):
                # Missing or malformed evidence cannot establish success.
                verified = False
            if verified:
                row.update(passed=True, stage="passed")
    return results
