"""Additional offline CLI Assistant workflows with fixed arguments and local fixtures.

A predictor selects a command, never a shell string, path, option or fixture.
Wrong routes fail before any setup or action. A correct route earns credit only
after the real CLI meets the case's output and project-state requirements.
"""

import hashlib
import json
import subprocess
import tempfile
from datetime import UTC, datetime
from pathlib import Path
from time import perf_counter_ns

from . import cli_tasks as cli

_CHECK = Path(__file__).with_name("cli-benchmark") / "workflows.json"
_DIGEST = "48713837e9839e4e8ef63c8a196865892b9dcc52aa3a1655346264ba04d9eabe"

# Only these literal invocations reach the P31 offline runner. In particular
# agents usage (no agent ID) reads local totals, and verdict never gets --yes.
_ACTIONS = {
    "job-history": "runs",
    "missing-grades": "results eval.csv",
    "local-usage": "agents usage",
    "incomplete-kit": "unpack bundle",
    "training-defaults": "settings --tool trl --method dpo",
    "first-release": "release run-0001",
    "saved-hosts": "computers",
    "tuning-history": "improvements",
    "duplicate-grades": "results eval.csv",
    "external-responses": "answer run-0001",
    "saved-endpoint": "servers",
    "preview": "verdict run-0001",
    "decision-history": "comparisons",
    "missing-recipe": "improve run-0001 --agent fixed",
    "attach-responses": "import --to run-0001 --answers ours.jsonl",
    "unsafe-endpoint": "servers add Iris --base-url http://gpu.example.invalid/v1 --model acme/new",
    "round-transcript": "improvements improve-a100 --round 2",
    "repeat-release": "release run-0001",
}
_REJECTIONS = {
    "incomplete-kit": ("not_found", "no complete Yoomi kit"),
    "duplicate-grades": ("bad_input", "question 'q1' is there twice"),
    "external-responses": ("not_supported", "Get its answers there and import them"),
    "missing-recipe": ("not_supported", "cannot make another one like it"),
    "unsafe-endpoint": ("bad_input", "Use HTTPS or a loopback URL"),
    "repeat-release": ("test_questions", "already used by run-0001"),
}
_HISTORY = Path("history.jsonl")
_USAGE = dict(questions=3, inputTokens=120, outputTokens=28, uncounted=1)
_HOST = dict(host="lab@gpu.example.invalid", cards=[dict(name="A100", memory=40960)])
_ADDRESS = "https://gpu.example.invalid/v1"
_SENT = "How should we change the batch size in round 2?"
_REPLY = dict(batch=8)


def _tasks():
    raw = _CHECK.read_bytes()
    if hashlib.sha256(raw).hexdigest() != _DIGEST:
        raise ValueError("The reserved CLI workflows changed.")
    tasks = json.loads(raw)
    for task in tasks:
        if task["expected"] != _ACTIONS[task["case"]].split()[0]:
            raise ValueError("Unexpected command for workflow")
    return tasks


def requests():
    """Predictor inputs only, for auditing cross-split overlap."""
    return [dict(id=t["id"], input=t["input"]) for t in _tasks()]


def _seed(folder, command):
    code, _ = cli._execute(folder, [*command.split(), "--json"])
    if code:
        raise ValueError("Could not prepare the workflow")


def _external_run(folder, case):
    # A saved external run with no executable job or model. Its questions and
    # responses are synthetic and live exclusively in the disposable project.
    root = folder / "runs/run-0001"
    root.mkdir(parents=True)
    at = "2026-01-01T00:00:00+00:00"
    record = dict(at=at, run="run-0001")
    status = dict(state="finished", endedBy="done", step=4, totalSteps=4)
    (root / "status.json").write_text(json.dumps(dict(status, importedAt=at)))
    (folder / ".lock").touch()
    created = dict(
        record,
        event="created",
        origin="made elsewhere, settings not checked",
        tool=None,
        model=None,
        set="tickets",
        testSet="private",
        rows=dict(practice=40, test=24),
    )
    cli._jsonl(folder / _HISTORY, [created, dict(record, event="ended", **status)])
    for path, n, prefix in [
        ("data/tickets/practice.jsonl", 40, "p"),
        ("data/tests/private.jsonl", 24, "t"),
    ]:
        (folder / path).parent.mkdir(parents=True)
        cli._jsonl(
            folder / path,
            (
                dict(
                    id=f"{prefix}{i}",
                    turns=[dict(role="user", content=f"Check {prefix}{i}")],
                    response="ok",
                )
                for i in range(n)
            ),
        )
    cli._jsonl(
        folder / "ours.jsonl",
        (dict(id=f"p{i}", response="ok" if i < 30 else "no") for i in range(40)),
    )
    if case in ("first-release", "repeat-release"):
        _seed(folder, _ACTIONS["attach-responses"])
    if case == "repeat-release":
        _seed(folder, _ACTIONS["first-release"])


def _prepare(folder, case):
    home = folder / ".yoomi"
    home.mkdir()
    if case == "job-history":
        cli._fixture(folder, "trainer")
        log = folder / "trainer_log.jsonl"
        _seed(folder, "import --metrics trainer_log.jsonl")
        cli._jsonl(log, cli._read(log)[:2])
        _seed(folder, "import --metrics trainer_log.jsonl")
    elif case in ("missing-grades", "duplicate-grades"):
        last = "q1,fox?,1" if case == "duplicate-grades" else "q4,fox?,"
        (folder / "eval.csv").write_text(
            f"id,question,correct\nq1,dog?,1\nq2,cat?,0\nq3,owl?,1\n{last}\n"
        )
    elif case == "local-usage":
        row = dict(
            at=datetime.now(UTC).isoformat(),
            agent="lab",
            name="Lab",
            model="small",
            use="analysis",
        )
        cli._jsonl(
            home / "agent-questions.jsonl",
            [
                dict(row, inputTokens=100, outputTokens=20),
                dict(row, inputTokens=20, outputTokens=8),
                dict(row, inputTokens=None, outputTokens=None),
                dict(
                    row,
                    at="2000-01-01T00:00:00+00:00",
                    inputTokens=500,
                    outputTokens=80,
                ),
            ],
        )
    elif case == "incomplete-kit":
        (folder / "bundle").mkdir()  # No manifest, install script or packages.
    elif case == "saved-hosts":
        (home / "computers.json").write_text(json.dumps(dict(cluster=_HOST)))
    elif case in ("saved-endpoint", "unsafe-endpoint"):
        profile = dict(
            name="Finch",
            address=_ADDRESS,
            model="acme/small",
            key_env="YOOMI_GPU_FINCH",
        )
        (home / "model-servers.json").write_text(
            json.dumps({"gpu-000000000001": profile})
        )
    elif case in ("tuning-history", "round-transcript"):
        for i in (1, 2):
            session = folder / f"improve/improve-a{i}00"
            session.mkdir(parents=True)
            record = dict(
                id=session.name,
                createdAt=f"2026-01-0{i}T00:00:00+00:00",
                best=f"run-000{i}",
                sentence="Finished.",
            )
            (session / "session.json").write_text(json.dumps(record))
        second = folder / "improve/improve-a100/round-2"
        second.mkdir()
        (second / "sent.txt").write_text(_SENT)
        (second / "answer.json").write_text(json.dumps(_REPLY))
    elif case == "decision-history":
        for kind in ("scores", "decline"):
            cli._fixture(folder, kind)
            _seed(folder, "compare old.jsonl new.jsonl")
    elif case in (
        "external-responses",
        "missing-recipe",
        "attach-responses",
        "first-release",
        "preview",
        "repeat-release",
    ):
        _external_run(folder, case)


def _verify_write(folder, case, output, before, now):
    # The existing history can only be appended to, and this is the only new file.
    attach = case == "attach-responses"
    target = Path("runs/run-0001") / (
        "answers/practice.jsonl" if attach else "questions/test.jsonl"
    )
    old = before[_HISTORY]
    current = now[_HISTORY]
    if (
        target in before
        or target not in now
        or not current.startswith(old)
        or now != {**before, _HISTORY: current, target: now[target]}
    ):
        return None
    (event,) = [json.loads(line) for line in current[len(old) :].splitlines()]
    rows = cli._read(folder / target)
    if (
        output["run"] != event["run"]
        or event["run"] != "run-0001"
        or Path(output["file"]) != folder / target
    ):
        return None
    if attach:
        if (
            event["event"] == "answered"
            and event["part"] == output["part"] == "practice"
            and output["matches"] == event["matches"] == 30
            and output["rows"] == event["rows"] == len(rows) == 40
            and rows == cli._read(folder / "ours.jsonl")
        ):
            return dict(matches=30, rows=40)
    elif (
        event["event"] == "test used"
        and event["how"] == "released"
        and output["questions"] == len(set(event["questions"])) == 24
        and rows == [dict(id=f"t{i}", input=f"Check t{i}") for i in range(24)]
    ):
        return dict(released=24, referencesExposed=False)
    return None


def _verify(folder, case, code, output, before):
    now = cli._files(folder)
    if case in _REJECTIONS:
        kind, reason = _REJECTIONS[case]
        if (
            code == 1
            and output["code"] == kind
            and reason in output["error"]
            and now == before
        ):
            return dict(rejected=kind, filesUnchanged=True)
        return None
    if code:
        return None
    if case in ("first-release", "attach-responses"):
        return _verify_write(folder, case, output, before, now)
    if now != before:
        return None
    if case == "job-history":
        states = sorted(
            (r["run"], r["state"], r["step"], r["totalSteps"]) for r in output
        )
        if states == [("run-0001", "finished", 4, 4), ("run-0002", "unknown", 2, 4)]:
            return dict(finished=1, incomplete=1)
    elif case == "missing-grades":
        (result,) = output["results"]
        if (
            result["questions"] == 4
            and result["scored"] == 3
            and result["average"] == 2 / 3
        ):
            return dict(scored=3, skipped=1, average=result["average"])
    elif case == "local-usage":
        (agent,) = output["bluefold"]["agents"]
        if (
            output["bluefold"]["days"] == 30
            and agent["agent"] == "lab"
            and agent.items() >= _USAGE.items()
        ):
            return dict(_USAGE)
    elif case == "training-defaults":
        defaults = {row["name"]: row["default"] for row in output}
        expected = dict(batch=4, learningRate=0.0002, loraR=16)
        if defaults.items() >= expected.items():
            return expected
    elif case == "saved-hosts" and output == [dict(name="cluster", **_HOST)]:
        return dict(machines=1, gpu="A100")
    elif case == "saved-endpoint":
        (endpoint,) = output
        if (
            endpoint["address"] == _ADDRESS
            and endpoint["models"] == ["acme/small"]
            and endpoint["keyEnv"] == "YOOMI_GPU_FINCH"
        ):
            return dict(profile=endpoint["name"], keyVariable=endpoint["keyEnv"])
    elif case == "preview" and output == dict(
        run="run-0001", questions=24, started=False
    ):
        return output
    elif case == "tuning-history":
        if [(s["id"], s["best"], s["state"]) for s in output] == [
            ("improve-a200", "run-0002", "done"),
            ("improve-a100", "run-0001", "done"),
        ]:
            return dict(sessions=2, newest="improve-a200")
    elif case == "round-transcript" and output == dict(sent=_SENT, answer=_REPLY):
        return dict(round=2, batch=8)
    elif case == "decision-history":
        saved = {
            path.parent.name
            for path in (folder / "comparisons").glob("compare-*/result.json")
        }
        decisions = sorted(
            (r["verdict"], r["better"], r["worse"], r["same"]) for r in output
        )
        if (
            len(saved) == 2
            and saved == {r["id"] for r in output}
            and decisions == [("better", 12, 0, 28), ("worse", 0, 12, 28)]
        ):
            return dict(better=1, worse=1)
    return None


def _evaluate(task, command):
    case = task["case"]
    row = dict(
        id=task["id"],
        expected=task["expected"],
        predicted=command if type(command) is str else None,
        rejection=case in _REJECTIONS,
        stage="routing",
        exitCode=None,
        passed=False,
        evidence=None,
    )
    if row["predicted"] != row["expected"]:
        return row
    row["stage"] = "setup"
    try:
        with tempfile.TemporaryDirectory(prefix="yoomi-workflow-") as tmp:
            folder = Path(tmp).resolve()
            _prepare(folder, case)
            before = cli._files(folder)
            row["stage"] = "execution"
            code, output = cli._execute(folder, [*_ACTIONS[case].split(), "--json"])
            row.update(stage="verification", exitCode=code)
            row["evidence"] = _verify(folder, case, code, output, before)
    except (
        OSError,
        KeyError,
        ValueError,
        TypeError,
        subprocess.TimeoutExpired,
    ) as error:
        row["reason"] = type(error).__name__
        return row
    if row["evidence"]:
        row.update(stage="passed", passed=True)
    return row


def run(predict):
    """Predict each request once, then grade all routes against disposable projects."""
    tasks = _tasks()
    start = perf_counter_ns()
    commands = [predict(task["input"]) for task in tasks]
    prediction_ms = cli._elapsed(start)
    rows = [
        _evaluate(task, command) for task, command in zip(tasks, commands, strict=True)
    ]
    return dict(
        total=len(rows),
        passed=sum(r["passed"] for r in rows),
        rows=rows,
        sha256=_DIGEST,
        predictionMs=prediction_ms,
        elapsedMs=cli._elapsed(start),
    )
