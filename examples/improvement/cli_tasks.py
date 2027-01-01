"""Run an offline CLI Assistant benchmark against disposable Yoomi projects.

The trusted predictor sees English clauses only. It chooses commands, not flags
or paths. Inputs supply file roles, and later commands consume earlier artifacts.
All grading happens after the predicted action, independently of dispatch.
"""

import hashlib
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path
from time import perf_counter_ns
from xml.etree import ElementTree

_ROOT = Path(__file__).resolve().parents[2]
_CHECK = Path(__file__).with_name("cli-task-check.json")
_DIGEST = "cf2963490e33adcd64e2f8867a2f6e7bf1109eab1da5e12d48d2d28c65f22cb5"
_PARTS = ("train", "practice", "test")
_LOSS = [[1, 4], [2, 3], [3, 2], [4, 1]]
_REJECTIONS = {
    "tiny": (1, "at least 8"),
    "reserved": (1, "labeled as held out"),
    "overlap": (1, "same question"),
    "occupied": (1, "already exists"),
    "disjoint": (2, "no question in common"),
}
# Only the local CLI runs here. Avoid inheriting shell configuration, accounts,
# model caches, user site packages, and active Yoomi project directories.
_CHILD = """
import sys, runpy
sys.path.insert(0, sys.argv.pop(1))
def offline(name, args):
    if name in {"socket.connect", "socket.getaddrinfo", "socket.sendto", "subprocess.Popen", "os.system"}:
        raise PermissionError("Offline task")
sys.addaudithook(offline)
runpy.run_module("yoomi", run_name="__main__")
"""


def _jsonl(path, rows):
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")


def _read(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def _fixture(folder, kind):
    if kind == "occupied":
        (folder / "tutorial").mkdir()
        (folder / "tutorial/train.jsonl").write_bytes(b"do not overwrite")
    elif kind == "overlap":
        (folder / "inputs").mkdir()
        for key, prompt in zip(
            _PARTS, ["Invoice?", " INVOICE? ", "Delivery?"], strict=True
        ):
            _jsonl(
                folder / "inputs" / f"{key}.jsonl", [dict(prompt=prompt, response="ok")]
            )
    elif kind == "duplicates":
        (folder / "examples.csv").write_text(
            "prompt,response\n"
            + "".join(f"Ticket {i % 24},Team {i % 3}\n" for i in range(27)),
            encoding="utf-8",
        )
    elif kind == "preferences":
        _jsonl(
            folder / "examples.jsonl",
            (
                dict(prompt=f"Ticket {i}", chosen=f"Team {i % 3}", rejected="unknown")
                for i in range(24)
            ),
        )
    elif kind in ("reserved", "tiny"):
        rows = [
            dict(prompt=f"Ticket {i}", response="ok")
            for i in range(12 if kind == "reserved" else 4)
        ]
        if kind == "reserved":
            rows[-1]["split"] = "test"
        _jsonl(folder / "examples.jsonl", rows)
    elif kind in ("scores", "decline", "disjoint"):
        for name, count in [("old", 20), ("new", 8 if kind == "decline" else 32)]:
            offset = 40 if kind == "disjoint" and name == "new" else 0
            _jsonl(
                folder / f"{name}.jsonl",
                (
                    dict(
                        id=f"q{i + offset}",
                        question=f"Question {i + offset}",
                        correct=int(i < count),
                    )
                    for i in range(40)
                ),
            )
    elif kind in ("agent-loss", "agent-gain"):
        for name, errors in [
            ("baseline", {0, 1}),
            ("candidate", {3} if kind == "agent-loss" else set()),
        ]:
            _jsonl(
                folder / f"{name}.jsonl",
                (
                    dict(
                        id=f"case-{i}",
                        prompt=f"Device {i}",
                        expected="on",
                        response="off" if i in errors else "on",
                    )
                    for i in range(10)
                ),
            )
    elif kind == "trainer":
        _jsonl(
            folder / "trainer_log.jsonl",
            (
                dict(
                    current_steps=step, total_steps=4, loss=loss, elapsed_time="0:00:01"
                )
                for step, loss in _LOSS
            ),
        )
    elif kind != "tutorial":
        raise ValueError("Unknown fixture")


def _arguments(command, folder, method):
    # Match exact names, including for commands that normally have unsafe modes.
    args = {
        "sample": ["tutorial"],
        "split": [
            "examples.csv" if (folder / "examples.csv").exists() else "examples.jsonl",
            "--method",
            method,
        ],
        "results": ["new.jsonl"],
        "compare": ["old.jsonl", "new.jsonl"],
        "comparisons": [],
        "regression": [
            "--baseline",
            "baseline.jsonl",
            "--candidate",
            "candidate.jsonl",
            "--junit",
            "report.xml",
        ],
        "log": ["trainer_log.jsonl"],
        "import": ["--metrics", "trainer_log.jsonl"],
        "runs": [],
    }
    sets = [
        p
        for p in (
            folder / "tutorial",
            folder / "inputs",
            *(folder / "uploads").glob("split-*"),
        )
        if all((p / f"{k}.jsonl").is_file() for k in _PARTS)
    ]
    if len(sets) == 1:
        args["check"] = ["--method", method]
        for key in _PARTS:
            args["check"].extend(
                ["--" + key, str((sets[0] / f"{key}.jsonl").relative_to(folder))]
            )
    runs = list((folder / "runs").glob("run-[0-9]*"))
    if len(runs) == 1:
        args["watch"] = [runs[0].name, "--once"]
        args["curves"] = [runs[0].name]
    if type(command) is str and command in args:
        return [command, *args[command], "--json"]
    return None


def _execute(folder, argv):
    result = subprocess.run(
        [sys.executable, "-I", "-B", "-X", "utf8", "-c", _CHILD, str(_ROOT), *argv],
        cwd=folder,
        timeout=20,
        stdin=subprocess.DEVNULL,
        capture_output=True,
        env={
            "HOME": str(folder),
            "USERPROFILE": str(folder),
            "BLUEFOLD_HOME": str(folder / ".yoomi"),
            "PATH": os.defpath,
            "TMPDIR": str(folder),
            "HF_HUB_OFFLINE": "1",
        },
    )
    return result.returncode, json.loads(result.stdout)


def _files(folder):
    return {
        p.relative_to(folder): p.read_bytes() for p in folder.rglob("*") if p.is_file()
    }


def _verify(folder, kind, command, code, output, before):
    """Return observed evidence. A wrong exit status or missing invariant fails."""
    now = _files(folder)
    if any(now.get(k) != v for k, v in before.items()):
        return None
    if kind in _REJECTIONS:
        status, message = _REJECTIONS[kind]
        if (
            code == status
            and output["code"] == "bad_input"
            and message in output["error"]
            and now == before
        ):
            return dict(rejected=message, filesUnchanged=True)
        return None
    if command == "regression":
        failed = int(kind == "agent-loss")
        suite = ElementTree.parse(folder / "report.xml").getroot()
        issues = [
            node.get("name")
            for node in suite.findall("testcase")
            if node.find("failure") is not None
        ]
        if (
            code == output["exitCode"] == failed
            and output["cases"] == 10
            and output["fixed"] == 2
            and output["regressed"] == failed
            and output["status"] == ("failed" if failed else "passed")
            and len(suite.findall("testcase")) == len(output["checks"]) > 0
            and int(suite.get("failures")) == len(issues)
            and int(suite.get("errors")) == 0
            and ("regressions" in issues if failed else not issues)
        ):
            return dict(fixed=2, regressed=failed, junitFailures=issues)
        return None
    if code:
        return None
    if command in ("sample", "split", "check"):
        if kind == "tutorial":
            target = folder / "tutorial"
            expected = dict(train=220, practice=40, test=40)
            if any(
                (target / f"{part}.jsonl").read_bytes()
                != (_ROOT / f"bluefold/engine/samples/{part}.jsonl").read_bytes()
                for part in _PARTS
            ):
                return None
        else:
            (target,) = (folder / "uploads").glob("split-*")
            expected = dict(train=12, practice=6, test=6)
            rows = []
            for key in _PARTS:
                for row in _read(target / f"{key}.jsonl"):
                    pair = kind == "preferences" and key != "test"
                    if pair and row["rejected"] != "unknown":
                        return None
                    rows.append((row["prompt"], row["chosen" if pair else "response"]))
            if len(rows) != 24 or set(rows) != {
                (f"Ticket {i}", f"Team {i % 3}") for i in range(24)
            }:
                return None
        counts = {key: len(_read(target / f"{key}.jsonl")) for key in _PARTS}
        if (
            counts == expected
            and (command == "sample" or output["rows"] == counts)
            and (command != "check" or now == before)
            and not (folder / "runs").exists()
        ):
            return dict(rows=counts, noTraining=True)
    elif command == "results":
        (series,) = output["results"]
        expected = sum(r["correct"] for r in _read(folder / "new.jsonl")) / 40
        if (
            series["questions"] == series["scored"] == 40
            and series["average"] == expected
            and now == before
        ):
            return dict(questions=40, average=expected)
    elif command in ("compare", "comparisons"):
        if command == "comparisons":
            (output,) = output
        change = "worse" if kind == "decline" else "better"
        (path,) = (folder / "comparisons").glob("compare-*/changed.jsonl")
        rows = _read(path)
        start = 8 if change == "worse" else 20
        if (
            output["id"] == path.parent.name
            and output["verdict"] == change
            and output[change] == len(rows) == 12
            and output["same"] == 28
            and all(r["change"] == change for r in rows)
            and {r["id"] for r in rows} == {f"q{i}" for i in range(start, start + 12)}
        ):
            return dict(verdict=change, changedQuestions=12, same=28)
    elif command == "log":
        if list(output["series"]["loss"].values()) == [_LOSS] and now == before:
            return dict(series=_LOSS, filesUnchanged=True)
    elif command in ("import", "watch", "runs"):
        if command == "runs":
            (output,) = output
        status = output["status"] if command == "watch" else output
        saved = _read(folder / "runs/run-0001/metrics.jsonl")
        if (
            status["state"] == "finished"
            and status["run"] == "run-0001"
            and [[r["step"], r["loss"]] for r in saved] == _LOSS
            and (command != "watch" or output["metrics"] == saved)
        ):
            return dict(state="finished", series=_LOSS)
    elif command == "curves":
        (file,) = (folder / "tensorboard/run-0001").glob("events.out.tfevents.*")
        if file == Path(output["file"]):
            status, check = _execute(
                folder, ["log", str(file.relative_to(folder)), "--json"]
            )
            if (
                status == 0
                and check["kind"] == "TensorBoard"
                and check["series"]["train/loss"]["run-0001"] == _LOSS
            ):
                return dict(format="TensorBoard", series=_LOSS)
    return None


def _elapsed(start):
    return round((perf_counter_ns() - start) / 1e6, 3)


def _task(task, predict):
    start = perf_counter_ns()
    kind = task["fixture"]
    clauses = task["input"].split(". Then ")
    steps = []
    # Generate the whole plan before executing or consulting the grading key.
    for request in clauses:
        then = perf_counter_ns()
        command = predict(request)
        steps.append(
            dict(
                request=request,
                command=command if type(command) is str else None,
                predictionMs=_elapsed(then),
                exitCode=None,
                passed=False,
                evidence=None,
            )
        )
    with tempfile.TemporaryDirectory(prefix="yoomi-task-") as tmp:
        folder = Path(tmp).resolve()
        _fixture(folder, kind)
        method = "dpo" if kind == "preferences" else "sft"
        passed = True
        for step, expected in zip(steps, task["expected"], strict=True):
            step["expected"] = expected
            if not passed:
                step["reason"] = "previous step failed"
                continue
            command = step["command"]
            then = perf_counter_ns()
            try:
                argv = _arguments(command, folder, method)
                if argv is None:
                    step["reason"] = "unsupported command or missing input"
                else:
                    before = _files(folder)
                    code, output = _execute(folder, argv)
                    step["exitCode"] = code
                    if command == expected:
                        step["evidence"] = _verify(
                            folder, kind, command, code, output, before
                        )
                        if not step["evidence"]:
                            step["reason"] = "output or state mismatch"
                    else:
                        step["reason"] = "wrong command"
            except (
                OSError,
                ValueError,
                KeyError,
                TypeError,
                subprocess.TimeoutExpired,
                ElementTree.ParseError,
            ):
                step["reason"] = "CLI execution or artifact validation failed"
            step["elapsedMs"] = _elapsed(then)
            passed = step["passed"] = bool(step["evidence"])
    return dict(
        id=task["id"],
        input=task["input"],
        passed=passed,
        steps=steps,
        elapsedMs=_elapsed(start),
    )


def _tasks():
    raw = _CHECK.read_bytes()
    if hashlib.sha256(raw).hexdigest() != _DIGEST:
        raise ValueError("The reserved CLI workflows changed.")
    return json.loads(raw)


def requests():
    """Expose only the actual predictor inputs for cross-split checks."""
    return [
        dict(id=f"{task['id']}-{i}", input=text)
        for task in _tasks()
        for i, text in enumerate(task["input"].split(". Then "))
    ]


def run(predict):
    """Predict each explicit clause once and verify every action in a fresh project."""
    cases = [_task(task, predict) for task in _tasks()]
    failed = [c["id"] for c in cases if not c["passed"]]
    multi = [c for c in cases if len(c["steps"]) > 1]
    steps = [s for c in cases for s in c["steps"]]
    return dict(
        total=len(cases),
        passed=len(cases) - len(failed),
        failed=failed,
        steps=len(steps),
        correctSteps=sum(s["command"] == s["expected"] for s in steps),
        verifiedSteps=sum(s["passed"] for s in steps),
        multiStep=len(multi),
        multiStepPassed=sum(c["passed"] for c in multi),
        cases=cases,
        sha256=_DIGEST,
    )
