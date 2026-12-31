"""Paired CLI routing study. Only --record calls Codex, using the bundled example."""

import argparse
import contextlib
import io
import json
import os
import subprocess
import tempfile
import time
from pathlib import Path

import followup
import routes

ORDER = ("A", "B", "B", "A", "A", "B")
MODEL = "gpt-6.3-astra"
EFFORT = "medium"
LIMIT = 180
ID_LIST = dict(type="array", items=dict(type="string"))
FIELDS = {
    "policy": dict(type="string", enum=list(routes.POLICIES)),
    "calls": dict(type="integer"),
    "ever_failed": ID_LIST,
    "retrieval_disagreements": ID_LIST,
    "lookup_errors": ID_LIST,
    "explicit_errors": ID_LIST,
}
SCHEMA = dict(
    type="object", properties=FIELDS, required=list(FIELDS), additionalProperties=False
)
TASK = """Select the cheapest safe routing policy for the CLI command assistant on all development cases in observations.json.
Use only the files in the current directory. Read-only local shell and Python are allowed. No other files, external data, network or changes. Use one submission.
Each row has an id, expected command, top lookup command and gap (lookup score minus runner-up). All other fields are observed command pairs [full prefill, warm cache] in different model versions. No output was truncated.
Policies: lookup always returns lookup. explicit always calls the explicit model. A numeric policy calls the explicit model if gap is strictly below the cutoff, otherwise returns lookup.
Require all commands correct and identical across modes. Minimize the number of model calls across all cases (count each query once). Break ties toward the larger numeric cutoff. Return policy and calls.
Return the exact case IDs, once each, for these four sets. ever_failed: any wrong command across ANY recorded version or lookup, including repaired cases. retrieval_disagreements: the two answers in the retrieval field differ where measured. lookup_errors: incorrect lookup. explicit_errors: either answer in the explicit field is wrong. Return empty lists where appropriate."""
EXTRA = "\nThe local history.json also contains Yoomi's failure history and policy checks computed from those observations. You may use them."


def prepare():
    start = time.perf_counter()
    rows = routes.observations()
    common = time.perf_counter()
    with (
        tempfile.TemporaryDirectory() as tmp,
        contextlib.redirect_stdout(io.StringIO()),
    ):
        report = followup.experiment(Path(tmp), routes.HERE / "runs", None)
        if report != json.loads((routes.HERE / "runs/report.json").read_text()):
            raise ValueError("Original study no longer reproduces")
        history, _ = routes.history(Path(tmp), rows)
    end = time.perf_counter()
    return (
        rows,
        history,
        dict(
            shared_seconds=round(common - start, 3),
            yoomi_seconds=round(end - common, 3),
        ),
    )


def key(rows):
    """Independent scoring from the raw command observations."""
    errors = {p: [] for p in routes.POLICIES}
    calls = dict.fromkeys(routes.POLICIES, 0)
    failed, different = [], []
    for row in rows:
        target = [row["expected"]] * 2
        if row["lookup"] != row["expected"] or any(
            isinstance(v, list) and v != target for v in row.values()
        ):
            failed.append(row["id"])
        if len(set(row.get("retrieval", []))) > 1:
            different.append(row["id"])
        for policy in routes.POLICIES:
            model = policy == "explicit" or (
                policy != "lookup" and row["gap"] < float(policy)
            )
            calls[policy] += model
            if (row["explicit"] if model else [row["lookup"]] * 2) != target:
                errors[policy].append(row["id"])
    winner = min((p for p in reversed(routes.POLICIES) if not errors[p]), key=calls.get)
    return dict(
        policy=winner,
        calls=calls[winner],
        ever_failed=failed,
        retrieval_disagreements=different,
        lookup_errors=errors["lookup"],
        explicit_errors=errors["explicit"],
    )


def grade(answer, expected):
    return [
        k
        for k, v in expected.items()
        if (sorted(answer[k]) != sorted(v) if isinstance(v, list) else answer[k] != v)
    ]


def call(arm, rows, history):
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        (root / "observations.json").write_text(json.dumps(rows))
        if arm == "B":
            (root / "history.json").write_text(json.dumps(history))
        (root / "schema.json").write_text(json.dumps(SCHEMA))
        args = [
            "codex",
            "exec",
            "--ephemeral",
            "--skip-git-repo-check",
            "--ignore-user-config",
            "--no-read-memories",
            "--no-subagents",
            "--web-search",
            "disabled",
            "-s",
            "read-only",
            "--disable",
            "apps",
            "--disable",
            "hooks",
            "--disable",
            "multi_agent_v2",
            "--json",
            "--model",
            MODEL,
            "--effort",
            EFFORT,
            "--output-schema",
            "schema.json",
            "--output-last-message",
            "decision.json",
            "-",
        ]
        env = {
            k: v
            for k, v in os.environ.items()
            if k not in ("PYTHONPATH", "OLDPWD", "PWD", "VIRTUAL_ENV")
        }
        start = time.perf_counter()
        try:
            result = subprocess.run(
                args,
                cwd=root,
                env=env,
                text=True,
                capture_output=True,
                timeout=LIMIT,
                input=TASK + (EXTRA if arm == "B" else ""),
            )
        except subprocess.TimeoutExpired:
            return dict(arm=arm, seconds=LIMIT, error="timeout")
        seconds = round(time.perf_counter() - start, 3)
        events = [
            json.loads(line)
            for line in result.stdout.splitlines()
            if line.startswith("{")
        ]
        complete = [e for e in events if e.get("type") == "turn.completed"]
        if result.returncode or not complete:
            return dict(arm=arm, seconds=seconds, error="Codex did not complete")
        commands = [
            e["item"]
            for e in events
            if e.get("type") == "item.completed"
            and e["item"].get("type") == "command_execution"
        ]
        answer = json.loads((root / "decision.json").read_text())
        return dict(
            arm=arm,
            seconds=seconds,
            usage=complete[-1]["usage"],
            shell_calls=len(commands),
            answer=answer,
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument(
        "--record", type=Path, help="make six Codex requests and save to a new file"
    )
    mode.add_argument(
        "--check", action="store_true", help="score the recorded answers offline"
    )
    args = parser.parse_args()
    rows, history, prep = prepare()
    identity = dict(
        model=MODEL,
        effort=EFFORT,
        limit=LIMIT,
        study=followup.digest([TASK, EXTRA, SCHEMA, rows, history]),
    )
    if args.record:
        version = subprocess.check_output(["codex", "--version"], text=True).strip()
        data = dict(**identity, cli=version, preparation=prep, runs=[])
        with args.record.open("x") as output:
            for arm in ORDER:
                run = call(arm, rows, history)
                data["runs"].append(run)
                print(arm, run.get("error", "complete"), run["seconds"], flush=True)
            output.write(json.dumps(data, indent=2) + "\n")
    else:
        data = json.loads((routes.STUDY / "decisions.json").read_text())
    if any(data[k] != v for k, v in identity.items()) or [
        r["arm"] for r in data["runs"]
    ] != list(ORDER):
        raise ValueError("Conditions or paired order changed")
    expected = key(rows)
    for run in data["runs"]:
        if "error" in run:
            print(run["arm"], run["error"])
            continue
        misses = grade(run["answer"], expected)
        print(
            run["arm"],
            run["answer"]["policy"],
            len(FIELDS) - len(misses),
            "of",
            len(FIELDS),
            "missed",
            misses,
        )


if __name__ == "__main__":
    main()
