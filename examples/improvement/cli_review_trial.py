"""Measure one local Qwen review per public request, then replay allocations.

Run with --server /path/to/llama-server --model /path/to/Qwen3-8B-Q4_K_M.gguf
--output NEW_FOLDER, using llama.cpp b13876 on Apple silicon. The stored
dist/p36/routes.json and dist/p37/cli-gaps.json define the local choices.
To regenerate missing gaps from P36, pass --encoder and --reranker with the
original model directories and archives. Use --replay FOLDER to recompute
the projection from saved replies and workflow verdicts. Add --output
NEW_FOLDER to re-execute the five sets of CLI tasks without model inference.

Each allocation uses the same measured public answers. Reviewer time sums
warm HTTP calls from the shared recording. It excludes local prediction,
startup and tool execution. The 1,000 random draws reuse those same replies.
"""

import argparse
import hashlib
import json
import math
import random
import secrets
import socket
import subprocess
import tempfile
import time
from contextlib import contextmanager
from http.client import HTTPConnection
from pathlib import Path
from statistics import fmean
from time import perf_counter

from . import cli_benchmark as benchmark
from . import cli_benchmark_reader as reader
from . import cli_tasks, cli_workflows
from .cli_discovery import _catalog, _read, _save

MODEL = "a3de86cd1c132c822487ededd47a324c50491393e6565cd14bafa40d0b8e686f"
LETTERS = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijkl"
QUOTAS = {"dev": 50, "work": 4, "wf": 9}
SEEDS = 1000


def _random(groups, seed):
    rng = random.Random(seed)
    return {key for k, n in QUOTAS.items() for key in rng.sample(groups[k], n)}


def _plan(rows, routes, gaps):
    ids = [r["id"] for r in rows]
    old = {r["id"]: r["baseline"] for r in routes}
    labels = _catalog()
    if any(r[k] not in labels for r in routes for k in ("baseline", "specialist")):
        raise ValueError("Use supported local commands.")
    if (
        len(old) != len(routes)
        or len(old) != len(ids)
        or set(ids) != old.keys()
        or old.keys() != gaps.keys()
    ):
        raise ValueError("Match every input, route and margin exactly once.")
    if any(
        type(x) not in (int, float) or not math.isfinite(x) or x < 0
        for x in gaps.values()
    ):
        raise ValueError("Expected finite nonnegative margins.")
    groups = {k: [i for i in ids if i.startswith(k + "-")] for k in QUOTAS}
    disputed = {r["id"] for r in routes if r["baseline"] != r["specialist"]}
    if sum(map(len, groups.values())) != len(ids) or any(
        len(disputed.intersection(groups[k])) != n for k, n in QUOTAS.items()
    ):
        raise ValueError("Disagreements must match the frozen per-source quotas.")

    def risk(key):
        return (0.1 * (key in disputed) - gaps[key], key)

    selected = {
        i
        for k, n in QUOTAS.items()
        for i in sorted(groups[k], key=risk, reverse=True)[:n]
    }
    options = dict(zip(LETTERS, labels, strict=True))
    catalog = "\n".join(f"{k}) {v}: {labels[v]}" for k, v in options.items())
    prefix = (
        "<|im_start|>system\nChoose the single best Yoomi CLI command for the user's requested action. "
        "Use the action they want now, ignoring actions they have completed or ruled out. "
        "Return only the case-sensitive letter next to the best choice.\n"
        + catalog
        + "<|im_end|>\n<|im_start|>user\n"
    )
    return dict(
        modelSHA256=MODEL,
        context=4096,
        prefix=prefix,
        suffix="\n/no_think<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n",
        settings=dict(
            temperature=0,
            n_predict=1,
            grammar="root ::= [A-Za-l]",
            cache_prompt=True,
            seed=37,
        ),
        options=options,
        groups=groups,
        quotas=QUOTAS,
        randomSeeds=SEEDS,
        baseline=old,
        gap=gaps,
        priority="0.1 * disagreement - specialist margin, descending, then ID descending",
        requestsSHA256=hashlib.sha256(
            json.dumps(rows, sort_keys=True).encode()
        ).hexdigest(),
        arms=dict(
            local=[],
            disagreement=sorted(disputed),
            risk=sorted(selected),
            random0=sorted(_random(groups, 0)),
            full=ids,
        ),
    )


def _review(conn, token, plan, text):
    payload = dict(plan["settings"], prompt=plan["prefix"] + text + plan["suffix"])
    start = perf_counter()
    conn.request(
        "POST",
        "/completion",
        json.dumps(payload),
        {"Content-Type": "application/json", "Authorization": "Bearer " + token},
    )
    result = conn.getresponse()
    data = json.loads(result.read())
    ms = 1000 * (perf_counter() - start)
    if (
        result.status != 200
        or data.get("truncated")
        or data.get("tokens_predicted") != 1
        or data.get("content") not in plan["options"]
    ):
        raise ValueError(
            f"Expected one valid option from local reviewer (HTTP {result.status})."
        )
    return dict(
        prediction=plan["options"][data["content"]],
        elapsedMs=ms,
        promptTokens=data["tokens_evaluated"],
        generated=data["tokens_predicted"],
        timings=data["timings"],
    )


def collect(rows, plan, folder, port, token):
    """Warm once on an ungraded string, then collect one blind answer per request."""
    connection = HTTPConnection("127.0.0.1", port, timeout=90)
    try:
        warm = _review(connection, token, plan, "Choose one letter.")
        _save(folder / "warmup.json", warm)
        records = []
        for row in rows:
            records.append(
                dict(id=row["id"], **_review(connection, token, plan, row["input"]))
            )
        _save(folder / "reviews.json", records)
    finally:
        connection.close()


def _answers(plan, records, chosen):
    predictions = {r["id"]: r["prediction"] for r in records}
    if (
        len(predictions) != len(records)
        or predictions.keys() != plan["baseline"].keys()
        or not set(predictions.values()) <= set(plan["options"].values())
        or any(
            r["generated"] != 1
            or not 0 < r["promptTokens"] < plan["context"]
            or r["timings"]["cache_n"] < 0
            or r["timings"]["prompt_n"] < 1
            or r["timings"]["cache_n"] + r["timings"]["prompt_n"] != r["promptTokens"]
            or not math.isfinite(r["elapsedMs"])
            or r["elapsedMs"] < 0
            for r in records
        )
    ):
        raise ValueError("Require one valid reviewer prediction per public input.")
    return {
        k: predictions[k] if k in chosen else v for k, v in plan["baseline"].items()
    }


def execute(plan, records, folder):
    """Run all benchmark fixtures for the named allocations using frozen replies."""
    for name, keys in plan["arms"].items():
        answers = _answers(plan, records, set(keys))
        result = reader.evaluate([dict(id=k, prediction=v) for k, v in answers.items()])
        _save(folder / (name + ".json"), result)


def _tasks():
    # A multi-step task counts once and requires every command in order.
    return {
        "dev": {r["id"]: {r["id"]: r["expected"]} for r in reader._cases()},
        "work": {
            t["id"]: {f"{t['id']}-{i}": y for i, y in enumerate(t["expected"])}
            for t in cli_tasks._tasks()
        },
        "wf": {r["id"]: {r["id"]: r["expected"]} for r in cli_workflows._tasks()},
    }


def _pass(tasks, answers):
    return {
        k
        for k, steps in tasks.items()
        if all(answers[i] == y for i, y in steps.items())
    }


def _expect(steps, base, full, n, quota):
    """Exact chance of choosing all necessary repairs and no harmful changes."""
    need = avoid = 0
    for k, y in steps.items():
        if base[k] != y and full[k] != y:
            return 0.0
        need += base[k] != y
        avoid += full[k] != y
    if need > quota or avoid > n - quota:
        return 0.0
    return math.comb(n - need - avoid, quota - need) / math.comb(n, quota)


def _cost(records, chosen):
    used = [r for r in records if r["id"] in chosen]
    times = sorted(r["elapsedMs"] for r in used)
    return dict(
        calls=len(used),
        promptTokens=sum(r["promptTokens"] for r in used),
        computedTokens=sum(r["timings"]["prompt_n"] for r in used),
        outputTokens=sum(r["generated"] for r in used),
        reviewerMs=sum(times),
        reviewerP95Ms=times[math.ceil(0.95 * len(times)) - 1] if times else None,
    )


def _checked(report, passed):
    original, added = report["original"], report["added"]
    if (
        report["development"]["correct"] != len(passed["dev"])
        or original["passed"] != len(passed["work"])
        or added["passed"] != len(passed["wf"])
        or original["total"] != len(original["cases"])
        or added["total"] != len(added["rows"])
        or {r["id"] for r in original["cases"] if r["passed"]} != passed["work"]
        or {r["id"] for r in added["rows"] if r["passed"]} != passed["wf"]
    ):
        raise ValueError("Executable workflow did not match the all-steps projection.")


def summary(plan, records, folder):
    tasks = _tasks()
    baseline = plan["baseline"]
    full = _answers(plan, records, set(baseline))
    initial = {k: _pass(t, baseline) for k, t in tasks.items()}

    def score(chosen):
        answers = {k: full[k] if k in chosen else v for k, v in baseline.items()}
        passed = {k: _pass(t, answers) for k, t in tasks.items()}
        return passed, dict(
            dev=len(passed["dev"]),
            original=len(passed["work"]),
            added=len(passed["wf"]),
            tasks=len(passed["work"]) + len(passed["wf"]),
            **_cost(records, chosen),
        )

    arms = {}
    for name, ids in plan["arms"].items():
        passed, metrics = score(set(ids))
        _checked(_read(folder / (name + ".json")), passed)
        arms[name] = dict(
            metrics,
            changes={
                k: dict(
                    fixed=sorted(passed[k] - initial[k]),
                    lost=sorted(initial[k] - passed[k]),
                )
                for k in tasks
            },
        )
    expected = {
        k: sum(
            _expect(steps, baseline, full, len(plan["groups"][k]), n)
            for steps in tasks[k].values()
        )
        for k, n in QUOTAS.items()
    }
    expected["tasks"] = expected["work"] + expected["wf"]
    draws = [score(_random(plan["groups"], seed))[1] for seed in range(SEEDS)]
    return dict(
        arms=arms,
        randomExpectation=expected,
        randomMean={k: fmean(r[k] for r in draws) for k in draws[0]},
        randomDraws=SEEDS,
        randomAtLeast={
            name: {
                k: sum(r[k] >= arms[name][k] for r in draws) for k in ("dev", "tasks")
            }
            for name in ("disagreement", "risk")
        },
        notes="Recorded reviewer requests only, no end-to-end cost. The 1,000 random draws project all correct clauses without execution. The five named arms verify the CLI offline.",
    )


def _gaps(root, encoder, reranker, rows, routes):
    if not encoder or not reranker:
        raise ValueError(
            "Supply the original encoder and reranker to regenerate margins."
        )
    data, protocol, _, _ = benchmark._load(root)
    models, _ = benchmark._models(data, root, encoder, reranker, protocol)
    old = {r["id"]: r["specialist"] for r in routes}
    saved = {
        r["id"]: r["candidate"]
        for r in _read(root / "p36/predictions.json")["development"]
    }
    result = {}
    for r in rows:
        item = saved.get(r["id"]) or models[1](r["input"])
        if item["specialist"] != old[r["id"]]:
            raise ValueError("Archived and reproduced specialist answers differ.")
        result[r["id"]] = item["gap"]
    return result


@contextmanager
def local_server(server, model, context):
    """Run one offline, loopback-only reviewer and always reap it on exit."""
    benchmark._check(model, MODEL)
    with tempfile.TemporaryDirectory() as tmp:
        token = secrets.token_urlsafe(32)
        key = Path(tmp) / "api-key"
        key.write_text(token + "\n", encoding="utf-8")
        with socket.socket() as sock:
            sock.bind(("127.0.0.1", 0))
            port = sock.getsockname()[1]
        command = [
            str(server.resolve()),
            "--offline",
            "--host",
            "127.0.0.1",
            "--port",
            str(port),
            "--model",
            str(model.resolve()),
            "--ctx-size",
            str(context),
            "--parallel",
            "1",
            "--api-key-file",
            str(key),
            "--no-webui",
            "--cache-ram",
            "0",
            "--n-gpu-layers",
            "all",
        ]
        proc = subprocess.Popen(command, env={"HOME": tmp, "PATH": "/usr/bin:/bin"})
        try:
            end = perf_counter() + 90
            while perf_counter() < end and proc.poll() is None:
                conn = HTTPConnection("127.0.0.1", port, timeout=2)
                try:
                    conn.request("GET", "/health")
                    if conn.getresponse().status == 200:
                        break
                except OSError:
                    pass
                finally:
                    conn.close()
                time.sleep(0.2)
            else:
                raise RuntimeError("Local reviewer unavailable.")
            yield port, token
        finally:
            if proc.poll() is None:
                proc.terminate()
            try:
                proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()


def _live(server, model, folder, plan, rows):
    with local_server(server, model, plan["context"]) as (port, token):
        collect(rows, plan, folder, port, token)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("dist"))
    for name in ("output", "server", "model", "encoder", "reranker", "replay"):
        parser.add_argument("--" + name, type=Path)
    args = parser.parse_args()
    if not args.replay and not (args.server and args.model and args.output):
        parser.error("Choose --replay or supply --server, --model and --output.")
    rows = reader.requests()
    routes = _read(args.root / "p36/routes.json")
    if args.replay:
        checksum = args.replay / "plan.sha256"
        if checksum.exists():
            benchmark._check(
                args.replay / "plan.json",
                checksum.read_text(encoding="utf-8").split()[0],
            )
        stored = _read(args.replay / "plan.json")
        plan = _plan(rows, routes, stored["gap"])
        if plan != stored:
            raise ValueError("The recorded plan no longer matches this comparison.")
        records = _read(args.replay / "reviews.json")
    else:
        path = args.root / "p37/cli-gaps.json"
        gaps = (
            _read(path)
            if path.exists()
            else _gaps(args.root, args.encoder, args.reranker, rows, routes)
        )
        plan = _plan(rows, routes, gaps)
    if args.output:
        args.output.mkdir(parents=True, exist_ok=False)
        plan_file = args.output / "plan.json"
        _save(plan_file, plan)
        digest = hashlib.sha256(plan_file.read_bytes()).hexdigest()
        (args.output / "plan.sha256").write_text(
            digest + "  plan.json\n", encoding="utf-8"
        )
        if args.replay:
            _save(args.output / "reviews.json", records)
        else:
            _live(args.server, args.model, args.output, plan, rows)
            records = _read(args.output / "reviews.json")
        execute(plan, records, args.output)
    result = summary(plan, records, args.output or args.replay)
    if args.output:
        _save(args.output / "summary.json", result)
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
