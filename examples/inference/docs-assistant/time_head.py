"""Time warm single-request responses on the 216 development questions only."""

import argparse
import hashlib
import json
import subprocess
from datetime import UTC, datetime
from pathlib import Path
from time import perf_counter_ns

import assistant
import auto_repair
import bench
import command_head as head
import continue_repair
import numpy as np

ROUNDS = 3


def incumbent(model_dir):
    from mlx_lm.models.cache import make_prompt_cache

    catalog = auto_repair.index(continue_repair.frozen()["aliases"])
    model, tok, kernel, _ = bench.load_model(model_dir)
    messages = assistant.instructions(bench.messages(), "explicit")
    prefix, _ = bench.prompts(tok, messages, [])
    cache = make_prompt_cache(model)
    kernel["prefill"](model, prefix, cache)

    def respond(question):
        command = auto_repair.route(question, catalog)
        if command is not None:
            return command, False
        prompt = assistant.request(question, "explicit")
        ids = list(
            tok.apply_chat_template(
                [*messages, {"role": "user", "content": prompt}],
                tokenize=True,
                add_generation_prompt=True,
            )
        )
        if ids[: len(prefix)] != prefix:
            raise ValueError("Changed Qwen prefix")
        _, output = kernel["run"](model, tok, ids, prefix, cache)
        if output[-1] not in tok.eos_token_ids:
            raise ValueError("Capped fallback")
        return tok.decode(output[:-1]), True

    return respond


def selected(project, model_dir, selection):
    path = project / "command-head.npz"
    if hashlib.sha256(path.read_bytes()).hexdigest() != selection["weights_sha256"]:
        raise ValueError("Selected weights changed")
    with np.load(path) as archive:
        params = dict(archive)
    spec = selection["spec"]
    runtimes = {name: head.load(name, model_dir) for name in spec["models"]}

    def respond(question):
        (pick,) = head.infer(spec, params, [question], model_dir, runtimes=runtimes)
        if pick is None:
            raise ValueError("Unexpected abstention on the refit workload")
        return pick, False

    return respond


def summarize(samples):
    ms = np.asarray(samples) / 1e6
    return dict(
        p50_ms=round(float(np.median(ms)), 4),
        p95_ms=round(float(np.percentile(ms, 95)), 4),
        mean_ms=round(float(ms.mean()), 4),
        totals_ms=[round(float(s), 3) for s in ms.sum(axis=1)],
        mean_total_ms=round(float(ms.sum(axis=1).mean()), 3),
    )


def measure(project, model_dir):
    _, rows = head.datasets()
    selection = json.loads((head.DATA / "selection.json").read_text())
    picks = selection["refit"]["picks"]
    if len(rows) != 216 or len(picks) != len(rows) or None in picks:
        raise ValueError("Expected 216 refit predictions without abstentions")
    methods = dict(
        incumbent=incumbent(model_dir),
        refit=selected(project, model_dir, selection),
    )
    times = {name: [[] for _ in range(ROUNDS)] for name in methods}
    # Both paths materialize answers synchronously. Keep expected values and
    # verification outside the timer. Pass -1 primes every model and route.
    for run in range(-1, ROUNDS):
        for i, row in enumerate(rows):
            expected = dict(
                incumbent=(row["after"], row["afterCall"]),
                refit=(picks[i], False),
            )
            question = row["prompt"]
            for name in reversed(methods) if (run + i) % 2 else methods:
                respond = methods[name]
                start = perf_counter_ns()
                actual = respond(question)
                elapsed = perf_counter_ns() - start
                if actual != expected[name]:
                    raise ValueError(f"{name} changed on {row['id']}: {actual}")
                if run >= 0:
                    times[name][run].append(elapsed)
    return dict(
        utc=datetime.now(UTC).isoformat(timespec="seconds"),
        chip=subprocess.check_output(
            ["sysctl", "-n", "machdep.cpu.brand_string"], text=True
        ).strip(),
        workload="development.json, in recorded order, no refit abstentions",
        method="Resident MLX, one request at a time, alternating order by request and pass. Includes routing, tokenization and final answers. Excludes loading and prefix setup.",
        cases=len(rows),
        warmup_passes=1,
        rounds=ROUNDS,
        selected=selection["selected"],
        verified_predictions_per_method=(ROUNDS + 1) * len(rows),
        incumbent=dict(
            calls_per_pass=sum(r["afterCall"] for r in rows),
            **summarize(times["incumbent"]),
        ),
        refit=dict(
            calls_per_pass=len(picks) * len(selection["spec"]["models"]),
            **summarize(times["refit"]),
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("project", type=Path)
    parser.add_argument("--model-dir", type=Path, required=True)
    args = parser.parse_args()
    result = measure(args.project, args.model_dir)
    continue_repair.write(head.DATA / "latency.json", result)
    print(json.dumps(result, indent=2))
