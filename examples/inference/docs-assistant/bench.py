"""Benchmark first-token latency of a local Yoomi CLI documentation assistant."""

import argparse
import hashlib
import json
import platform
import runpy
import subprocess
import sys
import tempfile
from datetime import UTC, datetime
from importlib.metadata import version
from pathlib import Path
from statistics import median
from time import perf_counter_ns

HERE = Path(__file__).resolve().parent
ROUNDS, WARMUPS = 3, 4


def messages():
    help_text = (HERE / "help.txt").read_text()
    system = (
        "You are the Yoomi CLI documentation assistant. Choose the single best "
        "subcommand for the user's question. Use only the commands in this help text.\n\n"
        + help_text
        + "\nRespond with just the subcommand name, no arguments, punctuation or explanation."
    )
    return [
        {"role": "system", "content": system},
        {"role": "user", "content": "How can I read an MLflow log?"},
        {"role": "assistant", "content": "log"},
        {"role": "user", "content": "How can I follow a run that is already running?"},
        {"role": "assistant", "content": "watch"},
    ]


def prompts(tok, common, inputs):
    def encode(messages, generate):
        return list(
            tok.apply_chat_template(
                messages, tokenize=True, add_generation_prompt=generate
            )
        )

    prefix = encode(common, False)
    cases = []
    for row in inputs:
        question = row["prompt"]
        ids = encode([*common, {"role": "user", "content": question}], True)
        if ids[: len(prefix)] != prefix or len(ids) <= len(prefix) + 1:
            raise ValueError("Token prefix mismatch")
        cases.append(ids)
    return prefix, cases


def summarize(rows):
    report = verify(rows)
    stats = {
        mode + "_median_ms": round(
            median(t for row in rows for t in row[mode + "_ms"]), 3
        )
        for mode in ("full", "reuse")
    }
    stats.update(
        same_ids=sum(row["full_ids"] == row["reuse_ids"] for row in rows),
        full_correct=report["before"]["pass"],
        reuse_correct=report["after"]["pass"],
        regressed=report["regressed"],
        fixed=report["fixed"],
    )
    return stats, report


def replay(path):
    data = json.loads(path.read_text())
    rows = data["rows"]
    questions = json.loads((HERE / "questions.json").read_text())
    if [[row["prompt"], row["expected"]] for row in rows] != questions or len(
        rows
    ) != data["cases"]:
        raise ValueError("Recorded cases differ from questions.json")
    for row in rows:
        for mode in ("full", "reuse"):
            times = row[mode + "_ms"]
            if len(times) != data["rounds"] or not all(
                0 < t < float("inf") for t in times
            ):
                raise ValueError("Missing or invalid timings")
    stats, report = summarize(rows)
    if stats != data["summary"] or report != data["yoomi_regression"]:
        raise ValueError("Computed summary or regression report differs from recording")
    print(json.dumps(stats, indent=2))
    print("Recorded measurements agree. Yoomi regression status:", report["status"])


def main():
    parser = argparse.ArgumentParser()
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--model-dir", type=Path)
    modes.add_argument(
        "--check", type=Path, help="Rescore an existing recording without MLX"
    )
    args = parser.parse_args()
    if args.check:
        return replay(args.check)
    questions = json.loads((HERE / "questions.json").read_text())
    inputs = [
        dict(id=f"CLI-{i:02d}", prompt=q, expected=answer)
        for i, (q, answer) in enumerate(questions, 1)
    ]
    runtime = load_model(args.model_dir)
    data = measure(runtime, messages(), inputs)
    data["summary"], data["yoomi_regression"] = summarize(data["rows"])
    print(json.dumps(data, indent=2))


def load_model(root):
    import mlx.core as mx
    from mlx_lm import load

    # Reuse the existing MLX benchmark's prefill, cache reset, greedy decoding
    # and clock boundaries. Only the workload and verification change.
    kernel = runpy.run_path(str(HERE.parent / "prefix-cache" / "prefix_cache.py"))
    if root is None:
        from huggingface_hub import snapshot_download

        root = Path(
            snapshot_download(
                kernel["REPO"],
                revision=kernel["REV"],
                token=False,
                allow_patterns=["*.json", "*.safetensors", "merges.txt"],
            )
        )
    with (root / "model.safetensors").open("rb") as f:
        digest = hashlib.file_digest(f, "sha256").hexdigest()
    if digest != "ddffab9cbc7bf6dde941c6724841eeca8981fcfa81ca20ff8efff1396326d153":
        raise ValueError("Unexpected model weights")
    if not mx.metal.is_available():
        raise RuntimeError("Requires Apple silicon and Metal")
    mx.set_default_device(mx.gpu)
    model, tok = load(str(root))
    return model, tok, kernel, digest


def measure(runtime, common, inputs):
    import mlx.core as mx
    from mlx_lm.models.cache import make_prompt_cache

    model, tok, kernel, digest = runtime
    prefix, cases = prompts(tok, common, inputs)
    init = make_prompt_cache(model)
    kernel["prefill"](model, prefix, init)
    for i in range(WARMUPS):
        for cache in (None, init) if i % 2 == 0 else (init, None):
            kernel["run"](model, tok, cases[i % len(cases)], prefix, cache)
    del init
    mx.synchronize()
    start = perf_counter_ns()
    warm = make_prompt_cache(model)
    kernel["prefill"](model, prefix, warm)
    setup = kernel["elapsed"](start)
    rows = [
        dict(
            **row,
            suffix_tokens=len(ids) - len(prefix),
            full_ms=[],
            reuse_ms=[],
        )
        for row, ids in zip(inputs, cases, strict=True)
    ]
    for r in range(ROUNDS):
        for i, (ids, row) in enumerate(zip(cases, rows, strict=True)):
            arms = [("full", None), ("reuse", warm)]
            if (r + i) % 2:
                arms.reverse()
            for mode, cache in arms:
                ms, output = kernel["run"](model, tok, ids, prefix, cache)
                row[mode + "_ms"].append(ms)
                if row.setdefault(mode + "_ids", output) != output:
                    raise RuntimeError("Greedy output changed across rounds")
                row[mode + "_answer"] = tok.decode(
                    [t for t in output if t not in tok.eos_token_ids]
                )
                row[mode + "_capped"] = output[-1] not in tok.eos_token_ids
    return {
        "model": kernel["REPO"],
        "revision": kernel["REV"],
        "weights_sha256": digest,
        "utc": datetime.now(UTC).isoformat(timespec="seconds"),
        "chip": subprocess.check_output(
            ["sysctl", "-n", "machdep.cpu.brand_string"], text=True
        ).strip(),
        "device": "Metal GPU",
        "macos": platform.mac_ver()[0],
        "python": platform.python_version(),
        "packages": {
            p: version(p)
            for p in (
                "mlx",
                "mlx-lm",
                "transformers",
                "tokenizers",
                "huggingface-hub",
            )
        },
        "batch_size": 1,
        "greedy": True,
        "max_new_tokens": kernel["LIMIT"],
        "warmup_pairs": WARMUPS,
        "rounds": ROUNDS,
        "cases": len(rows),
        "prefix_tokens": len(prefix),
        "prefix_build_ms": setup,
        "rows": rows,
    }


def verify(rows):
    """Score decoded outputs. No real commands are executed from model responses."""
    with tempfile.TemporaryDirectory() as tmp:
        files = [Path(tmp) / f"{mode}.jsonl" for mode in ("full", "reuse")]
        for path in files:
            mode = path.stem
            with path.open("w") as f:
                for row in rows:
                    case = {k: row[k] for k in ("id", "prompt", "expected")}
                    case.update(
                        response=row[mode + "_answer"], capped=row[mode + "_capped"]
                    )
                    print(json.dumps(case), file=f)
        check = subprocess.run(
            [
                sys.executable,
                "-m",
                "yoomi",
                "regression",
                "--baseline",
                str(files[0]),
                "--candidate",
                str(files[1]),
                "--json",
            ],
            text=True,
            stdout=subprocess.PIPE,
        )
        # The default gate requires 100% correct answers. A measured failure
        # belongs in the report. Invalid or inconclusive evidence does not.
        if check.returncode not in (0, 1):
            check.check_returncode()
        return json.loads(check.stdout)


if __name__ == "__main__":
    main()
