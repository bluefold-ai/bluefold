"""Measure local, paired time to first token (TTFT), serial batch size one."""

import argparse
import hashlib
import json
import platform
import subprocess
from datetime import UTC, datetime
from importlib.metadata import version
from pathlib import Path
from statistics import median
from time import perf_counter_ns

import mlx.core as mx
from mlx_lm import load
from mlx_lm.models.cache import make_prompt_cache, trim_prompt_cache

REPO = "mlx-community/Qwen2.5-0.5B-Instruct-4bit"
REV = "a5339a4131f135d0fdc6a5c8b5bbed2753bbe0f3"
N, WARMUPS, ROUNDS, LIMIT = 24, 4, 3, 8
LABELS = ("settled", "pending", "unknown")
RULE = (
    "Read a refund record. Copy the status field exactly. "
    "Reply with just one lowercase word: settled, pending, or unknown."
)


def record(i, status):
    return f"Refund RF-{i:04d} | region={['NA', 'EU', 'APAC', 'UK'][i % 4]} | status={status}"


def system():
    samples = []
    for i in range(1, 49):
        label = LABELS[i % 3]
        samples.append(f"{record(i, label)}\nAnswer: {label}")
    return RULE + "\nExamples:\n" + "\n".join(samples) + "\n" + RULE


def elapsed(start):
    mx.synchronize()
    return round((perf_counter_ns() - start) / 1e6, 3)


def prefill(model, ids, cache):
    # Force each KV layer. The discarded prefill logits need not be evaluated.
    model(mx.array(ids)[None], cache=cache)
    mx.eval([c.state for c in cache])


def run(model, tok, ids, prefix, cached):
    mx.synchronize()
    start = perf_counter_ns()
    cache = cached if cached is not None else make_prompt_cache(model)
    remaining = ids[len(prefix) :] if cached is not None else ids
    prefill(model, remaining[:-1], cache)
    output = []
    next_id = ids[-1]
    for step in range(LIMIT):
        logits = model(mx.array([[next_id]]), cache=cache)
        next_id = int(mx.argmax(logits[0, -1]).item())
        if step == 0:
            ttft = elapsed(start)
        output.append(next_id)
        if next_id in tok.eos_token_ids:
            break
    if cached is not None:
        # The final predicted token has not yet been fed back to the model.
        count = len(remaining) + len(output) - 1
        if trim_prompt_cache(cache, count) != count or any(
            c.offset != len(prefix) for c in cache
        ):
            raise RuntimeError("Failed to restore prefix cache")
    return ttft, output


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model-dir", type=Path)
    args = p.parse_args()
    root = args.model_dir
    if root is None:
        from huggingface_hub import snapshot_download

        root = Path(
            snapshot_download(
                REPO,
                revision=REV,
                token=False,
                allow_patterns=["*.json", "*.safetensors", "merges.txt"],
            )
        )
    weights = root / "model.safetensors"
    with weights.open("rb") as f:
        digest = hashlib.file_digest(f, "sha256").hexdigest()
    if digest != "ddffab9cbc7bf6dde941c6724841eeca8981fcfa81ca20ff8efff1396326d153":
        raise ValueError("Unexpected model weights")
    chip = subprocess.check_output(
        ["sysctl", "-n", "machdep.cpu.brand_string"], text=True
    ).strip()
    if not mx.metal.is_available():
        raise RuntimeError("Requires Apple Silicon and Metal")
    mx.set_default_device(mx.gpu)
    model, tok = load(str(root))

    def encode(messages, generate):
        return list(
            tok.apply_chat_template(
                messages, tokenize=True, add_generation_prompt=generate
            )
        )

    common = [{"role": "system", "content": system()}]
    prefix = encode(common, False)

    def case(i):
        target = LABELS[(i + i // 4) % 3]
        question = record(i, target) + "\nAnswer:"
        ids = encode(common + [{"role": "user", "content": question}], True)
        if ids[: len(prefix)] != prefix or len(ids) <= len(prefix) + 1:
            raise ValueError("Token prefix mismatch")
        return question, target, ids

    prompts = [case(1000 + i) for i in range(N)]
    # Warm the model and GPU kernels before measuring the one-time prefix build.
    init = make_prompt_cache(model)
    prefill(model, prefix, init)
    for i in range(WARMUPS):
        ids = case(9000 + i)[2]
        for arm in (None, init) if i % 2 == 0 else (init, None):
            run(model, tok, ids, prefix, arm)
    del init
    mx.synchronize()
    start = perf_counter_ns()
    cache = make_prompt_cache(model)
    prefill(model, prefix, cache)
    setup_ms = elapsed(start)
    rows = [
        {
            "question": q,
            "expected": label,
            "suffix_tokens": len(ids) - len(prefix),
            "full_ms": [],
            "reuse_ms": [],
        }
        for q, label, ids in prompts
    ]
    for r in range(ROUNDS):
        for i, ((_, _, ids), row) in enumerate(zip(prompts, rows, strict=True)):
            arms = [("full", None), ("reuse", cache)]
            if (r + i) % 2:
                arms.reverse()
            for name, arm in arms:
                t, output = run(model, tok, ids, prefix, arm)
                row[name + "_ms"].append(t)
                k = name + "_ids"
                if row.setdefault(k, output) != output:
                    raise RuntimeError(
                        f"Greedy token IDs varied across rounds for {name} case {i}"
                    )
    for row in rows:
        for arm in ("full", "reuse"):
            ids = row[arm + "_ids"]
            row[arm + "_answer"] = tok.decode(
                [i for i in ids if i not in tok.eos_token_ids]
            )
    stats = {
        arm + "_median_ms": round(
            median(t for row in rows for t in row[arm + "_ms"]), 3
        )
        for arm in ("full", "reuse")
    }
    for arm in ("full", "reuse"):
        stats[arm + "_correct"] = sum(
            r[arm + "_answer"].strip() == r["expected"] for r in rows
        )
    stats["same_ids"] = sum(r["full_ids"] == r["reuse_ids"] for r in rows)
    stats["same_answers"] = sum(r["full_answer"] == r["reuse_answer"] for r in rows)
    print(
        json.dumps(
            {
                "model": REPO,
                "revision": REV,
                "weights_sha256": digest,
                "utc": datetime.now(UTC).isoformat(timespec="seconds"),
                "chip": chip,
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
                "max_new_tokens": LIMIT,
                "warmup_pairs": WARMUPS,
                "rounds": ROUNDS,
                "cases": N,
                "order": "full first when (zero-based row + zero-based round) is even, otherwise reuse first",
                "prefix_tokens": len(prefix),
                "prefix_build_ms": setup_ms,
                "summary": stats,
                "rows": rows,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
