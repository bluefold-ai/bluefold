"""Select a shared KV prefix on local catalog requests, or replay the recording on CPU."""

import argparse
import hashlib
import json
import math
import os
import platform
from datetime import UTC, datetime
from importlib.metadata import version
from pathlib import Path
from statistics import median
from time import perf_counter_ns

from yoomi.improvement import Goal, Measurement, optimize

HERE = Path(__file__).with_suffix("")
REVISION = "12fd25f77366fa6b3b4b768ec3050bf629380bac"
WEIGHTS = "5af571cbf074e6d21a03528d2330792e532ca608f24ac70a143f6b369968ab8c"
CANDIDATES = {"cache-16": 16, "cache-32": 32}
SPLITS = {
    "examples": (0, ("socks", "dress", "belt", "skirt", "gloves")),
    "warmup": (9300, ("hat", "tie", "coat")),
    "development": (1000, ("shirt", "jacket")),
    "validation": (2000, ("pants", "sweater")),
}
ROUNDS = 3
GOAL = Goal(
    metric="medianTtftMs",
    direction="minimize",
    minimums={"accuracy": 100, "sameTokens": 24},
    max_increase_pct={"p95TtftMs": 0},
)


def _item(split, i):
    start, products = SPLITS[split]
    product = (
        products[i // 12]
        if split in ("development", "validation")
        else products[i % len(products)]
    )
    color = ("red", "green", "blue", "white")[i % 4]
    size = ("small", "medium", "large")[i % 3]
    return {
        "prompt": f"{product} #{start + i:04d}, size: {size}, color: {color}\nVariant:",
        "expected": f" {color} {size}\n",
    }


def _valid_ms(t):
    return type(t) in (int, float) and math.isfinite(t) and t > 0


def _measure(rows, name, build_ms):
    outcomes, times = {}, []
    matched = 0
    for row in rows:
        evidence = row[name]
        tokens, samples = evidence["tokens"], evidence["ms"]
        if (
            not isinstance(samples, list)
            or len(samples) != ROUNDS
            or not all(map(_valid_ms, samples))
            or not isinstance(tokens, list)
            or len(tokens) != 3
            or any(type(t) is not int or t < 0 for t in tokens)
            or not isinstance(evidence["answer"], str)
        ):
            raise ValueError("Expected three timings and a three-token completion.")
        times.extend(samples)
        matched += tokens == row["fresh"]["tokens"]
        outcomes[row["prompt"]] = evidence["answer"] == row["expected"]
    return Measurement(
        outcomes,
        metrics=dict(
            medianTtftMs=median(times),
            p95TtftMs=sorted(times)[math.ceil(0.95 * len(times)) - 1],
            cacheBuildMs=build_ms,
            sameTokens=matched,
        ),
    )


def evaluator(data, collect, make_item):
    """Measure fresh prefill and the requested caches together, live or offline."""
    setup = data["cacheBuildMs"]
    if set(setup) != set(CANDIDATES) or not all(map(_valid_ms, setup.values())):
        raise ValueError("Missing prefix construction time.")

    def run(split, candidates):
        names = ("fresh", *candidates)
        items = [make_item(split, i) for i in range(24)]
        if collect:
            data[split] = collect(items, names)
        rows = data[split]
        if len(rows) != len(items) or any(
            set(row) != {*item, *names} or not item.items() <= row.items()
            for item, row in zip(items, rows, strict=True)
        ):
            raise ValueError(f"Expected the frozen {split} items and arms.")
        return _measure(rows, "fresh", 0), {
            name: _measure(rows, name, setup[name]) for name in candidates
        }

    return run


def evaluate(data, collect=None):
    """Use the same scoring and winner-only validation for live runs and replay."""
    run = evaluator(data, collect, _item)
    baseline, development = run("development", CANDIDATES)

    def validate(name):
        fresh, results = run("validation", (name,))
        return fresh, results[name]

    return optimize(
        baseline,
        {name: lambda name=name: development[name] for name in CANDIDATES},
        goal=GOAL,
        budget=len(CANDIDATES),
        validate=validate,
    )


def _sha256(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def plan_hash(folder=HERE):
    plan = (folder / "plan.md").read_text(encoding="utf-8")
    return hashlib.sha256(plan.encode()).hexdigest()


def record(
    root,
    *,
    make_item=_item,
    instruction="Extract each product variant as color then size.\n",
    folder=HERE,
    score=evaluate,
):
    """Run a new Metal benchmark. Require local files and never download weights."""
    os.environ["HF_HUB_OFFLINE"] = "1"
    import mlx.core as mx
    from mlx_lm import load
    from mlx_lm.models.cache import make_prompt_cache, trim_prompt_cache

    if not mx.metal.is_available() or _sha256(root / "model.safetensors") != WEIGHTS:
        raise ValueError(
            "Requires Metal and the specified SmolLM2-135M-Instruct weights."
        )
    mx.set_default_device(mx.gpu)
    model, tokenizer = load(str(root.resolve()))
    examples = [make_item("examples", i) for i in range(32)]

    def prefix(n):
        return instruction + "".join(
            item["prompt"] + item["expected"] for item in examples[:n]
        )

    common = prefix(32)
    prefixes = {name: tokenizer.encode(prefix(n)) for name, n in CANDIDATES.items()}

    def encode(item):
        ids = tokenizer.encode(common + item["prompt"])
        if any(ids[: len(p)] != p or len(ids) <= len(p) + 1 for p in prefixes.values()):
            raise ValueError("Cached tokens must be an exact prefix.")
        return ids

    def prefill(ids, cache):
        model(mx.array([ids]), cache=cache)
        mx.eval([layer.state for layer in cache])

    def build(name):
        cache = make_prompt_cache(model)
        prefill(prefixes[name], cache)
        return cache

    def request(ids, name, caches):
        mx.synchronize()
        start = perf_counter_ns()
        cache = make_prompt_cache(model) if name == "fresh" else caches[name]
        offset = len(prefixes.get(name, ()))
        prefill(ids[offset:-1], cache)
        tokens = []
        last = ids[-1]
        for step in range(3):
            logits = model(mx.array([[last]]), cache=cache)
            last = int(mx.argmax(logits[0, -1]).item())
            if step == 0:
                mx.synchronize()
                ttft = round((perf_counter_ns() - start) / 1e6, 3)
            tokens.append(last)
        if offset:
            # Only the first two generated tokens have been fed back.
            count = len(ids) - offset + len(tokens) - 1
            if trim_prompt_cache(cache, count) != count or any(
                layer.offset != offset for layer in cache
            ):
                raise RuntimeError("Prefix restoration failed.")
        return ttft, tokens

    caches = {name: build(name) for name in CANDIDATES}
    for i in range(3):
        ids = encode(make_item("warmup", i))
        for name in ("fresh", *CANDIDATES):
            request(ids, name, caches)
    caches.clear()
    setup = {}
    for name in CANDIDATES:
        mx.synchronize()
        start = perf_counter_ns()
        caches[name] = build(name)
        mx.synchronize()
        setup[name] = round((perf_counter_ns() - start) / 1e6, 3)

    def collect(items, names):
        prompts = [encode(item) for item in items]
        rows = [item.copy() for item in items]
        for r in range(ROUNDS):
            for i, (ids, row) in enumerate(zip(prompts, rows, strict=True)):
                shift = (i + r) % len(names)
                for name in names[shift:] + names[:shift]:
                    ms, tokens = request(ids, name, caches)
                    entry = row.setdefault(name, {"ms": [], "tokens": tokens})
                    if tokens != entry["tokens"]:
                        raise RuntimeError("Greedy output varied between rounds.")
                    entry["ms"].append(ms)
        for row in rows:
            for name in names:
                row[name]["answer"] = tokenizer.decode(row[name]["tokens"])
        return rows

    data = dict(
        model="HuggingFaceTB/SmolLM2-135M-Instruct",
        revision=REVISION,
        weights_sha256=WEIGHTS,
        plan_sha256=plan_hash(folder),
        utc=datetime.now(UTC).isoformat(timespec="seconds"),
        chip=mx.device_info()["device_name"],
        macos=platform.mac_ver()[0],
        python=platform.python_version(),
        packages={
            p: version(p)
            for p in ("mlx", "mlx-lm", "transformers", "tokenizers", "huggingface-hub")
        },
        prefixTokens={k: len(v) for k, v in prefixes.items()},
        cacheBuildMs=setup,
    )
    data["report"] = score(data, collect)
    return data


def replay(path):
    data = json.loads(path.read_text(encoding="utf-8"))
    report = evaluate(data)
    if (
        data["plan_sha256"] != plan_hash()
        or data["revision"] != REVISION
        or data["weights_sha256"] != WEIGHTS
        or ("validation" in data) != (report["validation"] is not None)
        or report != data["report"]
    ):
        raise ValueError("Recording does not match the plan or computed report.")
    return report


def main(*, description=__doc__, folder=HERE, record=record, replay=replay):
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument(
        "--model-dir", type=Path, help="Run locally instead of replaying."
    )
    parser.add_argument(
        "--output", type=Path, help="New recording path for a local run."
    )
    args = parser.parse_args()
    if bool(args.model_dir) != bool(args.output):
        parser.error("Supply both --model-dir and --output to record a run.")
    if args.model_dir:
        with args.output.open("x", encoding="utf-8") as f:
            data = record(args.model_dir)
            json.dump(data, f, indent=2)
            f.write("\n")
        report = data["report"]
    else:
        report = replay(folder / "results.json")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
