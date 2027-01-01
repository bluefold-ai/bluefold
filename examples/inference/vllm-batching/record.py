"""Bounded single-GPU vLLM benchmark. Explicit opt-in required."""

import modal

app = modal.App("yoomi-vllm-news", include_source=False)
image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("libgl1", "libglib2.0-0")
    .pip_install(
        "vllm==0.8.5.post1",
        "transformers==4.51.3",
        "numpy==1.26.4",
        "huggingface_hub==0.31.4",
        "setuptools==78.1.1",
    )
    .env(
        {
            "HF_HUB_DISABLE_XET": "1",
            "HF_HUB_DISABLE_TELEMETRY": "1",
            "VLLM_USE_V1": "0",
            "VLLM_NO_USAGE_STATS": "1",
            "DO_NOT_TRACK": "1",
        }
    )
)


@app.function(
    image=image,
    gpu="T4",
    timeout=300,
    max_containers=1,
    retries=0,
    scaledown_window=5,
    cpu=4,
    memory=12288,
    serialized=True,
)
def measure(rows, batch):
    import time
    from collections import Counter
    from datetime import UTC, datetime

    import torch
    import vllm

    name = "Qwen/Qwen2.5-3B-Instruct"
    revision = "aa8e72537993ba99e69dfaafa59ed015b17504d1"
    engine = vllm.LLM(
        model=name,
        revision=revision,
        tokenizer_revision=revision,
        dtype="half",
        enforce_eager=True,
        max_model_len=1024,
        max_num_seqs=16,
        gpu_memory_utilization=0.65,
        enable_prefix_caching=False,
        disable_log_stats=True,
        seed=42,
    )
    tokenizer = engine.get_tokenizer()
    categories = ["World", "Sports", "Business", "Tech"]
    for row in rows:
        row["expected"] = categories[int(row["expected"]) - 1]
    prompts = [
        tokenizer.apply_chat_template(
            [
                {
                    "role": "user",
                    "content": row["text"]
                    + "\nWhich news section fits this article best? World, Sports, Business, or Tech (including science). Reply with just one word.",
                }
            ],
            tokenize=False,
            add_generation_prompt=True,
        )
        for row in rows
    ]
    sampling = vllm.SamplingParams(temperature=0, max_tokens=1)

    def trial(inputs, width):
        times, replies = [], []
        for i in range(0, len(inputs), width):
            chunk = inputs[i : i + width]
            torch.cuda.synchronize()
            start = time.perf_counter_ns()
            outputs = engine.generate(chunk, sampling, use_tqdm=False)
            torch.cuda.synchronize()
            times.append(round((time.perf_counter_ns() - start) / 1e6, 4))
            replies.extend(o.outputs[0].text for o in outputs)
        return dict(batch=width, ms=times, answers=replies)

    arms = [1, batch] if batch else [1]
    for width in arms:
        trial(prompts[:16], width)
    runs = []
    for idx in range(4 if batch else 1):
        for width in arms[::-1] if idx % 2 else arms:
            runs.append(trial(prompts, width))

    profiles = []
    for width in arms:
        try:
            with torch.profiler.profile(
                activities=[
                    torch.profiler.ProfilerActivity.CPU,
                    torch.profiler.ProfilerActivity.CUDA,
                ]
            ) as profile:
                trial(prompts[:16], width)
            totals, counts = Counter(), Counter()
            for event in profile.events():
                if (
                    event.device_type == torch.autograd.DeviceType.CUDA
                    and not event.name.startswith(("Memcpy", "Memset"))
                ):
                    totals[event.name] += event.time_range.elapsed_us()
                    counts[event.name] += 1
            profiles.append(
                dict(
                    batch=width,
                    launches=sum(counts.values()),
                    top=[
                        dict(kernel=k, calls=counts[k], us=round(us, 2))
                        for k, us in totals.most_common(8)
                    ],
                )
            )
        except Exception as exc:
            print("Trace unavailable", type(exc).__name__)
    return dict(
        utc=datetime.now(UTC).isoformat(),
        model=name,
        revision=revision,
        gpu=torch.cuda.get_device_name(),
        torch=str(torch.__version__),
        cuda=torch.version.cuda,
        vllm=vllm.__version__,
        rows=[(r["id"], r["expected"]) for r in rows],
        runs=runs,
        profiles=profiles,
    )


if __name__ == "__main__":
    import argparse
    import csv
    import hashlib
    import json
    from pathlib import Path

    parser = argparse.ArgumentParser()
    parser.add_argument("csv", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--batch", type=int, choices=[4, 8, 16])
    parser.add_argument("--run-gpu", action="store_true", required=True)
    args = parser.parse_args()
    data = args.csv.read_bytes()
    if (
        hashlib.sha256(data).hexdigest()
        != "521465c2428ed7f02f8d6db6ffdd4b5447c1c701962353eb2c40d548c3c85699"
    ):
        parser.error("Unexpected AG News test set")
    if args.output.exists():
        parser.error("Choose a new file")
    rows = [
        dict(id=i, expected=label, text=title + " " + body)
        for i, (label, title, body) in enumerate(
            csv.reader(data.decode().splitlines()), 1
        )
    ]
    with modal.enable_output(), app.run():
        record = measure.remote(rows[32:288] if args.batch else rows[:32], args.batch)
    args.output.write_text(json.dumps(record, indent=2) + "\n")
