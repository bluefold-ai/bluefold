"""One bounded Modal T4 experiment on a public model and four synthetic log tasks at three context lengths."""

import argparse
import json
from pathlib import Path

import modal

app = modal.App("yoomi-kv-decode-check", include_source=False)
image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install("torch==2.7.1", "transformers==4.53.3", "accelerate==1.9.0", "safetensors==0.6.2")
    .env({"HF_HUB_DISABLE_XET": "1", "HF_HUB_DISABLE_TELEMETRY": "1"})
    .add_local_file(Path(__file__).with_name("t4_prompts.py"), "/root/t4_prompts.py")
)


@app.function(image=image, gpu="T4", cpu=(2, 3), memory=(4096, 10240), timeout=540,
              max_containers=1, scaledown_window=10, retries=0, serialized=True)
def compare():
    from datetime import UTC, datetime
    from random import Random
    from time import perf_counter

    import torch
    import transformers
    from torch.profiler import ProfilerActivity, profile
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from transformers.models.qwen2.modeling_qwen2 import ALL_ATTENTION_FUNCTIONS

    name = "Qwen/Qwen2.5-1.5B-Instruct"
    revision = "989aa7980e4cf806f80c7fef2b1adb7bc71aa306"
    tok = AutoTokenizer.from_pretrained(name, revision=revision, trust_remote_code=False)
    model = AutoModelForCausalLM.from_pretrained(
        name, revision=revision, torch_dtype=torch.float16, use_safetensors=True,
        trust_remote_code=False, attn_implementation="sdpa",
    ).eval().to("cuda")
    from t4_prompts import log_prompts

    lengths = [128, 1024, 4096]
    cases = {}
    for length in lengths:
        tasks = log_prompts(tok, length)
        rows = torch.tensor(list(tasks.values()))
        for i, task in enumerate(tasks):
            cases[length, task] = rows[i:i + 1]
        cases[length, "batch"] = rows
    original = ALL_ATTENTION_FUNCTIONS["sdpa"]

    def grouped(module, query, key, value, attention_mask, **kwargs):
        if query.shape[2] != 1:
            return original(module, query, key, value, attention_mask, **kwargs)
        # Exactly one unpadded decode position attends to all cached positions.
        # Give each KV head six query rows. Keep the original query-head order.
        batch = query.size(0)
        if (query.shape != (batch, 12, 1, 128) or key.shape != value.shape
                or key.shape[:2] != (batch, 2) or key.shape[-1] != 128 or attention_mask is not None
                or module.training or kwargs.get("dropout") or kwargs.get("sliding_window")):
            raise ValueError("This experiment requires a single unmasked Qwen decode position")
        output = torch.nn.functional.scaled_dot_product_attention(
            query.reshape(batch, 2, 6, 128), key, value, is_causal=False, scale=kwargs["scaling"],
        )
        return output.reshape(batch, 1, 12, 128), None

    def inspect(trace):
        rows = []
        for event in trace.events():
            for kernel in event.kernels:
                if (event.name == "aten::copy_" and len(event.input_shapes[0]) >= 4
                        or event.name == "aten::_efficient_attention_forward"):
                    rows.append([event.name, event.input_shapes[:3], kernel.name, round(kernel.duration * 1000)])
        return rows

    def trial(case, arm, steps=24, capture=False):
        ALL_ATTENTION_FUNCTIONS["sdpa"] = grouped if arm == "grouped" else original
        inputs_cpu = cases[case]
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        start = perf_counter()
        x = inputs_cpu.to("cuda")
        past, tokens, arrivals, samples = None, [], [], []
        for step in range(1, steps + 1):
            sampled = capture and step in (2, 12, 24)
            if sampled:
                torch.cuda.synchronize()
                trace = profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA], record_shapes=True)
                trace.start()
            out = model(input_ids=x, use_cache=True, past_key_values=past, logits_to_keep=1)
            x = out.logits[:, -1].argmax(dim=-1, keepdim=True)
            tokens.append(x[:, 0].tolist())
            arrivals.append(round((perf_counter() - start) * 1000, 5))
            past = out.past_key_values
            del out
            if sampled:
                torch.cuda.synchronize()
                trace.stop()
                samples.append(dict(token=step, kernels=inspect(trace)))
        item = dict(inputTokens=case[0], case=case[1], batch=len(inputs_cpu), arm=arm, tokens=tokens)
        if capture:
            return dict(item, samples=samples)
        return dict(item, arrivalsMs=arrivals, peakBytes=torch.cuda.max_memory_allocated())

    result = dict(model=name, revision=revision, torch=str(torch.__version__), framework=transformers.__version__,
                  cuda=torch.version.cuda, gpu=torch.cuda.get_device_name(), utc=datetime.now(UTC).isoformat(),
                  useCache=True, outputTokens=24, seed=815, runs=[], profiles=[])
    arms = ("stock", "grouped")
    rng = Random(result["seed"])
    with torch.inference_mode():
        try:
            for length in lengths:
                for task in ("routing", "batch"):
                    for arm in arms:
                        trial((length, task), arm, steps=5)
            # Two AB and two BA pairs per case. Shuffle cases independently by round.
            schedule = {}
            for case in cases:
                order = [arms, arms, arms[::-1], arms[::-1]]
                rng.shuffle(order)
                schedule[case] = order
            for i in range(4):
                order = list(cases)
                rng.shuffle(order)
                for case in order:
                    for arm in schedule[case][i]:
                        result["runs"].append(dict(trial=i + 1, **trial(case, arm)))
                print("Completed round", i + 1, flush=True)
            for length in lengths:
                for task in ("routing", "batch"):
                    for arm in arms:
                        result["profiles"].append(trial((length, task), arm, capture=True))
                    print("Captured", length, task, flush=True)
        finally:
            ALL_ATTENTION_FUNCTIONS["sdpa"] = original
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--run-gpu", action="store_true", help="Spend Modal credits on one T4")
    args = parser.parse_args()
    if not args.run_gpu or args.output.exists():
        parser.error("Choose a new output file and pass --run-gpu to allocate the GPU")
    with modal.enable_output(), app.run():
        result = compare.remote()
    with args.output.open("x") as out:
        json.dump(result, out, separators=(",", ":"))
        out.write("\n")
