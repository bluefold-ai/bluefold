"""Record CUDA kernels in a fixed Qwen workload. This optional example consumes Modal compute credits.

Run with Python 3.12 and modal==1.7.1 in a separate, authenticated environment.
The remote function uses a public model and creates its own prompts.
"""

import argparse
import json
from pathlib import Path

import modal

app = modal.App("yoomi-kineto-flow", include_source=False)
image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install(
        "torch==2.7.1",
        "transformers==4.53.3",
        "accelerate==1.9.0",
        "safetensors==0.6.2",
    )
    .env({"HF_HUB_DISABLE_XET": "1", "HF_HUB_DISABLE_TELEMETRY": "1"})
    .add_local_file(Path(__file__).parent / "kv-profile/t4_prompts.py", "/root/t4_prompts.py")
)


@app.function(
    image=image,
    gpu="T4",
    cpu=(2, 3),
    memory=(4096, 10240),
    timeout=230,
    max_containers=1,
    scaledown_window=10,
    retries=0,
    serialized=True,
)
def capture(copies, cache, long_batch=False):
    import gzip
    import json
    import tempfile

    import torch
    import transformers
    from transformers import AutoModelForCausalLM, AutoTokenizer

    name = "Qwen/Qwen2.5-1.5B-Instruct"
    revision = "989aa7980e4cf806f80c7fef2b1adb7bc71aa306"
    tok = AutoTokenizer.from_pretrained(
        name, revision=revision, trust_remote_code=False
    )
    model = (
        AutoModelForCausalLM.from_pretrained(
            name,
            revision=revision,
            torch_dtype=torch.float16,
            use_safetensors=True,
            trust_remote_code=False,
        )
        .eval()
        .to("cuda")
    )
    cfg = model.config
    from torch.profiler import ProfilerActivity, profile, record_function

    if long_batch:
        from t4_prompts import log_prompts

        ids = torch.tensor(list(log_prompts(tok, 4096).values()), device="cuda")
    else:
        prompt = (
            "Context for this test. The model receives the prompt before producing the answer. "
            * copies
            + "Count upwards from one, using digits separated by commas. Continue to 100. Return only the list."
        )
        ids = tok.apply_chat_template(
            [{"role": "user", "content": prompt}],
            tokenize=True,
            add_generation_prompt=True,
            return_tensors="pt",
        ).to("cuda")
    sequence = []
    inputs, past = ids, None

    def step():
        nonlocal inputs, past
        result = model(
            input_ids=inputs, use_cache=cache, past_key_values=past, logits_to_keep=1
        )
        with record_function("flow.layer.0.sampling"):
            token = result.logits[:, -1].argmax(dim=-1, keepdim=True)
            sequence.append(token[:, 0].tolist() if long_batch else int(token.item()))
            past = result.past_key_values if cache else None
            inputs = token if cache else torch.cat((inputs, token), dim=1)

    hooks = []

    def annotate(module, name):
        stack = []

        def before(_module, _args):
            guard = record_function(name)
            guard.__enter__()
            stack.append(guard)

        def after(_module, _args, _result):
            stack.pop().__exit__(None, None, None)

        hooks.extend(
            [
                module.register_forward_pre_hook(before),
                module.register_forward_hook(after),
            ]
        )

    with torch.inference_mode():
        for _ in range(24):
            step()
        reference = sequence
        sequence, inputs, past = [], ids, None
        for i, layer in enumerate(model.model.layers, 1):
            for label, module in layer.named_modules():
                annotate(module, f"flow.layer.{i}.{label or 'block'}")
        for label in ("embed_tokens", "rotary_emb", "norm"):
            annotate(getattr(model.model, label), f"flow.layer.0.{label}")
        annotate(model.lm_head, "flow.layer.0.lm_head")
        torch.cuda.synchronize()
        chunks = []
        # Limit Kineto's tensor retention and avoid a single very large Chrome export.
        for start in range(0, 24, 4):
            with profile(
                activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA],
                record_shapes=True,
            ) as prof:
                for i in range(start, start + 4):
                    with record_function(f"flow.token.{i + 1}"):
                        step()
                torch.cuda.synchronize()
            # Kineto can replace the destination. Reopen the final path after export.
            with tempfile.TemporaryDirectory() as directory:
                path = directory + "/events.json"
                prof.export_chrome_trace(path)
                with open(path, encoding="utf-8") as file:
                    events = json.load(file)["traceEvents"]
            kernels = sum(e.get("cat") == "kernel" for e in events)
            print(f"Steps {start + 1}–{start + 4}: {kernels} kernels", flush=True)
            if not kernels:
                raise RuntimeError(
                    "No GPU kernels reported. Check CUPTI support on the device."
                )
            filtered = []
            for e in events:
                if e.get("cat") not in (
                    "kernel",
                    "cuda_runtime",
                    "cuda_driver",
                    "cpu_op",
                    "user_annotation",
                ):
                    continue
                if e.get("cat") == "user_annotation" and not e["name"].startswith(
                    "flow."
                ):
                    continue
                if e.get("cat") == "cpu_op":
                    e["args"] = {
                        k: v
                        for k, v in e.get("args", {}).items()
                        if k in ("Input Dims", "External id")
                    }
                filtered.append(e)
            chunks.append(
                gzip.compress(
                    json.dumps(filtered, separators=(",", ":")).encode(),
                    compresslevel=1,
                )
            )
            del events, filtered, prof
        for hook in hooks:
            hook.remove()
    return dict(
        format="yoomi.kineto.v1",
        project="Transformers batch 4" if long_batch else "Hugging Face Transformers",
        model=name,
        revision=revision,
        torch=str(torch.__version__),
        cuda=torch.version.cuda,
        gpu=torch.cuda.get_device_name(),
        framework=transformers.__version__,
        attention=cfg._attn_implementation,
        layers=cfg.num_hidden_layers,
        inputTokens=ids.shape[1],
        outputTokens=len(sequence),
        cache=cache,
        sameTokens=reference == sequence,
    ), chunks


def compact_capture(summary, chunks):
    import gzip

    from kineto_flow import extract, first_token_us

    specs, launches, indices = [], [], {}
    origin = None
    unmapped = 0
    for chunk in chunks:
        events = json.loads(gzip.decompress(chunk))
        if origin is None:
            origin = first_token_us(events)
        data = extract(events, origin)
        unmapped += data["unmapped"]
        remap = []
        for spec in data["specs"]:
            key = json.dumps(spec, separators=(",", ":"), sort_keys=True)
            if key not in indices:
                indices[key] = len(specs)
                specs.append(spec)
            remap.append(indices[key])
        for row in data["launches"]:
            row[3] = remap[row[3]]
            launches.append(row)
    if not launches:
        raise ValueError("No CUDA launches could be linked to token ranges.")
    return dict(**summary, specs=specs, launches=launches, unmapped=unmapped)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="New local kernel JSON file")
    parser.add_argument(
        "--run-gpu",
        action="store_true",
        help="Run a temporary T4 job using Modal credits.",
    )
    parser.add_argument("--short", action="store_true")
    parser.add_argument("--no-cache", action="store_true")
    parser.add_argument("--long-batch", action="store_true", help="Profile the four 4096-token log prompts with KV on")
    args = parser.parse_args()
    if args.long_batch and (args.short or args.no_cache):
        parser.error("--long-batch uses a fixed length and requires caching")
    if not args.run_gpu or args.output.exists() or not args.output.parent.is_dir():
        parser.error("Choose a new file and pass --run-gpu to spend compute credits.")
    with modal.enable_output(), app.run():
        summary, chunks = capture.remote(8 if args.short else 96, not args.no_cache, args.long_batch)
    capture_data = compact_capture(summary, chunks)
    with args.output.open("x", encoding="utf-8") as f:
        json.dump(capture_data, f, separators=(",", ":"), allow_nan=False)


if __name__ == "__main__":
    main()
