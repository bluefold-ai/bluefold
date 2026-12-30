"""Capture a fixed, synthetic GPU workload. This optional example consumes Modal compute credits.

Run with Python 3.12 and modal==1.7.1 in a separate, authenticated environment.
The remote function uses a public model and creates its own prompts.
"""

import argparse
import json
from pathlib import Path

import modal

app = modal.App("yoomi-inference-flow", include_source=False)
image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install(
        "torch==2.7.1",
        "transformers==4.53.3",
        "accelerate==1.9.0",
        "safetensors==0.6.2",
    )
    .env({"HF_HUB_DISABLE_XET": "1", "HF_HUB_DISABLE_TELEMETRY": "1"})
)


@app.function(
    image=image,
    gpu="T4",
    cpu=(2, 3),
    memory=(4096, 10240),
    timeout=210,
    max_containers=1,
    scaledown_window=10,
    retries=0,
    serialized=True,
)
def capture():
    from shutil import which
    from time import perf_counter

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
    props = torch.cuda.get_device_properties(0)
    device = dict(
        compute=f"{props.major}.{props.minor}",
        l2Bytes=props.L2_cache_size,
        sharedBytesPerSM=props.shared_memory_per_multiprocessor,
        sharedBytesPerBlock=props.shared_memory_per_block,
        registersPerSM=props.regs_per_multiprocessor,
        threadsPerSM=props.max_threads_per_multi_processor,
        warpSize=props.warp_size,
    )
    print(
        "Device limits",
        device,
        "Nsight Compute installed",
        bool(which("ncu")),
        flush=True,
    )

    def event():
        e = torch.cuda.Event(enable_timing=True)
        e.record()
        return e

    def instrument():
        hooks, times = [], []

        def before(events):
            def start(module, args):
                events.append([event()])

            return start

        def after(events):
            def stop(module, args, output):
                events[-1].append(event())

            return stop

        for block in model.model.layers:
            layer = []
            for module in (block, block.self_attn, block.mlp):
                pair = []
                hooks += [
                    module.register_forward_pre_hook(before(pair)),
                    module.register_forward_hook(after(pair)),
                ]
                layer.append(pair)
            times.append(layer)
        return hooks, times

    @torch.inference_mode()
    def measure(prompt, cache, profile=False, steps=24):
        # Fixed-length greedy generation eliminates differences in stop conditions.
        hooks, times = instrument() if profile else ([], [])
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        started = perf_counter()
        ids = tok.apply_chat_template(
            [{"role": "user", "content": prompt}],
            tokenize=True,
            add_generation_prompt=True,
            return_tensors="pt",
        )
        tokenized = perf_counter()
        inputs = ids.to("cuda")
        transferred = perf_counter()
        past, sequence, intervals, arrivals, kv = None, [], [], [], []
        try:
            for _ in range(steps):
                begin = event()
                output = model(
                    input_ids=inputs,
                    use_cache=cache,
                    past_key_values=past,
                    logits_to_keep=1,
                )
                next_id = output.logits[:, -1].argmax(dim=-1, keepdim=True)
                end = event()
                sequence.append(int(next_id.item()))
                arrivals.append((perf_counter() - started) * 1000)
                intervals.append(begin.elapsed_time(end))
                past = output.past_key_values if cache else None
                # Actual K and V tensor payload, excluding allocator overhead.
                kv.append(
                    sum(t.numel() * t.element_size() for pair in past for t in pair)
                    if cache
                    else 0
                )
                inputs = next_id if cache else torch.cat((inputs, next_id), dim=1)
                del output
            decode_start = perf_counter()
            tok.decode(sequence, skip_special_tokens=True)
            decoded = perf_counter()
            elapsed = (perf_counter() - started) * 1000
        finally:
            for hook in hooks:
                hook.remove()
        row = dict(
            cache=cache,
            inputTokens=ids.shape[1],
            tokenizeMs=(tokenized - started) * 1000,
            transferMs=(transferred - tokenized) * 1000,
            detokenizeMs=(decoded - decode_start) * 1000,
            elapsedMs=elapsed,
            arrivalsMs=arrivals,
            forwardMs=intervals,
            kvBytes=kv,
            peakBytes=torch.cuda.max_memory_allocated(),
        )
        if profile:
            # Timing instrumentation can perturb throughput. Keep this separate
            # from the timed trials. Triples are [whole block, attention, MLP].
            row["layerUs"] = [
                [
                    [
                        round(events[i][0].elapsed_time(events[i][1]) * 1000, 2)
                        for events in layer
                    ]
                    for layer in times
                ]
                for i in range(steps)
            ]
        return row, sequence

    results = []
    for copies in (8, 96):
        prompt = (
            "Context for this test. The model receives the prompt before producing the answer. "
            * copies
            + "Count upwards from one, using digits separated by commas. Continue to 100. Return only the list."
        )
        for cache in (False, True):
            measure(prompt, cache, steps=4)
        reference = None
        for rep in range(5):
            for cache in [False, True] if rep % 2 == 0 else [True, False]:
                row, ids = measure(prompt, cache, profile=rep == 4)
                if reference is None:
                    reference = ids
                row.update(trial=rep + 1, sameTokens=ids == reference)
                results.append(row)
        print(
            "Completed",
            copies,
            "copies,",
            row["inputTokens"],
            "input tokens",
            flush=True,
        )
    return dict(
        format="yoomi.cuda.v1",
        model=name,
        revision=revision,
        framework=transformers.__version__,
        torch=str(torch.__version__),
        cuda=torch.version.cuda,
        gpu=props.name,
        sms=props.multi_processor_count,
        memoryBytes=props.total_memory,
        device=device,
        attention=cfg._attn_implementation,
        layers=cfg.num_hidden_layers,
        heads=cfg.num_attention_heads,
        kvHeads=cfg.num_key_value_heads,
        headDim=cfg.hidden_size // cfg.num_attention_heads,
        trials=results,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="New local JSON file")
    parser.add_argument(
        "--run-gpu",
        action="store_true",
        help="Start a temporary Modal T4 job. Check credits first.",
    )
    args = parser.parse_args()
    if not args.run_gpu or args.output.exists() or not args.output.parent.is_dir():
        parser.error(
            "Choose a new file in an existing folder and pass --run-gpu to spend compute credits."
        )
    with modal.enable_output(), app.run():
        report = capture.remote()
    with args.output.open("x", encoding="utf-8") as f:
        json.dump(report, f, separators=(",", ":"), allow_nan=False)


if __name__ == "__main__":
    main()
