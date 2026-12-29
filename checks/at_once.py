"""How much faster are several questions at once, and how many answers change? Trains nothing and writes nothing into the run.

RUN's tool must be installed:  ENV/bin/python checks/at_once.py RUN short|long trained|before COUNT SIZE [SIZE ...]
RUN is a run's folder. The first SIZE is what the others are compared with, usually 1. Prints one line of JSON per size.
"""

import json
import os
import sys
import tempfile
import time
from pathlib import Path

run, kind, side, count, *sizes = sys.argv[1:]
run, count, sizes = Path(run).resolve(), int(count), [int(s) for s in sizes]
os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", HF_HUB_DISABLE_TELEMETRY="1", TOKENIZERS_PARALLELISM="false", PYTHONDONTWRITEBYTECODE="1")
sys.dont_write_bytecode = True
place = tempfile.TemporaryDirectory()  # links, so that nothing is written into the run
for name in ("job.json", "chat_template.jinja", "data", "questions"):
    (Path(place.name) / name).symlink_to(run / name)
(Path(place.name) / "out").mkdir()
for file in (run / "out").glob("adapter*"):
    (Path(place.name) / "out" / file.name).symlink_to(file)
os.chdir(place.name)
templates = Path(__file__).resolve().parent.parent / "bluefold/engine/templates"
sys.path.insert(0, str(templates))
import answer as A  # noqa: E402

mlx = A.JOB["tool"]["id"] == "mlx-lm"
Engine = __import__("engine_mlx" if mlx else "engine_trl").Engine
device = os.environ.get("DEVICE") or A.JOB["device"]
tok = A.tokenizer()
model = Engine(A.JOB["base"], device, tok.chat_template, "out" if side == "trained" else None, **({} if mlx else {"dtype": os.environ.get("DTYPE") or A.JOB["dtype"]}))
end = A.stops(tok, model.end)
if mlx:  # Loopomi does not use this: MLX-LM answers in the model's own bfloat16, and there the answers of a trained model change
    from mlx_lm import batch_generate

    # https://github.com/ml-explore/mlx-lm/blob/v0.32.2/mlx_lm/generate.py (batch_generate). It leaves out the end token.
    model.answers = lambda asked, limit, end: [x if len(x) == limit else x + end[:1] for x in batch_generate(
        model.model, model.tok, asked, max_tokens=limit, return_token_ids=True, completion_batch_size=len(asked), prefill_batch_size=len(asked)).token_ids]
    for token in end:
        model.tok.add_eos_token(str(token))
    if os.environ.get("DTYPE") == "float32":
        import mlx.core as mx

        model.model.set_dtype(mx.float32)

THINGS = ["a bridge", "bread", "a lighthouse", "rain", "a bicycle", "glass", "a library", "salt", "a violin", "paper", "a river", "wool", "a clock", "honey", "a windmill", "chalk"]
TASKS = ["Explain in detail how {} is made or comes about.", "Write a long story about {}.", "List many facts about {} with a sentence for each."]
if kind == "long" and not A.JOB["systemPrompt"].startswith("Describe"):
    asked = [[{"role": "user", "content": TASKS[n % 3].format(THINGS[n % 16]) + " Please keep it friendly." * (n % 7)}] for n in range(count)]
else:
    rows = [r for f in ("questions/test.jsonl", "questions/practice.jsonl") if Path(f).exists() for r in A.rows(f)]
    asked = [A.turns(r)[1] for r in rows] + [A.trained(r)[0] for r in A.rows("data/train.jsonl")]
    asked = [m[:-1] + [{**m[-1], "content": "Hello. " * (n * 7 % 40) + m[-1]["content"]}] for n, m in enumerate(asked[:count])]  # lengths far apart
ids = [A.shown(tok, m) for m in asked]
limit = 200 if kind == "long" else 16
order = sorted(range(len(ids)), key=lambda i: -len(ids[i]))


def clear():
    if mlx:
        import mlx.core as mx

        mx.clear_cache()
        mx.reset_peak_memory()
    else:
        model.free()


def memory():
    """GB. MLX and CUDA know the highest use. The chip's part of PyTorch only knows what it holds, and it holds what it once needed."""
    if mlx:
        import mlx.core as mx

        return round(mx.get_peak_memory() / 1e9, 2)
    t = model.torch
    return round({"mps": t.mps.driver_allocated_memory, "cuda": t.cuda.max_memory_allocated, "cpu": lambda: 0}[model.model.device.type]() / 1e9, 2)


model.answers([ids[i] for i in order[-2:]], 8, end)
model.answer(ids[0], 8, end)
first = None
for size in sizes:
    clear()
    out, began = [None] * len(ids), time.monotonic()
    for at in range(0, len(order), size):
        some = order[at : at + size]
        made = [model.answer(ids[some[0]], limit, end)] if size == 1 else model.answers([ids[i] for i in some], limit, end)
        for i, x in zip(some, made, strict=True):
            out[i] = x
    took = time.monotonic() - began
    first = first or out
    print(json.dumps(dict(model=A.JOB["base"]["model"], tool=A.JOB["tool"]["id"], device=device, kind=kind, side=side, questions=len(ids), atOnce=size, seconds=round(took, 1), GB=memory(),
                          changed=sum(a != b for a, b in zip(first, out, strict=True)), dtype=os.environ.get("DTYPE") or A.JOB.get("dtype") or "as in the model", capped=sum(x[-1] not in end for x in out), tokens=round(sum(map(len, out)) / len(out)),
                          shortest=min(map(len, ids)), longest=max(map(len, ids)))), flush=True)
