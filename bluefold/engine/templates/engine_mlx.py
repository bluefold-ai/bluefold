"""Load a model with MLX-LM and answer with it, and measure the loss on the practice rows.

python engine.py before    the loss on the practice rows before training
python engine.py record    reads what `mlx_lm.lora --train` prints and writes it to out/metrics.jsonl
python engine.py after     the same loss for every saved step, and after the last one

MLX-LM's own check is not used for the result, for three reasons (mlx_lm/tuner/trainer.py, v0.32.2):
its last check runs before the last step; practice rows that do not fill a batch are left out; and default_loss()
also counts one padding token after every answer, which other tools do not. Here all practice rows count, and only
their answers. out/practice-loss.json also has the number as MLX-LM would count it.
"""

import json
import math
import os
import re
import sys
import time
from pathlib import Path

os.environ.setdefault("HF_HUB_OFFLINE", "1")
METRICS = Path("out/metrics.jsonl")


def folder_for(base, template, target="out/cache/base"):
    """MLX-LM takes a model from a folder. This one has links to the pinned revision, and the template of this run."""
    from huggingface_hub import snapshot_download

    source = Path(base.get("folder") or snapshot_download(base["model"], revision=base["revision"], allow_patterns=["*.json", "*.safetensors", "*.jinja", "*.txt", "*.model"]))
    target = Path(target)
    target.mkdir(parents=True, exist_ok=True)
    for old in target.iterdir():
        old.unlink()
    for file in source.iterdir():
        if file.is_file() and file.name != "chat_template.jinja" and not file.name.startswith("."):
            (target / file.name).symlink_to(file.resolve())
    (target / "chat_template.jinja").write_text(template, encoding="utf-8")
    return str(target)


class Engine:
    # https://github.com/ml-explore/mlx-lm/blob/v0.32.2/README.md (load, stream_generate)
    def __init__(self, base, device, template, adapter=None, target="out/cache/base"):
        from mlx_lm import load

        self.path = folder_for(base, template, target)
        self.model, self.tok = load(self.path, adapter_path=adapter)
        if self.tok.chat_template != template:
            sys.exit("MLX-LM does not use the chat template of this run.")
        self.adapter, self.plain = adapter, None
        self.end = sorted(self.tok.eos_token_ids)

    def answer(self, ids, limit, end, base=False):
        """The new tokens, always the most likely ones. `base` leaves out what was trained."""
        from mlx_lm import load, stream_generate

        model = self.model
        if base and self.adapter:
            self.plain = self.plain or load(self.path)[0]
            model = self.plain
        for token in end:
            self.tok.add_eos_token(str(token))
        return [part.token for part in stream_generate(model, self.tok, ids, max_tokens=limit)]


def plain(value):
    return value if math.isfinite(value) else str(value)


def note(row):
    with METRICS.open("a", encoding="utf-8") as out:
        out.write(json.dumps({**row, "time": round(time.time(), 2)}) + "\n")


def measure(engine, step):
    """The loss per answer token over all practice rows, one row at a time."""
    import mlx.core as mx
    import mlx.nn as nn

    began, total, count, padding = time.time(), 0.0, 0, 0.0
    rows = [json.loads(x)["messages"] for x in Path("data/validation.jsonl").read_text(encoding="utf-8").split("\n") if x.strip()]
    for row in rows:
        start = len(engine.tok.apply_chat_template(row[:-1], add_generation_prompt=True, return_dict=False))
        ids = engine.tok.apply_chat_template(row, return_dict=False)
        scores = engine.model(mx.array([ids]))[0, start - 1 :].astype(mx.float32)
        losses = nn.losses.cross_entropy(scores, mx.array(ids[start:] + [0]))  # MLX-LM pads with token 0
        total += losses[:-1].sum().item()
        padding += losses[-1].item()
        count += len(ids) - start
    loss = total / count
    note({"step": step, "evalLoss": plain(loss), "took": round(time.time() - began, 2)})
    print(f"practice loss {loss:.4f} at step {step}, over the answers in {len(rows)} rows", flush=True)
    return {"step": step, "loss": plain(loss), "asMlxLmCountsIt": plain((total + padding) / (count + len(rows))), "rows": len(rows), "answerTokens": count}


def settings():
    import yaml

    return yaml.safe_load(Path("config.yaml").read_text(encoding="utf-8"))


def record():
    """https://github.com/ml-explore/mlx-lm/blob/v0.32.2/mlx_lm/cli_ui.py (TrainUI.report_train): step, loss, tokens per second, tokens.

    MLX-LM counts single rows here. One of our steps is grad_accumulation_steps of them.
    """
    config = settings()
    size = config["grad_accumulation_steps"]
    seen = 0
    for line in sys.stdin:
        line = re.sub(r"\x1b\[[0-9;?]*[A-Za-z]", "", line).rstrip()
        print(line, flush=True)
        if m := re.match(r"\s*(\d+)\s+(-?[\d.]+|nan|-?inf)\s+[▼▲]\s+(\S+)\s+([\d.]+)k\s*$", line):
            step = int(m[1]) // size
            # The rate is not printed. It follows from lr_schedule in config.yaml.
            rate = config["learning_rate"] * (1 - (step - 1) * size / config["iters"])
            seen = max(seen, round(float(m[4]) * 1000))
            note({"step": step, "loss": m[2], "learningRate": rate, "tokens": seen})


def main(what):
    if what == "record":
        return record()
    job = json.loads(Path("job.json").read_text(encoding="utf-8"))
    template = Path("chat_template.jinja").read_text(encoding="utf-8")
    kept = Path("out/practice-loss.json")
    if what == "before":
        kept.write_text(json.dumps([measure(Engine(job["base"], None, template), 0)], indent=2) + "\n")
        return
    engine = Engine(job["base"], None, template, "out")
    found = json.loads(kept.read_text())
    size = settings()["grad_accumulation_steps"]
    for file in sorted(Path("out").glob("*_adapters.safetensors")):
        step = int(file.name.split("_")[0]) // size
        if step < job["limits"]["maxSteps"]:
            engine.model.load_weights(str(file), strict=False)
            found.append(measure(engine, step))
    engine.model.load_weights("out/adapters.safetensors", strict=False)
    found.append(measure(engine, job["limits"]["maxSteps"]))
    kept.write_text(json.dumps(found, indent=2) + "\n")
    for file in Path("out").glob("*_adapters.safetensors"):
        file.unlink()


if __name__ == "__main__":
    if sys.argv[1:] not in (["before"], ["record"], ["after"]):
        sys.exit(__doc__)
    main(sys.argv[1])
