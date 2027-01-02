"""Cache the exact inputs to the last Qwen3 MLP projection for one-token LoRA."""

import hashlib
from time import perf_counter

from . import cli_teacher46 as teacher
from .cli_signals43 import _digest, _inputs

REVISION = "c1899de289a04d12100db370d81485cdf75e47ca"
FILES = {
    "config.json": "660db3b73d788119c04535e48cf9be5f55bc3100841a718637ae695b442f27dd",
    "tokenizer.json": "aeb13307a71acd8fe81861d94ad54ab689df773318809eed3cbe794b4492dae4",
    "model.safetensors": "f47f71177f32bcd101b7573ec9171e6a57f4f4d31148d38e382306f42996874b",
}
LABELS = tuple(teacher.OPTIONS.values())


def checksum(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


class Student:
    """Only the frozen system prompt may persist between requests."""

    def __init__(self, path, docs=True):
        import mlx.core as mx
        from mlx_lm.models.cache import make_prompt_cache
        from mlx_lm.utils import load_model
        from tokenizers import Tokenizer

        if any(checksum(path / name) != digest for name, digest in FILES.items()):
            raise ValueError("Use the pinned Qwen3-0.6B release.")
        if list(path.glob("*.safetensors")) != [path / "model.safetensors"]:
            raise ValueError("Use an unmodified weight directory.")
        self.net, config = load_model(path)
        self.net.eval()
        self.eps = config["rms_norm_eps"]
        self.tokenizer = Tokenizer.from_file(str(path / "tokenizer.json"))
        self.docs = docs
        ids = [self.tokenizer.encode(key).ids for key in teacher.OPTIONS]
        if any(len(row) != 1 for row in ids):
            raise ValueError("Each command must correspond to a single token.")
        self.index = mx.array([row[0] for row in ids])
        core = self.net.model
        self.readout = core.embed_tokens.weight[self.index].astype(mx.float32)
        self.norm = core.norm.weight.astype(mx.float32)
        prefix = teacher.prompt("PLACEHOLDER", docs).split("PLACEHOLDER")[0]
        # Exclude the final separator token in case it merges with user text.
        self.prefix = self.tokenizer.encode(prefix).ids[:-1]
        self.cache = make_prompt_cache(self.net)
        mx.eval(
            core(mx.array([self.prefix]), cache=self.cache), self.readout, self.norm
        )
        self.features("Warm up the routing model.")

    def features(self, text):
        import mlx.core as mx
        from mlx_lm.models.qwen3 import create_attention_mask, swiglu

        ids = self.tokenizer.encode(teacher.prompt(text, self.docs)).ids
        n = len(self.prefix)
        if ids[:n] != self.prefix or not n < len(ids) <= 4096:
            raise ValueError("Request must fit the fixed prompt without truncation.")
        core = self.net.model
        for c in self.cache:
            c.trim(c.offset - n)
        h = core.embed_tokens(mx.array([ids[n:]]))
        mask = create_attention_mask(h, self.cache[0])
        for layer, c in zip(core.layers[:-1], self.cache[:-1], strict=True):
            h = layer(h, mask, c)
        layer = core.layers[-1]
        h = (h + layer.self_attn(layer.input_layernorm(h), mask, self.cache[-1]))[:, -1]
        inp = layer.post_attention_layernorm(h)
        mlp = layer.mlp
        x = swiglu(mlp.gate_proj(inp), mlp.up_proj(inp))
        residual = (h + mlp.down_proj(x)).astype(mx.float32)
        return x.astype(mx.float32), residual

    def record(self, rows, *, adapter=None):
        import mlx.core as mx

        from yoomi.adapter_training import logits

        _inputs(rows)
        vectors, residuals, records = [], [], {}
        for row in rows:
            start = perf_counter()
            x, h = self.features(row["input"])
            scores = logits(x, h, self.readout, self.norm, self.eps, adapter)
            values = scores[0].tolist()
            ms = (perf_counter() - start) * 1000
            vectors.append(x)
            residuals.append(h)
            records[row["id"]] = dict(ms=ms, scores=values)
        return (
            dict(requests=_digest(rows), docs=self.docs, records=records),
            dict(
                x=mx.concatenate(vectors),
                h=mx.concatenate(residuals),
                readout=self.readout,
                norm=self.norm,
            ),
        )
