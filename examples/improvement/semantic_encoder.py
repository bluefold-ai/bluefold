"""Train the final two BERT blocks of a pinned local BGE-small-en-v1.5 on MLX.

Training can cache the frozen token representations from prepare(). Both the
cached and single-query paths apply the same attention mask and CLS pooling.
"""

import hashlib
import math
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

# BAAI/bge-small-en-v1.5 revision 5c38ec7c405ec4b44b94cc5a9bb96e735b38267a.
_BASE = "3c9f31665447c8911517620762200d2245a2518d6e7208acc78cd9db317e21ad"
_TOKENIZER = "d241a60d5e8f04cc1b2b3e9ef7a4921b27bf526d9f6050ab90f9267a1f9e5c66"
_METADATA = {"format": "yoomi-bge-last-two-v1", "base": _BASE, "tokenizer": _TOKENIZER}
_TUNED = ("10", "11")


def _verify(path, digest):
    with path.open("rb") as source:
        if hashlib.file_digest(source, "sha256").hexdigest() != digest:
            raise ValueError(f"Use the pinned BGE-small-en-v1.5 {path.name}.")


def _norm(x, params, prefix):
    import mlx.core as mx

    return mx.fast.layer_norm(
        x, params[prefix + ".weight"], params[prefix + ".bias"], 1e-12
    )


def _block(x, mask, params):
    import mlx.core as mx

    batch, length, _ = x.shape

    def linear(hidden, name):
        return mx.addmm(params[name + ".bias"], hidden, params[name + ".weight"].T)

    def project(name):
        return (
            linear(x, "attention.self." + name)
            .reshape(batch, length, 12, 32)
            .transpose(0, 2, 1, 3)
        )

    attended = (
        mx.fast.scaled_dot_product_attention(
            project("query"),
            project("key"),
            project("value"),
            scale=1 / math.sqrt(32),
            mask=mask[:, None, None, :],
        )
        .transpose(0, 2, 1, 3)
        .reshape(batch, length, 384)
    )
    x = _norm(
        x + linear(attended, "attention.output.dense"),
        params,
        "attention.output.LayerNorm",
    )
    inner = linear(x, "intermediate.dense")
    gelu = 0.5 * inner * (1 + mx.erf(inner / math.sqrt(2)))
    return _norm(x + linear(gelu, "output.dense"), params, "output.LayerNorm")


class Encoder:
    def __init__(self, path: Path):
        weights, tokenizer = path / "model.safetensors", path / "tokenizer.json"
        _verify(weights, _BASE)
        _verify(tokenizer, _TOKENIZER)

        import mlx.core as mx
        from tokenizers import Tokenizer

        self.tokenizer = Tokenizer.from_file(str(tokenizer))
        self.tokenizer.enable_truncation(max_length=512)
        self.tokenizer.enable_padding(pad_id=0)
        self._base_path = weights.resolve()
        tensors = mx.load(weights)
        self.embeddings = {
            k: v for k, v in tensors.items() if k.startswith("embeddings.")
        }
        self.layers = {}
        for i in range(12):
            prefix = f"encoder.layer.{i}."
            self.layers[str(i)] = {
                k.removeprefix(prefix): v
                for k, v in tensors.items()
                if k.startswith(prefix)
            }

    def initial(self):
        """Return fresh dictionaries of trainable weights for functional updates."""
        import mlx.core as mx

        return {
            i: {key: mx.array(v) for key, v in self.layers[i].items()} for i in _TUNED
        }

    def prepare(self, texts):
        """Return frozen states [batch, length, 384] and valid-token masks [batch, length]."""
        import mlx.core as mx

        if (
            not isinstance(texts, (list, tuple))
            or not texts
            or not all(isinstance(text, str) and text.strip() for text in texts)
        ):
            raise ValueError("Supply one or more nonempty requests.")
        encoded = self.tokenizer.encode_batch(list(texts))
        states, masks = [], []
        e = self.embeddings
        # All chunks share the same padded length for subsequent row indexing.
        for start in range(0, len(encoded), 32):
            rows = encoded[start : start + 32]
            ids = mx.array([r.ids for r in rows])
            mask = mx.array([r.attention_mask for r in rows], dtype=mx.bool_)
            x = e["embeddings.word_embeddings.weight"][ids]
            x = x + e["embeddings.token_type_embeddings.weight"][0]
            x = x + e["embeddings.position_embeddings.weight"][: ids.shape[1]]
            x = _norm(x, e, "embeddings.LayerNorm")
            for i in range(10):
                x = _block(x, mask, self.layers[str(i)])
            states.append(mx.stop_gradient(x))
            masks.append(mask)
            if len(encoded) > 32:
                mx.eval(states[-1], mask)
        if len(states) == 1:
            return states[0], masks[0]
        return mx.concatenate(states), mx.concatenate(masks)

    def encode(self, params, hidden, mask):
        """Apply the trainable blocks and return unit CLS vectors [batch, 384]."""
        import mlx.core as mx

        if (
            hidden.ndim != 3
            or hidden.shape[2] != 384
            or mask.shape != hidden.shape[:2]
            or mask.dtype != mx.bool_
        ):
            raise ValueError(
                "Use the matching states and valid-token mask from prepare()."
            )
        for i in _TUNED:
            hidden = _block(hidden, mask, params[i])
        cls = hidden[:, 0, :]
        return cls / mx.maximum(mx.linalg.norm(cls, axis=-1, keepdims=True), 1e-12)

    def _validate(self, flat):
        import mlx.core as mx

        expected = {
            f"{i}.{name}": x for i in _TUNED for name, x in self.layers[i].items()
        }
        if flat.keys() != expected.keys() or any(
            not isinstance(x, mx.array)
            or x.shape != expected[name].shape
            or x.dtype != expected[name].dtype
            for name, x in flat.items()
        ):
            raise ValueError("Use exactly two compatible BGE blocks.")
        if not mx.all(mx.stack([mx.all(mx.isfinite(x)) for x in flat.values()])).item():
            raise ValueError("Only finite encoder weights can be used.")

    def save(self, path: Path, params):
        """Atomically save only the trainable blocks with the base fingerprints."""
        import mlx.core as mx

        if path.suffix != ".safetensors" or params.keys() != set(_TUNED):
            raise ValueError("Save both trainable blocks as a .safetensors file.")
        if path.resolve() == self._base_path:
            raise ValueError("Choose a checkpoint distinct from the frozen base.")
        flat = {
            f"{i}.{key}": v for i, block in params.items() for key, v in block.items()
        }
        self._validate(flat)
        path.parent.mkdir(parents=True, exist_ok=True)
        with NamedTemporaryFile(
            dir=path.parent, suffix=".safetensors", delete=False
        ) as tmp:
            temporary = Path(tmp.name)
        try:
            mx.save_safetensors(temporary, flat, metadata=_METADATA)
            os.replace(temporary, path)
        finally:
            temporary.unlink(missing_ok=True)

    def load(self, path: Path):
        """Reject tensors from a different base or unsupported layout."""
        import mlx.core as mx

        if path.stat().st_size > 16 * 1024**2:
            raise ValueError("Expected only the final two BGE blocks.")
        flat, metadata = mx.load(path, format="safetensors", return_metadata=True)
        if metadata != _METADATA:
            raise ValueError("Use weights from this BGE base and tokenizer.")
        self._validate(flat)
        return {i: {k: flat[f"{i}.{k}"] for k in self.layers[i]} for i in _TUNED}
