"""Supervised adaptation of a local sentence encoder to a finite action set.

The encoder owns tokenization, frozen blocks and the trainable parameter tree.
Only labeled training rows enter this module. Label prototypes are recomputed
from the tuned training vectors for the deployed nearest-prototype head.
"""

import math
from collections import Counter

from bluefold.engine import Problem

from .hard_negatives import key


def _labels(rows):
    if not all(
        isinstance(r, dict)
        and isinstance(r.get("expected"), str)
        and isinstance(r.get("input"), str)
        for r in rows
    ):
        raise Problem("Use text inputs and named labels.")
    labels = sorted({r["expected"] for r in rows})
    if (
        len(labels) < 2
        or len(labels) > 512
        or not all(isinstance(label, str) and label.strip() for label in labels)
    ):
        raise Problem("Train on 2–512 named classes.")
    if len({key(r["input"]) for r in rows}) != len(rows) or any(
        not key(r["input"]) for r in rows
    ):
        raise Problem("Use unique nonempty training requests.")
    if any(
        "rival" in r and (r["rival"] not in labels or r["rival"] == r["expected"])
        for r in rows
    ):
        raise Problem("Hard negatives must refer to a different known class.")
    return labels


def _unit(x):
    import mlx.core as mx

    lengths = mx.linalg.norm(x, axis=-1, keepdims=True)
    if not mx.all(mx.isfinite(lengths) & (lengths > 1e-12)).item():
        raise Problem("Class prototypes need nonzero finite norms.")
    return x / lengths


def _vectors(encoder, params, prepared):
    import mlx.core as mx

    hidden, mask = prepared
    chunks = []
    for i in range(0, len(hidden), 32):
        chunks.append(encoder.encode(params, hidden[i : i + 32], mask[i : i + 32]))
        mx.eval(chunks[-1])
    return mx.concatenate(chunks)


def scores(encoder, model, texts):
    """Batch inference or a single request. No example IDs or gold references."""
    params, head = model
    return (_vectors(encoder, params, encoder.prepare(texts)) @ head.T).tolist()


def train(encoder, rows, *, epochs=6, seed=31, pair_weight=0.5, contrast_only=False):
    """Fit normalized class scores and an explicit target-versus-rival margin.

    With epochs=0 this produces the frozen centroid control. Each update uses
    inverse class counts and the same seeded shuffling for paired ablations.
    """
    if (
        type(epochs) is not int
        or not 0 <= epochs <= 32
        or type(seed) is not int
        or seed < 0
        or type(pair_weight) not in (int, float)
        or not 0 <= pair_weight <= 4
    ):
        raise Problem(
            "Choose 0–32 epochs, a nonnegative seed and a pair weight from 0 to 4."
        )
    if type(contrast_only) is not bool:
        raise Problem("Choose whether pairs can also define the prototypes.")
    labels = _labels(rows)
    if contrast_only and {r["expected"] for r in rows if "rival" not in r} != set(
        labels
    ):
        raise Problem(
            "Every label needs original training examples in contrast-only mode."
        )
    import mlx.core as mx
    import mlx.optimizers as optim
    import numpy as np

    params = encoder.initial()
    prepared = encoder.prepare([r["input"] for r in rows])
    hidden, mask = prepared
    xs = _vectors(encoder, params, prepared)
    ids = [labels.index(r["expected"]) for r in rows]
    targets = mx.array(ids)
    rival = mx.array([labels.index(r.get("rival", r["expected"])) for r in rows])
    counts = Counter(ids)
    weights = Counter((k, "rival" in r) for k, r in zip(ids, rows, strict=True))
    weight = mx.array(
        [
            len(rows)
            / (len(labels) * (weights[i, "rival" in r] if contrast_only else counts[i]))
            for i, r in zip(ids, rows, strict=True)
        ]
    )
    assignment = mx.eye(len(labels))[targets].T
    if contrast_only:
        assignment = assignment * (targets == rival)[None, :]
    anchors = _unit(assignment @ xs)
    mx.eval(anchors)
    rng = np.random.default_rng(seed)
    opt = optim.AdamW(learning_rate=3e-5, weight_decay=0.01, bias_correction=True)

    def loss_fn(state, indices):
        v = encoder.encode(state, hidden[indices], mask[indices])
        logits = 32 * (v @ anchors.T)
        y, z = targets[indices], rival[indices]
        j = mx.arange(len(indices))
        pos = logits[j, y]
        ce = mx.logsumexp(logits, axis=1) - pos
        if contrast_only:
            ce = ce * (y == z)
        # The extra loss is present only on an explicitly verified contrast.
        hard = mx.logaddexp(0.0, 1.0 + logits[j, z] - pos) * (y != z)
        return mx.mean(weight[indices] * (ce + pair_weight * hard))

    value_grad = mx.value_and_grad(loss_fn)
    history = []
    for _ in range(epochs):
        order = rng.permutation(len(ids)).tolist()
        losses = []
        for j in range(0, len(ids), 32):
            indices = mx.array(order[j : j + 32])
            loss, grad = value_grad(params, indices)
            grad, _ = optim.clip_grad_norm(grad, 1.0)
            params = opt.apply_gradients(grad, params)
            mx.eval(loss, params, opt.state)
            losses.append(float(loss.item()))
        if not all(map(math.isfinite, losses)):
            raise Problem("Stop training after a nonfinite loss.")
        history.append(sum(losses) / len(losses))
    head = (
        _unit(assignment @ _vectors(encoder, params, prepared)) if epochs else anchors
    )
    if not mx.all(mx.isfinite(head)).item():
        raise Problem("The trained label vectors must be finite.")
    report = dict(
        labels=labels,
        examples=len(ids),
        hardNegatives=sum("rival" in r for r in rows),
        counts={k: counts[i] for i, k in enumerate(labels)},
        seed=seed,
        epochs=epochs,
        pairWeight=pair_weight,
        contrastOnly=contrast_only,
        loss=history,
    )
    return (params, head), report
