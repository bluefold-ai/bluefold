"""Learn linear command classifiers on frozen local MLX language models."""

import argparse
import hashlib
import json
from itertools import combinations
from pathlib import Path

import assistant
import bench
from continue_repair import checked

DATA = bench.HERE / "model-study"
LABELS = [line.partition(":")[0] for line in assistant.ENTRIES]
REVISIONS = {
    "smol": "12fd25f77366fa6b3b4b768ec3050bf629380bac",
    "qwen2": "a5339a4131f135d0fdc6a5c8b5bbed2753bbe0f3",
    "qwen3": "6e9e69830b95c52b5fd889b7690dda3329508de3",
}
PREFIX = {
    "raw": "",
    "task": "Instruct: Identify the Yoomi CLI action requested by the user.\nQuery:\n",
}


def datasets():
    train = checked(
        DATA / "practice.json",
        "8b6c5aeae83751fad6bebaa8afdc0694bfa6f0c421bfd812800ed93dee2ad780",
    )
    dev = checked(
        DATA / "development.json",
        "8b9e5053d5431535471134531b3b9f213a83c8f716259b6e49f6c6850e0c8f41",
    )
    return train, dev


def load(name, model_dir):
    if name == "qwen2":
        return bench.load_model(model_dir)[:2]

    from mlx_lm import load as load_mlx

    from yoomi import api

    for entry in api.models():
        if entry["revision"] == REVISIONS[name] and entry["ready"]:
            return load_mlx(entry["folder"])
    raise FileNotFoundError(f"Register the local model at revision {REVISIONS[name]}")


def features(runtime, style, questions):
    """Pool request tokens only. Encode one at a time, as for an interactive request."""
    import mlx.core as mx
    import numpy as np

    model, tokenizer = runtime
    prefix = tokenizer.encode(PREFIX[style], add_special_tokens=False)
    rows = []
    for question in questions:
        ids = tokenizer.encode(question, add_special_tokens=False)
        if not ids:
            raise ValueError("Empty request")
        output = model.model(mx.array([prefix + ids]))[0, len(prefix) :].astype(
            mx.float32
        )
        rows.append(np.asarray(mx.stack([output.mean(0), output[-1]])))
    return np.stack(rows)


def manifest(folder, questions):
    digest = hashlib.sha256(json.dumps(questions).encode()).hexdigest()
    return dict(
        inputs=digest,
        revisions=REVISIONS,
        prefix=PREFIX,
        files={
            p.name: hashlib.sha256(p.read_bytes()).hexdigest()
            for p in (
                folder / f"{m}-{style}.npy" for m in REVISIONS for style in PREFIX
            )
        },
    )


def verify(folder, train, dev):
    questions = [q for q, _ in train] + [r["prompt"] for r in dev]
    if manifest(folder, questions) != json.loads(
        (folder / "manifest.json").read_text()
    ):
        raise ValueError("Feature inputs or arrays changed")


def extract(folder, model_dir):
    import numpy as np

    train, dev = datasets()
    questions = [q for q, _ in train] + [r["prompt"] for r in dev]
    folder.mkdir(parents=True, exist_ok=True)
    for name in REVISIONS:
        runtime = load(name, model_dir)
        for style in PREFIX:
            x = features(runtime, style, questions)
            np.save(folder / f"{name}-{style}.npy", x)
            print(name, style, x.shape, flush=True)
        del runtime
    (folder / "manifest.json").write_text(
        json.dumps(manifest(folder, questions), indent=2) + "\n"
    )


def folds(labels):
    import numpy as np

    rng = np.random.default_rng(42)
    assignment = np.full(len(labels), -1)
    for name in sorted(set(labels)):
        indices = rng.permutation(np.flatnonzero(np.asarray(labels) == name))
        assignment[indices] = np.arange(len(indices)) % 6
    return assignment


def design(features, pooling, center=None):
    """Learn centering on training requests only. Normalize each pool separately."""
    import numpy as np

    cols = {"mean": [0], "last": [1], "both": [0, 1]}[pooling]
    x = features[:, cols].astype(np.float64)
    if center is None:
        center = x.mean(0)
    x -= center
    norm = np.linalg.norm(x, axis=2, keepdims=True)
    x /= np.maximum(norm, 1e-12) * np.sqrt(len(cols))
    return x.reshape(len(x), -1), center


def targets(train, dev):
    import numpy as np

    labels = [y for _, y in train] + [r["expected"] for r in dev]
    return np.eye(len(LABELS))[[LABELS.index(y) for y in labels]]


PENALTIES = (0.01, 0.1, 1.0)


def cross_validate(data, y, assignment, pooling):
    """Negative fold IDs denote synthetic training rows. No estimates on those."""
    import numpy as np

    scores = {penalty: np.zeros_like(y) for penalty in PENALTIES}
    for fold in range(6):
        test = assignment == fold
        x, center = design(data[~test], pooling)
        xt, _ = design(data[test], pooling, center)
        gram = x @ x.T
        similarity = xt @ x.T
        for penalty in PENALTIES:
            dual = np.linalg.solve(gram + penalty * np.eye(len(x)), y[~test])
            scores[penalty][test] = similarity @ dual
    return {key: s[assignment >= 0] for key, s in scores.items()}


def decide(scores, cutoff):
    import numpy as np

    if not np.isfinite(scores).all():
        raise ValueError("Invalid class scores")
    top = np.partition(scores, -2, axis=1)[:, -2:]
    return np.where(top[:, 1] - top[:, 0] >= cutoff, scores.argmax(1), -1)


def grid(folder, train, dev):
    """Share the held-out scores across cutoffs and equal-weight combinations."""
    import numpy as np

    verify(folder, train, dev)
    y = targets(train, dev)
    assignment = np.r_[np.full(len(train), -1), folds([r["expected"] for r in dev])]
    for style in PREFIX:
        xs = {m: np.load(folder / f"{m}-{style}.npy") for m in REVISIONS}
        for pooling in ("mean", "last", "both"):
            scores = {
                m: cross_validate(x, y, assignment, pooling) for m, x in xs.items()
            }
            for n in range(1, len(xs) + 1):
                for models in combinations(sorted(xs), n):
                    for penalty in PENALTIES:
                        mean = np.mean([scores[m][penalty] for m in models], axis=0)
                        for i in range(11):
                            spec = dict(
                                models=list(models),
                                style=style,
                                pooling=pooling,
                                penalty=penalty,
                                cutoff=i / 20,
                            )
                            yield spec, decide(mean, spec["cutoff"])


def fit(folder, spec, train, dev):
    """Fit deployable linear weights. Never save examples in the model."""
    import numpy as np

    verify(folder, train, dev)
    y = targets(train, dev)
    params = {}
    for name in spec["models"]:
        data = np.load(folder / f"{name}-{spec['style']}.npy")
        x, center = design(data, spec["pooling"])
        dual = np.linalg.solve(x @ x.T + spec["penalty"] * np.eye(len(x)), y)
        params[name + "_center"] = center
        params[name + "_weight"] = x.T @ dual
    return params


def infer(spec, params, questions, model_dir, *, runtimes=None):
    import numpy as np

    outputs = []
    for name in spec["models"]:
        runtime = runtimes[name] if runtimes is not None else load(name, model_dir)
        raw = features(runtime, spec["style"], questions)
        x, _ = design(raw, spec["pooling"], params[name + "_center"])
        outputs.append(x @ params[name + "_weight"])
    picks = decide(np.mean(outputs, axis=0), spec["cutoff"])
    return [LABELS[i] if i >= 0 else None for i in picks]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--model-dir", type=Path, required=True)
    args = parser.parse_args()
    extract(args.folder, args.model_dir)
