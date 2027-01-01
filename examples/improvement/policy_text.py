"""Frozen BGE representations and interchangeable inference modules."""

import hashlib
import json
from time import perf_counter


def embed(folder, texts, cache):
    """Group by length to avoid paying maximum sequence length on every request."""
    import mlx.core as mx
    import numpy as np

    from .semantic_encoder import _BASE, _TOKENIZER, Encoder

    digest = hashlib.sha256(json.dumps([_BASE, _TOKENIZER, texts]).encode()).hexdigest()
    file = cache / f"{digest}.npy"
    start = perf_counter()
    if file.exists():
        vectors = np.load(file, allow_pickle=False)
        hit = True
    else:
        mx.set_cache_limit(128 * 1024**2)
        encoder = Encoder(folder)
        params = encoder.initial()
        vectors = np.empty((len(texts), 384), dtype=np.float32)
        order = sorted(range(len(texts)), key=lambda i: len(texts[i]))
        for offset in range(0, len(texts), 32):
            idx = order[offset : offset + 32]
            hidden, mask = encoder.prepare([texts[i] for i in idx])
            vectors[idx] = np.asarray(encoder.encode(params, hidden, mask))
        cache.mkdir(parents=True, exist_ok=True)
        np.save(file, vectors, allow_pickle=False)
        hit = False
    if vectors.shape != (len(texts), 384) or not np.isfinite(vectors).all():
        raise ValueError("Invalid embedding cache.")
    return vectors, dict(
        inputs=len(texts),
        fingerprint=digest,
        cacheHit=hit,
        seconds=perf_counter() - start,
        sha256=hashlib.sha256(vectors.tobytes()).hexdigest(),
    )


SPACE = {
    "ridge": ("0.01", "0.1", "1", "10"),
    "neighbors": ("off", "1", "5", "15"),
    "prototype": ("0", "0.3", "1"),
    "description": ("0", "0.3", "1"),
    "fusion": ("linear", "ranks", "uncertain"),
}
BASELINE = dict(
    ridge="1", neighbors="off", prototype="0", description="0", fusion="linear"
)


def _unit_scores(scores):
    return (scores - scores.mean(axis=1, keepdims=True)) / (
        scores.std(axis=1, keepdims=True) + 1e-6
    )


def _views(train, indices, query, docs):
    """Compute the same set of observable scores for every search algorithm."""
    import numpy as np

    targets = np.eye(len(docs), dtype=np.float64)[indices]
    x = train.astype(np.float64)
    gram = x.T @ x
    sums = x.T @ targets
    centers = sums / np.maximum(np.linalg.norm(sums, axis=0), 1e-8)
    views = {"prototype": query @ centers, "description": query @ docs.T}
    for reg in SPACE["ridge"]:
        weights = np.linalg.solve(gram + float(reg) * np.eye(len(gram)), sums)
        views["ridge" + reg] = query @ weights
    # Bound the temporary similarity matrix for the 77-intent task.
    ks = [int(k) for k in SPACE["neighbors"] if k != "off"]
    votes = {k: np.zeros((len(query), len(docs))) for k in ks}
    for i in range(0, len(query), 128):
        affinity = query[i : i + 128] @ train.T
        nearest = np.argpartition(-affinity, max(ks) - 1, axis=1)[:, : max(ks)]
        ix = np.arange(len(affinity))[:, None]
        order = np.argsort(-affinity[ix, nearest], axis=1, kind="stable")
        nearest = nearest[ix, order]
        weight = np.exp(30 * (affinity[ix, nearest] - affinity[ix, nearest[:, :1]]))
        for k in ks:
            np.add.at(votes[k], (ix + i, indices[nearest[:, :k]]), weight[:, :k])
    for k, v in votes.items():
        views["neighbors" + str(k)] = v
    return views


def build(training, requests, descriptions, folder, cache):
    """Fit once on training. Inference receives only request strings."""
    import numpy as np

    labels = sorted({r["expected"] for r in training})
    if len(training) < 15 or len(labels) < 2:
        raise ValueError("Require at least 15 examples spanning two or more classes.")
    lookups = {k: i for i, k in enumerate(labels)}
    indices = np.array([lookups[r["expected"]] for r in training])
    train, a = embed(folder, [r["input"] for r in training], cache)
    query, b = embed(folder, requests, cache)
    docs, c = embed(
        folder,
        [descriptions.get(label, label.replace("_", " ")) for label in labels],
        cache,
    )
    start = perf_counter()
    views = _views(train, indices, query, docs)
    linear = {k: _unit_scores(v).astype(np.float32) for k, v in views.items()}
    # Ties, including zero-vote classes, must receive identical rank scores.
    ranks = {}
    for key, values in linear.items():
        order = np.argsort(-values, axis=1, kind="stable")
        sorted_values = np.take_along_axis(values, order, axis=1)
        new = np.diff(sorted_values, axis=1, prepend=np.inf) != 0
        ranked = np.maximum.accumulate(new * np.arange(len(labels)), axis=1)
        score = np.empty_like(values)
        np.put_along_axis(score, order, 1 / (1 + ranked), axis=1)
        ranks[key] = score
    top = {k: np.argmax(v, axis=1) for k, v in linear.items()}

    def predict(policy):
        from yoomi.policy_search import validate

        validate(SPACE, policy)
        components = ranks if policy["fusion"] == "ranks" else linear
        base = components["ridge" + policy["ridge"]]
        combined = (
            base
            + float(policy["prototype"]) * components["prototype"]
            + float(policy["description"]) * components["description"]
        )
        if policy["neighbors"] != "off":
            combined += components["neighbors" + policy["neighbors"]]
        if policy["fusion"] == "uncertain":
            margins = np.partition(base, -2, axis=1)[:, -2:]
            combined = np.where(
                (margins[:, 1] - margins[:, 0] > 0.75)[:, None], base, combined
            )
        return [labels[i] for i in combined.argmax(axis=1)]

    # These are predictions, never gold labels. Only the evaluator computes errors.
    alternatives = {k: [labels[i] for i in v] for k, v in top.items()}
    return (
        predict,
        alternatives,
        dict(
            viewsSeconds=perf_counter() - start,
            embeddings=[a, b, c],
            classes=len(labels),
        ),
    )


def grader(rows, predict, alternatives):
    """Translate observed errors into hints for one component, outside the predictor."""

    def evaluate(policy):
        results = []
        for i, (row, answer) in enumerate(zip(rows, predict(policy), strict=True)):
            expected = row["expected"]
            passed = answer == expected
            if passed:
                stage = "passed"
            elif alternatives["description"][i] == expected:
                stage = "description"
            elif any(
                alternatives["neighbors" + k][i] == expected
                for k in SPACE["neighbors"][1:]
            ):
                stage = "neighbors"
            elif alternatives["prototype"][i] == expected:
                stage = "prototype"
            elif any(
                alternatives["ridge" + reg][i] == expected for reg in SPACE["ridge"]
            ):
                stage = "ridge"
            else:
                stage = "fusion"
            results.append(
                dict(id=row["id"], passed=passed, stage=stage, cost=1, critical=False)
            )
        return results

    return evaluate
