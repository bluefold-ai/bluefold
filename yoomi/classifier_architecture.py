"""Local semantic classifiers and a bounded ambiguity review for short labels."""

import math
from collections import Counter, defaultdict

from bluefold.engine import Problem

VECTORS = ("word_ngrams", "class_vectors")
REVIEWS = ("review_vectors", "review_lsa")
TEXT = "Text classifier"
SEMANTIC = "Semantic vectors"
CASCADE = "Two-stage classifier"
DESKTOP = {
    TEXT: ("word_ngrams", "averaged_perceptron"),
    SEMANTIC: VECTORS,
    CASCADE: ("word_ngrams", "averaged_perceptron", "review_vectors"),
}


def stages(ops):
    first = tuple(t for t in ops if t not in REVIEWS)
    second = VECTORS if "review_vectors" in ops else (*first, "lsa")
    return first, second


def _unit(vector):
    norm = math.sqrt(sum(v * v for v in vector.values()))
    return {k: v / norm for k, v in vector.items() if v} if norm else {}


def class_vectors(data, labels):
    """Embed tokens by positive pointwise mutual information with training labels.

    Use unit request vectors for the class centroids. Project terms onto the
    normalized centroids once, since query length cannot change cosine ranking.
    """
    counts = defaultdict(Counter)
    sizes = Counter()
    for tokens, y in data:
        sizes[y] += 1
        for token in tokens:
            counts[token][y] += 1

    vectors = {}
    for token, histogram in counts.items():
        total = histogram.total()
        weights = {
            y: math.log(n * len(data) / (sizes[y] * total))
            for y, n in histogram.items()
            if n * len(data) > sizes[y] * total
        }
        # Discount terms that occur only once, especially long-tail bigrams.
        scale = total / (total + 3)
        vectors[token] = {k: v * scale for k, v in _unit(weights).items()}

    sums = [Counter() for _ in labels]
    for tokens, y in data:
        query = Counter()
        for token in tokens:
            query.update(vectors[token])
        sums[y].update(_unit(query))
    centers = [_unit(v) for v in sums]
    table = {}
    for token, vector in vectors.items():
        row = {}
        for i, center in enumerate(centers):
            score = sum(v * center.get(k, 0) for k, v in vector.items())
            weight = round(score * 2**20)
            if weight:
                row[str(i)] = weight
        if row:
            table[token] = row
    return table


def latent_weights(x, targets):
    """Truncated latent semantic analysis followed by a ridge readout."""
    import numpy as np

    values, basis = np.linalg.eigh(x @ x.T)
    keep = np.flatnonzero(values > 1e-10)[-256:]
    u = basis[:, keep]
    # X = U S V.T. Fold the projection onto V and the readout into one map.
    return x.T @ (u @ ((u.T @ targets) / (values[keep, None] + 0.5)))


def cascade(labels, primary, reviewer, on_review):
    """Each scorer returns packed lanes and their common offset."""
    if len(labels) < 2:
        return lambda prompt: labels[0]

    def predict(prompt):
        scores, offset = primary(prompt)
        best = max(scores)
        i = scores.index(best)
        runner = max(max(scores[:i], default=-1), max(scores[i + 1 :], default=-1))
        if runner != best and 4 * (best - runner) > best - offset:
            return labels[i]

        review, bias = reviewer(prompt)
        top = max(review)
        j = review.index(top)
        second = scores.index(runner, i + 1 if runner == best else 0)
        take = top > bias and review.count(top) == 1 and j == second
        answer = labels[j] if take else labels[i]
        if on_review is not None:
            on_review(labels[i], answer)
        return answer

    return predict


def checked_stages(model, ops):
    first, second = stages(ops)
    primary, reviewer = model.get("primary", {}), model.get("reviewer", {})
    for component, expected in ((primary, first), (reviewer, second)):
        if (
            component.get("labels") != model["labels"]
            or tuple(component.get("ops", ())) != expected
            or component.get("schema") != "research-1"
        ):
            raise Problem("Two-stage labels or operators changed.")
    return primary, reviewer


def review_summary(events, rows):
    fixed, lost, changed, routed = [], [], [], []
    for row in rows:
        if row["prompt"] not in events:
            continue
        before, after = events[row["prompt"]]
        routed.append(row["id"])
        if before != after:
            changed.append(row["id"])
            if before == row["expected"]:
                lost.append(row["id"])
            if after == row["expected"]:
                fixed.append(row["id"])
    return dict(routed=routed, changed=changed, fixed=fixed, regressed=lost)
