"""Local TF-IDF centroids and ridge regression on the same text representation."""

import math
import re
from collections import Counter
from copy import deepcopy
from itertools import pairwise

from bluefold.engine import Problem

from . import text_trainer

_FORMAT = "yoomi-research-text-v1"
_MAX_FEATURES = 16_384
_MAX_CELLS = 4_194_304  # 32 MiB per dense float64 matrix


def _numpy():
    try:
        import numpy
    except (ImportError, OSError):
        return None
    return numpy


def available() -> list[str]:
    """Only fitting ridge requires NumPy. Either model can predict without it."""
    return ["tfidf"] if _numpy() is None else ["tfidf", "ridge"]


def _terms(text):
    words = re.findall(r"\w+", text.casefold())
    line = " ".join(words)
    counts = Counter("w " + word for word in words)
    counts.update(f"b {a} {b}" for a, b in pairwise(words))
    for n in (3, 4, 5):
        counts.update("c " + line[i : i + n] for i in range(len(line) - n + 1))
    return counts


def _vocabulary(training, limit):
    # Discard rare candidates if the vocabulary grows too large, then count
    # retained terms again to get exact training-only document frequencies.
    counts = Counter()
    pruned = False
    for row in training:
        counts.update(_terms(row["input"]).keys())
        if len(counts) > 4 * _MAX_FEATURES:
            counts = Counter(dict(counts.most_common(2 * _MAX_FEATURES)))
            pruned = True
    selected = sorted(term for term, _ in counts.most_common(limit))
    if pruned:
        retained = set(selected)
        counts = Counter(
            term
            for row in training
            for term in _terms(row["input"])
            if term in retained
        )
    idf = [1 + math.log((1 + len(training)) / (1 + counts[t])) for t in selected]
    return {term: i for i, term in enumerate(selected)}, idf


def _vectors(training, labels, vocab, idf):
    for row in training:
        values = [
            (vocab[t], count * idf[vocab[t]])
            for t, count in _terms(row["input"]).items()
            if t in vocab
        ]
        norm = math.sqrt(sum(v * v for _, v in values))
        yield labels.index(row["expected"]), [(i, v / norm) for i, v in values]


def _centroids(vectors, features, classes):
    weights = [[0.0] * classes for _ in range(features)]
    for label, row in vectors:
        for i, value in row:
            weights[i][label] += value
    for label in range(classes):
        norm = math.sqrt(sum(row[label] ** 2 for row in weights))
        if norm:
            for row in weights:
                row[label] /= norm
    return weights


def _ridge(vectors, count, features, classes):
    np = _numpy()
    if np is None:
        raise Problem("Install NumPy to fit a ridge classifier.")
    x = np.zeros((count, features))
    y = np.zeros((count, classes))
    for j, (label, row) in enumerate(vectors):
        y[j, label] = 1
        for i, value in row:
            x[j, i] = value
    # With unit regularization the dual and primal solutions coincide. Solve
    # on the smaller axis so the Gram matrix never exceeds the input matrix.
    dual = count < features
    gram = x @ x.T if dual else x.T @ x
    gram.flat[:: len(gram) + 1] += 1
    weights = np.linalg.solve(gram, y if dual else x.T @ y)
    return (x.T @ weights if dual else weights).tolist()


class _Predictor:
    def __init__(self, model):
        self.model = model

    def scores(self, text: str) -> dict[str, float]:
        """Raw class scores for within-request comparisons, not probabilities."""
        text_trainer._input(text)
        labels = self.model["labels"]
        scores = [0.0] * len(labels)
        for term, count in _terms(text).items():
            row = self.model["weights"].get(text_trainer._key(term))
            if row:
                for i, weight in enumerate(row):
                    scores[i] += count * weight
        return dict(zip(labels, scores, strict=True))

    def rank(self, text: str) -> list[str]:
        """Rank every label, breaking ties (including no matches) alphabetically."""
        scores = self.scores(text)
        return sorted(scores, key=scores.get, reverse=True)

    def __call__(self, text):
        return dict(response=self.rank(text)[0], features=len(self.model["weights"]))


def train(training, method):
    """Fit on labeled training rows only. Never include raw features in the model."""
    if method not in ("tfidf", "ridge"):
        raise Problem("Choose tfidf or ridge for the research text classifier.")
    text_trainer.validate(training, [])
    labels = sorted({row["expected"] for row in training})
    limit = _MAX_FEATURES
    if method == "ridge":
        limit = min(limit, _MAX_CELLS // len(training))
    vocab, idf = _vocabulary(training, limit)
    vectors = _vectors(training, labels, vocab, idf)
    if method == "ridge":
        weights = _ridge(vectors, len(training), len(vocab), len(labels))
    else:
        weights = _centroids(vectors, len(vocab), len(labels))

    # Fold IDF into the weights. Normalizing each query would multiply all
    # class scores by the same positive number, leaving their order unchanged.
    table = {
        text_trainer._key(t): [v * idf[i] for v in weights[i]] for t, i in vocab.items()
    }
    return _Predictor(dict(format=_FORMAT, method=method, labels=labels, weights=table))


def export_model(predictor):
    """Return an independent JSON-compatible copy of the fitted classifier."""
    if not isinstance(predictor, _Predictor):
        raise Problem("Export a fitted research text model.")
    return deepcopy(predictor.model)


def load_model(model):
    """Validate the artifact and load it without NumPy or training examples."""
    if (
        not isinstance(model, dict)
        or set(model) != {"format", "method", "labels", "weights"}
        or model["format"] != _FORMAT
        or model["method"] not in ("tfidf", "ridge")
        or not isinstance(labels := model["labels"], list)
        or not 2 <= len(labels) <= 64
        or not all(map(text_trainer._label, labels))
        or labels != sorted(set(labels))
        or not isinstance(table := model["weights"], dict)
        or len(table) > _MAX_FEATURES
    ):
        raise Problem("Provide an exported Yoomi research text model.")
    # IDF is below 10. Unit centroids have coefficients at most 1, and
    # ridge's unit penalty bounds each class vector by sqrt(training size).
    low, high = (0, 10) if model["method"] == "tfidf" else (-710, 710)
    for key, weights in table.items():
        if (
            not isinstance(key, str)
            or not re.fullmatch("[0-9a-f]{32}", key)
            or not isinstance(weights, list)
            or len(weights) != len(labels)
            or any(type(w) not in (int, float) or not low <= w <= high for w in weights)
        ):
            raise Problem("The research text model contains an invalid feature weight.")
    return _Predictor(deepcopy(model))
