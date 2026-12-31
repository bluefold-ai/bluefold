"""Cheap request signals and out-of-fold recordings for the CLI study."""

from collections import Counter, defaultdict

from yoomi import research_text, text_trainer


def folds(training):
    """Hold out one of the six practice requests per command on each pass."""
    counts = Counter()
    groups = [[] for _ in range(6)]
    for row in training:
        label = row["expected"]
        groups[counts[label] % len(groups)].append(row)
        counts[label] += 1
    if set(counts.values()) != {6}:
        raise ValueError("Expected six practice requests per command.")
    for held in groups:
        ids = {r["id"] for r in held}
        yield [r for r in training if r["id"] not in ids], held


def _similarities(training):
    """How strongly does each command retrieve the other's examples?"""
    centroids = research_text.train(training, "tfidf")
    scores = defaultdict(Counter)
    for row in training:
        scores[row["expected"]].update(centroids.scores(row["input"]))

    def relative(a, b):
        own = scores[a][a]
        return scores[a][b] / own if own else 0

    return {
        (a, b): (relative(a, b) + relative(b, a)) / 2
        for a in scores
        for b in scores
        if a != b
    }


def signals_for(training, base):
    similarity = _similarities(training)
    model = base.model.get("baseline", base.model)
    indices = {label: i for i, label in enumerate(model["labels"])}
    weights = {
        key: [(int(i), v) for i, v in row.items()]
        for key, row in model["weights"].items()
    }

    def signals(text, current, ordered, extra, lead):
        # The reviewed answer can differ from the original classifier's
        # winner. Measure the original support for the actual fast answer.
        totals = [0] * len(indices)
        for word in text_trainer._grams(text, model["config"]):
            for i, v in weights.get(text_trainer._key(word), ()):
                totals[i] += v
        own = totals.pop(indices[current])
        rival = max(totals)
        word = (own - rival) / (own + rival) if own + rival else 0
        a, b = ordered[:2]
        return dict(
            agreement=int(a == current) + int(extra == current),
            jointLead=max(word, 0) * lead if a == current else 0,
            wordLead=word,
            similarity=similarity[a, b] if current in (a, b) else 0,
        )

    return signals
