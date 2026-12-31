"""Example project trainer. Save as trainer.py in a Yoomi project.

Train on labeled text and return one response plus the declared features metric.
The example scores each label by matching term counts. It needs only Python.
"""

import re
from collections import Counter, defaultdict


def train(training, config):
    n = config.get("ngram", 1)
    limit = config.get("maxFeatures", 512)

    def terms(text):
        sequence = re.findall(r"\w+", text.casefold())
        if config.get("unit") == "char":
            sequence = " ".join(sequence)
        return {" ".join(sequence[i : i + n]) for i in range(len(sequence) - n + 1)}

    counts = defaultdict(Counter)
    frequency = Counter()
    for row in training:
        features = terms(row["input"])
        counts[row["expected"]].update(features)
        frequency.update(features)
    vocab = sorted(frequency, key=lambda t: (-frequency[t], t))[:limit]
    weights = {label: {t: f[t] for t in vocab if t in f} for label, f in counts.items()}

    def predict(text):
        features = terms(text)

        def score(label):
            return sum(weights[label].get(t, 0) for t in features)

        return {"response": max(weights, key=score), "features": len(vocab)}

    predict.model = {"weights": weights, "config": config}
    return predict


def propose(feedback):
    if not feedback["failed"]:
        return None
    settings = feedback["configs"]
    best = settings[feedback["selected"] or "baseline"]
    for n in (3, 2, 4):
        candidate = dict(best, unit="char", ngram=n)
        if candidate not in settings.values() and f"substring-{n}" not in settings:
            return {
                "name": f"substring-{n}",
                "config": candidate,
                "reason": f"Some cases still fail. Try {n}-character groups for word variations.",
            }
    return None


def export_model(predictor):
    # This sample stores vocabulary terms. Keep exported models private.
    return predictor.model
