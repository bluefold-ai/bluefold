"""Paired development probes for stalled short-label experiments.

A signal suggests what to try next. It cannot establish why a user made a request.
"""

import re
from collections import Counter
from math import ceil

from bluefold.auto_improve import LABEL, key
from bluefold.engine import Problem
from bluefold.engine.files import digest

from .generalization import fold_assignment

ACTIONS = {
    "coverage": (
        "Test broader training coverage",
        "Collect varied requests for the confused labels. Compare them with a plain refit.",
    ),
    "representation": (
        "Test richer features",
        "Compare representations on the same examples and check the latency limit.",
    ),
    "ambiguity": (
        "Review overlapping instructions",
        "Check the intended action in the flagged pairs before changing labels or training again.",
    ),
    "inconclusive": (
        "No clear bottleneck",
        "Collect examples from a different source before attributing the errors to data or model capacity.",
    ),
}


def _halves(pairs):
    # Split each label reproducibly. Alternate the odd example across labels.
    parts = ([], [])
    side = 0
    for pair in sorted(pairs, key=lambda p: (p[1], digest(p[0]))):
        parts[side].append(pair)
        side = 1 - side
    # Keep the full fit's example order within each subsample.
    left = {q for q, _ in parts[0]}
    return tuple(
        tuple(p for p in pairs if (p[0] in left) == keep) for keep in (True, False)
    )


def _terms(q):
    return set(re.findall(r"\w+", q.casefold()))


def _review(row, training, support):
    """Flag near copies with competing labels. Never infer a corrected label."""
    terms = _terms(row["prompt"])
    nearest, overlap = None, 0.0
    if len(terms) >= 3:
        for case, label, words in training:
            if label == row["expected"] or min(len(words), len(terms)) < 0.8 * max(
                len(words), len(terms)
            ):
                continue
            shared = len(terms & words)
            similarity = shared / (len(terms) + len(words) - shared)
            if similarity >= 0.8 and similarity > overlap:
                nearest, overlap = case, similarity
    return dict(
        id=row["id"],
        expected=row["expected"],
        observed=row["response"],
        support=support,
        nearest=nearest,
        overlap=round(overlap, 3),
    )


def _decision(probes, total, ambiguous, count, sparse):
    if ambiguous and 2 * ambiguous >= count:
        return "ambiguity"
    if sparse:
        return "coverage"
    threshold = max(2, ceil(total / 200))
    # Require a repeatable direction across folds and a gain over both half samples.
    gain = probes["reference"] - max(probes["halfA"], probes["halfB"])
    change = probes["alternative"] - probes["reference"]
    data = gain >= threshold and probes["dataWins"] >= 3
    features = change >= threshold and probes["featureWins"] >= 3
    if features and (not data or change > gain):
        return "representation"
    if data:
        return "coverage"
    return "inconclusive"


def diagnose(rows, group, reference, alternative, *, seed=()):
    """Compare training volume and representation on the same four held-out folds."""
    groups, assignment, sizes = fold_assignment(rows, group)
    seen = {key(r["prompt"]) for r in rows}
    if any(key(q) in seen for q, _ in seed):
        raise Problem("Keep seed examples separate from development cases.")
    counts = Counter()
    cases, folds = [], []
    for slot, size in enumerate(sizes):
        train, test = [], []
        for row, name in zip(rows, groups, strict=True):
            (test if assignment[name] == slot else train).append(row)
        pairs = tuple((r["prompt"], r["expected"]) for r in train)
        a, b = _halves(pairs)
        support = Counter(y for _, y in (*seed, *pairs))
        neighbors = [(r["id"], r["expected"], _terms(r["prompt"])) for r in train]
        predictions = {}
        for name, build, subset in (
            ("halfA", reference, a),
            ("halfB", reference, b),
            ("reference", reference, pairs),
            ("alternative", alternative, pairs),
        ):
            predict = build((*seed, *subset))
            answers = [predict(r["prompt"]) for r in test]
            if any(not isinstance(y, str) or not LABEL.fullmatch(y) for y in answers):
                raise Problem("Expected one short prediction per question.")
            predictions[name] = answers
        scores = {
            name: sum(y == r["expected"] for y, r in zip(answers, test, strict=True))
            for name, answers in predictions.items()
        }
        counts.update(scores)
        counts["dataWins"] += (
            2 * scores["reference"] > scores["halfA"] + scores["halfB"]
        )
        counts["featureWins"] += scores["alternative"] > scores["reference"]
        folds.append(
            dict(total=size, train=len(train), halves=[len(a), len(b)], **scores)
        )
        for i, row in enumerate(test):
            target = row["expected"]
            if row["response"] == target:
                continue
            item = _review(row, neighbors, support[target])
            hits = {name: answers[i] == target for name, answers in predictions.items()}
            if item["nearest"]:
                signal = "Similar wording has a different label. Review both requests."
            elif item["support"] < 2:
                signal = "Fewer than two examples for this label in the training fold."
            elif hits["alternative"] and not hits["reference"]:
                signal = "Only the alternative features worked at full training size."
            elif hits["reference"] and not (hits["halfA"] or hits["halfB"]):
                signal = "Both half samples missed it. The full sample worked."
            elif not (hits["reference"] or hits["alternative"]):
                signal = (
                    "Both full models missed it. Review the action and its examples."
                )
            else:
                signal = "The reference refit worked on this held-out case."
            cases.append(dict(item, signal=signal, probes=hits))
    cases.sort(key=lambda c: (c["nearest"] is None, c["support"], c["id"]))
    ambiguous = sum(c["nearest"] is not None for c in cases)
    sparse = sum(c["support"] < 2 for c in cases)
    focus = _decision(counts, len(rows), ambiguous, len(cases), sparse)
    title, action = ACTIONS[focus]
    return dict(
        focus=focus,
        title=title,
        next=action,
        total=len(rows),
        probes=dict(counts),
        folds=folds,
        ambiguous=ambiguous,
        sparse=sparse,
        failures=len(cases),
        cases=cases[:10],
    )
