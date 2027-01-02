"""Minimal contrasts and a small supervised token-role model for intent routing.

The host supplies a frozen contextual encoder. No template, answer or pair
metadata is supplied to the scorer at prediction time.
"""

from itertools import combinations, product
from string import Formatter

from bluefold.engine import Problem

ROLES = ("action", "object", "state", "goal")
_TAGS = (*ROLES, "other")


def _text(v):
    return isinstance(v, str) and bool(v.strip()) and "<|" not in v


def contrasts(families, labels, *, limit=10000):
    """Expand a single edited field at a time, including exact span supervision."""
    if not families or type(limit) is not int or limit < 1:
        raise Problem("Provide template families and a positive pair limit.")
    seen = set()
    pairs = []
    for index, family in enumerate(families):
        try:
            axis, fixed, choices = family["axis"], family["fixed"], family["choices"]
            parts = list(Formatter().parse(family["template"]))
            if (
                not isinstance(fixed, dict)
                or not isinstance(choices, list)
                or any(
                    not isinstance(c, dict) or not {"label", "value"} <= c.keys()
                    for c in choices
                )
            ):
                raise Problem("Provide named fields, values and labels.")
        except (TypeError, KeyError, ValueError) as exc:
            raise Problem("Malformed contrast template.") from exc
        if (
            sorted(key for _, key, _, _ in parts if key is not None) != sorted(ROLES)
            or any(spec or conversion for _, _, spec, conversion in parts)
            or axis not in ROLES
            or set(fixed) != set(ROLES) - {axis}
            or not all(
                isinstance(v, list) and v and all(map(_text, v)) for v in fixed.values()
            )
            or not all(c["label"] in labels and _text(c["value"]) for c in choices)
            or len({c["label"] for c in choices}) < 2
        ):
            raise Problem(
                "Vary one field with distinct labels and render all four fields once."
            )
        for context in product(*fixed.values()):
            slots = dict(zip(fixed, context, strict=True))
            for left, right in combinations(choices, 2):
                if left["label"] == right["label"]:
                    continue
                if len(pairs) >= limit:
                    raise Problem("Too many generated pairs.")
                pair = []
                for c in (left, right):
                    text = ""
                    spans = {}
                    values = {**slots, axis: c["value"]}
                    for literal, key, _, _ in parts:
                        text += literal
                        if key is not None:
                            spans[key] = [len(text), len(text) + len(values[key])]
                            text += values[key]
                    pair.append(dict(input=text, expected=c["label"], spans=spans))
                identity = tuple(
                    sorted(" ".join(r["input"].casefold().split()) for r in pair)
                )
                if (
                    identity in seen
                    or identity[0] == identity[1]
                    or not all(map(_text, identity))
                ):
                    raise Problem("Repeated or empty contrast.")
                seen.add(identity)
                pairs.append(dict(family=index, axis=axis, rows=pair))
    return pairs


def tags(offsets, spans):
    """Map each encoder token to its annotated role, excluding template glue."""
    if set(spans) != set(ROLES):
        raise Problem("Annotate every intent role.")
    result = []
    for i, j in offsets:
        matched = [name for name, (a, b) in spans.items() if i < b and a < j]
        if len(matched) > 1 or i < 0 or j <= i:
            raise Problem("A token cannot cross two annotated fields.")
        result.append(matched[0] if matched else "other")
    if not set(ROLES) <= set(result):
        raise Problem("A required field has no visible tokens.")
    return result


def _matrix(x):
    import numpy as np

    x = np.asarray(x, dtype=np.float64)
    if x.ndim != 2 or not min(x.shape) or not np.isfinite(x).all():
        raise Problem("Require a finite matrix of features.")
    return x


def _unit(x):
    import numpy as np

    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-10)


def _learn(x, y, penalty, pairs=()):
    import numpy as np

    center = x.mean(0)
    x = x - center
    gram = x.T @ x
    rhs = x.T @ y
    if pairs:
        a, b = np.array(pairs).T
        delta = x[a] - x[b]
        gram += delta.T @ delta
        rhs += delta.T @ (y[a] - y[b])
    w = np.linalg.solve(gram + penalty * np.eye(len(gram)), rhs)
    return dict(weights=w.tolist(), bias=(y.mean(0) - center @ w).tolist())


def _linear(head, width):
    import numpy as np

    w = _matrix(head["weights"])
    b = np.asarray(head["bias"], dtype=float)
    if w.shape[1] != width or b.shape != (width,) or not np.isfinite(b).all():
        raise Problem("Incompatible scoring head.")

    def apply(x):
        if x.shape[-1] != w.shape[0]:
            raise Problem("Incompatible feature width.")
        return x @ w + b

    return apply


def _represent(tagger, row):
    import numpy as np

    hidden = _unit(_matrix(row["tokens"]))
    scores = tagger(hidden)
    # Soft role assignment lets ambiguous tokens contribute to more than one
    # field. Background competes for probability but never becomes a role.
    weights = np.exp(6 * (scores - scores.max(axis=1, keepdims=True)))
    weights /= weights.sum(axis=1, keepdims=True)
    pools = _unit(weights[:, : len(ROLES)].T @ hidden)
    cls = np.asarray(row["sentence"], dtype=float)
    if cls.shape != (hidden.shape[1],) or not np.isfinite(cls).all():
        raise Problem("Sentence and token features must share an encoder width.")
    return np.concatenate([cls, 0.4 * pools.ravel()]), scores.argmax(axis=1)


def fit(labels, rows, pairs):
    """Fit token roles, then learn class scores and within-pair differences.

    Rows contain sentence and token vectors, expected label, and token tags on
    paired examples. Each pair is two row indices. The flat control has the
    same data and difference loss but only sees sentence vectors.
    """
    import numpy as np

    labels = list(labels)
    if (
        not pairs
        or len(labels) < 2
        or len(set(labels)) != len(labels)
        or set(r["expected"] for r in rows) != set(labels)
        or not all(map(_text, labels))
    ):
        raise Problem("Use a complete, distinct label vocabulary and paired examples.")
    annotated = set()
    for a, b in pairs:
        if (
            any(type(i) is not int or not 0 <= i < len(rows) for i in (a, b))
            or rows[a]["expected"] == rows[b]["expected"]
        ):
            raise Problem("Pair distinct decisions within the training rows.")
        annotated.update((a, b))
    vectors = []
    classes = []
    for i in sorted(annotated):
        row = rows[i]
        if (
            not row.get("tags")
            or len(row["tags"]) != len(row["tokens"])
            or not set(ROLES) <= set(row["tags"]) <= set(_TAGS)
        ):
            raise Problem("Match token roles to each training token.")
        hidden = _matrix(row["tokens"])
        if vectors and hidden.shape[1] != vectors[0].shape[1]:
            raise Problem("Use a consistent encoder width.")
        vectors.append(hidden)
        classes.extend(_TAGS.index(t) for t in row["tags"])
    role = _learn(_unit(np.vstack(vectors)), np.eye(len(_TAGS))[classes], 0.3)
    tagger = _linear(role, len(_TAGS))
    x = np.stack([_represent(tagger, r)[0] for r in rows])
    y = np.eye(len(labels))[[labels.index(r["expected"]) for r in rows]]
    return dict(
        labels=labels,
        role=role,
        structured=_learn(x, y, 0.35, pairs),
        flat=_learn(x[:, : x.shape[1] // (1 + len(ROLES))], y, 0.35, pairs),
    )


def predictor(model, labels):
    """Return both top-two margins and the learned role per input token."""
    import numpy as np

    labels = tuple(labels)
    if (
        tuple(model["labels"]) != labels
        or len(set(labels)) != len(labels)
        or len(labels) < 2
    ):
        raise Problem("The output labels changed.")
    width = len(model["role"]["weights"])
    if len(model["flat"]["weights"]) != width or len(
        model["structured"]["weights"]
    ) != width * (1 + len(ROLES)):
        raise Problem("Model feature dimensions do not match.")
    tagger = _linear(model["role"], len(_TAGS))
    heads = {k: _linear(model[k], len(labels)) for k in ("structured", "flat")}

    def predict(row):
        x, indices = _represent(tagger, row)
        result = dict(tags=[_TAGS[i] for i in indices])
        for key, score in heads.items():
            z = score(x if key == "structured" else x[: len(row["sentence"])])
            if not np.isfinite(z).all():
                raise Problem("Expected finite intent scores.")
            a, b = np.argsort(-z, kind="stable")[:2]
            result[key] = dict(
                label=labels[a], runnerUp=labels[b], margin=float(z[a] - z[b])
            )
        return result

    return predict


def apply(previous, prediction, thresholds):
    """Only a high-margin first choice can replace the previous label."""
    label = prediction["label"]
    cutoff = thresholds.get((previous, label))
    return label if cutoff is not None and prediction["margin"] >= cutoff else previous


def calibrate(
    baseline,
    previous,
    scores,
    expected,
    eligible,
    measure,
    groups,
    *,
    margins,
    cap,
    max_rules,
):
    """Greedily recover lost decisions before adding complete group gains.

    The baseline and the previous experiment may each have unique successes.
    No step may lose a previous gain. A deployable candidate must also recover
    every baseline success. Measure charges and individual workflow outcomes in
    the host, including any second opinions that keep the original answer.
    """
    from . import protected_search as guard

    if (
        not previous
        or any(v.keys() != expected.keys() for v in (baseline, previous, scores))
        or not set(eligible) <= expected.keys()
        or not guard._amount(cap)
        or type(max_rules) is not int
        or max_rules < 1
        or not margins
        or not all(guard._amount(x) and x > 0 for x in margins)
    ):
        raise Problem("Use aligned labels, thresholds and a finite budget.")
    if any(
        not _text(p["label"]) or not guard._amount(p["margin"]) for p in scores.values()
    ):
        raise Problem("Require finite margins and named predictions.")
    options = sorted(
        {
            (previous[k], expected[k])
            for k in eligible
            if previous[k] != expected[k] and scores[k]["label"] == expected[k]
        }
    )
    mandatory = {k for k, v in baseline.items() if v == expected[k]}
    rules = {}
    decisions = previous.copy()
    current = measure(decisions, frozenset())
    if current["answers"] != {k: v == expected[k] for k, v in decisions.items()}:
        raise Problem("Inconsistent protected decision scores.")
    first = current
    journal = []
    for step in range(max_rules):
        winner = None
        for src, dst in options:
            if (src, dst) in rules:
                continue
            for margin in sorted(set(margins), reverse=True):
                proposed = {**rules, (src, dst): margin}
                choices = {
                    k: apply(v, scores[k], proposed) for k, v in previous.items()
                }
                fixes = {
                    k
                    for k in eligible
                    if decisions[k] != expected[k] and choices[k] == expected[k]
                }
                if not fixes:
                    continue
                observed = measure(choices, frozenset(a for a, b in proposed))
                if observed["answers"] != {
                    k: v == expected[k] for k, v in choices.items()
                }:
                    raise Problem("The host changed the submitted answers.")
                delta = guard.assess(current, observed, groups=groups, max_cost=cap)
                stats = delta["selected"]
                repairs = len(mandatory.intersection(fixes))
                status = delta["decision"]
                entry = dict(
                    round=step + 1,
                    source=src,
                    target=dst,
                    threshold=margin,
                    score=stats,
                    restored=repairs,
                    changes=delta["changes"],
                    status=status,
                )
                journal.append(entry)
                if status in ("regression", "over_budget"):
                    continue
                if not repairs and stats["complete"] <= delta["baseline"]["complete"]:
                    entry["status"] = "no_group_gain"
                    continue
                rank = (
                    repairs,
                    stats["complete"],
                    stats["workflows"],
                    -stats["cost"],
                    margin,
                )
                if winner is None or rank > winner[0]:
                    winner = (rank, entry, proposed, choices, observed)
        if not winner:
            break
        _, entry, rules, decisions, current = winner
        entry["status"] = "accepted"
    lost = sorted(k for k in mandatory if not current["answers"][k])
    return dict(
        rules=[dict(source=a, target=b, threshold=t) for (a, b), t in rules.items()],
        comparedToPrevious=guard.assess(first, current, groups=groups, max_cost=cap),
        unrecovered=lost,
        trials=journal,
    )
