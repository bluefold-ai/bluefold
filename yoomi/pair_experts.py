"""Find confusion pairs inside training folds and learn small binary classifiers."""

import math
import re
from collections import Counter
from itertools import islice

from bluefold.engine import Problem

from .generalization import fold_assignment

# Expert shape and reciprocal of the largest relative gap that permits review.
METHODS = {
    "expert_words": (False, 4),
    "expert_fragments": (True, 4),
    "expert_words_wide": (False, 2),
    "expert_fragments_wide": (True, 2),
}
LIMIT = 24
CUES = 128
MIN_SUPPORT = 3


def discover(rows, group, build):
    """Only top-two mistakes predicted out of fold nominate an expert."""
    support = Counter(r["expected"] for r in rows)
    if sum(n >= MIN_SUPPORT for n in support.values()) < 2:
        return []
    groups, assignment, sizes = fold_assignment(rows, group, folds=3)
    errors = Counter()
    for slot in range(len(sizes)):
        train, held = [], []
        for r, g in zip(rows, groups, strict=True):
            (held if assignment[g] == slot else train).append(
                (r["prompt"], r["expected"])
            )
        labels, score = build(train)
        if len(labels) < 2:
            continue
        for q, expected in held:
            scores, bias = score(q)
            first, second = sorted(
                range(len(labels)), key=scores.__getitem__, reverse=True
            )[:2]
            if scores[first] > bias and labels[second] == expected:
                edge = tuple(sorted((labels[first], expected)))
                if all(support[y] >= MIN_SUPPORT for y in edge):
                    errors[edge] += 1
    return [
        dict(
            labels=list(edge), mistakes=errors[edge], support=[support[y] for y in edge]
        )
        for edge in sorted(errors, key=lambda edge: (-errors[edge], edge))[:LIMIT]
    ]


def _fragments(word):
    marked = "<" + word + ">"
    return {":" + marked[i : i + 3] for i in range(len(word))}


def _features(text, fragments):
    words = re.findall(r"\w+", text.casefold())
    terms = set(words)
    if fragments:
        for word in set(words):
            terms.update(_fragments(word))
    else:
        terms.update(a + " " + b for a, b in zip(words, words[1:], strict=False))
    return terms


def _weights(left, right, n, m):
    """Shrink rare cues and preserve balanced evidence on a fixed memory budget."""
    table = {}
    for t in left.keys() | right.keys():
        a, b = left[t], right[t]
        ratio = math.log((a + 1) * (m + 2) / ((b + 1) * (n + 2)))
        table[t] = round(4096 * ratio * (a + b) / (a + b + 2))
    result = {}
    for sign in (1, -1):
        tokens = sorted(
            (t for t, w in table.items() if sign * w > 0),
            key=lambda t: (-abs(table[t]), t),
        )
        result.update((t, table[t]) for t in tokens[:CUES])
    return result


def _check(plan, labels):
    if not isinstance(plan, list) or len(plan) > LIMIT:
        raise Problem("Invalid number of pair experts.")
    seen = set()
    for entry in plan:
        if not isinstance(entry, dict):
            raise Problem("Invalid expert record.")
        edge = entry.get("labels")
        support = entry.get("support")
        if (
            not isinstance(edge, list)
            or len(edge) != 2
            or any(not isinstance(y, str) or y not in labels for y in edge)
            or edge[0] >= edge[1]
            or tuple(edge) in seen
            or not isinstance(support, list)
            or len(support) != 2
            or any(type(n) is not int or n < MIN_SUPPORT for n in support)
            or type(entry.get("mistakes")) is not int
            or not 1 <= entry["mistakes"] <= sum(support)
        ):
            raise Problem("Invalid pair labels, mistakes or support.")
        seen.add(tuple(edge))


def train(pairs, labels, plan, method):
    _check(plan, labels)
    fragments, _ = METHODS[method]
    counts = {y: Counter() for item in plan for y in item["labels"]}
    sizes = Counter()
    for q, y in pairs:
        if y in counts:
            counts[y].update(_features(q, fragments))
            sizes[y] += 1
    experts = []
    for item in plan:
        a, b = item["labels"]
        if any(sizes[y] < n for y, n in zip((a, b), item["support"], strict=True)):
            raise Problem("Expert support exceeds training data.")
        weights = _weights(counts[a], counts[b], sizes[a], sizes[b])
        experts.append(
            dict(
                labels=[a, b],
                support=item["support"],
                mistakes=item["mistakes"],
                weights=weights,
            )
        )
    return experts


def _active_cues(text, indexed, table):
    """Take the union so a shared fragment still contributes only once."""
    active = set()
    for word in re.findall(r"\w+", text.casefold()):
        known = indexed.get(word)
        if known is None:
            active.update(table.keys() & (_fragments(word) | {word}))
        elif known:
            active.update(known)
    return active


def compile_experts(labels, primary, experts, method, on_review, *, vocabulary=()):
    _check(experts, labels)
    fragments, factor = METHODS[method]
    # Index words already in the primary model. Never cache evaluation inputs.
    words = {}
    if fragments and experts:
        tokens = (w for w in vocabulary if " " not in w and not w.startswith(":"))
        words = {w: _fragments(w) | {w} for w in islice(tokens, 4096)}
    lookup = {}
    for item in experts:
        a, b = item["labels"]
        weights = item.get("weights")
        if (
            not isinstance(weights, dict)
            or len(weights) > 2 * CUES
            or any(
                type(k) is not str or type(w) is not int or not 0 < abs(w) < 2**31
                for k, w in weights.items()
            )
        ):
            raise Problem("Invalid binary expert weights.")
        i, j = labels.index(a), labels.index(b)
        indexed = {w: tuple(weights.keys() & terms) for w, terms in words.items()}
        lookup[i, j] = weights, indexed, 1
        lookup[j, i] = weights, indexed, -1

    def predict(prompt):
        scores, offset = primary(prompt)
        best = max(scores)
        i = scores.index(best)
        if not lookup or best <= offset:
            return labels[i]
        runner = max(max(scores[:i], default=-1), max(scores[i + 1 :], default=-1))
        if factor * (best - runner) > best - offset:
            return labels[i]
        j = scores.index(runner, i + 1 if best == runner else 0)
        expert = lookup.get((i, j))
        if expert is None:
            return labels[i]
        table, indexed, direction = expert
        active = (
            _active_cues(prompt, indexed, table)
            if fragments
            else _features(prompt, False)
        )
        vote = mass = 0
        for term in active:
            w = table.get(term, 0)
            vote += w
            mass += abs(w)
        take = mass > 0 and -4 * direction * vote >= mass
        answer = labels[j] if take else labels[i]
        if on_review is not None:
            on_review(labels[i], answer)
        return answer

    return predict
