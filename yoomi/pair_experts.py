"""Find confusion pairs inside training folds and learn small binary classifiers."""

import math
import re
from collections import Counter
from itertools import islice

from bluefold.auto_improve import key
from bluefold.engine import Problem

from . import contrast_pairs
from .generalization import fold_assignment

# Expert shape and reciprocal of the largest relative gap that permits review.
METHODS = {
    "expert_words": (False, 4),
    "expert_fragments": (True, 4),
    "expert_words_wide": (False, 2),
    "expert_fragments_wide": (True, 2),
}
# The matched control uses identical routing and features, without extra rows.
GAP_CONTROLS = {name.replace("expert_", "gap_"): name for name in METHODS}
METHODS.update({name: METHODS[base] for name, base in GAP_CONTROLS.items()})
LIMIT = 24
CUES = 128
MIN_SUPPORT = 3


def _predictions(rows, group, build, folds):
    groups, assignment, sizes = fold_assignment(rows, group, folds=folds)
    for slot in range(len(sizes)):
        train, held = [], []
        for r, g in zip(rows, groups, strict=True):
            if assignment[g] == slot:
                held.append(r)
            else:
                train.append((r["prompt"], r["expected"]))
        labels, score = build(train)
        if len(labels) < 2:
            continue
        for row in held:
            scores, bias = score(row["prompt"])
            first, second = sorted(
                range(len(labels)), key=scores.__getitem__, reverse=True
            )[:2]
            yield (
                row,
                labels[first],
                labels[second],
                scores[first] - bias,
                scores[first] - scores[second],
            )


def discover(rows, group, build):
    """Only top-two mistakes predicted out of fold nominate an expert."""
    support = Counter(r["expected"] for r in rows)
    if sum(n >= MIN_SUPPORT for n in support.values()) < 2:
        return []
    errors = Counter()
    for row, first, second, top, _ in _predictions(rows, group, build, 3):
        if top > 0 and second == row["expected"]:
            edge = tuple(sorted((first, second)))
            if all(support[y] >= MIN_SUPPORT for y in edge):
                errors[edge] += 1
    return [
        dict(
            labels=list(edge), mistakes=errors[edge], support=[support[y] for y in edge]
        )
        for edge in sorted(errors, key=lambda edge: (-errors[edge], edge))[:LIMIT]
    ]


def discover_gaps(rows, group, build, *, actions=None, seed=()):
    """Prioritize recurring close errors and prepare balanced, expert-only examples."""
    plan, correct, misses = gap_evidence(rows, group, build)
    return gap_examples(plan, correct, misses, rows, actions, seed)


def gap_evidence(rows, group, build):
    """Separate the current shortlist from generation so a past win can qualify too."""
    support = Counter(r["expected"] for r in rows)
    folds = min(4, len({group(r["id"]) for r in rows}))
    if folds < 3 or sum(n >= MIN_SUPPORT for n in support.values()) < 2:
        return [], [], []
    errors = Counter()
    correct, misses = [], []
    for row, first, second, top, gap in _predictions(rows, group, build, folds):
        if top <= 0:
            continue
        if first == row["expected"]:
            correct.append(dict(row, response=first))
        elif (
            second == row["expected"]
            and 2 * gap <= top
            and min(support[first], support[second]) >= MIN_SUPPORT
        ):
            errors[first, second] += 1
            misses.append(dict(row, response=first))

    candidates = []
    for a, b in sorted({tuple(sorted(edge)) for edge in errors}):
        directions = [errors[a, b], errors[b, a]]
        if sum(directions) >= 2:
            candidates.append(
                dict(
                    labels=[a, b],
                    directions=directions,
                    mistakes=sum(directions),
                    support=[support[a], support[b]],
                    examples=[],
                )
            )
    candidates.sort(
        key=lambda x: (not all(x["directions"]), -x["mistakes"], x["labels"])
    )
    return candidates[:LIMIT], correct, misses


def gap_examples(plan, correct, misses, rows, actions, seed):
    if not plan:
        return []
    index = {tuple(x["labels"]): x for x in plan}
    focused = [
        r for r in misses if tuple(sorted((r["response"], r["expected"]))) in index
    ]
    batch = contrast_pairs.generate(
        [*correct, *focused],
        actions=actions,
        seed=[*seed, *((r["prompt"], r["expected"]) for r in rows)],
        per_edge=2,
        directional=True,
    )
    for pair in batch["examples"]:
        left, right = pair["left"], pair["right"]
        index[left["label"], right["label"]]["examples"].extend([left, right])
    return plan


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


def _augmented(item, seen, counts, sizes, fragments):
    """Do not let a sample for (a, b) influence a second expert for (a, c)."""
    a, b = item["labels"]
    examples = item.get("examples", [])
    if not isinstance(examples, list) or len(examples) not in (0, 2, 4):
        raise Problem("Expected up to two balanced pairs per expert.")
    if not examples:
        return _weights(counts[a], counts[b], sizes[a], sizes[b])
    local = {y: counts[y].copy() for y in (a, b)}
    added = Counter()
    for ex in examples:
        if (
            not isinstance(ex, dict)
            or ex.get("label") not in (a, b)
            or not isinstance(ex.get("prompt"), str)
        ):
            raise Problem("Expected examples for the matching expert labels.")
        normalized = key(ex["prompt"])
        if not normalized or normalized in seen:
            raise Problem("Expected distinct expert training examples.")
        seen.add(normalized)
        y = ex["label"]
        local[y].update(_features(ex["prompt"], fragments))
        added[y] += 1
    if added[a] != added[b]:
        raise Problem("Expected balanced expert training examples.")
    return _weights(local[a], local[b], sizes[a] + added[a], sizes[b] + added[b])


def train(pairs, labels, plan, method):
    _check(plan, labels)
    fragments, _ = METHODS[method]
    counts = {y: Counter() for item in plan for y in item["labels"]}
    sizes = Counter()
    for q, y in pairs:
        if y in counts:
            counts[y].update(_features(q, fragments))
            sizes[y] += 1
    seen = {key(q) for q, _ in pairs} if method in GAP_CONTROLS else None
    experts = []
    for item in plan:
        a, b = item["labels"]
        if any(sizes[y] < n for y, n in zip((a, b), item["support"], strict=True)):
            raise Problem("Expert support exceeds training data.")
        weights = (
            _augmented(item, seen, counts, sizes, fragments)
            if seen is not None
            else _weights(counts[a], counts[b], sizes[a], sizes[b])
        )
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
