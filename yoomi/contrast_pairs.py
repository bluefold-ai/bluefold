"""Generate balanced contrast pairs locally from labelled training data.

A labelled mistake identifies two intents. Only supported actions can supply
training text. Both sides use the same frame and pass the same checks.
"""

import re
from collections import Counter, defaultdict
from itertools import product

from bluefold.auto_improve import key
from bluefold.engine import Problem

FRAMES = (
    "How would I {}?",
    "I need to {}.",
    "Can you help me {}?",
    "What's the best way to {}?",
    "How can I {}?",
    "I'd like to {}.",
)
REQUEST = re.compile(
    r"^(?:how (?:do|can|would) I|can (?:I|you)|could (?:I|you)|"
    r"I (?:need|want) to|I'd like to|what's the best way to) ([^?.!]+)[?.!]?$",
    re.I,
)
STOP = set(
    "how can would could what which where please want need should from this that with have about there these before after into using".split()
)


def _tokens(text):
    return {w[:6] for w in re.findall(r"[a-z]{3,}", text.casefold()) if w not in STOP}


def _phrases(rows, actions):
    if actions is None:
        # Preserve an entire request body. Do not complete an ambiguous fragment.
        for row in rows:
            if row["response"] != row["expected"]:
                continue
            match = REQUEST.fullmatch(row["prompt"].strip())
            if match:
                yield row["expected"], match[1].strip(), row["id"]
    else:
        for label, specs in actions.items():
            for entry in specs:
                for verb, obj in product(entry["verbs"], entry["objects"]):
                    yield label, f"{verb} {obj}", entry["source"]


def _pool(rows, actions, rejected):
    owners = defaultdict(set)
    pool = defaultdict(dict)
    for label, text, source in _phrases(rows, actions):
        if not 3 <= len(text.split()) <= 24 or not re.fullmatch(
            r"[A-Za-z][A-Za-z0-9 ,'/()\-]*", text
        ):
            rejected["unsupported wording"] += 1
            continue
        words = _tokens(text)
        if len(words) < 2:
            rejected["too little context"] += 1
            continue
        k = key(text)
        owners[k].add(label)
        pool[label][k] = (text, source, words)
    for k, labels in owners.items():
        if len(labels) > 1:
            for label in labels:
                del pool[label][k]
            rejected["conflicting labels"] += 1
    return pool


def _rank(pool, target):
    return sorted(pool.values(), key=lambda p: (-len(p[2] & target), len(p[2]), p[0]))[
        :24
    ]


def _candidates(a, b, target, sides=None):
    def score(pair):
        left, right = pair
        shared = left[2] & right[2]
        relevance = len((left[2] | right[2]) & target)
        # A term from a mistaken request is strongest evidence for its true action.
        direct = (
            0 if sides is None else len(left[2] & sides[0]) + len(right[2] & sides[1])
        )
        return (
            -direct,
            -(2 * relevance + len(shared)),
            -len(shared),
            len(left[2]) + len(right[2]),
        )

    ta, tb = sides if sides is not None else (target, target)
    return sorted(product(_rank(a, ta or target), _rank(b, tb or target)), key=score)


def generate(
    rows,
    *,
    actions=None,
    seed=(),
    per_edge=2,
    limit=48,
    focused=True,
    directional=False,
):
    """Use only training-side rows to identify confusions, rank and deduplicate pairs."""
    if (
        type(focused) is not bool
        or type(directional) is not bool
        or (directional and not focused)
    ):
        raise Problem("Choose whether to use the wording of mistakes.")
    if (
        type(per_edge) is not int
        or not 1 <= per_edge <= 6
        or type(limit) is not int
        or not 1 <= limit <= 48
    ):
        raise Problem("Choose 1–6 pairs per confusion and at most 48 pairs.")
    edges = Counter()
    targets = defaultdict(set)
    by_label = defaultdict(set)
    seen = {key(q) for q, _ in seed}
    for row in rows:
        seen.add(key(row["prompt"]))
        if row["expected"] != row["response"]:
            edge = tuple(sorted((row["expected"], row["response"])))
            edges[edge] += 1
            if focused:
                words = _tokens(row["prompt"])
                targets[edge].update(words)
                if directional:
                    by_label[edge, row["expected"]].update(words)
    rejected = Counter()
    pool = _pool(rows, actions, rejected)
    queues = {}
    for edge, _ in edges.most_common(48):
        a, b = edge
        if not pool[a] or not pool[b]:
            rejected["missing support"] += 1
            continue
        sides = (by_label[edge, a], by_label[edge, b]) if directional else None
        queues[edge] = iter(_candidates(pool[a], pool[b], targets[edge], sides))
    pairs = []
    used = set()
    for turn in range(per_edge):
        for edge, queue in queues.items():
            if len(pairs) >= limit:
                break
            for left, right in queue:
                if (edge[0], left[0]) in used or (edge[1], right[0]) in used:
                    continue
                if left[2] == right[2]:
                    rejected["indistinguishable actions"] += 1
                    continue
                for i in range(len(FRAMES)):
                    frame = FRAMES[(turn + i) % len(FRAMES)]
                    items = [
                        dict(
                            prompt=frame.format(action[0]),
                            label=label,
                            source=action[1],
                        )
                        for label, action in zip(edge, (left, right), strict=True)
                    ]
                    keys = {key(r["prompt"]) for r in items}
                    if len(keys) == 2 and seen.isdisjoint(keys):
                        break
                else:
                    rejected["duplicate pair"] += 1
                    continue
                seen.update(keys)
                used.update(((edge[0], left[0]), (edge[1], right[0])))
                pairs.append(dict(left=items[0], right=items[1]))
                break
    return dict(
        confusions=len(edges),
        accepted=len(pairs),
        rejected=dict(rejected),
        examples=pairs,
    )


def examples(batch):
    return [
        (item["prompt"], item["label"])
        for pair in batch["examples"]
        for item in (pair["left"], pair["right"])
    ]


def check_separation(batch, prompts):
    """Reject a contaminated evaluation without dropping difficult questions."""
    held = {key(q) for q in prompts}
    if any(key(q) in held for q, _ in examples(batch)):
        raise Problem(
            "Generated training text overlaps evaluation inputs. Use a new split."
        )
