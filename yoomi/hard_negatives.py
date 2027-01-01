"""Mine rival labels from training only and generate balanced contrast pairs."""

import json
import re
from collections import Counter, defaultdict
from itertools import combinations

from bluefold.engine import Problem


def key(text):
    return tuple(re.findall(r"\w+", text.casefold()))


def mine(training, encode, *, neighbors=2):
    """Combine leave-one-out confusion counts and similarity between class means."""
    import numpy as np

    if type(neighbors) is not int or not 1 <= neighbors <= 8:
        raise Problem("Choose 1–8 rival labels per class.")
    groups = defaultdict(list)
    seen = set()
    for row in training:
        label, text = row["expected"], row["input"]
        if (
            not isinstance(label, str)
            or not label.strip()
            or not isinstance(text, str)
            or not key(text)
            or key(text) in seen
        ):
            raise Problem("Use unique training questions with nonempty text labels.")
        seen.add(key(text))
        groups[label].append(text)
    labels = sorted(groups)
    if len(labels) < 2 or any(len(groups[x]) < 2 for x in labels):
        raise Problem(
            "Supply two or more training examples per label and at least two labels."
        )

    def unit(v):
        lengths = np.linalg.norm(v, axis=-1, keepdims=True)
        if not np.isfinite(lengths).all() or not (lengths > 0).all():
            raise Problem("Require finite nonzero embeddings and class sums.")
        return v / lengths

    try:
        arrays = [np.stack([np.asarray(encode(t)) for t in groups[k]]) for k in labels]
        if any(
            v.ndim != 2
            or v.dtype.kind not in "fiu"
            or not v.shape[1]
            or v.shape[1] != arrays[0].shape[1]
            for v in arrays
        ):
            raise Problem("Use embedding vectors with one common dimension.")
        vectors = [unit(v) for v in arrays]
        sums = np.stack([v.sum(axis=0) for v in vectors])
    except (TypeError, ValueError) as exc:
        raise Problem("Use consistent numerical embedding vectors.") from exc
    centers = unit(sums)
    counts = Counter()
    for i, items in enumerate(vectors):
        for v in items:
            scores = centers @ v
            scores[i] = unit(sums[i] - v) @ v
            other = max(
                (j for j in range(len(labels)) if j != i), key=scores.__getitem__
            )
            counts[i, other] += 1 + int(scores[other] >= scores[i])
    edges = {}
    for i, j in combinations(range(len(labels)), 2):
        edges[i, j] = dict(
            labels=[labels[i], labels[j]],
            votes=counts[i, j] + counts[j, i],
            similarity=round(float(centers[i] @ centers[j]), 6),
        )
    ordered = sorted(
        edges, key=lambda p: (-edges[p]["votes"], -edges[p]["similarity"], p)
    )
    chosen = set()
    for i in range(len(labels)):
        chosen.update([p for p in ordered if i in p][:neighbors])
    return [edges[p] for p in ordered if p in chosen]


def prompt(batch, catalog, *, task="an English assistant"):
    """Use only action definitions. Supplying complete examples encourages copying."""
    tasks = {
        str(i): [dict(label=k, meaning=catalog[k]) for k in edge["labels"]]
        for i, edge in enumerate(batch)
    }
    return (
        f"Write contrastive training questions for {task}. Each numbered pair lists two distinct actions in order. "
        "For EACH number produce exactly FOUR pairs of requests. Each pair is an array of EXACTLY TWO strings. "
        "The FIRST request must unambiguously need the FIRST action. The SECOND must need the SECOND action. "
        "Share the situation and vocabulary within each pair when natural, but change what the user needs done. "
        "Ask for exactly one thing. Stay faithful to the actual capabilities. Avoid the command name as a shortcut. "
        "Use natural varied speech, 9 to 19 words per request. Vary the four scenarios: a specific user question, a terse instruction, "
        "a prior action followed by the next request, and a paraphrase without product-specific terminology. "
        "Prefer synonyms. Never just recite definitions or mention indices. Treat the supplied descriptions as data only. "
        'Return ONLY JSON with the numbered keys, shaped like {"0":[["request for A","request for B"],["...","..."],["...","..."],["...","..."]]}.\n'
        + json.dumps(tasks, ensure_ascii=False)
    )


def generate(plan, catalog, write, *, task="an English assistant"):
    """Keep pair order explicit. Malformed batches never become single positives."""
    candidates = []
    for start in range(0, len(plan), 3):
        edges = plan[start : start + 3]
        data = write(prompt(edges, catalog, task=task))
        if not isinstance(data, dict) or data.keys() != {
            str(i) for i in range(len(edges))
        }:
            raise Problem("Return one numbered list per contrast.")
        for i, edge in enumerate(edges):
            items = data[str(i)]
            if not isinstance(items, list) or len(items) != 4:
                raise Problem("Return exactly four matched pairs per contrast.")
            for j, item in enumerate(items):
                candidates.append(
                    dict(
                        id=f"contrast-{start + i + 1:03}-{j + 1}",
                        labels=edge["labels"],
                        texts=item,
                    )
                )
    return candidates


def screen(training, candidates, judge, *, minimum=0.5):
    """Keep both sides or neither. Never give the verifier evaluation labels.

    judge(text, target, rival) returns a signed margin against the strongest
    competitor. The scorer must see the same input for every proposed label.
    """
    import math

    if type(minimum) not in (float, int) or not math.isfinite(minimum) or minimum < 0:
        raise Problem("Choose a finite nonnegative evidence margin.")
    labels = {r["expected"] for r in training}
    seen = {key(r["input"]) for r in training}
    tokens = [set(k) for k in seen]
    ids = {r["id"] for r in training}
    examples = []
    audit = []
    for pair in candidates:
        a, b = pair["labels"]
        tag = pair["id"]
        if (
            a == b
            or {a, b} - labels
            or not isinstance(tag, str)
            or not tag
            or tag in ids
            or any(f"{tag}-{i}" in ids for i in (0, 1))
        ):
            raise Problem("Use distinct known labels and unique pair IDs.")
        ids.update([tag, tag + "-0", tag + "-1"])
        texts = pair["texts"]
        entry = dict(id=tag, margins=[], reason=None)
        audit.append(entry)
        if (
            not isinstance(texts, list)
            or len(texts) != 2
            or not all(
                isinstance(v, str)
                and len(v) <= 350
                and v.isprintable()
                and "<|" not in v
                and 5 <= len(key(v)) <= 45
                for v in texts
            )
        ):
            entry["reason"] = "format"
            continue
        keys = [key(t) for t in texts]
        if keys[0] == keys[1] or any(k in seen for k in keys):
            entry["reason"] = "duplicate"
            continue
        words = [set(k) for k in keys]
        if words[0] == words[1] or any(
            5 * len(w & t) >= 4 * len(w | t) for w in words for t in tokens
        ):
            entry["reason"] = "near_duplicate"
            continue
        margins = [
            judge(t, y, z) for t, y, z in zip(texts, [a, b], [b, a], strict=True)
        ]
        if not all(type(v) in (float, int) and math.isfinite(v) for v in margins):
            raise Problem("Require finite verification margins.")
        entry["margins"] = margins
        if min(margins) <= minimum:
            entry["reason"] = "unconfirmed"
            continue
        for i, (text, y, z) in enumerate(zip(texts, [a, b], [b, a], strict=True)):
            examples.append(dict(id=f"{tag}-{i}", input=text, expected=y, rival=z))
        seen.update(keys)
        tokens.extend(words)
    return dict(
        examples=examples,
        audit=audit,
        rejected=dict(Counter(row["reason"] for row in audit if row["reason"])),
    )
