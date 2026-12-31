"""Retrieve one command description without seeing labels or executing commands."""

import math
import re
from collections import Counter
from pathlib import Path

CATALOG = Path(__file__).with_name("commands.txt").read_text().strip()
STOP = frozenset(
    "the and you into how can what which that all one two have this for from any "
    "want need without with does there yoomi command some could would should like "
    "get when use way".split()
)


def terms(text):
    return {
        word.removesuffix("s")
        for word in re.findall(r"[a-z0-9]+", text.lower())
        if (len(word) >= 3 or word == "ci") and word not in STOP
    }


ENTRIES = {line: terms(line) for line in CATALOG.split("\n\n")[1].splitlines()}
FREQUENCY = Counter(term for words in ENTRIES.values() for term in words)
IDF = {term: math.log(len(ENTRIES) / count) for term, count in FREQUENCY.items()}


def best_match(question, *, entries=ENTRIES, weights=IDF, pairs=None):
    """Rank CLI help by shared terms. Break ties in catalog order."""
    query = terms(question)
    best, score, second = "", 0, 0
    for line, words in entries.items():
        weight = sum(weights[term] for term in sorted(query & words))
        if pairs and any(pair <= query for pair in pairs.get(line, ())):
            weight += 1.5 * math.log(len(entries))
        if weight > score:
            best, score, second = line, weight, score
        elif weight > second:
            second = weight
    return best, round(score - second, 6)


def lookup(question):
    return best_match(question)[0]


def request(question, variant):
    if variant in ("base", "catalog"):
        return question
    match = lookup(question)
    query = f"CLI help:\n{match}\nQ: {question}" if match else question
    if variant == "retrieval":
        return query
    if variant == "explicit":
        return query + "\nSubcommand:"
    raise ValueError(f"Unknown prompt variant: {variant}")


def instructions(original, variant):
    """Apply the same retrieval policy to the examples and the live request."""
    if variant == "base":
        return original
    messages = [row.copy() for row in original]
    messages[0]["content"] = CATALOG
    if variant == "explicit":
        messages[0]["content"] = CATALOG.rsplit("\n", 1)[0] + (
            "\nReturn only the single most appropriate command name from the reference. "
            "Do not include arguments, punctuation or explanation."
        )
    for row in messages:
        if row["role"] == "user":
            row["content"] = request(row["content"], variant)
    return messages
