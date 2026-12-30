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


def lookup(question):
    """Rank CLI help by shared terms. Break ties in catalog order."""
    query = terms(question)
    best, score = "", 0
    for line, words in ENTRIES.items():
        weight = sum(IDF[term] for term in sorted(query & words))
        if weight > score:
            best, score = line, weight
    return best


def augment(question):
    match = lookup(question)
    return f"CLI help:\n{match}\nQ: {question}" if match else question


def instructions(original, retrieve):
    """Apply the same retrieval policy to the examples and the live request."""
    messages = [row.copy() for row in original]
    messages[0]["content"] = CATALOG
    if retrieve:
        for row in messages:
            if row["role"] == "user":
                row["content"] = augment(row["content"])
    return messages
