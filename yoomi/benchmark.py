"""Check independent benchmark splits and compare frozen outputs on matched cases."""

import re
import unicodedata
from collections import defaultdict
from collections.abc import Mapping

from bluefold.engine import Problem


def _field(row, name):
    value = row.get(name) if isinstance(row, Mapping) else None
    if not isinstance(value, str) or not value.strip():
        raise Problem(f"Supply a nonempty text {name} for every case.")
    return value


def _normalized(text):
    return unicodedata.normalize("NFKC", text).casefold().strip()


def separation(splits):
    """Reject repeated IDs, normalized inputs and groups shared across splits.

    Provide stable source groups across all splits whenever possible. An
    ungrouped example is checked only by ID and input. Flag cross-split token
    set Jaccard >= 0.8 for review, without disclosing requests or group IDs.
    """
    if not isinstance(splits, Mapping) or len(splits) < 2:
        raise Problem("Supply at least two benchmark splits.")
    ids, inputs, owners, counts = set(), set(), {}, {}
    index = defaultdict(list)
    near = 0
    for name, rows in splits.items():
        tokens, groups = [], set()
        for row in rows:
            key = _normalized(_field(row, "id"))
            text = _normalized(_field(row, "input"))
            words = re.findall(r"\w+", text)
            normalized = " ".join(words) or text
            if key in ids or normalized in inputs:
                raise Problem("Repeated benchmark ID or normalized request.")
            ids.add(key)
            inputs.add(normalized)
            if "group" in row:
                group = _normalized(_field(row, "group"))
                if owners.setdefault(group, name) != name:
                    raise Problem("A source group spans multiple benchmark splits.")
                groups.add(group)
            terms = frozenset(words)
            # A shared token is necessary for positive similarity. Index only
            # earlier splits, keeping multiplicity for distinct prior cases.
            if terms:
                matches = {i: s for word in terms for i, s in index[word]}
                near += sum(
                    5 * len(terms & s) >= 4 * len(terms | s)
                    for s in matches.values()
                    if 5 * min(len(s), len(terms)) >= 4 * max(len(s), len(terms))
                )
            tokens.append((len(ids), terms))
        if not tokens:
            raise Problem("Each benchmark split must contain cases.")
        for item in tokens:
            for term in item[1]:
                index[term].append(item)
        counts[name] = dict(total=len(tokens), groups=len(groups))
    return dict(splits=counts, nearPairs=near)


def paired(cases, baseline, candidate, *, by=()):
    """Measure matched exact-label changes overall and per predeclared slice.

    Predictions must be complete ID-to-label maps. The macro score gives each
    represented label equal weight, including labels with no correct answers.
    """
    rows = list(cases)
    ids = {_field(row, "id") for row in rows}
    if not rows or len(ids) != len(rows):
        raise Problem("Require benchmark cases with distinct IDs.")
    for outputs in (baseline, candidate):
        if not isinstance(outputs, Mapping) or outputs.keys() != ids:
            raise Problem("Provide predictions for exactly the same case IDs.")
        if any(not isinstance(v, str) or not v.strip() for v in outputs.values()):
            raise Problem("Require a text prediction for each case.")

    def count(group):
        classes = defaultdict(list)
        before = after = fixed = lost = 0
        for row in group:
            key, label = row["id"], _field(row, "expected")
            a, b = baseline[key] == label, candidate[key] == label
            before += a
            after += b
            fixed += b and not a
            lost += a and not b
            classes[label].append((a, b))
        macro = [
            sum(
                sum(pair[i] for pair in items) / len(items)
                for items in classes.values()
            )
            / len(classes)
            for i in (0, 1)
        ]
        return dict(
            total=len(group),
            before=before,
            after=after,
            fixed=fixed,
            lost=lost,
            bothWrong=len(group) - before - fixed,
            macroBefore=macro[0],
            macroAfter=macro[1],
        )

    slices = {}
    for name in by:
        buckets = defaultdict(list)
        for row in rows:
            buckets[_field(row, name)].append(row)
        slices[name] = {k: count(v) for k, v in sorted(buckets.items())}
    return dict(count(rows), slices=slices)
