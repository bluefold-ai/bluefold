"""Paired diagnosis, execution-filtered distillation and costed policy selection.

The host owns the vocabulary, model calls and execution checks. Each expected
action in this module must be the unique action that passes its fixture.
"""

import math
from collections import defaultdict


def _text(value):
    return isinstance(value, str) and bool(value.strip())


def _amount(value):
    return type(value) in (int, float) and 0 <= value < math.inf


def _check(expected, records):
    if (
        not expected
        or records.keys() != expected.keys()
        or not all(
            _text(k)
            and _text(expected[k])
            and isinstance(r, dict)
            and _text(r.get("label"))
            and _amount(r.get("ms"))
            and _amount(r.get("margin", 0))
            for k, r in records.items()
        )
    ):
        raise ValueError(
            "Require complete labeled predictions and finite nonnegative costs."
        )


def _members(groups):
    result = defaultdict(list)
    for k, group in groups.items():
        if not _text(group):
            raise ValueError("Provide a workflow group for each request.")
        result[group].append(k)
    return result


def compare(expected, groups, records, baseline):
    """Score full workflows and count repairs and losses separately."""
    _check(expected, records)
    _check(expected, baseline)
    if groups.keys() != expected.keys():
        raise ValueError("Include every workflow step.")
    ok = {k for k, r in records.items() if r["label"] == expected[k]}
    prior = {k for k, r in baseline.items() if r["label"] == expected[k]}
    complete = sum(all(k in ok for k in g) for g in _members(groups).values())
    return dict(
        correct=len(ok),
        complete=complete,
        fixed=sorted(ok - prior),
        lost=sorted(prior - ok),
        ms=math.fsum(r["ms"] for r in records.values()),
    )


def diagnose(expected, groups, matrix):
    """Measure the model and context contrasts on exactly the same inputs."""
    if len(matrix) < 2 or any(set(v) != {"plain", "docs"} for v in matrix.values()):
        raise ValueError("Require paired plain and documented calls for each model.")
    results = {}
    first = next(iter(matrix.values()))
    for name, arms in matrix.items():
        results[name] = dict(
            context=compare(expected, groups, arms["docs"], arms["plain"]),
            byContext={
                c: compare(expected, groups, r, first[c]) for c, r in arms.items()
            },
        )
    available = sum(
        any(
            arm[k]["label"] == label
            for model in matrix.values()
            for arm in model.values()
        )
        for k, label in expected.items()
    )
    return dict(
        reference=next(iter(matrix)),
        models=results,
        union=available,
        total=len(expected),
    )


def curate(rows, choices, evidence):
    """Keep only complete groups with trusted, matching execution receipts."""
    ids = {r["id"] for r in rows}
    if (
        not ids
        or len(ids) != len(rows)
        or choices.keys() != ids
        or evidence.keys() != ids
    ):
        raise ValueError("Match all demonstrations to choices and verified receipts.")
    groups = _members({r["id"]: r["group"] for r in rows})
    for r in rows:
        k = r["id"]
        e = evidence[k]
        if (
            not all(_text(v) for v in (k, r["input"], r["expected"], choices[k]))
            or e["expected"] != r["expected"]
            or e["prediction"] != choices[k]
            or e["group"] != r["group"]
            or type(e["passed"]) is not bool
            or (e["passed"] and (choices[k] != r["expected"] or not e["receipt"]))
        ):
            raise ValueError("The teacher choice and execution evidence disagree.")
    keep = [g for g, ks in groups.items() if all(evidence[k]["passed"] for k in ks)]
    examples = [r["id"] for r in rows if r["group"] in keep]
    return dict(
        groups=keep,
        accepted=examples,
        discarded=sorted(ids - set(examples)),
        classes=len({choices[k] for k in examples}),
    )


def apply(policy, primary, secondary):
    """Charge every scheduled call, even if a model leaves a choice intact."""
    mode = policy["mode"]
    rules = policy["rules"]
    if (
        (mode != "selective" and rules)
        or any(
            not _amount(r.get("margin"))
            or not all(_text(r.get(k)) for k in ("source", "target"))
            or r["source"] == r["target"]
            for r in rules
        )
        or len({(r["source"], r["target"]) for r in rules}) != len(rules)
    ):
        raise ValueError("Use distinct valid switches for selective review only.")
    if mode == "direct":
        if secondary.keys() != primary.keys():
            raise ValueError("Missing direct predictions.")
        return secondary.copy()
    if mode not in ("baseline", "selective"):
        raise ValueError("Unknown routing mode.")
    switches = {(r["source"], r["target"]): r["margin"] for r in policy["rules"]}
    active = {src for src, _ in switches}
    needed = {k for k, r in primary.items() if r["label"] in active}
    if secondary.keys() != needed:
        raise ValueError("Record every active source exactly once.")
    result = primary.copy()
    for k, r in secondary.items():
        prior = primary[k]
        cutoff = switches.get((prior["label"], r["label"]))
        label = (
            r["label"]
            if cutoff is not None and r["margin"] >= cutoff
            else prior["label"]
        )
        result[k] = dict(label=label, ms=prior["ms"] + r["ms"])
    return result


def search(
    expected,
    groups,
    primary,
    candidates,
    *,
    ratio=1.1,
    margins=(0.0, 1.0, 2.0, 4.0),
    limit=8,
):
    """Compare direct inference with selective review under a latency budget.

    Keys outside groups protect historical results but never justify a rule.
    Rank by complete workflows, individual successes and then warm routing time.
    """
    _check(expected, primary)
    if (
        not _amount(ratio)
        or ratio < 1
        or type(limit) is not int
        or limit < 1
        or not groups
        or not groups.keys() <= expected.keys()
        or not margins
        or not all(_amount(m) for m in margins)
    ):
        raise ValueError("Specify a valid development split and budget.")
    truth = {k: expected[k] for k in groups}
    dev = {k: primary[k] for k in groups}
    guard = {k for k, r in primary.items() if r["label"] == expected[k]}
    reference = compare(truth, groups, dev, dev)
    cap = reference["ms"] * ratio
    history = []

    def assess(name, mode, rules, records):
        policy = dict(model=name, mode=mode, rules=rules)
        active = {r["source"] for r in rules}
        calls = (
            records
            if mode == "direct"
            else {k: v for k, v in records.items() if primary[k]["label"] in active}
        )
        out = apply(policy, primary, calls)
        stats = compare(truth, groups, {k: out[k] for k in groups}, dev)
        lost = sum(out[k]["label"] != expected[k] for k in guard)
        status = (
            "regression" if lost else "over_budget" if stats["ms"] > cap else "eligible"
        )
        item = dict(
            policy=policy,
            score=stats,
            status=status,
            losses=lost,
            devCalls=len(calls.keys() & groups.keys()),
        )
        history.append(item)
        return item

    def rank(item):
        s = item["score"]
        return s["complete"], s["correct"], -s["ms"]

    best = assess(None, "baseline", [], {})
    for name, records in sorted(candidates.items()):
        _check(expected, records)
        if not _text(name) or not all("margin" in r for r in records.values()):
            raise ValueError("Each candidate needs margins and a name.")
        direct = assess(name, "direct", [], records)
        if direct["status"] == "eligible" and rank(direct) > rank(best):
            best = direct
        # Find the lowest safe cutoff per transition. A shared source pays once.
        safe = []
        for src, dst in sorted(
            {
                (dev[k]["label"], truth[k])
                for k in groups
                if dev[k]["label"] != truth[k] and records[k]["label"] == truth[k]
            }
        ):
            keys = [
                k
                for k, r in primary.items()
                if r["label"] == src and records[k]["label"] == dst
            ]
            for m in sorted(set(margins)):
                if any(k in guard and records[k]["margin"] >= m for k in keys):
                    continue
                if any(
                    k in groups and truth[k] == dst and records[k]["margin"] >= m
                    for k in keys
                ):
                    safe.append(dict(source=src, target=dst, margin=m))
                break
        rules = []
        while safe and len(rules) < limit:
            options = [assess(name, "selective", rules + [r], records) for r in safe]
            feasible = [o for o in options if o["status"] == "eligible"]
            if not feasible:
                break
            picked = max(feasible, key=rank)
            rules = picked["policy"]["rules"]
            safe.remove(rules[-1])
            if rank(picked) > rank(best):
                best = picked
    return dict(reference=reference, cap=cap, winner=best, trials=history)
