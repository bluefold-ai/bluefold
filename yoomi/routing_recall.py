"""Learn when to widen an already planned rerank, using paired recordings."""

import math
from dataclasses import dataclass

from bluefold.engine import Problem

from . import routing_gain
from . import routing_verification as verification

SCHEMA = "yoomi-rerank-recall-v1"


@dataclass(frozen=True)
class Expansion:
    """Total cost and replacement context, both available before dispatch."""

    cost: int | float
    context: object = None


def unpack(policy):
    if not isinstance(policy, dict) or policy.get("schema") != SCHEMA:
        return policy, None
    if policy.keys() != {"schema", "route", "cutoff"}:
        raise Problem("Choose an exported Yoomi recall policy.")
    routing_gain.validate_confidence(policy["cutoff"])
    route, _ = verification.unpack(policy["route"])
    if not isinstance(route, dict) or route.get("schema") not in (
        routing_gain.SCHEMA,
        routing_gain.RELIABLE_SCHEMA,
    ):
        raise Problem("Dynamic recall requires a gain policy.")
    return policy["route"], policy["cutoff"]


def widen(call, confidence, cutoff):
    if cutoff is None:
        return False
    routing_gain.validate_confidence(confidence)
    return call and confidence <= cutoff


def expanded(row):
    # Never inherit the narrower list's score when the wider score is missing.
    return {**row, "advantage": None, **row["expanded"]}


def _passes(row, threshold):
    if (
        threshold is not None
        and verification.decision(
            row["fast"], row["reranked"], row.get("advantage"), threshold
        )
        != "accepted"
    ):
        return row["fast"] == row["expected"]
    return row["reranked"] == row["expected"]


def paired(rows, score, threshold):
    """Keep dispatch identical across fixed, conditional and always-wide lists."""
    for row in rows:
        if score(row["signals"], row["cost"], row["confidence"])["call"]:
            wide = expanded(row)
            yield (
                row,
                _passes(row, threshold),
                _passes(wide, threshold),
                wide["cost"] - row["cost"],
            )


def _effects(pairs, cutoff, loss, price):
    chosen = [p for p in pairs if widen(True, p[0]["confidence"], cutoff)]
    fixes = [r["id"] for r, before, after, _ in chosen if after and not before]
    losses = [r["id"] for r, before, after, _ in chosen if before and not after]
    extra = math.fsum(cost for _, _, _, cost in chosen)
    return dict(
        expanded=[p[0]["id"] for p in chosen],
        fixed=fixes,
        regressed=losses,
        extraCost=extra,
        net=len(fixes) - loss * len(losses) - price * extra,
    )


def exceeds(extra, fixed, cap):
    return 100 * extra > cap * fixed and not math.isclose(
        100 * extra, cap * fixed, rel_tol=1e-12
    )


def learn(development, evidence, known, score, threshold, loss, price, cap):
    # Only development supplies cut points. Rank by independent evidence, then
    # let development and history veto new losses or excess candidate cost.
    dev, rates, checks = (
        list(paired(rows, score, threshold)) for rows in (development, evidence, known)
    )
    values = sorted(p[0]["confidence"] for p in dev)
    cuts = {values[max(0, len(values) * i // 20 - 1)] for i in range(1, 21)}
    options = []
    for cut in sorted(cuts):
        effect = _effects(rates, cut, loss, price)
        if effect["net"] > 0:
            options.append((cut, effect))
    options.sort(key=lambda x: (-x[1]["net"], x[1]["extraCost"], x[0]))

    def safe(pairs, cut):
        delta = _effects(pairs, cut, loss, price)
        fixed = math.fsum(p[0]["cost"] for p in pairs)
        return not delta["regressed"] and not exceeds(delta["extraCost"], fixed, cap)

    for cut, effect in options:
        if safe(dev, cut) and safe(checks, cut):
            return dict(cutoff=cut, evidence=effect, maxExtraCostPct=cap)
    return dict(cutoff=None, evidence=None, maxExtraCostPct=cap)


def summarize(rows, score, threshold, cutoff, loss, price):
    pairs = list(paired(rows, score, threshold))
    effects = _effects(pairs, cutoff, loss, price)
    active = set(effects["expanded"])
    bypass = sum(r["fast"] == r["expected"] for r in rows) - sum(
        r["fast"] == r["expected"] for r, *_ in pairs
    )
    hits = sum(r["expected"] in r["candidates"] for r in rows)
    recovered = [
        r["id"]
        for r, *_ in pairs
        if r["id"] in active
        and r["expected"] not in r["candidates"]
        and r["expected"] in r["expanded"]["candidates"]
    ]
    return dict(
        fixedCorrect=bypass + sum(p[1] for p in pairs),
        fixedCost=math.fsum(p[0]["cost"] for p in pairs),
        wideCorrect=bypass + sum(p[2] for p in pairs),
        wideCost=math.fsum(p[0]["expanded"]["cost"] for p in pairs),
        fixedHits=hits,
        hits=hits + len(recovered),
        recovered=recovered,
        **effects,
    )
