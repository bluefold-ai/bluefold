"""Small histograms of the benefit and risk of reranking.

The thresholds for bucketing signals come only from development. Separate
paired evidence, when provided, supplies all outcome counts. Known cases may
veto a policy but never determine its estimates, cut points or ranking.
"""

from bisect import bisect_left
from functools import lru_cache
from itertools import combinations, product

from bluefold.engine import Problem

from .improvement import _finite

SCHEMA = "yoomi-rerank-gain-v1"
# A fixed grid lets known cases veto choices without supplying new cutoffs.
_THRESHOLDS = tuple(i / 20 for i in range(19, -1, -1))


def weights(loss, cost):
    if not _finite(loss) or not 1 <= loss <= 100:
        raise Problem("Set the loss weight between 1 and 100.")
    if not _finite(cost) or not 0 <= cost <= 100:
        raise Problem("Set the cost weight between 0 and 100.")


def _rates(counts):
    n, fixes, losses = counts
    # Half a pseudo-observation in each of fix, loss, unchanged. With no
    # evidence the benefit never exceeds the risk, even for a free call.
    return (fixes + 0.5) / (n + 1.5), (losses + 0.5) / (n + 1.5)


def scorer(policy, names):
    """Compile a defensive copy of a bounded, data-only scoring table."""
    if (
        policy.keys()
        != {
            "schema",
            "signals",
            "tests",
            "counts",
            "threshold",
            "lossWeight",
            "costWeight",
        }
        or policy["schema"] != SCHEMA
        or not isinstance(policy["tests"], list)
        or len(policy["tests"]) > 4
        or not isinstance(policy["counts"], list)
        or len(policy["counts"]) != 1 << len(policy["tests"])
        or not _finite(policy["threshold"])
        or policy["threshold"] not in _THRESHOLDS
    ):
        raise Problem("Choose an exported Yoomi gain policy.")
    loss, price, threshold = (
        policy["lossWeight"],
        policy["costWeight"],
        policy["threshold"],
    )
    weights(loss, price)
    tests = {}
    for test in policy["tests"]:
        if (
            not isinstance(test, dict)
            or test.keys() != {"signal", "threshold"}
            or test["signal"] not in names
            or test["signal"] in tests
            or not _finite(test["threshold"])
        ):
            raise Problem("Invalid gain signal threshold.")
        tests[test["signal"]] = test["threshold"]
    table = []
    total = 0
    for row in policy["counts"]:
        if (
            not isinstance(row, list)
            or len(row) != 3
            or any(type(x) is not int or x < 0 for x in row)
            or row[1] + row[2] > row[0]
        ):
            raise Problem("Invalid gain evidence counts.")
        total += row[0]
        table.append(_rates(row))
    if not 1 <= total <= 5000:
        raise Problem("Invalid gain evidence size.")

    def score(signals, cost):
        i = 0
        for name, cut in tests.items():
            i = 2 * i + int(signals[name] > cut)
        fix, harm = table[i]
        net = fix - loss * harm - price * cost
        return dict(fix=fix, loss=harm, net=net, call=net > threshold)

    return score


def _mask(flags):
    return sum(1 << i for i, flag in enumerate(flags) if flag)


def _axes(rows, names, size):
    # At most 24 candidate cuts, one per signal per table, at most 16 cells.
    limit = min(6, 24 // len(names))
    for name in names:
        values = [r["signals"][name] for r in rows]
        distinct = sorted(set(values[:size]))
        n = len(distinct)
        cuts = []
        for j in range(1, min(n, limit + 1)):
            i = j * n // min(n, limit + 1)
            a, b = distinct[i - 1 : i + 1]
            middle = a / 2 + b / 2
            cut = middle if a <= middle < b else a
            cuts.append((name, cut, _mask(v <= cut for v in values)))
        if cuts:
            yield cuts


def _affordable(rows, price):
    # Exact same subtraction and strict comparison as the live scorer.
    # Prefix masks avoid rescanning all rows for each possible cutoff.
    amounts = {}
    for i, row in enumerate(rows):
        fee = price * row.get("cost", 1)
        amounts[fee] = amounts.get(fee, 0) | (1 << i)
    fees = sorted(amounts, reverse=True)
    masks = [0] * (len(fees) + 1)
    for i in reversed(range(len(fees))):
        masks[i] = masks[i + 1] | amounts[fees[i]]

    @lru_cache(maxsize=4096)
    def eligible(value):
        return tuple(
            masks[bisect_left(fees, True, key=lambda fee: value - fee > cutoff)]
            for cutoff in _THRESHOLDS
        )

    return eligible


def fit(dev, names, cap, loss, price, evidence, known, total_cost):
    n = len(dev)
    rows = [*dev, *known, *evidence]
    development = (1 << n) - 1
    checks = ((1 << len(known)) - 1) << n
    training = (
        ((1 << len(evidence)) - 1) << (len(known) + n) if evidence else development
    )
    fast = _mask(r["fast"] == r["expected"] for r in rows)
    slow = _mask(r["reranked"] == r["expected"] for r in rows)
    fixes, losses = slow & ~fast, fast & ~slow
    required = _mask(r.get("required") for r in rows) & (development | checks)
    if required & ~(fast | slow):
        return None, [], 0
    must_call = required & ~fast
    forbid = losses & (development | checks)
    axes = list(_axes(rows, names, n))
    eligible = _affordable(rows[: n + len(known)], price)
    baseline = (fast & development).bit_count()
    seen, best = set(), {}
    selected = key = None
    for depth in range(min(4, len(axes)) + 1):
        for subset in combinations(axes, depth):
            for tests in product(*subset):
                groups = [training | development | checks]
                for _, _, lower in tests:
                    groups = [
                        child for g in groups for child in (g & lower, g & ~lower)
                    ]
                calls = [0] * len(_THRESHOLDS)
                counts = []
                for group in groups:
                    g = group & training
                    row = [
                        g.bit_count(),
                        (fixes & g).bit_count(),
                        (losses & g).bit_count(),
                    ]
                    counts.append(row)
                    fix, harm = _rates(row)
                    value = fix - loss * harm
                    if value > 0:
                        for i, mask in enumerate(eligible(value)):
                            calls[i] |= group & mask
                for threshold, mask in zip(_THRESHOLDS, calls, strict=True):
                    if mask & forbid or (mask & checks).bit_count() * 100 > cap * len(
                        known
                    ):
                        break  # Lower cutoffs can only add calls.
                    if must_call & ~mask:
                        continue
                    active = mask & development
                    if active in seen:
                        continue
                    seen.add(active)
                    size = active.bit_count()
                    correct = baseline + (fixes & active).bit_count()
                    cost = total_cost(active)
                    rank = (price * cost - correct, -correct, cost, size, depth)
                    # One displayed point per call count, ranked like selection.
                    # A pricier option with more hits can have a lower net gain.
                    if size not in best or rank[:3] < best[size]:
                        best[size] = rank[:3]
                    if 100 * size <= cap * n and (key is None or rank < key):
                        key = rank
                        selected = dict(
                            schema=SCHEMA,
                            signals=list(names),
                            counts=counts,
                            tests=[
                                dict(signal=name, threshold=t) for name, t, _ in tests
                            ],
                            lossWeight=loss,
                            costWeight=price,
                            threshold=threshold,
                        )
    frontier = []
    for size, (_, negative, cost) in sorted(best.items()):
        if not any(p["correct"] >= -negative and p["cost"] <= cost for p in frontier):
            frontier.append(dict(calls=size, correct=-negative, cost=cost))
    return selected, frontier, len(seen)
