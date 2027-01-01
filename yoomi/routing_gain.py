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
RELIABLE_SCHEMA = "yoomi-rerank-reliable-v1"
_MIN_SUPPORT = 32
# A fixed grid lets known cases veto choices without supplying new cutoffs.
_THRESHOLDS = tuple(i / 20 for i in range(19, -1, -1))
# Under a latency limit, finer cuts can keep an affordable subset of calls.
_LATENCY_THRESHOLDS = tuple(
    sorted(
        set(_THRESHOLDS) | {i / 100 for i in (1, 2, 3, 4, 6, 8, 12, 14, 16, 18)},
        reverse=True,
    )
)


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


def validate_confidence(value):
    if not _finite(value) or not 0 <= value <= 1:
        raise Problem("Supply a finite pre-call confidence from 0 to 1.")


def _valid_counts(row):
    return (
        isinstance(row, list)
        and len(row) == 3
        and all(type(x) is int and x >= 0 for x in row)
        and row[1] + row[2] <= row[0] <= 5000
    )


def _pooled(local, within, total, loss):
    """Fill missing support with evidence from *other* low-confidence cells."""
    n, fixes, harms = local
    if harms or n >= _MIN_SUPPORT or total[0] - within[0] < _MIN_SUPPORT:
        return None
    other = [a - b for a, b in zip(total, within, strict=True)]
    fix, harm = _rates(other)
    missing = _MIN_SUPPORT - n
    rates = _rates((_MIN_SUPPORT, fixes + missing * fix, missing * harm))
    base = _rates(local)
    return rates if rates[0] - loss * rates[1] > base[0] - loss * base[1] else None


def _reliable_table(config, counts, loss):
    if (
        not isinstance(config, dict)
        or config.keys() != {"minSupport", "cutoff", "lowCounts"}
        or type(config["minSupport"]) is not int
        or config["minSupport"] != _MIN_SUPPORT
        or not isinstance(config["lowCounts"], list)
        or len(config["lowCounts"]) != len(counts)
    ):
        raise Problem("Invalid reliability settings.")
    cutoff = config["cutoff"]
    if cutoff is not None:
        validate_confidence(cutoff)
    low = config["lowCounts"]
    for local, within in zip(counts, low, strict=True):
        if (
            not _valid_counts(within)
            or (cutoff is None and within[0])
            or not _valid_counts([a - b for a, b in zip(local, within, strict=True)])
        ):
            raise Problem("Invalid low-confidence evidence counts.")
    total = tuple(map(sum, zip(*low, strict=True)))
    return cutoff, [
        _pooled(local, within, total, loss)
        for local, within in zip(counts, low, strict=True)
    ]


def reliability_summary(policy):
    config = policy["reliability"] if policy else {}
    return dict(minSupport=_MIN_SUPPORT, cutoff=config.get("cutoff"))


def scorer(policy, names):
    """Compile a defensive copy of a bounded, data-only scoring table."""
    reliable = policy.get("schema") == RELIABLE_SCHEMA
    keys = {
        "schema",
        "signals",
        "tests",
        "counts",
        "threshold",
        "lossWeight",
        "costWeight",
    }
    if reliable:
        keys.add("reliability")
    if (
        policy.keys() != keys
        or policy["schema"] not in (SCHEMA, RELIABLE_SCHEMA)
        or not isinstance(policy["tests"], list)
        or len(policy["tests"]) > 4
        or not isinstance(policy["counts"], list)
        or len(policy["counts"]) != 1 << len(policy["tests"])
        or not _finite(policy["threshold"])
        or policy["threshold"] not in _LATENCY_THRESHOLDS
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
        if not _valid_counts(row):
            raise Problem("Invalid gain evidence counts.")
        total += row[0]
        table.append(_rates(row))
    if not 1 <= total <= 5000:
        raise Problem("Invalid gain evidence size.")

    if reliable:
        support = [row[0] for row in policy["counts"]]
        cutoff, adjusted = _reliable_table(
            policy["reliability"], policy["counts"], loss
        )

    def score(signals, cost, confidence=None):
        i = 0
        for name, cut in tests.items():
            i = 2 * i + int(signals[name] > cut)
        fix, harm = table[i]
        extra = {}
        if reliable:
            validate_confidence(confidence)
            use = (
                cutoff is not None and confidence <= cutoff and adjusted[i] is not None
            )
            extra = dict(
                support=support[i],
                baseNet=fix - loss * harm - price * cost,
                adjusted=use,
            )
            if use:
                fix, harm = adjusted[i]
        net = fix - loss * harm - price * cost
        return dict(fix=fix, loss=harm, net=net, call=net > threshold, **extra)

    return score


def _mask(flags):
    return sum(1 << i for i, flag in enumerate(flags) if flag)


def _axes(rows, names, size, *, refine=False):
    # Allow a denser grid for the fixed control in recall studies. Both
    # searches still use at most one cut per signal and 16 cells per table.
    limit = min(9, 36 // len(names)) if refine else min(6, 24 // len(names))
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


def _latency_check(dev, known, max_p95_ms):
    # Nearest-rank P95 <= limit iff at most floor(N / 20) values exceed
    # the limit. Keep the two split budgets separate, even on tiny splits.
    n = len(dev)
    development = (1 << n) - 1
    dev_limit, known_limit = n // 20, len(known) // 20
    rows = [*dev, *known]
    slow_bypass = _mask(r["fastMs"] > max_p95_ms for r in rows)
    slow_call = _mask(r["elapsedMs"] > max_p95_ms for r in rows)

    def allows(calls):
        late = (slow_call & calls) | (slow_bypass & ~calls)
        dev_late = (late & development).bit_count()
        return dev_late <= dev_limit and (late >> n).bit_count() <= known_limit

    return allows


def _affordable(rows, price, thresholds):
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
            for cutoff in thresholds
        )

    return eligible


def _confidence_masks(rows, n):
    # Derive boundaries only from development, never split confidence ties.
    values = sorted(row["confidence"] for row in rows[:n])
    cuts = {values[max(0, n * pct // 100 - 1)] for pct in (5, 10, 20)}
    for cut in sorted(cuts - {values[-1]}):
        yield cut, _mask(row["confidence"] <= cut for row in rows)


def _tables(axes, training, targets, fixes, losses, loss, eligible, cuts, thresholds):
    def count(g):
        return [g.bit_count(), (fixes & g).bit_count(), (losses & g).bit_count()]

    def add(calls, group, rates):
        value = rates[0] - loss * rates[1]
        if value > 0:
            for i, mask in enumerate(eligible(value)):
                calls[i] |= group & mask

    pools = [(cut, low, count(low & training)) for cut, low in cuts]
    for depth in range(min(4, len(axes)) + 1):
        for subset in combinations(axes, depth):
            for tests in product(*subset):
                groups = [training | targets]
                for _, _, lower in tests:
                    groups = [
                        child for g in groups for child in (g & lower, g & ~lower)
                    ]
                calls = [0] * len(thresholds)
                counts = [count(group & training) for group in groups]
                for group, local in zip(groups, counts, strict=True):
                    add(calls, group, _rates(local))
                yield tests, counts, calls, None, None
                for cut, low, total in pools:
                    if total[0] < _MIN_SUPPORT:
                        continue
                    low_counts = [count(group & training & low) for group in groups]
                    boosted = calls.copy()
                    for group, local, within in zip(
                        groups, counts, low_counts, strict=True
                    ):
                        if group & targets & low:
                            rates = _pooled(local, within, total, loss)
                            if rates:
                                add(boosted, group & low, rates)
                    if boosted != calls:
                        yield tests, counts, boosted, cut, low_counts


def fit(
    dev,
    names,
    cap,
    loss,
    price,
    evidence,
    known,
    total_cost,
    *,
    reliability=False,
    refine=False,
    max_p95_ms=None,
    within_cost=None,
):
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
    axes = list(_axes(rows, names, n, refine=refine))
    thresholds = _THRESHOLDS
    latency = None
    if max_p95_ms is not None:
        thresholds = _LATENCY_THRESHOLDS
        latency = _latency_check(dev, known, max_p95_ms)
    eligible = _affordable(rows[: n + len(known)], price, thresholds)
    baseline = (fast & development).bit_count()
    seen, best = set(), {}
    selected = key = None
    cuts = _confidence_masks(rows, n) if reliability else ()
    tables = _tables(
        axes,
        training,
        development | checks,
        fixes,
        losses,
        loss,
        eligible,
        cuts,
        thresholds,
    )
    for tests, counts, calls, cut, low_counts in tables:
        for threshold, mask in zip(thresholds, calls, strict=True):
            if mask & forbid or (mask & checks).bit_count() * 100 > cap * len(known):
                break  # Lower cutoffs can only add calls.
            if must_call & ~mask:
                continue
            # Identical development calls can have different known-case tails.
            # A later threshold may replace a slow bypass with a faster call.
            if latency is not None and not latency(mask):
                continue
            if within_cost and not (
                within_cost(mask & development) and within_cost(mask & checks)
            ):
                continue
            active = mask & development
            if active in seen:
                continue
            seen.add(active)
            size = active.bit_count()
            correct = baseline + (fixes & active).bit_count()
            cost = total_cost(active)
            rank = (price * cost - correct, -correct, cost, size, len(tests))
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
                    tests=[dict(signal=name, threshold=t) for name, t, _ in tests],
                    lossWeight=loss,
                    costWeight=price,
                    threshold=threshold,
                )
                if reliability:
                    selected["schema"] = RELIABLE_SCHEMA
                    selected["reliability"] = dict(
                        minSupport=_MIN_SUPPORT,
                        cutoff=cut,
                        lowCounts=low_counts or [[0, 0, 0] for _ in counts],
                    )
    frontier = []
    for size, (_, negative, cost) in sorted(best.items()):
        if not any(p["correct"] >= -negative and p["cost"] <= cost for p in frontier):
            frontier.append(dict(calls=size, correct=-negative, cost=cost))
    return selected, frontier, len(seen)
