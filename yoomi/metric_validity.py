"""Diagnose whether a frozen development ranking predicts task completion."""

import math
import random
from collections import defaultdict
from itertools import combinations

from bluefold.engine import Problem


def _text(value):
    return isinstance(value, str) and bool(value.strip())


def _keys(table):
    if not isinstance(table, dict) or not table or not all(map(_text, table)):
        raise Problem("Use nonempty tables with nonblank text identifiers.")
    return table.keys()


def _validate(metrics, outcomes, baseline, groups):
    candidates = _keys(outcomes)
    if not _text(baseline) or baseline not in candidates:
        raise Problem("Include the named baseline among the frozen candidates.")
    tasks = _keys(outcomes[baseline])
    for row in outcomes.values():
        if _keys(row) != tasks or any(type(v) is not bool for v in row.values()):
            raise Problem("Report a boolean outcome for every candidate and task.")
    if groups is not None and (
        _keys(groups) != tasks or not all(map(_text, groups.values()))
    ):
        raise Problem("Provide one nonblank group ID for each task.")
    for name in _keys(metrics):
        scores = metrics[name]
        if _keys(scores) != candidates or not all(
            type(v) is int or (type(v) is float and math.isfinite(v))
            for v in scores.values()
        ):
            raise Problem("Score the same candidates with finite numeric metrics.")


def _ranks(values):
    # Twice the centered midrank. Keeping these integral avoids round-off on ties.
    freq = defaultdict(int)
    for v in values:
        freq[v] += 1
    ranks = {}
    start = 0
    for v in sorted(freq):
        ranks[v] = 2 * start + freq[v] - len(values)
        start += freq[v]
    return [ranks[v] for v in values]


def _correlation(a, b):
    norm = sum(x * x for x in a) * sum(y * y for y in b)
    if norm:
        return sum(x * y for x, y in zip(a, b, strict=True)) / math.sqrt(norm)
    return None


def _interval(values):
    if len(values) < 2:
        return None
    v = sorted(values)

    def percentile(q):
        pos = (len(v) - 1) * q
        i = int(pos)
        return v[i] + (pos - i) * (v[i + 1] - v[i])

    return [percentile(0.025), percentile(0.975)]


def _resample(blocks, seed, draws):
    # Sample the same group indices for every candidate and metric. Weight by
    # tasks within a draw, allowing the denominator to vary with group size.
    rng = random.Random(seed)
    for _ in range(draws):
        sample = rng.choices(blocks, k=len(blocks))
        size, *totals = map(sum, zip(*sample, strict=True))
        yield size, totals, _ranks(totals)


def _verdict(row, info):
    if row["spearman"] is None:
        return "inconclusive", "One ranking has no variation."
    if info["candidates"] < 5 or info["groups"] < 10 or info["draws"] < 200:
        return "inconclusive", "Need five candidates, ten groups and 200 draws."
    if row["validRankDraws"] < 0.95 * info["draws"]:
        return "inconclusive", "Too many resamples have no rank variation."
    lo, hi = row["spearmanCi95"]
    lower, upper = row["deltaCi95Pp"]
    if hi < 0:
        return "reject", "Higher scores predict worse task rankings."
    if upper < 0:
        return "reject", "The selected candidate loses to the baseline."
    if lo <= 0 or lower <= 0:
        return "inconclusive", "Uncertain rank association or gain over baseline."
    if len(row["tiedWinners"]) != 1:
        return "inconclusive", "The metric ties at the top."
    if row["pairCoverage"] < 0.5 or (row["pairAccuracy"] or 0) <= 0.5:
        return "inconclusive", "Too few pairs are distinguished or ordered correctly."
    return "promising", "Ranking and selected gain warrant independent confirmation."


def _measure(scores, candidates, outcomes, totals, samples, info):
    best_score = max(scores.values())
    tied = [c for c in candidates if scores[c] == best_score]
    baseline = info["baseline"]
    winner = baseline if baseline in tied else tied[0]
    base = candidates.index(baseline)
    pick = candidates.index(winner)
    ranks = _ranks([scores[c] for c in candidates])
    rho = _correlation(ranks, _ranks(totals))

    pairs = comparable = correct = 0
    for i, j in combinations(range(len(candidates)), 2):
        product = (ranks[i] - ranks[j]) * (totals[i] - totals[j])
        pairs += 1
        comparable += product != 0
        correct += product > 0

    correlations, deltas = [], []
    for n, counts, sampled_ranks in samples:
        r = _correlation(ranks, sampled_ranks)
        if r is not None:
            correlations.append(r)
        deltas.append(100 * (counts[pick] - counts[base]) / n)

    before, after = outcomes[baseline], outcomes[winner]
    fixed = sum(after[k] and not before[k] for k in before)
    lost = sum(before[k] and not after[k] for k in before)
    regret = max(totals) - totals[pick]
    row = dict(
        spearman=rho,
        spearmanCi95=_interval(correlations) if rho is not None else None,
        validRankDraws=len(correlations),
        pairAccuracy=correct / comparable if comparable else None,
        pairCoverage=comparable / pairs if pairs else None,
        comparablePairs=comparable,
        winner=winner,
        tiedWinners=tied,
        passed=totals[pick],
        fixed=fixed,
        lost=lost,
        deltaPp=100 * (fixed - lost) / info["total"],
        deltaCi95Pp=_interval(deltas),
        regret=regret,
        regretPp=100 * regret / info["total"],
    )
    row["verdict"], row["reason"] = _verdict(row, info)
    return row


def audit(metrics, outcomes, *, baseline, groups=None, seed=41, draws=1000):
    """Compare development proxies with independent, aligned boolean outcomes.

    Freeze metrics[name][candidate] (higher is better) before collecting
    outcomes[candidate][task]. Proxy ties prefer the baseline, then the first
    lexicographic ID. Pair accuracy excludes ties in either ranking. Coverage
    is the comparable fraction of all pairs. Regret counts passes short of
    the best measured candidate. Fields ending in Pp use percentage points.

    Optional groups[task] identifies correlated tasks. Percentile intervals
    resample whole groups, conditional on the fixed candidates and scores.
    Undefined rank correlations are excluded and their valid count reported.
    Thresholds in _verdict are exploratory heuristics. Confirm on fresh tasks
    before changing a metric or policy. Never use this audit to deploy one.
    """
    if type(seed) is not int or seed < 0 or type(draws) is not int or draws < 2:
        raise Problem("Use a nonnegative integer seed and at least two draws.")
    _validate(metrics, outcomes, baseline, groups)
    candidates = sorted(outcomes)
    totals = [sum(outcomes[c].values()) for c in candidates]
    blocks = defaultdict(list)
    for task in outcomes[baseline]:
        blocks[groups[task] if groups is not None else task].append(task)
    columns = []
    for label in sorted(blocks):
        tasks = blocks[label]
        counts = [sum(outcomes[c][k] for k in tasks) for c in candidates]
        columns.append([len(tasks), *counts])
    samples = list(_resample(columns, seed, draws))
    info = dict(
        baseline=baseline,
        baselinePassed=sum(outcomes[baseline].values()),
        bestPassed=max(totals),
        total=len(outcomes[baseline]),
        candidates=len(candidates),
        groups=len(blocks),
        seed=seed,
        draws=draws,
    )
    info["metrics"] = {
        name: _measure(scores, candidates, outcomes, totals, samples, info)
        for name, scores in metrics.items()
    }
    return info
