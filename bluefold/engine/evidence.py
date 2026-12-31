"""Is it better, worse, or can it be luck? One question, or one group of questions, is one vote.

tail, lower and paired are a fixed rule that never changes with the result. Gains are percentage points.
"""

from math import ceil, exp, lgamma, log, log1p, sqrt

ENOUGH = 30
LUCK = 0.05


def tail(m, fixed, p=0.5):
    """P(Binomial(m, p) >= fixed), summing from the cutoff into the smaller tail."""
    if fixed <= 0 or p == 1:
        return 1.0
    if fixed > m or p == 0:
        return 0.0
    if fixed <= m * p:
        return 1 - tail(m, m - fixed + 1, 1 - p)
    mass = exp(lgamma(m + 1) - lgamma(fixed + 1) - lgamma(m - fixed + 1) + fixed * log(p) + (m - fixed) * log1p(-p))
    total = mass
    for i in range(fixed, m):
        mass *= (m - i) * p / ((i + 1) * (1 - p))
        total += mass
        if mass <= total * 1e-16:
            break
    return total


def lower(m, successes):
    """The share of successes that is certain at 95% (Clopper-Pearson, one side)."""
    if not successes:
        return 0.0
    lo, hi = 0.0, 1.0
    for _ in range(52):
        mid = (lo + hi) / 2
        if tail(m, successes, mid) < LUCK:
            lo = mid
        else:
            hi = mid
    return lo


def paired(n, fixed, broken):
    m = fixed + broken
    if not n or min(fixed, broken) < 0 or m > n:
        raise ValueError("Invalid paired counts.")
    return dict(
        n=n, fixed=fixed, broken=broken, p=tail(m, fixed), reverse=tail(m, broken), net=100 * (fixed - broken) / n,
        lower=(2 * lower(m, fixed) - 1) * 100 * m / n if m else None, upper=(1 - 2 * lower(m, broken)) * 100 * m / n if m else None,
    )


def clean(n, fixed):
    """Fixes with nothing lost: an improvement, or only a candidate while luck can do it. And how often luck does."""
    chance = paired(n, fixed, 0)["p"]
    return "improved" if chance <= LUCK else "candidate", chance


def needed(n, better, worse):
    """About how many new questions would settle it, planned with half of the difference seen here. None if there is none.

    The normal approximation for 80%, with a continuity correction because the test is exact.
    """
    changed, gain = (better + worse) / n, abs(better - worse) / n / 2
    if not gain:
        return None
    rough = 6.18 * changed / gain**2
    return max(ENOUGH, ceil(rough / 4 * (1 + sqrt(1 + 4 / (rough * gain))) ** 2))
