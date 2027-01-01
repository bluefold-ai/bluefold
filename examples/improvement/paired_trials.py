"""Compare two methods evaluated on aligned seeds and cases."""

from collections.abc import Mapping, Set
from numbers import Integral


def _index(groups, total):
    if groups is None:
        return range(total)
    if isinstance(groups, (str, bytes, Mapping, Set)):
        raise ValueError("Supply an ordered group ID for each case.")
    try:
        labels = list(groups)
    except TypeError:
        raise ValueError("Supply an ordered group ID for each case.") from None
    if len(labels) != total:
        raise ValueError("Supply one group ID per case.")
    ids = {}
    for label in labels:
        if not (
            (isinstance(label, str) and label.strip())
            or (isinstance(label, Integral) and not isinstance(label, bool))
        ):
            raise ValueError("Use nonempty text or integer group IDs.")
        ids.setdefault(label, len(ids))
    return [ids[label] for label in labels]


def compare(before, after, *, seed=3701, draws=2000, groups=None):
    """Measure paired changes for boolean [seed, case] matrices in identical order.

    Counts are means over seeds. The exploratory percentile interval resamples
    cases after averaging over seeds. With groups, sample whole groups with
    replacement and give each selected case equal weight within that draw.
    The interval conditions on the observed seeds. Their separate sample SD
    describes run variability and is undefined with only one seed.
    """
    import numpy as np

    if type(seed) is not int or seed < 0 or type(draws) is not int or draws < 2:
        raise ValueError("Use a nonnegative integer seed and at least two draws.")
    if any(np.ma.isMaskedArray(x) for x in (before, after)):
        raise ValueError("Require complete outcomes without masked data.")
    a, b = np.asarray(before), np.asarray(after)
    if (
        a.shape != b.shape
        or a.ndim != 2
        or not a.size
        or a.dtype.kind != "b"
        or b.dtype.kind != "b"
    ):
        raise ValueError(
            "Supply nonempty boolean matrices with matching seed and case dimensions."
        )
    seeds, total = a.shape
    per_seed = b.sum(axis=1) - a.sum(axis=1)
    per_case = (b.sum(axis=0) - a.sum(axis=0)) / seeds
    # Aggregate once. Never replicate the seed dimension when bootstrapping.
    index = _index(groups, total)
    sizes = np.bincount(index)
    effects = np.bincount(index, weights=per_case)
    units = len(sizes)
    rng = np.random.default_rng(seed)
    samples = np.empty(draws)
    batch = max(1, 131072 // units)
    for start in range(0, draws, batch):
        block = samples[start : start + batch]
        chosen = rng.integers(units, size=(len(block), units))
        block[:] = 100 * effects[chosen].sum(axis=1) / sizes[chosen].sum(axis=1)

    delta = float(per_seed.mean())
    return dict(
        total=total,
        seeds=seeds,
        groups=units,
        before=float(a.sum(axis=1).mean()),
        after=float(b.sum(axis=1).mean()),
        fixed=float((b & ~a).sum(axis=1).mean()),
        lost=float((a & ~b).sum(axis=1).mean()),
        delta=delta,
        deltaPp=100 * delta / total,
        wins=int((per_seed > 0).sum()),
        ties=int((per_seed == 0).sum()),
        losses=int((per_seed < 0).sum()),
        caseCi95Pp=np.quantile(samples, [0.025, 0.975]).tolist(),
        seedSdPp=float(per_seed.std(ddof=1) * 100 / total) if seeds > 1 else None,
        draws=draws,
        seed=seed,
    )
