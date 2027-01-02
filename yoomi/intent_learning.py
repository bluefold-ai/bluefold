"""Learn intent scores from embeddings and optional, label-free semantic features.

NumPy is needed for fitting and live prediction only. Inputs, goals, labels and
scoring remain host-owned. The policy can only delegate to the top scored label
after it clears a calibrated margin over the closest competing intent.
"""

import math
from dataclasses import dataclass

from bluefold.engine import Problem

from . import protected_search as guard


def _positive(x):
    return type(x) in (float, int) and 0 < x < math.inf


def _features(embeddings, cues, names, weight):
    import numpy as np

    dense = np.asarray(embeddings, dtype=float)
    if dense.ndim != 2 or not dense.shape[1] or not np.isfinite(dense).all():
        raise Problem("Use one finite embedding per request.")
    if len(cues) != len(dense):
        raise Problem("Match cue sets to embeddings.")
    if not names:
        return dense
    extra = np.array([[weight if n in row else 0.0 for n in names] for row in cues])
    return np.column_stack((dense, extra))


def fit(contract, embeddings, cues, targets, *, penalty=0.3, weight=0.25):
    """Fit a centered multiclass ridge head. No fitted example is stored."""
    import numpy as np

    if (
        not isinstance(contract, guard.Contract)
        or not _positive(penalty)
        or not _positive(weight)
        or len(targets) != len(cues)
        or set(targets) != set(contract.labels)
    ):
        raise Problem("Provide all and only fixed labels, with positive penalties.")
    if any(not isinstance(n, str) or not n.strip() for row in cues for n in row):
        raise Problem("Use named cues.")
    names = sorted({cue for row in cues for cue in row})
    x = _features(embeddings, cues, names, weight)
    center = x.mean(axis=0)
    x = x - center
    y = np.eye(len(contract.labels))[[contract.labels.index(k) for k in targets]]
    w = np.linalg.solve(x.T @ x + penalty * np.eye(x.shape[1]), x.T @ y)
    return dict(
        labels=list(contract.labels),
        cues=names,
        weight=weight,
        coefficients=w.tolist(),
        intercept=(y.mean(axis=0) - center @ w).tolist(),
    )


def predictor(contract, head):
    """Compile a fitted head for single-request inference and report the margin."""
    import numpy as np

    labels = contract.labels
    coef = np.asarray(head["coefficients"], dtype=float)
    bias = np.asarray(head["intercept"], dtype=float)
    names, weight = tuple(head["cues"]), head["weight"]
    if (
        tuple(head["labels"]) != labels
        or not _positive(weight)
        or coef.ndim != 2
        or coef.shape[1] != len(labels)
        or coef.shape[0] <= len(names)
        or bias.shape != (len(labels),)
        or not np.isfinite(coef).all()
        or not np.isfinite(bias).all()
        or any(not isinstance(n, str) or not n.strip() for n in names)
        or tuple(sorted(set(names))) != names
    ):
        raise Problem("Invalid head or changed output contract.")

    def predict(embedding, cues):
        x = _features([embedding], [cues], names, weight)
        if x.shape[1] != coef.shape[0]:
            raise Problem("Incompatible input dimensions.")
        scores = (x @ coef)[0] + bias
        first, second = np.argsort(-scores, kind="stable")[:2]
        gap = float(scores[first] - scores[second])
        if not math.isfinite(gap):
            raise Problem("Expected a finite margin.")
        return dict(label=labels[first], runnerUp=labels[second], margin=gap)

    return predict


@dataclass(frozen=True)
class Policy:
    contract: guard.Contract
    rules: tuple[tuple[str, float], ...] = ()
    blocked: frozenset[tuple[str, str]] = frozenset()

    def __post_init__(self):
        if (
            not isinstance(self.contract, guard.Contract)
            or not isinstance(self.blocked, frozenset)
            or any(
                not isinstance(pair, tuple)
                or len(pair) != 2
                or pair[0] == pair[1]
                or not set(pair) <= set(self.contract.labels)
                for pair in self.blocked
            )
            or not isinstance(self.rules, tuple)
            or any(not isinstance(rule, tuple) or len(rule) != 2 for rule in self.rules)
            or any(
                k not in self.contract.labels or not _positive(n) for k, n in self.rules
            )
            or len(dict(self.rules)) != len(self.rules)
        ):
            raise Problem("Use one positive threshold per eligible intent.")

    def apply(self, primary, label, runnerUp, margin):
        if (
            any(k not in self.contract.labels for k in (primary, label, runnerUp))
            or label == runnerUp
            or type(margin) not in (float, int)
            or not 0 <= margin < math.inf
        ):
            raise Problem("Invalid prediction or margin.")
        if (primary, label) in self.blocked:
            return primary
        return label if margin >= dict(self.rules).get(label, math.inf) else primary


def vetoes(baseline, alternative, expected):
    """Block any directed transition known to have broken a correct answer."""
    if (
        not baseline
        or baseline.keys() != alternative.keys()
        or baseline.keys() != expected.keys()
    ):
        raise Problem("Compare exactly the same decisions.")
    return frozenset(
        (v, alternative[k])
        for k, v in baseline.items()
        if expected[k] == v and alternative[k] != v
    )


def calibrate(
    contract,
    evaluate,
    *,
    groups,
    max_rules,
    max_ratio,
    margins,
    support,
    blocked=frozenset(),
    reference_cost=None,
):
    """Add one intent at a time, requiring at least two supporting corrections.

    A fixed margin grid keeps the choice independent of individual score values.
    With equal workflow success and cost, prefer the stricter threshold. The
    evaluator returns complete measurements including the unmodified fallback.
    """
    if (
        type(max_rules) is not int
        or max_rules < 1
        or not _positive(max_ratio)
        or max_ratio < 1
        or not margins
        or not all(map(_positive, margins))
    ):
        raise Problem("Check the rule limit, cost ratio and positive margin grid.")
    policy = Policy(contract, blocked=blocked)
    base = current = evaluate(policy)
    reference_cost = base["cost"] if reference_cost is None else reference_cost
    if not guard._amount(reference_cost):
        raise Problem("Use a finite nonnegative reference cost.")
    cap = reference_cost * max_ratio
    if base["cost"] > cap:
        raise Problem("The protected starting policy exceeds the budget.")
    support = frozenset(support)
    if not support <= base["answers"].keys():
        raise Problem("Support must refer to evaluated decisions.")
    journal = []
    # The eligible label sets are disjoint. Each intent can only change requests
    # where it was the top prediction, independent of the other thresholds.
    for i in range(max_rules):
        best = None
        for label in sorted(set(contract.labels) - dict(policy.rules).keys()):
            for threshold in sorted(set(margins), reverse=True):
                candidate = Policy(
                    contract, (*policy.rules, (label, threshold)), blocked
                )
                result = evaluate(candidate)
                paired = guard.assess(current, result, max_cost=cap, groups=groups)
                status = paired["decision"]
                fixes = len(set(paired["changes"]["answers"]["fixed"]) & support)
                if status == "improved":
                    status = "eligible" if fixes >= 2 else "insufficient_support"
                stats = paired["selected"]
                entry = dict(
                    round=i + 1,
                    label=label,
                    threshold=threshold,
                    status=status,
                    support=fixes,
                    score=stats,
                    changes=paired["changes"],
                )
                journal.append(entry)
                rank = (
                    stats["complete"],
                    stats["workflows"],
                    -stats["cost"],
                    threshold,
                )
                if status == "eligible" and (best is None or rank > best[0]):
                    best = rank, candidate, result, entry
        if best is None:
            break
        _, policy, current, entry = best
        entry["status"] = "accepted"
    final = guard.assess(base, current, max_cost=cap, groups=groups)
    return dict(
        **final,
        rules=dict(policy.rules),
        blocked=[list(t) for t in sorted(blocked)],
        maxCost=cap,
        trials=journal,
    )
