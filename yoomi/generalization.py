"""Local grouped model selection. A trainer only sees its own training split."""

import re
from collections import Counter, defaultdict

from bluefold.auto_improve import LABEL, key
from bluefold.engine import Problem


def contrasts(pairs, limit=96):
    """Pair labels sharing context, preserving the action and removing polite prefixes."""
    index = defaultdict(dict)
    seen = {key(q) for q, _ in pairs}
    for q, y in pairs:
        short = re.sub(
            r"^(?:how (?:do|can) i|can (?:you|i)|please|i (?:want|need) to)\s+",
            "",
            q,
            flags=re.I,
        )
        if short == q or len(short.split()) < 3 or key(short) in seen:
            continue
        for word in sorted(set(re.findall(r"[a-z]{5,}", short.lower()))):
            index[word].setdefault(y, short)
    result = []
    for word in sorted(index, key=lambda w: (len(index[w]), -len(w), w)):
        available = [(q, y) for y, q in index[word].items() if key(q) not in seen]
        if (
            len(available) >= 2
            and len(result) + 2 <= limit
            and key(available[0][0]) != key(available[1][0])
        ):
            result.extend(available[:2])
            seen.update(key(q) for q, _ in available[:2])
    return result


def fold_assignment(rows, group, folds=4):
    """Keep whole source groups together for both diagnosis and selection."""
    if type(folds) is not int or not 2 <= folds <= 10:
        raise Problem("Choose 2–10 folds.")
    if not 1 <= len(rows) <= 5000 or len({key(r["prompt"]) for r in rows}) != len(rows):
        raise Problem("Provide distinct development prompts.")
    groups = [group(r["id"]) for r in rows]
    counts = Counter(groups)
    if len(counts) < folds:
        raise Problem("Each fold needs a separate source group.")
    loads = [0] * folds
    assignment = {}
    for name, count in sorted(counts.items(), key=lambda item: (-item[1], item[0])):
        slot = loads.index(min(loads))
        assignment[name] = slot
        loads[slot] += count
    return groups, assignment, loads


def cross_validate(rows, group, builders, *, folds=4, progress=None):
    """Rank named builders by total held-out hits, then worst fold accuracy.
    Each builder takes training pairs and returns a prompt-only classifier.
    """
    if not 1 <= len(builders) <= 32:
        raise Problem("Choose 1–32 builders.")
    groups, assignment, loads = fold_assignment(rows, group, folds)
    splits = []
    for slot in range(folds):
        train, test = [], []
        for r, g in zip(rows, groups, strict=True):
            dest = test if assignment[g] == slot else train
            dest.append((r["prompt"], r["expected"]))
        splits.append((tuple(train), test))
    results = []
    for name, build in builders.items():
        if progress:
            progress(len(results) + 1, name)
        scores = []
        for train, test in splits:
            predict = build(train)
            correct = 0
            for q, y in test:
                answer = predict(q)
                if not isinstance(answer, str) or not LABEL.fullmatch(answer):
                    raise Problem("Expected one short prediction per question.")
                correct += answer == y
            scores.append(correct)
        results.append(
            dict(
                name=name,
                correct=sum(scores),
                folds=scores,
                worst=min(a / b for a, b in zip(scores, loads, strict=True)),
            )
        )
    ranked = sorted(results, key=lambda t: (-t["correct"], -t["worst"]))
    return dict(
        groups=assignment,
        sizes=loads,
        rounds=results,
        ranking=[t["name"] for t in ranked],
    )


def within_budget(times, allowance=5):
    """Both statistics must meet the same relative latency budget."""
    if type(allowance) not in (int, float) or not 0 <= allowance <= 100:
        raise Problem("Choose a slowdown allowance between 0 and 100 percent.")
    return all(
        0 < times["after"][k] <= times["before"][k] * (1 + allowance / 100)
        for k in ("meanMs", "p95Ms")
    )


def choose_route(rows, baseline, build, review, thresholds=(0.08, 0.02), allowance=5):
    """Try selective review in priority order, then a fast path with no review.

    review must actually run the reviewer. A dormant branch proves no latency bound.
    """
    from .auto_improve import _measure

    if (
        not rows
        or len(thresholds) > 16
        or any(
            type(t) not in (int, float) or not 0 < t < float("inf") for t in thresholds
        )
    ):
        raise Problem("Use calibration inputs and up to 16 positive thresholds.")
    calls = 0

    def counted(q):
        nonlocal calls
        calls += 1
        return review(q)

    trials = []
    for threshold in (*thresholds, 0):
        calls = 0
        route = build(counted if threshold else None, threshold)
        _, times = _measure(baseline, None, rows, 3, route)
        speed = within_budget(times, allowance) and (not threshold or calls > 0)
        trials.append(
            dict(
                threshold=threshold,
                calls=calls // 4,
                total=len(rows),
                timing=times,
                speedMet=speed,
            )
        )
        if speed:
            return trials, review if threshold else None
    raise Problem("No route met the speed budget.")


def assess(report):
    """Apply quality and latency requirements to both live splits without promoting a blocked run."""
    if "live" not in report:
        return report
    live = report["live"]
    speed = all(
        within_budget(live[k]["timing"], report["maxSlowdownPct"])
        for k in ("dev", "fresh")
    )
    gain = live["fresh"]["after"] > live["fresh"]["before"]
    ok = (
        speed
        and gain
        and all(t["status"] == "passed" and not t["regressed"] for t in live.values())
    )
    return dict(
        report,
        speedMet=speed,
        freshGain=gain,
        decision=report["decision"] if ok else "blocked",
    )
