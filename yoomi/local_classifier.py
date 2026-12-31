"""Portable local classifiers for label-only runs. No project code is loaded."""

import re
from collections import Counter, defaultdict
from math import ceil
from statistics import fmean
from time import perf_counter_ns

from bluefold import home_stream, traces
from bluefold.auto_improve import diagnose, guard
from bluefold.engine import Problem

from .generalization import contrasts, cross_validate


def _features(q, kind):
    words = re.findall(r"\w+", q.casefold())
    keys = {"w:" + w for w in words}
    if kind in ("phrases", "mixed"):
        keys.update("p:" + a + " " + b for a, b in zip(words, words[1:], strict=False))
    if kind in ("characters", "mixed"):
        s = " " + " ".join(words) + " "
        keys.update("c:" + s[i : i + 3] for i in range(len(s) - 2))
    return sorted(keys)


def _vote(weights, keys, default):
    scores = {}
    for token in keys:
        for label, value in weights.get(token, {}).items():
            scores[label] = scores.get(label, 0) + value
    return max(scores, key=lambda y: (scores[y], y), default=default)


def predict(model, prompt):
    """Return a label from the model in an exported Auto improve report."""
    return _vote(model["weights"], _features(prompt, model["kind"]), model["default"])


def _train(pairs, kind, augment):
    extra = contrasts(pairs) if augment else []
    data = [(_features(q, kind), y) for q, y in (*pairs, *extra)]
    default = Counter(y for _, y in data).most_common(1)[0][0]
    weights = defaultdict(Counter)
    for epoch in range(12):
        mistakes = 0
        for keys, y in reversed(data) if epoch % 2 else data:
            guess = _vote(weights, keys, default)
            if guess != y:
                mistakes += 1
                for token in keys:
                    weights[token][guess] -= 1
                    weights[token][y] += 1
        if not mistakes:
            break
    return dict(
        schema=1, kind=kind, default=default, extra=len(extra), weights=dict(weights)
    )


def _measure(model, rows):
    times = []
    fixed, regressed, failed = [], [], []
    for i in range(4):
        for name, r in rows.items():
            start = perf_counter_ns()
            answer = predict(model, r["prompt"])
            if i:
                times.append((perf_counter_ns() - start) / 1e6)
                continue
            ok = answer == r["expected"]
            if not ok:
                failed.append(name)
            if ok != (r["actual"] == r["expected"]):
                (fixed if ok else regressed).append(name)
    correct = len(rows) - len(failed)
    return dict(
        before=correct - len(fixed) + len(regressed),
        correct=correct,
        total=len(rows),
        fixed=fixed,
        regressed=regressed,
        failed=failed,
        meanMs=round(fmean(times), 6),
        p95Ms=round(sorted(times)[ceil(0.95 * len(times)) - 1], 6),
    )


def _read(project, baseline, validation):
    with traces.store(project) as db:
        dev = traces.regression(db, baseline)
        fresh = traces.regression(db, validation)
        if guard(db, dev) & guard(db, fresh) or dev.keys() & fresh.keys():
            raise Problem("Keep validation IDs and inputs separate from development.")
        return dev, fresh


def train(project, baseline, validation, goal, trials, max_ms, stamp):
    if (
        type(goal) not in (int, float)
        or not 0 < goal <= 100
        or type(max_ms) not in (int, float)
        or not 0 < max_ms <= 60000
        or type(trials) is not int
        or not 1 <= trials <= 8
    ):
        raise Problem(
            "Choose 1–8 strategies, a positive accuracy up to 100% and a latency limit up to 60,000 ms."
        )
    home_stream.progress("Checking labels and separating validation cases")
    dev, fresh = _read(project, baseline, validation)
    stamps = [traces.suite_stamp(t) for t in (dev, fresh)]
    if stamp is not None and stamp != stamps[0]:
        raise Problem("Baseline changed. Reopen failure analysis.")
    if len(dev) < 4 or len({r["expected"] for r in dev.values()}) < 2:
        raise Problem(
            "Training needs at least four distinct inputs and two labels. Try rule replay for smaller sets."
        )
    if sum(len(r["prompt"]) for r in dev.values()) > 250000:
        raise Problem("Use up to 250,000 development characters for local training.")
    rows = [
        dict(id=n, prompt=dev[n]["prompt"], expected=dev[n]["expected"])
        for n in sorted(dev)
    ]
    pairs = tuple((r["prompt"], r["expected"]) for r in rows)
    groups = {n: n.rsplit("-", 1)[0] for n in dev}
    grouped = len(set(groups.values())) >= 4 and len(set(groups.values())) < len(dev)
    specs = {
        kind + (" + contrasts" if aug else ""): (kind, aug)
        for aug in (False, True)
        for kind in ("words", "characters", "phrases", "mixed")
    }
    names = list(specs)[:trials]

    def trainer(name):
        def build(data):
            model = _train(data, *specs[name])
            return lambda q: predict(model, q)

        return build

    def progress(i, name):
        home_stream.progress(f"Cross-validation {i} of {trials} · {name}")

    cv = cross_validate(
        rows,
        groups.get if grouped else str,
        {name: trainer(name) for name in names},
        progress=progress,
    )
    home_stream.progress("Comparing accuracy, regressions and local latency")
    history = []
    chosen = None
    model = None
    development = None
    for name in cv["ranking"]:
        candidate = _train(pairs, *specs[name])
        score = _measure(candidate, dev)
        history.append(
            dict(
                name=name,
                correct=score["correct"],
                lost=len(score["regressed"]),
                p95Ms=score["p95Ms"],
                meanMs=score["meanMs"],
                extra=candidate["extra"],
            )
        )
        if (
            chosen is None
            and not score["regressed"]
            and score["fixed"]
            and max(score["meanMs"], score["p95Ms"]) <= max_ms
        ):
            chosen, model, development = name, candidate, score
    check = None
    reasons = []
    if model is None:
        reasons.append(
            "No strategy improved development accuracy without regressions inside the time limit."
        )
    else:
        home_stream.progress("Testing the selected model on independent inputs")
        check = _measure(model, fresh)
        if check["regressed"]:
            reasons.append("Previously correct validation answers were lost.")
        if check["correct"] <= check["before"]:
            reasons.append("Validation accuracy did not improve.")
        if any(s["correct"] * 100 < goal * s["total"] for s in (development, check)):
            reasons.append("Accuracy target missed.")
        if max(check["meanMs"], check["p95Ms"]) > max_ms:
            reasons.append("Validation latency exceeded the limit.")
    if [traces.suite_stamp(t) for t in _read(project, baseline, validation)] != stamps:
        raise Problem("Inputs changed while training. Run again.")
    return dict(
        kind="local-classifier",
        baseline=baseline,
        independent=validation,
        goal=goal,
        maxMs=max_ms,
        diagnosis=diagnose(dev),
        grouped=grouped,
        cv=cv,
        history=history,
        chosen=chosen,
        model=model,
        development=development,
        validation=check,
        reasons=reasons,
        decision="keep_baseline" if not model else "blocked" if reasons else "review",
    )
