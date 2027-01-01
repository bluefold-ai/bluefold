"""Checkpoint selection for training with a frozen development panel."""

import math
from collections.abc import Mapping
from copy import deepcopy


def _name(key):
    return isinstance(key, str) and key.strip()


def _finite(value):
    return type(value) in (int, float) and math.isfinite(value)


def run(
    initial,
    methods,
    evaluate,
    *,
    groups,
    max_steps=120,
    every=5,
    patience=4,
    monitor=None,
    protect=None,
    snapshot=deepcopy,
):
    """Return the retained state and its decision journal.

    Each named factory gets a private copy of the starting state. Its advance(n)
    must perform n additional steps, preserving optimizer state, and return
    (state, loss). evaluate(state) must cover the same held-out development
    IDs every time with Boolean outcomes. Keep acceptance data entirely separate.
    A group succeeds only if all of its cases pass. Optional monitor(state)
    numbers (for example training accuracy) have no vote in selection.

    Optional protect(state) returns Boolean outcomes for a separate set of
    previously correct cases. A failure vetoes the checkpoint. These cases
    contribute neither to development counts nor to the ranking.

    Budget is per method, patience is in checks. A lost case since the best
    safe checkpoint ends that trial, even on a net gain. The next method
    starts again from the original state. Use a custom snapshot for tensors
    that cannot be deep-copied.
    """
    if not all(type(n) is int and n > 0 for n in (max_steps, every, patience)):
        raise ValueError("Use positive integer step budgets, intervals and patience.")
    if (
        not isinstance(groups, Mapping)
        or not groups
        or not all(_name(k) and _name(v) for k, v in groups.items())
    ):
        raise ValueError("Assign every development case to a named group.")
    if (
        not isinstance(methods, Mapping)
        or not methods
        or not all(
            _name(k) and k != "initial" and callable(v) for k, v in methods.items()
        )
    ):
        raise ValueError("Supply named training factories.")
    groups = dict(groups)
    total = len(set(groups.values()))

    guard_ids = set()

    def check(state, method, step, loss, protected):
        flags = evaluate(state)
        if (
            not isinstance(flags, Mapping)
            or flags.keys() != groups.keys()
            or not all(type(v) is bool for v in flags.values())
        ):
            raise ValueError("Provide one Boolean outcome per development case.")
        passed = {k for k in groups if flags[k]}
        failed = {groups[k] for k in groups if k not in passed}
        guards = protect(state) if protect is not None else {}
        if not isinstance(guards, Mapping) or not all(
            _name(k) and type(v) is bool for k, v in guards.items()
        ):
            raise ValueError("Require Boolean guard outcomes.")
        if step == 0:
            if guards.keys() & groups.keys() or not all(guards.values()):
                raise ValueError("Protect only separate, previously correct cases.")
            guard_ids.update(guards)
        if guards.keys() != guard_ids:
            raise ValueError("Protection panel changed.")
        metrics = monitor(state) if monitor is not None else {}
        if not isinstance(metrics, Mapping) or not all(
            _name(k) and _finite(v) for k, v in metrics.items()
        ):
            raise ValueError("Require finite numeric observations.")
        return dict(
            method=method,
            step=step,
            loss=loss,
            passed=sorted(passed),
            lost=sorted(protected - passed),
            protectedLost=sorted(k for k in guards if not guards[k]),
            correct=len(passed),
            complete=total - len(failed),
            metrics=dict(metrics),
        )

    def rank(record):
        return record["complete"], record["correct"], -record["step"]

    retained = snapshot(initial)
    first = selected = check(retained, "initial", 0, None, set())
    trials = []
    for name, start in methods.items():
        advance = start(snapshot(initial))
        best = first
        stale = step = 0
        checks = []
        stop = "budget"
        while step < max_steps:
            n = min(every, max_steps - step)
            state, loss = advance(n)
            step += n
            if not _finite(loss):
                raise ValueError("Training returned a nonfinite loss.")
            record = check(state, name, step, loss, set(best["passed"]))
            checks.append(record)
            if record["lost"] or record["protectedLost"]:
                stop = "regression"
                break
            if rank(record) > rank(best):
                best = record
                stale = 0
                if rank(best) > rank(selected):
                    retained = snapshot(state)
                    selected = best
            else:
                stale += 1
                if stale >= patience:
                    stop = "plateau"
                    break
        trials.append(
            dict(
                method=name, stop=stop, steps=step, checks=checks, bestStep=best["step"]
            )
        )
    return retained, dict(
        decision="keep_initial" if selected is first else "improved",
        protected=sorted(guard_ids),
        initial=first,
        selected=selected,
        trials=trials,
        steps=sum(r["steps"] for r in trials),
        settings=dict(
            methods=list(methods), max_steps=max_steps, every=every, patience=patience
        ),
    )


def verify(report, groups):
    """Recompute decisions from recorded outcomes, without running a trainer."""

    def replay(trial):
        def start(_):
            records = iter(trial["checks"])

            def advance(_):
                row = next(records)
                return row, row["loss"]

            return advance

        return start

    try:
        methods = {t["method"]: replay(t) for t in report["trials"]}
        settings = report["settings"].copy()
        if settings.pop("methods") != list(methods):
            raise ValueError("Training method order changed.")

        def protect(row):
            lost = set(row["protectedLost"])
            return {k: k not in lost for k in report["protected"]}

        _, rebuilt = run(
            report["initial"],
            methods,
            lambda row: {k: k in row["passed"] for k in groups},
            groups=groups,
            monitor=lambda row: row["metrics"],
            protect=protect,
            **settings,
        )
        if any(report[k] != v for k, v in rebuilt.items()):
            raise ValueError("Checkpoint decisions do not match the recorded outcomes.")
    except (AttributeError, KeyError, TypeError, StopIteration) as exc:
        raise ValueError("Invalid checkpoint journal.") from exc
