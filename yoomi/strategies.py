"""Select among trusted local agent builders, using development examples only."""

from bluefold.auto_improve import LABEL
from bluefold.engine import Problem


def select(rows, strategies, first_pass, goal, budget):
    """Builders receive immutable pairs of passing inputs and labels, never validation data."""
    if (
        not isinstance(strategies, dict)
        or not strategies
        or set(strategies) - {"route", "prompt", "augment", "refit"}
    ):
        raise Problem("Supply route, prompt, augment or refit strategies.")
    for builders in strategies.values():
        if (
            not isinstance(builders, dict)
            or not builders
            or any(
                not isinstance(name, str) or not name.strip() or not callable(build)
                for name, build in builders.items()
            )
        ):
            raise Problem("Provide named strategy builders.")
    failed = {r["id"] for r in rows if r["response"] != r["expected"]}
    overrides = []
    if first_pass is not None:
        for r in rows:
            if r["id"] in failed and first_pass(r["prompt"]) == r["expected"]:
                overrides.append(r["id"])
    passing = tuple((r["prompt"], r["expected"]) for r in rows if r["id"] not in failed)
    sparse = any(
        sum(y == r["expected"] for _, y in passing) < 2
        for r in rows
        if r["id"] in failed
    )
    order = ["prompt", "route", "augment", "refit"]
    if overrides:
        order = ["route", "prompt", "augment", "refit"]
    elif sparse:
        order = ["augment", "prompt", "route", "refit"]
    history = []
    winner = None
    best = failed
    answers = {}
    choice = None
    total = len(rows)

    def enough():
        return 100 * (total - len(best)) >= goal * total

    for kind in order:
        for name, build in strategies.get(kind, {}).items():
            if enough() or len(history) >= budget:
                break
            predict = build(passing)
            if not callable(predict):
                raise Problem("A strategy must build a predictor.")
            outputs = {}
            for r in rows:
                answer = predict(r["prompt"])
                if not isinstance(answer, str) or not LABEL.fullmatch(answer.strip()):
                    raise Problem("Strategies must return a single short label.")
                outputs[r["id"]] = answer.strip()
            errors = {r["id"] for r in rows if outputs[r["id"]] != r["expected"]}
            keep = errors < best
            trial = dict(
                kind=kind,
                name=name,
                correct=total - len(errors),
                fixed=sorted(failed - errors),
                lost=sorted(errors - best),
                accepted=keep,
            )
            history.append(trial)
            if keep:
                winner, best, answers = predict, errors, outputs
                choice = dict(kind=kind, name=name)
    report = dict(
        firstPassCorrectOnFailures=overrides,
        strategy=choice,
        history=history,
        stop="goal"
        if enough()
        else "budget"
        if len(history) >= budget
        else "exhausted",
        before=total - len(failed),
        development=dict(
            total=total,
            correct=total - len(best),
            fixed=sorted(failed - best),
            failed=sorted(best),
            regressed=[],
        ),
    )
    return report, winner, answers
