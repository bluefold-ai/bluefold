"""Select among trusted local agent builders, using development examples only."""

from bluefold.auto_improve import LABEL
from bluefold.engine import Problem

from .improvement import Goal, Measurement, Search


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

    search = Search(
        Measurement({r["id"]: r["id"] not in failed for r in rows}),
        goal=Goal(target=goal),
        budget=budget,
    )
    history = []
    winner, answers, choice = None, {}, None
    fixed = []
    for kind in order:
        for name, build in strategies.get(kind, {}).items():
            if search.stop:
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
            trial = search.consider(
                f"{kind}/{name}",
                Measurement({r["id"]: outputs[r["id"]] == r["expected"] for r in rows}),
            )
            history.append(
                dict(
                    kind=kind,
                    name=name,
                    correct=trial["metrics"]["correct"],
                    fixed=trial["fixed"],
                    lost=trial["lost"],
                    accepted=trial["accepted"],
                )
            )
            if trial["accepted"]:
                winner, answers = predict, outputs
                choice = dict(kind=kind, name=name)
                fixed = trial["fixed"].copy()
            del predict
    result = search.finish()
    before = result["baseline"]["correct"]
    report = dict(
        firstPassCorrectOnFailures=overrides,
        strategy=choice,
        history=history,
        stop=result["stop"],
        before=before,
        development=dict(
            total=len(rows),
            correct=before + len(fixed),
            fixed=fixed,
            failed=sorted(failed.difference(fixed)),
            regressed=[],
        ),
    )
    return report, winner, answers
