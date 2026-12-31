"""Choose a CLI Assistant intervention on 600 development questions."""

import argparse
import hashlib
import json
from functools import partial
from pathlib import Path

import auto_run
import review_route as review
from continue_repair import checked, write

from yoomi import api
from yoomi.auto_improve import compile_policy, run

DATA = auto_run.DATA.parent / "strategy"
FRESH = "ed02b59becdc8c732f5abc1d945fcf0efc1e8c3febd58c180ff80edfe2ca818f"


def inputs():
    policy = compile_policy(
        json.loads((auto_run.DATA / "report.json").read_text())["policy"]
    )
    rows = auto_run.baseline()
    pairs = checked(auto_run.DATA / "fresh.json", auto_run.FRESH)
    answers = json.loads((auto_run.DATA / "answers.json").read_text())
    rows.extend(
        dict(id=f"AUTO-{i:02}", prompt=q, expected=y, response=a)
        for i, ((q, y), a) in enumerate(zip(pairs, answers, strict=True), 1)
    )
    for row in rows:
        row["response"] = policy(row["prompt"], row["response"])
    fresh = [
        dict(id=f"STRATEGY-{i:02}", prompt=q, expected=y)
        for i, (q, y) in enumerate(checked(DATA / "fresh.json", FRESH), 1)
    ]
    return rows, fresh, policy


def assistant(weights, policy):
    import numpy as np

    recording = json.loads((review.DATA / "selection.json").read_text())
    if hashlib.sha256(weights.read_bytes()).hexdigest() != recording["sha256"]:
        raise ValueError("Weights changed")
    with np.load(weights) as loaded:
        params = dict(loaded)
    runtime = review.h.load("qwen3", None)
    lex = review.prior.lookup(params)

    def first(q):
        return review.h.LABELS[lex(q).argmax()]

    def build(
        passing, *, threshold=0.4, blend=0, style="task", fit=False, augment=False
    ):
        local = params
        if fit:
            train, _ = review.dataset()
            pairs = list(train) + list(passing)
            if augment:
                pairs.extend(
                    (
                        " ".join(
                            w
                            for w in q.split()
                            if w.lower()
                            not in {"how", "do", "i", "the", "a", "can", "my"}
                        ),
                        y,
                    )
                    for q, y in passing
                )
            local = {
                **params,
                **review.prior.lexical(
                    [q for q, _ in pairs], review.h.targets(pairs, [])
                ),
            }
        predict = review.respond(
            dict(recording["spec"], v=blend),
            local,
            runtime,
            threshold=threshold,
            style=style,
        )
        return lambda q: policy(q, predict(q)[0])

    strategies = {
        "route": {
            **{
                f"threshold-{t}": partial(build, threshold=t)
                for t in (0, 0.1, 0.2, 0.3)
            },
            **{f"blend-{v}": partial(build, blend=v) for v in (0.5, 1, 2, 4)},
        },
        "prompt": {"remove-instruction": partial(build, style="raw")},
        "augment": {
            "drop-function-words": partial(build, fit=True, augment=True, threshold=0.1)
        },
        "refit": {
            f"lexical-{t}": partial(build, fit=True, threshold=t)
            for t in (0.4, 0.2, 0.1, 0)
        },
    }
    return build(()), first, strategies


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("project", type=Path)
    parser.add_argument("--weights", type=Path, required=True)
    args = parser.parse_args()
    rows, fresh, policy = inputs()
    args.project.mkdir(parents=True)
    api.import_agent_run(args.project, "auto-600", rows)
    predict, first, strategies = assistant(args.weights, policy)
    report = run(
        args.project,
        "auto-600",
        predict,
        fresh,
        strategies=strategies,
        first_pass=first,
        trials=14,
        prefix="strategy",
    )
    write(args.project / "report.json", report)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
