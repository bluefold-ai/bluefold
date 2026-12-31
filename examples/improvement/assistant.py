"""Replay the recorded CLI Assistant search change without running a model."""

import argparse
import json
from pathlib import Path

from yoomi.improvement import Goal, Measurement, optimize

DATA = Path(__file__).resolve().parents[2] / "site/assets/cli-study.json"


def _measure(rows, version):
    outcomes = {}
    calls = 0
    for row in rows:
        if row["id"] in outcomes:
            raise ValueError("Duplicate question ID in the CLI Assistant recording")
        called = row[version + "Call"]
        if type(called) is not bool or (called and row[version] != row["model"]):
            raise ValueError("Inconsistent fallback record for " + row["id"])
        calls += called
        outcomes[row["id"]] = row[version] == row["expected"]
    return Measurement(outcomes, metrics={"calls": calls})


def assistant():
    """Score the recorded search revision on development, then on reserved questions."""
    study = json.loads(DATA.read_text(encoding="utf-8"))
    known = study["known"]

    def validate(_name):
        fresh = study["fresh"]
        prompts = {r["prompt"].strip().casefold() for r in known + fresh}
        if len(prompts) != len(known) + len(fresh):
            raise ValueError("Repeated question in the CLI Assistant recording")
        return _measure(fresh, "before"), _measure(fresh, "after")

    return optimize(
        _measure(known, "before"),
        {"revised-search": lambda: _measure(known, "after")},
        goal=Goal(metric="accuracy", target=100, max_increase_pct={"calls": 0}),
        budget=1,
        validate=validate,
    )


def _summary(label, before, result):
    after = result["metrics"]
    print(
        f"{label} ({before['total']} questions)  "
        f"{before['correct']} → {after['correct']} correct, "
        f"{before['calls']} → {after['calls']} model calls, "
        f"{len(result['fixed'])} fixed, {len(result['regressed'])} regressed"
    )


def desktop_cases():
    """Translate the public study to the desktop's recorded prediction format."""
    study = json.loads(DATA.read_text(encoding="utf-8"))

    def case(row):
        def reading(version):
            return dict(response=row[version], calls=int(row[version + "Call"]))

        return dict(
            id=row["id"],
            input=row["prompt"],
            expected=row["expected"],
            baseline=reading("before"),
            candidates={"revised-search": reading("after")},
        )

    return dict(
        protocol="cli-command-exact-v1",
        context={"task": "command routing", "language": "en"},
        methods=["revised-search"],
        metrics={"calls": "sum"},
        development=[case(row) for row in study["known"]],
        validation=[case(row) for row in study["fresh"]],
    )


def training_cases(*, include_validation=True):
    """Use the original study splits to train new text classifiers on CPU."""
    root = Path(__file__).resolve().parents[1] / "inference/docs-assistant/model-study"

    def read(name):
        return json.loads((root / f"{name}.json").read_text(encoding="utf-8"))

    def pairs(name):
        return [
            dict(id=f"{name}-{i}", input=text, expected=label)
            for i, (text, label) in enumerate(read(name), 1)
        ]

    return dict(
        protocol="cli-classifier-v1",
        context={"task": "command routing", "language": "en"},
        baseline={"unit": "word", "ngram": 1, "maxFeatures": 512},
        candidates=[
            dict(
                name="word-2-512",
                config={"unit": "word", "ngram": 2, "maxFeatures": 512},
            )
        ],
        metrics={"features": "max"},
        training=pairs("practice"),
        development=[
            dict(id=r["id"], input=r["prompt"], expected=r["expected"])
            for r in read("development")
        ],
        validation=pairs("independent") if include_validation else [],
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument(
        "--desktop", action="store_true", help="Print importable JSON cases."
    )
    modes.add_argument(
        "--training",
        action="store_true",
        help="Print the training, development and validation splits for Train models.",
    )
    args = parser.parse_args()
    if args.desktop or args.training:
        print(
            json.dumps(training_cases() if args.training else desktop_cases(), indent=2)
        )
        return
    report = assistant()
    _summary("Development", report["baseline"], report["history"][0])
    if fresh := report.get("validation"):
        _summary("Held out", fresh["baseline"], fresh)
    print(" · ".join([report["decision"].upper(), *report["reasons"]]))


if __name__ == "__main__":
    main()
