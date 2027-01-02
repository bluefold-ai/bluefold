"""Compare exhaustive and staged local fits without opening validation cases."""

import argparse
import json
from pathlib import Path
from statistics import median
from time import perf_counter, process_time

from yoomi import experiment, text_trainer
from yoomi.study import Study

from .assistant import training_cases

_CONFIGS = [
    ("word", 2, 512),
    ("word", 1, 1024),
    ("word", 1, 2048),
    ("word", 2, 2048),
    ("char", 2, 512),
    ("char", 3, 512),
    ("char", 4, 1024),
    ("char", 5, 2048),
]


def _measure(data, cases, staged):
    calls = 0

    def fit(config):
        model = text_trainer.train(data["training"], config)

        def predict(text):
            nonlocal calls
            calls += 1
            return model(text)["response"]

        return predict

    methods = {
        f"{unit}-{n}-{size}": lambda u=unit, k=n, s=size: fit(
            dict(unit=u, ngram=k, maxFeatures=s)
        )
        for unit, n, size in _CONFIGS
    }
    study = (
        Study(area="training", controls=(("run", "run", True), ("watch", "run", False)))
        if staged
        else None
    )
    start, cpu = perf_counter(), process_time()
    report = experiment.run(
        fit(data["baseline"]),
        methods,
        development=cases,
        budget=len(methods),
        study=study,
    )
    elapsed, work = perf_counter() - start, process_time() - cpu
    if staged and report["study"]["efficiency"]["predictions"] != calls:
        raise ValueError("Pilot accounting disagrees with observed calls.")
    return dict(
        selected=report["selected"],
        decision=report["decision"],
        before=report["baseline"]["correct"],
        after=len(cases) - len(report["progress"]["development"]["failed"]),
        predictions=calls,
        wallSeconds=elapsed,
        cpuSeconds=work,
        fullChecks=[r["name"] for r in report["history"]],
    )


def compare(pairs=5):
    if pairs < 1:
        raise ValueError("Run at least one pair.")
    data = training_cases(include_validation=False)
    cases = [experiment.Case(**r) for r in data["development"]]
    arms = {"full": [], "pilot": []}
    for index in range(pairs):
        for name in ("full", "pilot") if index % 2 == 0 else ("pilot", "full"):
            arms[name].append(_measure(data, cases, name == "pilot"))
        for key in ("selected", "decision", "before", "after"):
            if arms["full"][-1][key] != arms["pilot"][-1][key]:
                raise ValueError(f"The staged result diverged on {key}.")
    return dict(
        mode="Paired training and development checks only, including baseline fit. No independent check.",
        training=len(data["training"]),
        development=len(cases),
        candidates=len(_CONFIGS),
        medians={
            name: {
                k: median(r[k] for r in rows)
                for k in ("predictions", "wallSeconds", "cpuSeconds")
            }
            for name, rows in arms.items()
        },
        runs=arms,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pairs", type=int, default=5)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    text = json.dumps(compare(args.pairs), indent=2)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(text + "\n", encoding="utf-8")
    else:
        print(text)
