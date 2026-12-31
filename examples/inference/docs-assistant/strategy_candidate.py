"""Rebuild and verify the blocked lexical candidate for offline inspection only."""

import argparse
import json
from pathlib import Path

import strategy_run as study


def rebuild(path):
    import numpy as np

    report = json.loads((study.DATA / "report.json").read_text())
    if report["strategy"] != {"kind": "refit", "name": "lexical-0"}:
        raise ValueError("This reconstruction requires the lexical-only selection")
    rows, fresh, policy = study.inputs()
    train, _ = study.review.dataset()
    pairs = list(train) + [
        (r["prompt"], r["expected"]) for r in rows if r["response"] == r["expected"]
    ]
    weights = study.review.prior.lexical(
        [q for q, _ in pairs], study.review.h.targets(pairs, [])
    )
    predict = classifier(weights, policy)
    recorded = json.loads((study.DATA / "answers.json").read_text())["fresh-after"]
    for r in rows + fresh:
        if predict(r["prompt"]) != recorded.get(r["id"], r["expected"]):
            raise ValueError(f"Changed result on {r['id']}")
    with path.open("xb") as out:
        np.savez_compressed(out, **weights)


def classifier(weights, policy):
    score = study.review.prior.lookup(weights)
    return lambda q: policy(q, study.review.h.LABELS[score(q).argmax()])


def main():
    import numpy as np

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("--rebuild", action="store_true")
    parser.add_argument("--question")
    args = parser.parse_args()
    if args.rebuild:
        rebuild(args.archive)
    if args.question:
        with np.load(args.archive, allow_pickle=False) as archive:
            predict = classifier(dict(archive), study.inputs()[2])
        print(predict(args.question))


if __name__ == "__main__":
    main()
