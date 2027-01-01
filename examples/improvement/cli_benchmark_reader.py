"""Export public CLI requests without answers or score an external assistant offline."""

import argparse
import json
from pathlib import Path

from yoomi import benchmark

from . import cli_benchmark as study
from . import cli_tasks, cli_workflows
from .cli_discovery import _read


def _cases():
    path = study._DATA / "development.json"
    study._check(path, _read(study._DATA / "protocol.json")["files"][path.name])
    return _read(path)


def _plan(routes):
    rows = (
        [{"id": r["id"], "input": r["input"]} for r in _cases()]
        + cli_tasks.requests()
        + cli_workflows.requests()
    )
    if routes is None:
        return rows, {}
    ids = {r["id"] for r in rows}
    retained, seen = {}, set()
    for r in routes:
        if not isinstance(r, dict) or not all(
            isinstance(r.get(k), str) and r[k].strip()
            for k in ("id", "baseline", "specialist")
        ):
            raise ValueError("Expected two local answers per request.")
        key = r["id"]
        if key not in ids or key in seen:
            raise ValueError("Unexpected or repeated local route.")
        seen.add(key)
        if r["baseline"] == r["specialist"]:
            retained[key] = r["baseline"]
    if seen != ids:
        raise ValueError("Incomplete local routes.")
    return rows, retained


def requests(routes=None):
    """Return only public requests needing review, without the local choices."""
    rows, retained = _plan(routes)
    return [r for r in rows if r["id"] not in retained]


def evaluate(predictions, routes=None):
    """Require all requested choices before grading. Never run a model's shell text."""
    rows, retained = _plan(routes)
    submissions = {}
    for r in predictions:
        if (
            not isinstance(r, dict)
            or not isinstance(r.get("id"), str)
            or not isinstance(r.get("prediction"), str)
            or not r["prediction"].strip()
            or r["id"] in submissions
        ):
            raise ValueError("Supply one text prediction per distinct ID.")
        submissions[r["id"]] = r["prediction"]
    ids = {r["id"] for r in rows}
    reviews = ids - retained.keys()
    if submissions.keys() not in (ids, reviews):
        raise ValueError(
            "Answer exactly the requested IDs or provide a complete replay."
        )
    # On a full replay the reader also saw agreements. Never change those answers.
    answers = {**submissions, **retained}
    lookup = {r["input"]: answers[r["id"]] for r in rows}
    if len(lookup) != len(rows):
        raise ValueError("Repeated public input.")
    cases = _cases()
    gold = {r["id"]: r["expected"] for r in cases}
    matched = benchmark.paired(cases, gold, {k: answers[k] for k in gold}, by=["kind"])

    def scores(report):
        return dict(
            total=report["total"], correct=report["after"], macro=report["macroAfter"]
        )

    return dict(
        mode="disagreement" if routes is not None else "full",
        submitted=len(submissions),
        lookups=dict(
            development=len(reviews.intersection(gold)),
            workflowSteps=len(reviews.difference(gold)),
        ),
        development=dict(
            scores(matched),
            kinds={k: scores(v) for k, v in matched["slices"]["kind"].items()},
        ),
        original=cli_tasks.run(lookup.__getitem__),
        added=cli_workflows.run(lookup.__getitem__),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--predictions",
        type=Path,
        help="JSON array of id and prediction entries. Omit to export requests.",
    )
    parser.add_argument(
        "--routes",
        type=Path,
        help="Request external decisions only on local disagreements.",
    )
    args = parser.parse_args()
    routes = _read(args.routes) if args.routes else None
    data = (
        evaluate(_read(args.predictions), routes)
        if args.predictions
        else requests(routes)
    )
    print(json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False))


if __name__ == "__main__":
    main()
