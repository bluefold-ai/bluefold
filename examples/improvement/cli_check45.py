"""Record all three submissions before grading a fresh panel of task pairs."""

import argparse
import math
from pathlib import Path

from . import (
    cli_check43,
    cli_fit44,
    cli_frame45,
    cli_grade45,
    cli_routes45,
    cli_trial45,
)
from .cli_discovery import _read, _save


def _load(folder, digest):
    result = cli_trial45.verify(folder, digest)
    name = result["winner"]
    if name is None:
        raise ValueError("No model passed development. Keep the new tasks sealed.")
    return (
        _read(folder / "history.json")["conf"],
        _read(folder / "model.json")[name]["model"],
        result["arms"][name]["search"]["rules"],
    )


def _active(rows, previous, rules):
    labels = {r["source"] for r in rules}
    return [r for r in rows if previous[r["id"]] in labels]


def _routes(rows, configuration, doc):
    conf, model, rules = configuration
    routes, costs = cli_routes45.replay(conf, rows, doc["controls"])
    previous = routes["previous"]
    active = _active(rows, previous, rules)
    records = cli_frame45.checked(model, active, doc["predictions"])
    routes["selected"] = cli_trial45.classify(previous, records, rules)
    ms = math.fsum(r["ms"] for r in records.values())
    costs["selected"] = {
        **costs["previous"],
        "structured": len(records),
        "structuredMs": ms,
        "totalMs": costs["previous"]["totalMs"] + ms,
    }
    return routes, costs


def _inputs(folder):
    from . import cli_acceptance45 as source

    rows = source.requests()
    cli_trial45.dataset(folder, rows)
    return rows


def check(folder, digest, **paths):
    configuration = _load(folder, digest)
    with (folder / "acceptance.lock").open("x") as lock:
        lock.write(digest + "\n")
    rows = _inputs(folder)
    conf, model, rules = configuration
    controls = cli_routes45.collect(conf, rows, **paths)
    previous = cli_routes45.replay(conf, rows, controls)[0]["previous"]
    predictions = cli_frame45.predict(
        paths["encoder"], model, _active(rows, previous, rules)
    )
    doc = dict(controls=controls, predictions=predictions)
    routes, costs = _routes(rows, configuration, doc)
    _save(folder / "blind.json", dict(document=doc, routes=routes))
    from . import cli_acceptance45 as source

    evidence = {arm: source.evaluate(choices.copy()) for arm, choices in routes.items()}
    _save(folder / "evidence.json", evidence)
    _save(folder / "acceptance.json", cli_grade45.report(routes, costs, evidence))
    _save(folder / "receipt.json", cli_check43._receipt(folder, digest))
    return verify(folder, digest)


def verify(folder, digest):
    configuration = _load(folder, digest)
    if (
        cli_check43._receipt(folder, digest) != _read(folder / "receipt.json")
        or (folder / "acceptance.lock").read_text().strip() != digest
    ):
        raise ValueError("Changed acceptance evidence.")
    blind = _read(folder / "blind.json")
    routes, costs = _routes(_inputs(folder), configuration, blind["document"])
    report = cli_grade45.report(routes, costs, _read(folder / "evidence.json"))
    if routes != blind["routes"] or report != _read(folder / "acceptance.json"):
        raise ValueError("Independent result changed on replay.")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--folder", type=Path, required=True)
    parser.add_argument("--digest", required=True)
    sub = parser.add_subparsers(dest="mode", required=True)
    cli_fit44.model_args(sub.add_parser("check"))
    sub.add_parser("verify")
    params = vars(parser.parse_args())
    report = (check if params.pop("mode") == "check" else verify)(**params)
    print(report["decision"], report["scores"])
