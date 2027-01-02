"""One independent paired check of a frozen policy, with no search feedback."""

import argparse
from pathlib import Path

from yoomi import benchmark
from yoomi import protected_search as guard

from . import cli_guard43 as study
from . import cli_search43, cli_signals43
from .assistant import training_cases
from .cli_discovery import _read, _save


def _inputs(folder, rows):
    prior = study.requests(study.cases(folder))
    training = [
        dict(id="fit/" + r["id"], input=r["input"])
        for r in training_cases(include_validation=False)["training"]
    ]
    for seen in (prior, training):
        if benchmark.separation(dict(previous=seen, acceptance=rows))["nearPairs"]:
            raise ValueError("A new task overlaps a prior request.")
    return rows


def _routes(folder, policy, rows, document):
    signals = cli_signals43.verify(
        _inputs(folder, rows), document, rules=policy.export()
    )
    before, base_cost = study.routing(guard.Policy(study.CONTRACT), signals)
    after, policy_cost = study.routing(policy, signals)
    return dict(baseline=before, selected=after), dict(
        baseline=base_cost, selected=policy_cost
    )


def _report(routes, costs, evidence):
    judged = {}
    gold = {}
    if set(evidence) != {"baseline", "selected"}:
        raise ValueError("Require both independent assessments.")
    for name, choices in routes.items():
        records = evidence[name]
        if records.keys() != choices.keys():
            raise ValueError("Missing or unexpected workflow IDs.")
        labels, workflows = {}, {}
        for key, answer in choices.items():
            row = records[key]
            expected = row["expected"]
            if (
                row["prediction"] != answer
                or expected not in study.CONTRACT.labels
                or expected != gold.setdefault(key, expected)
                or type(row["passed"]) is not bool
                or (row["passed"] and answer != expected)
            ):
                raise ValueError("Invalid or changed workflow verdict.")
            labels[key] = answer == expected
            workflows[key] = row["passed"]
        judged[name] = dict(
            answers=labels, workflows=workflows, cost=costs[name]["totalMs"]
        )
    cap = judged["baseline"]["cost"] * study.MAX_RATIO
    paired = guard.assess(**judged, max_cost=cap)
    before, after = routes["baseline"], routes["selected"]
    changed = sorted(k for k, v in before.items() if v != after[k])
    return dict(
        paired=paired,
        costs=costs,
        changed=changed,
        maxCost=cap,
        disposition="independent_gain"
        if paired["decision"] == "improved"
        else "keep_baseline",
        deployed=False,
    )


def _receipt(folder, digest):
    return dict(
        freeze=digest,
        artifacts={
            name: study.digest(folder / name)
            for name in (
                "acceptance.lock",
                "blind.json",
                "evidence.json",
                "acceptance.json",
            )
        },
    )


def check(folder, digest, **paths):
    result = cli_search43.verify(folder, digest)
    policy = guard.Policy.load(study.CONTRACT, result["search"]["rules"])
    # No acceptance inputs or targets enter the optimizer, even on replay.
    from . import cli_acceptance43 as source

    with (folder / "acceptance.lock").open("x") as stream:
        stream.write(digest + "\n")
    rows = _inputs(folder, source.requests())
    document = cli_signals43.collect(rows, **paths, rules=policy.export())
    routes, costs = _routes(folder, policy, rows, document)
    _save(folder / "blind.json", dict(document=document, routes=routes))
    # Both decision vectors are immutable before the first execution sees labels.
    evidence = {
        name: source.evaluate(dict(choices)) for name, choices in routes.items()
    }
    _save(folder / "evidence.json", evidence)
    _save(folder / "acceptance.json", _report(routes, costs, evidence))
    _save(folder / "receipt.json", _receipt(folder, digest))
    return verify(folder, digest)


def verify(folder, digest):
    result = cli_search43.verify(folder, digest)
    if (
        _read(folder / "receipt.json") != _receipt(folder, digest)
        or (folder / "acceptance.lock").read_text().strip() != digest
    ):
        raise ValueError("Changed independent assessment records.")
    policy = guard.Policy.load(study.CONTRACT, result["search"]["rules"])
    from . import cli_acceptance43 as source

    blind = _read(folder / "blind.json")
    routes, costs = _routes(folder, policy, source.requests(), blind["document"])
    report = _report(routes, costs, _read(folder / "evidence.json"))
    if routes != blind["routes"] or report != _read(folder / "acceptance.json"):
        raise ValueError("Replayed predictions or decisions have changed.")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--folder", type=Path, required=True)
    parser.add_argument("--digest", required=True)
    commands = parser.add_subparsers(dest="mode", required=True)
    study.model_args(commands.add_parser("check"))
    commands.add_parser("verify")
    params = vars(parser.parse_args())
    result = (check if params.pop("mode") == "check" else verify)(**params)
    print(result)
