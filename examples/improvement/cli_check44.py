"""One blind comparison of the incumbent, the P43 seed and the frozen candidate."""

import argparse
from pathlib import Path

from yoomi import benchmark, protected_search

from . import cli_check43, cli_fit44, cli_search44, cli_signals43
from . import cli_guard43 as study
from .assistant import training_cases
from .cli_discovery import _read, _save

NAMES = ("baseline", "seed", "selected")


def _inputs(folder, rows):
    cli_signals43._inputs(rows)
    data = cli_fit44.cases(folder)
    _, extra = cli_fit44.training(folder, data)
    prior = (
        study.requests(data)
        + training_cases(include_validation=False)["training"]
        + extra
    )
    if benchmark.separation(dict(previous=prior, acceptance=rows))["nearPairs"]:
        raise ValueError("An acceptance request overlaps a previous example.")
    return rows


def _active(rows, signals, plan):
    ids = set(cli_search44.eligible(signals, plan["sources"]))
    return [r for r in rows if r["id"] in ids]


def _routes(rows, plan, heads, doc):
    signals = cli_signals43.verify(rows, doc["primary"], rules=plan["seed"])
    scores = cli_fit44.checked(heads, _active(rows, signals, plan), doc["semantic"])
    pairs = [
        study.routing(protected_search.Policy(study.CONTRACT), signals),
        study.routing(cli_fit44.seed(plan["seed"]), signals),
        cli_search44.route(plan, signals, scores),
    ]
    return {k: p for k, (p, c) in zip(NAMES, pairs, strict=True)}, {
        k: c for k, (p, c) in zip(NAMES, pairs, strict=True)
    }


def _report(routes, costs, evidence):
    if any(set(x) != set(NAMES) for x in (routes, costs, evidence)):
        raise ValueError("Require all three arms.")

    def compare(arm):
        def subset(values):
            return dict(baseline=values[arm], selected=values["selected"])

        return cli_check43._report(subset(routes), subset(costs), subset(evidence))

    result = compare("baseline")
    relative = compare("seed")
    groups = {}
    for key, base in evidence["baseline"].items():
        group = base["group"]
        for name in NAMES:
            r = evidence[name][key]
            if (
                not group
                or r["group"] != group
                or r["source"] != base["source"]
                or r["expectedExit"] != base["expectedExit"]
                or (
                    r["passed"]
                    and (r["exitCode"] != r["expectedExit"] or r["stage"] != "passed")
                )
                or (
                    r["prediction"] != r["expected"]
                    and (r["exitCode"] is not None or r["stage"] != "routing")
                )
            ):
                raise ValueError("Inconsistent execution evidence.")
        groups.setdefault(group, []).append(key)
    slices = {
        g: dict(
            total=len(keys),
            **{name: sum(evidence[name][k]["passed"] for k in keys) for name in NAMES},
        )
        for g, keys in groups.items()
    }
    result.update(
        groups=slices,
        againstSeed=relative["paired"],
        seedCost=costs["seed"],
        changedFromSeed=relative["changed"],
    )
    if relative["paired"]["decision"] == "regression":
        result["disposition"] = "keep_baseline"
    return result


def _setup(folder, digest):
    plan = cli_search44.verify(folder, digest)["search"]
    heads = dict(combined=_read(folder / "heads.json")["combined"])
    return plan, heads


def check(folder, digest, **paths):
    plan, heads = _setup(folder, digest)
    with (folder / "acceptance.lock").open("x") as stream:
        stream.write(digest + "\n")
    from . import cli_acceptance44 as source

    rows = _inputs(folder, source.requests())
    primary = cli_signals43.collect(rows, rules=plan["seed"], **paths)
    active = _active(rows, primary["signals"], plan)
    doc = dict(
        primary=primary, semantic=cli_fit44.predict(paths["encoder"], heads, active)
    )
    routes, costs = _routes(rows, plan, heads, doc)
    _save(folder / "blind.json", dict(document=doc, routes=routes))
    evidence = {
        name: source.evaluate(dict(choices)) for name, choices in routes.items()
    }
    _save(folder / "evidence.json", evidence)
    _save(folder / "acceptance.json", _report(routes, costs, evidence))
    _save(folder / "receipt.json", cli_check43._receipt(folder, digest))
    return verify(folder, digest)


def verify(folder, digest):
    plan, heads = _setup(folder, digest)
    if (
        cli_check43._receipt(folder, digest) != _read(folder / "receipt.json")
        or (folder / "acceptance.lock").read_text().strip() != digest
    ):
        raise ValueError("Changed acceptance records.")
    from . import cli_acceptance44 as source

    rows = _inputs(folder, source.requests())
    blind = _read(folder / "blind.json")
    routes, costs = _routes(rows, plan, heads, blind["document"])
    report = _report(routes, costs, _read(folder / "evidence.json"))
    if routes != blind["routes"] or report != _read(folder / "acceptance.json"):
        raise ValueError("Changed acceptance result on replay.")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--folder", type=Path, required=True)
    parser.add_argument("--digest", required=True)
    commands = parser.add_subparsers(dest="mode", required=True)
    cli_fit44.model_args(commands.add_parser("check"))
    commands.add_parser("verify")
    params = vars(parser.parse_args())
    print((check if params.pop("mode") == "check" else verify)(**params))
