"""Calibrate semantic delegation against CLI workflows and protect each gain."""

import argparse
import math
from pathlib import Path

from yoomi import intent_learning as intent
from yoomi import protected_search as guard

from . import cli_acceptance43, cli_fit44, cli_ledger43, cli_search43
from . import cli_guard43 as study
from .cli_discovery import _read, _save

MARGINS = (0.03, 0.06, 0.10, 0.15, 0.20, 0.30)
PANELS = ("original", "replica")


def identity(folder):
    base = cli_search43._identity(folder)
    here = Path(__file__).parent
    for p in [
        Path(intent.__file__),
        Path(__file__),
        *(
            here / f
            for f in (
                "cli_search43.py",
                "cli_teach44.py",
                "cli_cues44.py",
                "cli_fit44.py",
                "cli_check44.py",
                "cli_acceptance44.py",
                "semantic_encoder.py",
                "assistant.py",
                "cli_benchmark_reader.py",
                "../inference/docs-assistant/commands.txt",
            )
        ),
        *(folder / f for f in ("scores.json", "heads.json", "teacher.json")),
    ]:
        base["files"][p.name] = study.digest(p)
    base["acceptance"] = (
        "One blind CLI execution per arm. Protect P28 and P43, require strict gains "
        "over P28 in workflows or equal workflows at lower cost, within 110% of P28."
    )
    return dict(
        base,
        seed="Frozen eight-rule P43. maxRules applies to additional semantic decisions.",
        margins=list(MARGINS),
        treatment="combined",
        training="practice + public legacy + screened generated pairs",
        selection="Protect P28 and P43 on 1538 decisions and 88 workflows. Charge everything against P28. Require two corrected non-fit decisions per rule. Prefer stricter thresholds on ties.",
    )


def eligible(signals, sources):
    active = {p for values in sources.values() for p in values}
    return [k for k, v in signals.items() if v["primary"] in active]


def costs(seed_cost, scores, ids):
    extra = math.fsum(scores[k]["ms"] for k in ids)
    return {
        **seed_cost,
        "semantic": len(ids),
        "semanticMs": extra,
        "totalMs": seed_cost["totalMs"] + extra,
    }


def route(plan, signals, scores):
    """Preserve the seed unless the proposed change clears both gates."""
    policy = intent.Policy(
        study.CONTRACT,
        tuple(plan["rules"].items()),
        frozenset(tuple(row) for row in plan["blocked"]),
    )
    fallback, seed_cost = study.routing(cli_fit44.seed(plan["seed"]), signals)
    active = eligible(signals, plan["sources"])
    for key in active:
        primary = signals[key]["primary"]
        decision = policy.apply(primary, **scores[key]["combined"])
        if decision != primary and primary in plan["sources"].get(decision, []):
            fallback[key] = decision
    return fallback, costs(seed_cost, scores, active)


class Workflows:
    """Reuse only executions with the same arguments, fixture and command."""

    def __init__(self, data, records):
        self.data = data
        self.ledger = cli_ledger43.Ledger(
            None if records is None else records["ledger"]
        )
        self.cache = {}
        # An incorrect command always fails at the routing stage. Run and
        # verify each allowed action once on the retired P43 fixtures.
        expected = {r["id"]: r["expected"] for r in data["prior"]}
        self.prior = (
            cli_acceptance43.evaluate(expected) if records is None else records["prior"]
        )
        if self.prior.keys() != expected.keys() or any(
            r["expected"] != expected[k]
            or r["prediction"] != expected[k]
            or r["passed"] is not True
            or r["exitCode"] != r["expectedExit"]
            or r["stage"] != "passed"
            for k, r in self.prior.items()
        ):
            raise ValueError("A former acceptance action no longer reproduces.")

    def measure(self, choices, cost):
        answers = {
            r["id"]: choices[r["id"]] == r["expected"]
            for panel in self.data.values()
            for r in panel
        }
        workflows = {k: answers[k] for k in self.prior}
        for panel in PANELS:
            steps = {
                r["id"].split("/", 1)[1]: choices[r["id"]] for r in self.data[panel]
            }
            key = (panel, tuple(steps.values()))
            if key not in self.cache:
                self.cache[key] = self.ledger.evaluate(panel, steps)
            workflows.update({f"{panel}/{k}": v for k, v in self.cache[key].items()})
        return dict(answers=answers, workflows=workflows, cost=cost)

    def finish(self):
        return dict(prior=self.prior, ledger=self.ledger.finish())


def profile(data, measured):
    wf = measured["workflows"]
    passed = {
        p: {k.split("/", 1)[1] for k, v in wf.items() if v and k.startswith(p + "/")}
        for p in PANELS
    }
    return dict(
        correct={
            p: sum(measured["answers"][r["id"]] for r in rows)
            for p, rows in data.items()
        },
        passed={p: len(v) for p, v in passed.items()},
        both=len(passed["original"] & passed["replica"]),
        prior=sum(wf[r["id"]] for r in data["prior"]),
    )


def optimize(folder, records=None):
    data = cli_fit44.cases(folder)
    rows = study.requests(data)
    signals, seed = cli_fit44.reference(folder, rows)
    train, extra = cli_fit44.training(folder, data)
    heads = _read(folder / "heads.json")
    if set(heads) != set(cli_fit44.ARMS):
        raise ValueError("Require all four heads.")
    scores = cli_fit44.checked(heads, rows, _read(folder / "scores.json"))
    groups = {f"{p}/{r['task']}": r["task"] for p in PANELS for r in data[p]}
    groups.update({r["id"]: r["id"] for r in data["prior"]})
    protected = Workflows(data, records)
    primary, before = study.routing(guard.Policy(study.CONTRACT), signals)
    original, seed_cost = study.routing(seed, signals)
    baseline = protected.measure(primary, before["totalMs"])
    incumbent = protected.measure(original, seed_cost["totalMs"])
    if (
        guard.assess(
            baseline,
            incumbent,
            groups=groups,
            max_cost=before["totalMs"] * study.MAX_RATIO,
        )["decision"]
        != "improved"
    ):
        raise ValueError("P43 failed to reproduce its protected development gains.")
    expected = {r["id"]: r["expected"] for panel in data.values() for r in panel}
    proposed = {k: v["combined"]["label"] for k, v in scores.items()}
    blocked = intent.vetoes(primary, proposed, expected)
    # Eligible sources are historical confusions, never request IDs or phrases.
    sources = {
        label: sorted(
            {
                primary[k]
                for k, v in expected.items()
                if v == label
                and primary[k] != label
                and (primary[k], label) not in blocked
            }
        )
        for label in study.CONTRACT.labels
    }
    by_label = {k: {} for k in study.CONTRACT.labels}
    for k, v in scores.items():
        pred = v["combined"]
        if primary[k] in sources[pred["label"]]:
            by_label[pred["label"]][k] = pred["margin"]

    def evaluate(policy):
        if not policy.rules:
            return incumbent
        predictions = original.copy()
        for label, threshold in policy.rules:
            predictions.update(
                {k: label for k, x in by_label[label].items() if x >= threshold}
            )
        active = eligible(signals, {k: sources[k] for k, _ in policy.rules})
        return protected.measure(
            predictions, costs(seed_cost, scores, active)["totalMs"]
        )

    result = intent.calibrate(
        study.CONTRACT,
        evaluate,
        groups=groups,
        max_rules=study.MAX_RULES,
        max_ratio=study.MAX_RATIO,
        reference_cost=before["totalMs"],
        margins=MARGINS,
        blocked=blocked,
        support={r["id"] for p, panel in data.items() if p != "legacy" for r in panel},
    )
    result.update(seed=seed.export(), sources={k: sources[k] for k in result["rules"]})
    chosen, after = route(result, signals, scores)
    selected = protected.measure(chosen, after["totalMs"])
    check = guard.assess(incumbent, selected, groups=groups, max_cost=result["maxCost"])
    if check != {k: result[k] for k in check} or (
        result["rules"] and check["decision"] != "improved"
    ):
        raise ValueError("The protected delegation did not reproduce.")
    overall = guard.assess(
        baseline, selected, groups=groups, max_cost=result["maxCost"]
    )
    if overall["decision"] != "improved":
        raise ValueError("The candidate does not improve over P28.")
    diagnostics = {}
    for name in cli_fit44.ARMS:
        raw = {k: v[name]["label"] for k, v in scores.items()}
        observed = protected.measure(raw, 0)
        # Raw heads are accuracy diagnostics only, outside selection.
        diagnostics[name] = profile(data, observed)
    return dict(
        search=result,
        overall=overall,
        seed=profile(data, incumbent),
        baseline=profile(data, baseline),
        selected=profile(data, selected),
        costs=dict(baseline=before, seed=seed_cost, selected=after),
        training=len(train),
        generated=len(extra),
        raw=diagnostics,
        changed={
            k: dict(before=primary[k], after=v)
            for k, v in chosen.items()
            if primary[k] != v
        },
    ), protected.finish()


def search(folder):
    with (folder / "search.lock").open("x") as stream:
        stream.write(study.digest(folder / "scores.json") + "\n")
    plan = identity(folder)
    _save(folder / "plan.json", plan)
    result, records = optimize(folder)
    if identity(folder) != plan:
        raise ValueError("Changed experiment during search.")
    _save(folder / "search.json", result)
    _save(folder / "ledger.json", records)
    _save(
        folder / "frozen.json",
        {
            k: study.digest(folder / k)
            for k in ("plan.json", "search.lock", "search.json", "ledger.json")
        },
    )
    return study.digest(folder / "frozen.json")


def verify(folder, digest):
    if study.digest(folder / "frozen.json") != digest:
        raise ValueError("Use the original freeze digest.")
    files = _read(folder / "frozen.json")
    if (
        set(files) != {"plan.json", "search.lock", "search.json", "ledger.json"}
        or any(study.digest(folder / k) != v for k, v in files.items())
        or identity(folder) != _read(folder / "plan.json")
    ):
        raise ValueError("Frozen experiment changed.")
    records = _read(folder / "ledger.json")
    result, replay = optimize(folder, records)
    if result != _read(folder / "search.json") or replay != records:
        raise ValueError("Search or evidence changed on replay.")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--folder", type=Path, required=True)
    args = parser.parse_args()
    digest = search(args.folder)
    print("Freeze SHA-256", digest, flush=True)
    print(verify(args.folder, digest)["selected"])
