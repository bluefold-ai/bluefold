"""Learn from single-field contrasts, preserving correct P28 and P44 routes."""

import argparse
import math
import shutil
from pathlib import Path

from yoomi import protected_search as guard
from yoomi import structured_intent as frames

from . import (
    cli_acceptance44,
    cli_fit44,
    cli_search44,
    cli_synthesis45,
)
from . import cli_frame45 as training
from . import cli_guard43 as study
from . import cli_routes45 as routes
from .cli_discovery import _read, _save

MARGINS = (0.04, 0.08, 0.12, 0.16, 0.20, 0.24, 0.28, 0.32, 0.40)
ARMS = ("templates", "enriched")
ARTIFACTS = ("plan.json", "ledger.json", "search.json", "search.lock")


def dataset(folder, blind=None):
    data = training.panels(folder)
    extra = cli_synthesis45.verify(folder, _read(folder / "synthesis.json"))
    parts = training.split(extra)
    training.validate(data, parts, _read(folder / "teacher.json")["examples"], blind)
    return data, parts


def collect(folder, previous, synthesis, **paths):
    archive = routes.archive(previous)
    folder.mkdir(parents=True, exist_ok=False)
    _save(folder / "history.json", archive)
    for name in ("signals", "measurements", "teacher"):
        filename = name + ".json"
        shutil.copyfile(previous / filename, folder / filename)
    shutil.copyfile(synthesis, folder / "synthesis.json")
    data, parts = dataset(folder)
    probe = training.clean(parts["probe"])
    _save(folder / "probe.json", routes.collect(archive["conf"], probe, **paths))
    fit(folder, paths["encoder"])


def fit(folder, encoder):
    data, parts = dataset(folder)
    rows = study.requests(data) + training.clean(parts["probe"])
    heads, scores = {}, {}
    for name in ARMS:
        arm = training.split() if name == "templates" else parts
        heads[name] = training.fit(encoder, arm, data)
        scores[name] = training.predict(encoder, heads[name]["model"], rows)
        print(name, "paired fit and predictions complete", flush=True)
    _save(folder / "model.json", heads)
    _save(folder / "predictions.json", scores)


def plan(folder):
    here = Path(__file__).parent
    files = {}
    for path in [
        Path(frames.__file__),
        Path(guard.__file__),
        Path(__file__),
        *(
            here / name
            for name in (
                "cli_acceptance43.py",
                "cli_acceptance44.py",
                "cli_acceptance45.py",
                "cli_contrasts45.py",
                "cli_frame45.py",
                "cli_synthesis45.py",
                "cli_check45.py",
                "cli_grade45.py",
                "cli_routes45.py",
                "cli_guard43.py",
                "cli_ledger43.py",
                "cli_teach44.py",
                "cli_check44.py",
                "cli_search44.py",
                "cli_fit44.py",
                "cli_signals43.py",
                "cli_cues44.py",
                "cli_tasks.py",
                "cli_workflows.py",
                "cli_discovery.py",
                "cli_replication.py",
                "cli_benchmark.py",
                "cli_metric_execution.py",
                "cli_reflector.py",
                "cli_review_trial.py",
                "assistant.py",
                "semantic_encoder.py",
                "../inference/docs-assistant/commands.txt",
                "cli-benchmark/development.json",
                "cli-benchmark/protocol.json",
                "cli-benchmark/workflows.json",
                "cli-task-check.json",
            )
        ),
        *(
            folder / (k + ".json")
            for k in (
                "history",
                "signals",
                "teacher",
                "measurements",
                "synthesis",
                "probe",
                "model",
                "predictions",
            )
        ),
    ]:
        files[path.name] = study.digest(path)
    return dict(
        files=files,
        previousFreeze=routes.FREEZE,
        labels=list(training.LABELS),
        goal=study.CONTRACT.goal,
        format=study.CONTRACT.output_format,
        maxRatio=study.MAX_RATIO,
        maxRules=study.MAX_RULES,
        margins=list(MARGINS),
        selection="Protect correct P28 and P44 outcomes. Rank eligible arms by complete probe pairs, all complete groups, individual passes and lower time.",
        acceptance="More complete new pairs than P28 within 110% of its cost, no individual losses vs P28 or P44.",
    )


def partitions(data, parts):
    groups = {
        f"{p}/{r['task']}": r["task"] for p in cli_search44.PANELS for r in data[p]
    }
    groups.update({r["id"]: r["id"] for p in ("prior", "retired") for r in data[p]})
    groups.update({r["id"]: r["pair"] for r in parts["probe"]})
    return groups


def classify(previous, records, rules):
    table = {(x["source"], x["target"]): x["threshold"] for x in rules}
    active = {a for a, b in table}
    return {
        k: frames.apply(v, records[k]["structured"], table) if v in active else v
        for k, v in previous.items()
    }


def optimize(folder, records=None):
    data, parts = dataset(folder)
    probe = training.clean(parts["probe"])
    rows = study.requests(data) + probe
    heads = _read(folder / "model.json")
    predictions = _read(folder / "predictions.json")
    controls, costs = routes.details(folder, probe)
    incumbent = controls["previous"]
    expected = {
        r["id"]: r["expected"] for r in [*sum(data.values(), []), *parts["probe"]]
    }
    groups = partitions(data, parts)
    # The former acceptance goals are now available for development. Only the
    # declared action can pass, and each declared action must still work.
    answers = {r["id"]: r["expected"] for r in data["retired"]}
    old = cli_acceptance44.evaluate(answers) if records is None else records["retired"]
    if old.keys() != answers.keys() or any(
        x["expected"] != answers[k]
        or x["prediction"] != answers[k]
        or x["passed"] is not True
        or x["exitCode"] != x["expectedExit"]
        or x["stage"] != "passed"
        for k, x in old.items()
    ):
        raise ValueError("Former CLI evidence changed.")
    ledger = cli_search44.Workflows(
        data, None if records is None else records["historical"]
    )

    def observe(predictions, ms):
        value = ledger.measure(predictions, ms)
        value["workflows"].update({k: value["answers"][k] for k in old})
        for r in parts["probe"]:
            k = r["id"]
            value["answers"][k] = value["workflows"][k] = predictions[k] == expected[k]
        return value

    cap = costs["baseline"] * study.MAX_RATIO
    judgments = {arm: observe(control, costs[arm]) for arm, control in controls.items()}

    def compare(arm):
        signals = training.checked(heads[arm]["model"], rows, predictions[arm])

        def evaluate(predictions, active):
            ms = math.fsum(
                r["ms"] for k, r in signals.items() if incumbent[k] in active
            )
            return observe(predictions, costs["previous"] + ms)

        result = frames.calibrate(
            controls["baseline"],
            incumbent,
            {k: r["structured"] for k, r in signals.items()},
            expected,
            set(expected) - {r["id"] for r in data["legacy"]},
            evaluate,
            groups,
            margins=MARGINS,
            cap=cap,
            max_rules=study.MAX_RULES,
        )
        rules = result["rules"]
        active = {x["source"] for x in rules}
        selected = classify(incumbent, signals, rules)
        observed = evaluate(selected, active)
        versus = {
            name: guard.assess(j, observed, groups=groups, max_cost=cap)
            for name, j in judgments.items()
        }
        if versus["previous"] != result["comparedToPrevious"]:
            raise ValueError("The deployed route would not reproduce the experiment.")
        safe = not result["unrecovered"] and all(
            v["decision"] == "improved" for v in versus.values()
        )
        summaries = {}
        for name, measurement in {**judgments, "selected": observed}.items():
            profile = cli_search44.profile(data, measurement)
            passed = measurement["workflows"]
            profile["real"] = sum(
                v for k, v in passed.items() if not k.startswith("pair-")
            )
            profile["pairs"] = {
                a: sum(
                    all(passed[r["id"]] for r in parts["probe"] if r["pair"] == pair)
                    for pair in {r["pair"] for r in parts["probe"] if r["axis"] == a}
                )
                for a in frames.ROLES
            }
            summaries[name] = profile
        return dict(
            search=result,
            eligible=safe,
            comparisons=versus,
            profiles=summaries,
            trainingPairs=len(
                (training.split() if arm == "templates" else parts)["practice"]
            )
            // 2,
            probePairs=len(probe) // 2,
            calls=sum(v in active for v in incumbent.values()),
            diagnostics=training.diagnostics(parts["probe"], signals),
        )

    reports = {k: compare(k) for k in ARMS}

    def rank(name):
        report = reports[name]
        summary = report["comparisons"]["baseline"]["selected"]
        return (
            report["eligible"],
            sum(report["profiles"]["selected"]["pairs"].values()),
            summary["complete"],
            summary["workflows"],
            -summary["cost"],
        )

    winner = max(ARMS, key=rank)
    return dict(
        arms=reports, winner=winner if reports[winner]["eligible"] else None
    ), dict(retired=old, historical=ledger.finish())


def freeze(folder):
    with (folder / "search.lock").open("x") as stream:
        stream.write(study.digest(folder / "predictions.json") + "\n")
    initial = plan(folder)
    _save(folder / "plan.json", initial)
    result, ledger = optimize(folder)
    if plan(folder) != initial:
        raise ValueError("Experiment changed during calibration.")
    _save(folder / "search.json", result)
    _save(folder / "ledger.json", ledger)
    _save(folder / "frozen.json", {k: study.digest(folder / k) for k in ARTIFACTS})
    return study.digest(folder / "frozen.json")


def verify(folder, digest):
    if study.digest(folder / "frozen.json") != digest:
        raise ValueError("Use the original freeze digest.")
    if _read(folder / "frozen.json") != {
        k: study.digest(folder / k) for k in ARTIFACTS
    } or _read(folder / "plan.json") != plan(folder):
        raise ValueError("Changed protected experiment.")
    ledger = _read(folder / "ledger.json")
    result, replay = optimize(folder, ledger)
    if result != _read(folder / "search.json") or replay != ledger:
        raise ValueError("Protected calibration changed on replay.")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("folder", "previous", "synthesis"):
        parser.add_argument("--" + name, type=Path, required=True)
    cli_fit44.model_args(parser)
    args = vars(parser.parse_args())
    collect(**args)
    digest = freeze(args["folder"])
    print("Freeze SHA-256", digest, flush=True)
    print("Selected", verify(args["folder"], digest)["winner"])
