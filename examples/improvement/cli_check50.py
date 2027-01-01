"""Run P46–P50 on the CLI Assistant, lock selection and replay one submission."""

import argparse
import math
from pathlib import Path

from yoomi import post_training

from . import (
    cli_check43,
    cli_check45,
    cli_fit44,
    cli_frame45,
    cli_grade45,
    cli_routes45,
)
from . import cli_joint50 as joint
from . import cli_student48 as student
from . import cli_teacher46 as teacher
from . import cli_training49 as train
from .cli_discovery import _read, _save

FRESH = "0a37a7b907aa9940935d04ac75d08f0f3f43416e5717760bbe255379c44f37a5"


def _inputs(folder):
    if student.checksum(Path(__file__).with_name("cli_acceptance50.py")) != FRESH:
        raise ValueError("The independent task source changed.")
    from . import cli_acceptance50 as source

    rows = source.requests()
    train.data(folder, rows)
    return rows


def _controls(rows, config, paths):
    conf, head, rules = config
    controls = cli_routes45.collect(conf, rows, **paths)
    previous = cli_routes45.replay(conf, rows, controls)[0]["previous"]
    active = cli_check45._active(rows, previous, rules)
    predictions = cli_frame45.predict(paths["encoder"], head, active)
    return dict(controls=controls, predictions=predictions)


def _active(rows, primary, policy):
    if policy["mode"] == "direct":
        return rows
    active = {r["source"] for r in policy["rules"]}
    return [r for r in rows if primary[r["id"]] in active]


def _predict(folder, rows, policy, config, student_path, paths):
    import mlx.core as mx

    doc = _controls(rows, config, paths)
    baseline = cli_check45._routes(rows, config, doc)[0]["baseline"]
    selected = policy["model"]
    kind, stage = selected.split("-")
    net = student.Student(student_path, docs=kind == "docs")

    def run(items, arm):
        adapter = (
            None
            if arm == "base"
            else mx.load(str(folder / f"{kind}-{arm}.safetensors"))
        )
        if adapter is not None:
            mx.eval(adapter)
        return net.record(items, adapter=adapter)[0] if items else None

    # The actual policy only invokes its student on active requests. Diagnostic
    # models run separately and cannot change this decision or its timing.
    live = run(_active(rows, baseline, policy), stage)
    shadow = {arm: run(rows, arm) for arm in train.STAGES}
    net = None
    teachers = {
        c: teacher.collect(rows, paths["server"], paths["model"], docs=c == "docs")
        for c in train.CONTEXTS
    }
    return dict(controls=doc, live=live, shadow=shadow, teachers=teachers)


def _routes(rows, policy, config, doc):
    old, costs = cli_check45._routes(rows, config, doc["controls"])
    baseline = old["baseline"]
    primary = {
        k: dict(
            label=v,
            ms=doc["controls"]["controls"]["primary"]["signals"][k]["primaryMs"],
        )
        for k, v in baseline.items()
    }
    kind = policy["model"].split("-")[0]

    def decoded(d, items):
        if not items and d is None:
            return {}
        records = train.check_record(d, items, kind)
        return {k: train.top(r["scores"], r["ms"]) for k, r in records.items()}

    secondary = decoded(doc["live"], _active(rows, baseline, policy))
    chosen = post_training.apply(policy, primary, secondary)
    routes = dict(
        baseline=baseline,
        previous=old["selected"],
        selected={k: r["label"] for k, r in chosen.items()},
    )
    budget = dict(
        baseline=costs["baseline"],
        previous=costs["selected"],
        selected=dict(
            student=len(secondary), totalMs=math.fsum(r["ms"] for r in chosen.values())
        ),
    )
    shadow = {key: decoded(doc["shadow"][key], rows) for key in train.STAGES}
    for context in train.CONTEXTS:
        t = doc["teachers"][context]
        if t["modelSHA256"] != teacher.LARGE or t["docs"] is not (context == "docs"):
            raise ValueError("Changed reference teacher.")
        shadow["teacher-" + context] = teacher.verify(t, rows)
    return routes, budget, shadow


def _grade(routes, costs, shadow, evidence):
    primary = {k: evidence[k] for k in cli_grade45.ARMS}
    result = cli_grade45.report(routes, costs, primary)
    # A fixed input has one allowed action. Reuse one execution of that
    # action per fixture for all standalone comparisons. All others fail.
    records = evidence["reference"]
    if records.keys() != routes["baseline"].keys():
        raise ValueError("Reference evidence must cover the full panel.")
    expected = {}
    groups = {}
    for k, r in records.items():
        cli_grade45._validate(r, r["expected"], student.LABELS)
        if not r["passed"] or any(
            r[f] != primary["baseline"][k][f]
            for f in ("source", "expected", "expectedExit", "axis", "group")
        ):
            raise ValueError("The reference action did not pass its declared fixture.")
        expected[k] = r["expected"]
        groups[k] = r["group"]
    result["standalone"] = {
        name: post_training.compare(expected, groups, arm, shadow["base"])
        for name, arm in shadow.items()
    }
    return result


def check(folder, digest, student_path, **paths):
    policy, config = joint.verify(folder, digest)
    if policy["mode"] == "baseline":
        raise ValueError("No development winner. Leave the new panel sealed.")
    with (folder / "acceptance.lock").open("x") as lock:
        lock.write(digest + "\n")
    rows = _inputs(folder)
    doc = _predict(folder, rows, policy, config, student_path, paths)
    routes, costs, shadow = _routes(rows, policy, config, doc)
    _save(folder / "blind.json", dict(document=doc, routes=routes))
    from . import cli_acceptance50 as source

    evidence = {k: source.evaluate(v.copy()) for k, v in routes.items()}
    evidence["reference"] = source.evaluate(
        {k: r["expected"] for k, r in evidence["baseline"].items()}
    )
    _save(folder / "evidence.json", evidence)
    _save(folder / "acceptance.json", _grade(routes, costs, shadow, evidence))
    _save(folder / "receipt.json", cli_check43._receipt(folder, digest))
    return verify(folder, digest)


def verify(folder, digest):
    policy, config = joint.verify(folder, digest)
    if (
        cli_check43._receipt(folder, digest) != _read(folder / "receipt.json")
        or (folder / "acceptance.lock").read_text().strip() != digest
    ):
        raise ValueError("Changed acceptance record.")
    blind = _read(folder / "blind.json")
    routes, costs, shadow = _routes(_inputs(folder), policy, config, blind["document"])
    result = _grade(routes, costs, shadow, _read(folder / "evidence.json"))
    if routes != blind["routes"] or result != _read(folder / "acceptance.json"):
        raise ValueError("Submission or outcomes changed on replay.")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--folder", type=Path, required=True)
    modes = parser.add_subparsers(dest="mode", required=True)
    prepare = modes.add_parser("train")
    prepare.add_argument("--root", type=Path, default=Path("dist"))
    for key in ("small", "large", "model", "server"):
        prepare.add_argument("--" + key, type=Path, required=True)
    live = modes.add_parser("check")
    cli_fit44.model_args(live)
    live.add_argument("--student-path", type=Path, required=True)
    for sub in [live, modes.add_parser("verify")]:
        sub.add_argument("--digest", required=True)
    args = vars(parser.parse_args())
    mode = args.pop("mode")
    if mode == "train":
        train.collect(**args)
        folder = args["folder"]
        train.fit(folder)
        print("Freeze SHA-256", joint.freeze(folder, args["root"] / "p45"))
    else:
        outcome = (check if mode == "check" else verify)(**args)
        print(outcome["decision"], outcome["scores"])
