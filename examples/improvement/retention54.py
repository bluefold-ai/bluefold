"""Compare guarded alignment trials from the verified CLI Assistant adapter.

Uses only the cached training and development portion of the P50 archive.
The development panel is used for selection, never for reporting blind gains.
"""

import argparse
import math
from collections import defaultdict
from pathlib import Path
from time import perf_counter

from yoomi import adapter_training, retention

from . import cli_training49 as train
from .cli_discovery import _read, _save
from .cli_student48 import LABELS, checksum

FROZEN = "d7c14a5c6d1b5994a9e5ed525d8ac974fce21ebf0d73e924764625760d6a7754"
METHODS = ("dpo", "dpo_kl", "reward")
RATE = 0.00005
RATES = {**dict.fromkeys(METHODS, RATE), "dpo_kl_slow": RATE / 10}
BETA = 0.5
KL = dict(dpo=0.0, dpo_kl=1.0, reward=0.05, dpo_kl_slow=1.0)


def _inputs(archive):
    frozen = archive / "frozen.json"
    if checksum(frozen) != FROZEN:
        raise ValueError("Unexpected P50 training archive.")
    artifacts = _read(frozen)["artifacts"]
    for name in (
        "measurements.json",
        "gold-dev.json",
        "screen.json",
        "students.json",
        "plain-verified.safetensors",
        "train-plain.safetensors",
        "dev-plain.safetensors",
        "train-plain.json",
        "dev-plain.json",
    ):
        if checksum(archive / name) != artifacts[name]:
            raise ValueError(f"Changed training artifact {name}.")
    rows, dev = train.data(archive)
    expected, groups = train.panel(archive)
    screen = _read(archive / "screen.json")
    demos = train.demos.demos()
    if screen["verified"]["gold"]["discarded"] or rows[-len(demos) :] != demos:
        raise ValueError("Require verified demonstration targets.")
    timings = {}
    for split, cases in (("train", rows), ("dev", dev)):
        raw = train.check_record(_read(archive / f"{split}-plain.json"), cases, "plain")
        timings.update({k: r["ms"] for k, r in raw.items()})
    return rows, dev, expected, groups, screen["teacherChoices"], timings


def _logits(features, state):
    return adapter_training.logits(**features, eps=train.EPS, adapter=state)


def _learner(method, initial, features, targets, prefs, workflows):
    """Keep one reference and one Adam optimizer across all checks of a trial."""
    import mlx.core as mx
    import mlx.optimizers as optim

    y = mx.array(targets)
    ix = mx.arange(len(y))
    reference = _logits(features, initial)
    ref = reference - mx.logsumexp(reference, axis=1, keepdims=True)
    pick = mx.array(list(prefs))
    rejected = mx.array(list(prefs.values()))
    width = max(map(len, workflows))
    gather = mx.array([group + [len(y)] * (width - len(group)) for group in workflows])

    def gap(z):
        return z[pick, y[pick]] - z[pick, rejected]

    base_gap = gap(reference)

    def objective(state):
        scores = _logits(features, state)
        if method != "dpo":
            lp = scores - mx.logsumexp(scores, axis=1, keepdims=True)
            # All training rows provide the KL anchor, including the old tasks.
            penalty = KL[method] * mx.mean(mx.sum(mx.exp(lp) * (lp - ref), axis=1))
            if method == "reward":
                success = mx.concatenate([lp[ix, y], mx.zeros(1)])
                return penalty - mx.mean(mx.exp(mx.sum(success[gather], axis=1)))
        else:
            penalty = 0
        return penalty + mx.mean(mx.logaddexp(0.0, -BETA * (gap(scores) - base_gap)))

    params = initial.copy()
    optimizer = optim.Adam(learning_rate=RATES[method])
    grad = mx.value_and_grad(objective)

    def advance(n):
        nonlocal params
        for _ in range(n):
            _, g = grad(params)
            params = optimizer.apply_gradients(g, params)
            mx.eval(params, optimizer.state)
        return params, objective(params).item()

    return advance


def _predictions(state, features, cases, timings):
    # Replicate P49's single-request development readout, including its cost.
    records = {}
    for i, row in enumerate(cases):
        k = row["id"]
        t = perf_counter()
        single = {**features, **{key: features[key][i : i + 1] for key in ("x", "h")}}
        scores = _logits(single, state)[0].tolist()
        records[k] = train.top(scores, timings[k] + 1000 * (perf_counter() - t))
    return records


def _passed(records, expected):
    return {k: records[k]["label"] == action for k, action in expected.items()}


def _metrics(labels, rows, start):
    correct = [label == r["expected"] for label, r in zip(labels, rows, strict=True)]
    return dict(old=sum(correct[:start]), demos=sum(correct[start:]))


def _training(rows, groups, methods):
    demos = train.demos.demos()
    return dict(
        reference="plain-verified",
        sftSeed=46,
        sftSteps=800,
        sftRate=0.0008,
        rank=train.RANK,
        optimizer="Adam",
        rate={m: RATES[m] for m in methods},
        beta=BETA,
        kl={m: KL[m] for m in methods},
        fullBatch=True,
        old=len(rows) - len(demos),
        demos=len(demos),
        workflows=len({row["group"] for row in demos}),
        development=len(groups),
        developmentGroups=len(set(groups.values())),
    )


def _guards(archive, rows, protect_training):
    if type(protect_training) is not bool:
        raise ValueError("Require a Boolean training protection setting.")
    if not protect_training:
        return {}
    reference = _read(archive / "students.json")["plain-verified"]["records"]
    return {
        row["id"]: i
        for i, row in enumerate(rows)
        if reference[row["id"]]["label"] == row["expected"]
    }


def run(
    archive,
    folder,
    *,
    methods=METHODS,
    max_steps=120,
    every=5,
    patience=4,
    protect_training=False,
):
    import mlx.core as mx

    t = perf_counter()
    archive, folder = Path(archive), Path(folder)
    if (
        not methods
        or any(m not in RATES for m in methods)
        or len(set(methods)) != len(methods)
    ):
        raise ValueError("Select distinct alignment objectives.")
    if folder.exists() and any(folder.iterdir()):
        raise ValueError("Use an empty output folder.")
    rows, dev, expected, groups, teachers, timings = _inputs(archive)
    features = mx.load(str(archive / "train-plain.safetensors"))
    validation = mx.load(str(archive / "dev-plain.safetensors"))
    initial = mx.load(str(archive / "plain-verified.safetensors"))
    start = len(rows) - len(train.demos.demos())
    targets = [LABELS.index(r["expected"]) for r in rows]
    scores = _logits(features, initial).tolist()
    workflows = defaultdict(list)
    prefs = {}
    for i in range(start, len(rows)):
        row = rows[i]
        workflows[row["group"]].append(i)
        rejected = LABELS.index(teachers[row["id"]])
        if rejected == targets[i]:
            rejected = max(
                (j for j in range(len(LABELS)) if j != targets[i]),
                key=scores[i].__getitem__,
            )
        prefs[i] = rejected

    def factory(method):
        def begin(state):
            return _learner(
                method, state, features, targets, prefs, list(workflows.values())
            )

        return begin

    def evaluate(state):
        return _passed(_predictions(state, validation, dev, timings), expected)

    guards = _guards(archive, rows, protect_training)

    def labels(state):
        return [LABELS[i] for i in mx.argmax(_logits(features, state), axis=1).tolist()]

    def monitor(state):
        return _metrics(labels(state), rows, start)

    def protect(state):
        observed = labels(state)
        return {k: observed[i] == rows[i]["expected"] for k, i in guards.items()}

    train_start = perf_counter()
    best, report = retention.run(
        initial,
        {m: factory(m) for m in methods},
        evaluate,
        groups=groups,
        max_steps=max_steps,
        every=every,
        patience=patience,
        monitor=monitor,
        protect=protect if protect_training else None,
        snapshot=dict.copy,
    )
    train_seconds = perf_counter() - train_start
    folder.mkdir(parents=True, exist_ok=True)
    weights = folder / "selected.safetensors"
    mx.save_safetensors(str(weights), best)
    # Read the saved adapter back before producing reusable predictions.
    best = mx.load(str(weights))
    records = _predictions(best, validation, dev, timings)
    for row, z in zip(rows, _logits(features, best).tolist(), strict=True):
        k = row["id"]
        records[k] = train.top(z, timings[k])
    _save(folder / "predictions.json", dict(records=records))
    report.update(
        archive=FROZEN,
        training=_training(rows, groups, methods),
        protectTraining=protect_training,
        stepsSaved=len(methods) * max_steps - report["steps"],
        trainingAndValidationSeconds=train_seconds,
        seconds=perf_counter() - t,
        artifacts={
            k: checksum(folder / k)
            for k in ("selected.safetensors", "predictions.json")
        },
    )
    _save(folder / "report.json", report)
    return verify(archive, folder)


def verify(archive, folder):
    """Audit selection, archived inputs and retained predictions without MLX."""
    archive, folder = Path(archive), Path(folder)
    rows, _, expected, groups, _, timings = _inputs(archive)
    report = _read(folder / "report.json")
    retention.verify(report, groups)
    settings = report["settings"]
    methods = settings["methods"]
    if (
        any(m not in RATES for m in methods)
        or report["training"] != _training(rows, groups, methods)
        or report["stepsSaved"]
        != len(methods) * settings["max_steps"] - report["steps"]
        or not 0
        < report["trainingAndValidationSeconds"]
        <= report["seconds"]
        < math.inf
    ):
        raise ValueError("Changed alignment settings or training costs.")
    if report["archive"] != FROZEN or report["artifacts"] != {
        k: checksum(folder / k) for k in ("selected.safetensors", "predictions.json")
    }:
        raise ValueError("Changed checkpoint artifacts.")
    records = _read(folder / "predictions.json")["records"]
    if records.keys() != timings.keys() or not all(
        r["label"] in LABELS
        and math.isfinite(r["margin"])
        and r["margin"] >= 0
        and timings[k] <= r["ms"] < math.inf
        for k, r in records.items()
    ):
        raise ValueError("Invalid retained predictions.")
    guards = _guards(archive, rows, report["protectTraining"])
    if report["protected"] != sorted(guards) or any(
        records[k]["label"] != rows[i]["expected"] for k, i in guards.items()
    ):
        raise ValueError("Training protection changed or a protected answer was lost.")
    reference = _read(archive / "students.json")["plain-verified"]["records"]
    start = len(rows) - len(train.demos.demos())
    for stage, outputs in (("initial", reference), ("selected", records)):
        passed = sorted(k for k, ok in _passed(outputs, expected).items() if ok)
        metrics = _metrics([outputs[r["id"]]["label"] for r in rows], rows, start)
        if report[stage]["passed"] != passed or report[stage]["metrics"] != metrics:
            raise ValueError("Checkpoint predictions disagree with the journal.")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, default=Path("dist/p50"))
    parser.add_argument("--folder", type=Path, required=True)
    parser.add_argument("--verify", action="store_true")
    parser.add_argument("--protect-training", action="store_true")
    parser.add_argument("--methods", nargs="+", choices=RATES, default=METHODS)
    parser.add_argument("--every", type=int, default=5)
    args = parser.parse_args()
    if args.verify:
        result = verify(args.archive, args.folder)
    else:
        result = run(
            args.archive,
            args.folder,
            methods=args.methods,
            every=args.every,
            protect_training=args.protect_training,
        )
    for trial in result["trials"]:
        print(trial["method"], trial["steps"], trial["stop"], trial["bestStep"])
    print(
        result["decision"],
        {k: v for k, v in result["selected"].items() if k != "passed"},
        result["seconds"],
    )
