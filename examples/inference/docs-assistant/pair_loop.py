"""Test training-only contrast pairs against the previous CLI model and a plain refit."""

import argparse
import json
from pathlib import Path

import diagnosis_loop as p7

from bluefold.engine.files import digest, write_json
from yoomi import classifier_memory as memory
from yoomi import contrast_pairs as pairs
from yoomi.generalization import fold_assignment
from yoomi.research_program import compile_model

p6 = p7.p6
DATA = p7.DATA.parent / "pair-loop"
FRESH = "4498f0ee990f8f8022c22f10d04860f7d887508ba600e01fec5ac3ab1ca12a4a"
P7_REPORT = "8f7802befad9b05029940c71e2fd7fc5d58cf2a2bb39a7bf0443608c4c5337dc"
ACTIONS = "22243e855fc622d29d732bea0a929aa5397a519c3fd574024ebb8ceaad8b1f6f"
CONTROL = "P7 refit"
TRIALS = {
    "focused-1": (1, True),
    "focused-2": (2, True),
    "focused-4": (4, True),
    "unfocused-2": (2, False),
    "recorded-2": (2, True),
}


def inputs():
    seed, dev, ops, _ = p7.inputs()
    selected, analysis = p7.frozen(p7.DATA)
    report = p6.p5.checked(p7.DATA / "report.json", P7_REPORT)
    extra = p7.frozen_data(seed, dev)
    recipe, supplements = p7.menu(analysis["bottleneck"]["focus"], ops, extra)[
        selected["chosen"]
    ]
    if supplements or report["selected"] != selected["chosen"]:
        raise ValueError("Expected the archived P7 feature recipe.")
    rows = [dict(r, response=r["expected"]) for r in dev]
    cohort = p6.p5.checked(p7.DATA / "fresh.json", p7.FRESH)
    rows.extend(
        dict(id=f"DIAGNOSIS-{i:03}", prompt=q, expected=y, response=a)
        for i, ((q, y), a) in enumerate(
            zip(cohort, report["answers"]["after"], strict=True), 1
        )
    )
    return seed, rows, recipe, sum(extra.values(), [])


def training_evidence(seed, training, ops):
    """Reconstruct the earlier model on the older sources inside this split only."""
    old = [r for r in training if not r["id"].startswith("DIAGNOSIS-")]
    ref = compile_model(p7.refit(seed, old, (ops, [])))
    observed = [dict(r, response=ref(r["prompt"])) for r in training]
    return observed, ref


def generate(seed, rows, ops, extra):
    actions = p6.p5.checked(DATA / "actions.json", ACTIONS)
    groups, assignment, sizes = fold_assignment(rows, lambda n: n.split("-")[0])
    batches = {}
    audit = []
    for slot in range(len(sizes) + 1):
        training, held = [], []
        for row, g in zip(rows, groups, strict=True):
            (held if assignment[g] == slot else training).append(row)
        observed, _ = training_evidence(seed, training, ops)
        if not held and observed != rows:
            raise ValueError("P7 baseline changed.")
        candidates = {CONTROL: []}
        evidence = {}
        for name, (count, focused) in TRIALS.items():
            batch = pairs.generate(
                observed,
                actions=None if name == "recorded-2" else actions,
                seed=[*seed, *extra],
                per_edge=count,
                focused=focused,
            )
            pairs.check_separation(batch, (r["prompt"] for r in held))
            candidates[name] = pairs.examples(batch)
            evidence[name] = batch
        train = tuple((r["prompt"], r["expected"]) for r in training)
        batches[train] = candidates
        audit.append(
            dict(
                training=len(training),
                held=len(held),
                inputDigest=digest(train),
                mistakes=[r["id"] for r in observed if r["response"] != r["expected"]],
                trials={
                    n: dict(accepted=b["accepted"], digest=digest(b))
                    for n, b in evidence.items()
                },
            )
        )
    if not any(candidates.values()):
        raise ValueError("No pair has support on both sides.")
    return batches, dict(folds=audit[:-1], full=audit[-1], trials=evidence)


def select(folder, seed, rows, ops, extra):
    batches, audit = generate(seed, rows, ops, extra)
    train = tuple((r["prompt"], r["expected"]) for r in rows)
    full = batches[train]
    names = [CONTROL, *[n for n in TRIALS if full[n]]]
    summary = dict(
        expanded=dict(recommended=names), added={n: len(full[n]) for n in names}
    )
    _, reference = training_evidence(seed, rows, ops)
    write_json(folder / "generation.json", audit)
    selection, _ = p6.select(
        folder,
        seed,
        rows,
        dict.fromkeys(names, ops),
        CONTROL,
        reference,
        summary,
        supplements=lambda data, n: batches[tuple(data)][n],
        challenger=True,
    )
    write_json(folder / "freeze.json", digest([selection, audit, FRESH, ACTIONS]))
    return selection, audit


def frozen(folder):
    selection = p6.load(folder, "selection.json")
    audit = p6.load(folder, "generation.json")
    if p6.load(folder, "freeze.json") != digest([selection, audit, FRESH, ACTIONS]):
        raise ValueError("Selection or generated data changed.")
    return selection, audit


def data_for(audit, name):
    return [] if name == CONTROL else pairs.examples(audit["trials"][name])


def compare_control(selection, report, questions, *, control=CONTROL, prefix="PAIR"):
    """Count switches relative to retraining on the same data, not just the older model."""
    answers = report["answers"]
    fixed, lost = [], []
    for i, ((_, target), before, after) in enumerate(
        zip(questions, answers["refit"], answers["after"], strict=True), 1
    ):
        if (before == target) != (after == target):
            (fixed if after == target else lost).append(f"{prefix}-{i:03}")
    scores = {r["name"]: r["correct"] for r in selection["cv"]["rounds"]}
    gain = scores[selection["chosen"]] - scores[control]
    reasons = []
    if gain <= 0:
        reasons.append("no_cv_gain_over_refit")
    if len(fixed) <= len(lost):
        reasons.append("no_gain_over_refit")
    if lost:
        reasons.append("regression_vs_refit")
    return dict(cvGain=gain, fixed=fixed, regressed=lost, reasons=reasons)


def run(folder, *, select_only=False):
    with memory.session(folder):
        seed, rows, ops, extra = inputs()
        if (folder / "selection.json").exists():
            selection, audit = frozen(folder)
        else:
            if any(
                (folder / f).exists()
                for f in (
                    "model.json",
                    "generation.json",
                    "candidate.py",
                    "freeze.json",
                    "report.json",
                )
            ):
                raise ValueError("Use an empty folder for selection.")
            selection, audit = select(folder, seed, rows, ops, extra)
        chosen = selection["chosen"]
        history = selection["history"]
        programs = {trial["name"]: ops for trial in history}
        contexts = {
            n: p6.conditions(rows, [*seed, *data_for(audit, n)], FRESH)
            for n in programs
        }
        stored = [
            n
            for n in programs
            if memory.recall(folder, contexts[n], {n: ops}, 1)["skipped"]
        ]
        if (folder / "report.json").exists():
            report = p6.load(folder, "report.json")
            if (
                report["reservedSha256"] != FRESH
                or report["selected"] != chosen
                or report["saved"] != len(history)
                or len(stored) != len(history)
                or (
                    chosen
                    and any(
                        len(report["answers"][k]) != 120
                        for k in ("before", "after", "refit")
                    )
                )
            ):
                raise ValueError("The trial history and report disagree.")
            return dict(decision="stopped", trained=0, alreadyTested=len(stored))
        if stored:
            raise ValueError("The report is incomplete. Restore the saved experiment.")
        if select_only:
            return dict(decision="frozen", selected=chosen)
        if chosen:
            # Audit every split and the full batch before opening the reserved file.
            batches, rebuilt = generate(seed, rows, ops, extra)
            if audit != rebuilt:
                raise ValueError("Generated examples changed.")
            generated = [
                pair
                for split in batches.values()
                for values in split.values()
                for pair in values
            ]
            _, reference = training_evidence(seed, rows, ops)
            control = compile_model(p7.refit(seed, rows, (ops, [])))
            report = p6.verify(
                folder,
                [*seed, *extra, *generated],
                rows,
                selection,
                reference,
                control,
                data=DATA,
                reserved=FRESH,
                prefix="pair",
            )
            questions = p6.p5.checked(DATA / "fresh.json", FRESH)
            comparison = compare_control(selection, report, questions)
            report["vsRefit"] = comparison
            if comparison["reasons"]:
                report["decision"] = "blocked"
                report["reasons"].extend(comparison["reasons"])
        else:
            report = dict(decision="keep_baseline", reasons=["no_candidate"], live={})
        saved = sum(
            memory.remember(
                folder,
                contexts[t["name"]],
                programs,
                selection["cv"],
                [t],
                chosen,
                report["live"].get("fresh"),
            )
            for t in history
        )
        report.update(
            selected=chosen, goal=100, maxMs=p7.LIMIT, reservedSha256=FRESH, saved=saved
        )
        write_json(folder / "report.json", report)
        return {k: v for k, v in report.items() if k != "answers"}


def replay(folder):
    """Regenerate the winning samples, rebuild the weights and verify predictions."""
    import hashlib

    seed, rows, ops, extra = inputs()
    source = folder if (folder / "selection.json").exists() else DATA
    selection, audit = frozen(source)
    report = p6.load(source, "report.json")
    chosen = selection["chosen"]
    if not chosen or chosen != report["selected"] or report["reservedSha256"] != FRESH:
        raise ValueError("No matching evaluated challenger.")
    observed, ref = training_evidence(seed, rows, ops)
    count, focused = TRIALS[chosen]
    batch = pairs.generate(
        observed,
        actions=None
        if chosen == "recorded-2"
        else p6.p5.checked(DATA / "actions.json", ACTIONS),
        seed=[*seed, *extra],
        per_edge=count,
        focused=focused,
    )
    if batch != audit["trials"][chosen]:
        raise ValueError("Different training pairs.")
    model = p7.refit(seed, rows, (ops, pairs.examples(batch)))
    sha = hashlib.sha256((json.dumps(model, indent=2) + "\n").encode()).hexdigest()
    predict = compile_model(model)
    control = compile_model(p7.refit(seed, rows, (ops, [])))
    fresh = p6.p5.checked(DATA / "fresh.json", FRESH)
    for name, fn in (("before", ref), ("after", predict), ("refit", control)):
        if [fn(q) for q, _ in fresh] != report["answers"][name]:
            raise ValueError("Reserved predictions changed.")
    verified = dict(
        selected=chosen,
        samePairs=True,
        sameWeights=sha == selection["sha256"],
        samePredictions=True,
        sha256=sha,
    )
    write_json(folder / "verification.json", verified)
    return verified


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("project", type=Path)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--select-only", action="store_true")
    mode.add_argument("--replay", action="store_true")
    args = parser.parse_args()
    result = (
        replay(args.project)
        if args.replay
        else run(args.project, select_only=args.select_only)
    )
    print(json.dumps(result, indent=2))
