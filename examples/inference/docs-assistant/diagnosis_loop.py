"""Diagnose a stalled CLI Assistant, test a bounded remedy and check a fresh cohort."""

import argparse
import hashlib
import json
import re
from functools import partial
from pathlib import Path

import memory_loop as p6

from bluefold.auto_improve import key
from bluefold.engine.files import digest, write_json
from yoomi import classifier_memory as memory
from yoomi.auto_improve import _measure
from yoomi.classifier_diagnosis import diagnose
from yoomi.research_planner import plan
from yoomi.research_program import SOURCES, compile_model, fit

DATA = p6.DATA.parent / "diagnosis-loop"
FRESH = "64814d66b3719f566835f4db093261937de7e56adfd0fbe04a06a2f7ed6537da"
P6_SELECTION = "47bedcbe459efc46e4930a0381c0ca4b38fb9ed070c648652a984ad0f0074f29"
P6_REPORT = "9dc2053f34feebc6593cf4ba4384c9d2e9f6e9b70df833cddb859f9b4300d48d"
COMMANDS = "26e7c9bb0db7250ef08edba49d7807a3a6454ee8f998427307a8041312e10764"
HELP = "972dbb333cf9dee98ae9087d7b16432aa5e6bf38b3eb9ab4dd929033598d1515"
CONTRASTS = "81a4ba5b29aa5d46dc9142823bd791b2ddf2dde6430e4e3f9517607729cdc714"
ARCHIVE = "1877f3457a4153ebef06ea862896c5982e539cfa308c0f5d2549120b23030e72"
LIMIT = p6.LIMIT
CONTROL = "P6 refit"
WIDE = "Three and four character features"


def inputs():
    base = p6.p5.checked(p6.DATA / "selection.json", P6_SELECTION)
    report = p6.p5.checked(p6.DATA / "report.json", P6_REPORT)
    seed, dev, programs, _, _, _ = p6.inputs()
    rows = [dict(row, response=row["expected"]) for row in dev]
    previous = p6.p5.checked(p6.DATA / "fresh.json", p6.FRESH)
    rows.extend(
        dict(id=f"MEMORY-{i:03}", prompt=q, expected=y, response=a)
        for i, ((q, y), a) in enumerate(
            zip(previous, report["answers"]["after"], strict=True), 1
        )
    )
    ops = programs[base["chosen"]]
    return seed, rows, ops, report


def baseline(seed, rows, ops):
    dev = [r for r in rows if not r["id"].startswith("MEMORY-")]
    reference = compile_model(refit(seed, dev, (ops, [])))
    if any(reference(r["prompt"]) != r["response"] for r in rows):
        raise ValueError("P6 predictions changed.")
    return reference


def sources():
    def text(name, expected):
        value = (DATA.parent / name).read_text(encoding="utf-8")
        if hashlib.sha256(value.encode()).hexdigest() != expected:
            raise ValueError(f"Changed source in {name}")
        return value

    commands = re.findall(r"^([\w-]+): (.+)$", text("commands.txt", COMMANDS), re.M)
    usage = re.sub(r"\n {18}", " ", text("help.txt", HELP))
    help_rows = re.findall(r"^    ([\w-]+) +(.+)$", usage, re.M)
    if len(commands) != 38 or sorted(y for y, _ in commands) != sorted(
        y for y, _ in help_rows
    ):
        raise ValueError("Check the command references.")
    return {
        "catalog": [(q, y) for y, q in commands],
        "help": [(q, y) for y, q in help_rows],
        "contrasts": p6.p5.checked(DATA.parent / "review/contrast.json", CONTRASTS),
    }


def analyze(seed, rows, ops, previous):
    def build(pairs, *, recipe):
        return compile_model(fit(pairs, recipe))

    finding = diagnose(
        rows,
        lambda n: n.split("-")[0],
        partial(build, recipe=ops),
        partial(build, recipe=(*ops, "multiscale")),
        seed=seed,
    )
    research = plan([dict(previous, bottleneck=finding)], SOURCES, max_ms=LIMIT)
    return dict(bottleneck=finding, research=research)


def menu(focus, ops, sources):
    # Vary training coverage or the feature map, always including a plain refit.
    wide = (*ops, "multiscale")
    options = {CONTROL: (ops, []), WIDE: (wide, [])}
    if focus == "coverage":
        for name, pairs in sources.items():
            options[name] = (ops, pairs)
        options["all sources"] = (ops, sum(sources.values(), []))
    elif focus == "representation":
        options.update(
            {
                "weighted": ((*ops, "nbsvm"), []),
                "weighted multiscale": ((*wide, "nbsvm"), []),
                "short fragments": (tuple(op for op in ops if op != "char_ngrams"), []),
            }
        )
    return options


def frozen_data(seed, rows):
    extra = sources()
    seen = {key(r["prompt"]) for r in rows} | {key(q) for q, _ in seed}
    for pairs in extra.values():
        for q, _ in pairs:
            if not key(q) or key(q) in seen:
                raise ValueError("Overlapping supplementary examples.")
            seen.add(key(q))
    return extra


def refit(seed, rows, option):
    ops, more = option
    return fit([*seed, *more, *[(r["prompt"], r["expected"]) for r in rows]], ops)


def frozen(folder):
    selection = p6.load(folder, "selection.json")
    analysis = p6.load(folder, "diagnosis.json")
    # The original run froze both files in git. New projects have their own timings.
    stamp = (
        p6.load(folder, "freeze.json")
        if (folder / "freeze.json").is_file()
        else ARCHIVE
    )
    if stamp != digest([analysis, selection, FRESH]):
        raise ValueError("The frozen selection or diagnosis changed.")
    return selection, analysis


def follow_up(selection, report):
    """Contrast the initial hypothesis with fixed-recipe controls."""
    scores = {r["name"]: r["correct"] for r in selection["cv"]["rounds"]}
    added = selection["memory"]["added"]
    deltas = {n: scores[n] - scores[CONTROL] for n in scores if added[n]}
    result = dict(sourceDeltas=deltas, featureDelta=scores[WIDE] - scores[CONTROL])
    if report["live"]:
        check = report["live"]["fresh"]
        result.update(
            gainOverRefit=check["after"] - check["refitCorrect"],
            remaining=len(check["remaining"]),
        )
    if deltas and max(deltas.values()) <= 0:
        result["next"] = (
            "The added sources did not beat a plain refit. Collect independent requests that contrast similar actions, then reserve a new evaluation set."
        )
    elif report["decision"] == "blocked":
        result["next"] = (
            "Review the remaining errors with a new source of requests before another evaluation."
        )
    else:
        result["next"] = "Review the checks before changing the assistant."
    return result


def run(folder, *, select_only=False):
    with memory.session(folder):
        seed, rows, ops, previous = inputs()
        extra = frozen_data(seed, rows)
        selection = None
        if (folder / "selection.json").exists():
            selection, analysis = frozen(folder)
        else:
            if any(
                (folder / f).exists()
                for f in (
                    "model.json",
                    "candidate.py",
                    "diagnosis.json",
                    "report.json",
                    "freeze.json",
                )
            ):
                raise ValueError("Use a new project for selection.")
            analysis = analyze(seed, rows, ops, previous)
        options = menu(analysis["bottleneck"]["focus"], ops, extra)
        programs = {n: v[0] for n, v in options.items()}
        supplements = {n: v[1] for n, v in options.items()}
        contexts = {
            n: p6.conditions(rows, [*seed, *pairs], FRESH)
            for n, pairs in supplements.items()
        }
        stored = [
            n
            for n in options
            if memory.recall(folder, contexts[n], {n: programs[n]}, 1)["skipped"]
        ]
        if (folder / "report.json").exists():
            report = p6.load(folder, "report.json")
            if (
                report["reservedSha256"] != FRESH
                or report["selected"] != selection["chosen"]
                or report["saved"] != len(options)
                or len(stored) != len(options)
                or set(stored) != {t["name"] for t in selection["history"]}
                or (
                    report["selected"]
                    and (
                        report["live"]["fresh"]["total"] != 120
                        or any(
                            len(report["answers"][k]) != 120
                            for k in ("before", "after", "refit")
                        )
                    )
                )
            ):
                raise ValueError("Results disagree with the frozen experiment.")
            return dict(decision="stopped", trained=0, alreadyTested=len(stored))
        if stored:
            raise ValueError(
                "Trials exist without a complete report. Recover the archived run."
            )
        reference = baseline(seed, rows, ops)
        if selection is not None:
            control = compile_model(refit(seed, rows, options[CONTROL]))
        else:
            write_json(folder / "diagnosis.json", analysis)
            summary = dict(
                expanded=dict(recommended=list(options)),
                focus=analysis["bottleneck"]["focus"],
                added={n: len(pairs) for n, pairs in supplements.items()},
            )
            selection, control = p6.select(
                folder,
                seed,
                rows,
                programs,
                CONTROL,
                reference,
                summary,
                supplements=supplements,
            )
            write_json(folder / "freeze.json", digest([analysis, selection, FRESH]))
        scores = {t["name"]: t["correct"] for t in selection["cv"]["rounds"]}
        probes = analysis["bottleneck"]["probes"]
        if (
            scores[CONTROL] != probes["reference"]
            or scores[WIDE] != probes["alternative"]
        ):
            raise ValueError("Diagnosis and selection disagree on the same folds.")
        chosen = selection["chosen"]
        if select_only:
            return dict(selected=chosen, scores=scores, decision="frozen")
        if chosen:
            report = p6.verify(
                folder,
                [*seed, *sum(extra.values(), [])],
                rows,
                selection,
                reference,
                control,
                data=DATA,
                reserved=FRESH,
                prefix="diagnosis",
            )
        else:
            report = dict(decision="keep_baseline", reasons=["no_candidate"], live={})
        saved = 0
        for trial in selection["history"]:
            name = trial["name"]
            saved += memory.remember(
                folder,
                contexts[name],
                programs,
                selection["cv"],
                [trial],
                chosen,
                report["live"].get("fresh"),
            )
        report.update(
            saved=saved, selected=chosen, goal=100, maxMs=LIMIT, reservedSha256=FRESH
        )
        write_json(folder / "follow-up.json", follow_up(selection, report))
        write_json(folder / "report.json", report)
        return {k: v for k, v in report.items() if k != "answers"}


def replay(folder):
    """Rebuild the recorded choice and compare all predictions without a new search."""
    seed, rows, ops, _ = inputs()
    reference = baseline(seed, rows, ops)
    source = folder if (folder / "selection.json").exists() else DATA
    selection, analysis = frozen(source)
    report = p6.load(source, "report.json")
    if (
        not selection["chosen"]
        or selection["chosen"] != report["selected"]
        or report["reservedSha256"] != FRESH
    ):
        raise ValueError("No matching evaluated candidate.")
    focus = analysis["bottleneck"]["focus"]
    options = menu(focus, ops, frozen_data(seed, rows))
    model = refit(seed, rows, options[selection["chosen"]])
    rebuilt = hashlib.sha256((json.dumps(model, indent=2) + "\n").encode()).hexdigest()
    predict = compile_model(model)
    control = compile_model(refit(seed, rows, options[CONTROL]))
    if any(predict(row["prompt"]) != row["expected"] for row in rows):
        raise ValueError("Different development predictions.")
    fresh = p6.p5.checked(DATA / "fresh.json", FRESH)
    answers, timing = _measure(
        reference, None, [dict(prompt=q) for q, _ in fresh], 10, predict
    )
    answers["refit"] = [control(q) for q, _ in fresh]
    if answers != report["answers"]:
        raise ValueError("Different reserved predictions.")
    result = dict(
        selected=selection["chosen"],
        sha256=rebuilt,
        sameWeights=rebuilt == selection["sha256"],
        samePredictions=True,
        timing=timing,
    )
    write_json(folder / "follow-up.json", follow_up(selection, report))
    write_json(folder / "verification.json", result)
    return result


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
