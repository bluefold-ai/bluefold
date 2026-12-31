"""Run evidence search and generate bounded CLI classifier experiments."""

import argparse
import hashlib
import json
from functools import partial
from pathlib import Path

import generalize as g
from continue_repair import checked, write

from bluefold.auto_improve import key
from yoomi.auto_improve import _compare, _measure
from yoomi.generalization import cross_validate
from yoomi.research_planner import plan
from yoomi.research_program import (
    SOURCES,
    compile_model,
    emit,
    fit,
    synthesize,
    transfer,
)

DATA = g.DATA.parent / "research-loop"
FRESH = "0646c6e05b909b6d97c34749bd3452a860a042810398391ccd4de358fbccee06"
MAX_MS = 0.025


def development():
    recorded = json.loads((g.DATA / "report.json").read_text())
    pilot = json.loads((g.DATA / "pilot.json").read_text())
    rows, _ = g.development()
    rows = [dict(r, response=r["expected"]) for r in rows]
    for name, file, sha in (
        ("gen", "fresh", g.FRESH),
        ("confirm", "confirm", g.CONFIRM),
    ):
        pairs = checked(g.DATA / (file + ".json"), sha)
        answers = recorded["answers"][name]["after"]
        rows.extend(
            dict(id=f"{name.upper()}-{i:02}", prompt=q, expected=y, response=a)
            for i, ((q, y), a) in enumerate(zip(pairs, answers, strict=True), 1)
        )
    return rows, [recorded["gen"], recorded["confirm"], pilot["report"]]


def original(weights, rows, seed):
    import numpy as np

    if weights:
        with np.load(weights, allow_pickle=False) as archive:
            params = dict(archive)
    else:
        params, _ = g.fit(
            seed, [(r["prompt"], r["expected"]) for r in rows[:672]], 0.5, False
        )
    predict = g.classifier(params)
    if any(predict(r["prompt"]) != r["response"] for r in rows):
        raise ValueError("P3 changed. Check the original weights and input order.")
    return predict


def select(folder, rows, seed, baseline, research):
    programs = synthesize(research, 15)
    if not programs:
        raise ValueError(research["reason"])

    def build(pairs, ops):
        if not ops:
            return g.classifier(g.fit(seed, pairs, 0.5, False)[0])
        return compile_model(fit([*seed, *pairs], ops))

    controls = {"P3 refit": partial(build, ops=())}
    cv = cross_validate(
        rows,
        lambda n: n.split("-")[0],
        {
            **controls,
            **{name: partial(build, ops=ops) for name, ops in programs.items()},
        },
        progress=lambda i, name: print(f"Fold evaluation {i}: {name}", flush=True),
    )
    second = transfer(programs, cv, "P3 refit")
    if second:
        extra = cross_validate(
            rows,
            lambda n: n.split("-")[0],
            {name: partial(build, ops=ops) for name, ops in second.items()},
        )
        programs.update(second)
        cv["rounds"].extend(extra["rounds"])
        cv["ranking"] = [
            t["name"]
            for t in sorted(cv["rounds"], key=lambda t: (-t["correct"], -t["worst"]))
        ]
    pairs = [(r["prompt"], r["expected"]) for r in rows]
    history = []
    best = None
    scores = {t["name"]: t["correct"] for t in cv["rounds"]}
    for name in cv["ranking"]:
        if name == "P3 refit":
            continue
        ops = programs[name]
        model = fit([*seed, *pairs], ops)
        candidate = compile_model(model)
        answers, timing = _measure(baseline, None, rows, 3, candidate)
        fixed, lost = [], []
        for r, a in zip(rows, answers["after"], strict=True):
            if (a == r["expected"]) != (r["response"] == r["expected"]):
                (fixed if a == r["expected"] else lost).append(r["id"])
        speed = all(timing["after"][k] <= MAX_MS for k in ("meanMs", "p95Ms"))
        eligible = (
            bool(fixed) and not lost and speed and scores[name] >= scores["P3 refit"]
        )
        trial = dict(
            name=name,
            ops=list(ops),
            fixed=fixed,
            lost=lost,
            timing=timing["after"],
            eligible=eligible,
        )
        history.append(trial)
        print(name, len(fixed), len(lost), timing["after"]["p95Ms"], flush=True)
        if eligible and not best:
            best = (name, model)
    selection = dict(
        secondRound=list(second),
        cv=cv,
        history=history,
        chosen=best[0] if best else None,
    )
    if best:
        write(folder / "model.json", best[1])
        (folder / "candidate.py").write_text(emit(best[1]["ops"]), encoding="utf-8")
        selection["sha256"] = hashlib.sha256(
            (folder / "model.json").read_bytes()
        ).hexdigest()
    write(folder / "selection.json", selection)
    return selection


def verify(folder, rows, baseline, seed, selection):
    """No validation examples enter model selection or program construction."""
    model = checked(folder / "model.json", selection["sha256"])
    predict = compile_model(model)
    dev_answers, dev_times = _measure(baseline, None, rows, 3, predict)
    dev = _compare(folder, "research-dev", rows, dev_answers, 100)
    if dev["regressed"] or not dev["fixed"]:
        raise ValueError("Candidate no longer matches selection")
    control = g.classifier(
        g.fit(seed, [(r["prompt"], r["expected"]) for r in rows], 0.5, False)[0]
    )
    reserved = checked(DATA / "fresh.json", FRESH)
    seen = {key(r["prompt"]) for r in rows} | {
        key(q) for q, _ in seed + g.prior.review.contrast()
    }
    test = []
    for i, (q, y) in enumerate(reserved, 1):
        if key(q) in seen:
            raise ValueError("Repeated input in reserved set.")
        seen.add(key(q))
        test.append(dict(id=f"RESERVED-{i:03}", prompt=q, expected=y))
    answers, timing = _measure(baseline, None, test, 10, predict)
    fresh = _compare(folder, "research-fresh", test, answers, 100)
    answers["refit"] = [control(q) for q, y in reserved]
    fresh["refitCorrect"] = sum(
        a == r["expected"] for a, r in zip(answers["refit"], test, strict=True)
    )
    reasons = []
    if fresh["after"] <= fresh["before"]:
        reasons.append("no_gain")
    if fresh["regressed"]:
        reasons.append("regression")
    if any(t["status"] != "passed" for t in (dev, fresh)):
        reasons.append("quality_gate")
    if max(timing["after"]["meanMs"], timing["after"]["p95Ms"]) > MAX_MS:
        reasons.append("latency")
    report = dict(
        decision="blocked" if reasons else "review",
        reasons=reasons,
        selected=selection["chosen"],
        maxMs=MAX_MS,
        goal=100,
        reservedSha256=FRESH,
        live=dict(
            dev=dict(**dev, timing=dev_times), fresh=dict(**fresh, timing=timing)
        ),
        answers=answers,
    )
    write(folder / "report.json", report)
    return report


def replay(folder, rows, seed, baseline):
    """Rebuild the selected program from its recorded operators without another search."""
    selection = json.loads((DATA / "selection.json").read_text())
    saved = json.loads((DATA / "report.json").read_text())
    choice = next(t for t in selection["history"] if t["name"] == selection["chosen"])
    pairs = [(r["prompt"], r["expected"]) for r in rows]
    model = fit([*seed, *pairs], choice["ops"])
    write(folder / "model.json", model)
    (folder / "candidate.py").write_text(emit(choice["ops"]), encoding="utf-8")
    predict = compile_model(model)
    if any(predict(q) != y for q, y in pairs):
        raise ValueError("Different development predictions")
    answers = saved["answers"]
    pairs = checked(DATA / "fresh.json", FRESH)
    fresh = [dict(prompt=q) for q, _ in pairs]
    predictions, timing = _measure(baseline, None, fresh, 10, predict)
    if any(predictions[k] != answers[k] for k in predictions):
        raise ValueError("Different reserved predictions")
    control = g.classifier(
        g.fit(seed, [(r["prompt"], r["expected"]) for r in rows], 0.5, False)[0]
    )
    repeat, refit = _measure(control, None, fresh, 10, predict)
    if repeat["before"] != answers["refit"] or repeat["after"] != answers["after"]:
        raise ValueError("Different control predictions")
    archive = folder / "model.json"
    result = dict(
        sameWeights=hashlib.sha256(archive.read_bytes()).hexdigest()
        == selection["sha256"],
        samePredictions=True,
        originalComparison=timing,
        refitComparison=refit,
    )
    write(folder / "verification.json", result)
    print(result)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("project", type=Path)
    parser.add_argument("--weights", type=Path)
    parser.add_argument(
        "--replay", action="store_true", help="Rebuild the recorded candidate offline"
    )
    parser.add_argument(
        "--public",
        action="store_true",
        help="Search public papers using only generic method terms",
    )
    parser.add_argument(
        "--library", action="store_true", help="Include local reading passages"
    )
    args = parser.parse_args()
    folder = args.project
    folder.mkdir(parents=True)
    rows, reports = development()
    seed, _ = g.prior.review.dataset()
    if {key(q) for q, _ in seed} & {key(r["prompt"]) for r in rows}:
        raise ValueError("Seed overlap")
    baseline = original(args.weights, rows, seed)
    if args.replay:
        replay(folder, rows, seed, baseline)
        return
    proposal = plan(
        reports, SOURCES, max_ms=MAX_MS, public=args.public, library=args.library
    )
    write(folder / "research.json", proposal)
    if not proposal["proposals"]:
        print(proposal["reason"])
        return
    selection = select(folder, rows, seed, baseline, proposal)
    if not selection["chosen"]:
        print("No candidate passed the development, cross-validation and speed checks.")
        return
    report = verify(folder, rows, baseline, seed, selection)
    print(report["decision"], report["reasons"], report["live"]["fresh"])


if __name__ == "__main__":
    main()
