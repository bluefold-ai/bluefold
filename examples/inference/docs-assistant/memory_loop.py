"""Continue the P5 study with persistent, project-local method scores."""

import argparse
import hashlib
import json
import runpy
from functools import partial
from pathlib import Path
from tempfile import TemporaryDirectory

import research_loop as p5

from bluefold.auto_improve import key
from bluefold.engine.files import write_json
from yoomi import classifier_architecture as architecture
from yoomi import classifier_memory as memory
from yoomi.auto_improve import _compare, _measure
from yoomi.generalization import cross_validate
from yoomi.research_program import (
    EXPERT_METHODS,
    compile_model,
    emit,
    fit,
    track_reviews,
)

DATA = p5.DATA.parent / "memory-loop"
FRESH = "440da39b07f9a2a1d8ada37614d44333a93defda999946328d1c4097f75a765f"
P5_SELECTION = "63733bea65ea52ff8b07ba6e0a4f8020ea0790ea569a416b36b378e2a6df2848"
P5_REPORT = "d0c72df104d34fccd66cb02912bd503c1a5cbe5e8e0d2f798f5673e00688d718"
P5_RESEARCH = "a5a009be16a70943130d0941ce6f3d70f34eb2834417442d5f1da8dfef47aa73"
BUDGET = 6
LIMIT = p5.MAX_MS


def load(folder, name):
    return json.loads((folder / name).read_text())


def conditions(rows, seed, digest):
    return memory.context(
        rows, "cli-source-4-v1", 100, LIMIT, validation=digest, seed=seed
    )


def inputs():
    """Pin the previous experiment before importing any of its observations."""
    selection = p5.checked(p5.DATA / "selection.json", P5_SELECTION)
    recorded = p5.checked(p5.DATA / "report.json", P5_REPORT)
    plan = p5.checked(p5.DATA / "research.json", P5_RESEARCH)
    seed, _ = p5.g.prior.review.dataset()
    original, _ = p5.development()
    # Recreate the source order independently of P5's final scores.
    programs = p5.synthesize(plan, 15)
    first = selection["cv"]["rounds"][: len(programs) + 1]
    leader = max(first, key=lambda t: (t["correct"], t["worst"]))["name"]
    programs.update(p5.transfer(programs, {"ranking": [leader]}, "P3 refit"))
    if programs != {t["name"]: tuple(t["ops"]) for t in selection["history"]}:
        raise ValueError("Changed program menu.")
    prior = conditions(original, seed, p5.FRESH)
    rows = [dict(r, response=r["expected"]) for r in original]
    pairs = p5.checked(p5.DATA / "fresh.json", p5.FRESH)
    rows.extend(
        dict(id=f"RESERVED-{i:03}", prompt=q, expected=y, response=a)
        for i, ((q, y), a) in enumerate(
            zip(pairs, recorded["answers"]["after"], strict=True), 1
        )
    )
    return seed, rows, programs, selection, prior, recorded


def restore(folder):
    """Reconstruct P5's historical context, then add the former test rows."""
    seed, rows, programs, selection, prior, recorded = inputs()
    count = memory.remember(
        folder,
        prior,
        programs,
        selection["cv"],
        selection["history"],
        selection["chosen"],
        recorded["live"]["fresh"],
    )
    repeat = memory.recall(folder, prior, programs, BUDGET)
    if repeat["recommended"]:
        raise ValueError("Previous trials were not fully restored.")
    ctx = conditions(rows, seed, FRESH)
    schedule = memory.recall(folder, ctx, programs, BUDGET)
    return (
        seed,
        rows,
        programs,
        selection,
        ctx,
        dict(imported=count, unchanged=repeat, expanded=schedule),
    )


def reference(seed, rows, selection, programs):
    pairs = [*seed, *[(r["prompt"], r["expected"]) for r in rows[:816]]]
    ref = compile_model(fit(pairs, programs[selection["chosen"]]))
    if any(ref(r["prompt"]) != r["response"] for r in rows):
        raise ValueError("P5 predictions changed.")
    return ref


def select(
    folder,
    seed,
    rows,
    programs,
    incumbent,
    reference,
    summary,
    *,
    supplements=None,
    challenger=False,
    expert_plans=None,
    require_examples=False,
    require_scope=False,
):
    plan = summary["expanded"]
    names = plan["recommended"]
    if incumbent not in names:
        raise ValueError(
            "The same-recipe control is missing from the historical shortlist."
        )

    def train(pairs, name):
        if callable(supplements):
            extra = supplements(pairs, name)
        else:
            extra = supplements[name] if supplements else ()
        training = [*seed, *extra, *pairs]
        if set(programs[name]).intersection(EXPERT_METHODS):
            return fit(training, programs[name], expert_plan=expert_plans[tuple(pairs)])
        return fit(training, programs[name])

    events = {
        n: {}
        for n in names
        if set(programs[n]).intersection((*architecture.REVIEWS, *EXPERT_METHODS))
    }

    def build(pairs, *, name):
        model = train(pairs, name)
        return (
            track_reviews(model, events[name])
            if name in events
            else compile_model(model)
        )

    cv = cross_validate(
        rows,
        lambda n: n.split("-")[0],
        {n: partial(build, name=n) for n in names},
    )
    for trial in cv["rounds"]:
        if trial["name"] in events:
            trial["review"] = architecture.review_summary(events[trial["name"]], rows)
    scores = {r["name"]: r["correct"] for r in cv["rounds"]}
    history = []
    chosen = None
    control = None
    pairs = [(r["prompt"], r["expected"]) for r in rows]
    for name in cv["ranking"]:
        model = train(pairs, name)
        predict = compile_model(model)
        if name == incumbent:
            control = predict
        answers, times = _measure(reference, None, rows, 3, predict)
        fixed, lost = [], []
        for r, answer in zip(rows, answers["after"], strict=True):
            ok = answer == r["expected"]
            if ok != (r["response"] == r["expected"]):
                (fixed if ok else lost).append(r["id"])
        timing = times["after"]
        eligible = (
            bool(fixed)
            and not lost
            and max(timing["meanMs"], timing["p95Ms"]) <= LIMIT
            and (name not in events or bool(events[name]))
            and ("experts" not in model or bool(model["experts"]))
            and (not require_examples or model["extra"] > 0)
            and (not require_scope or model.get("scopeExtra", 0) > 0)
            and (name != incumbent if challenger else scores[name] >= scores[incumbent])
        )
        history.append(
            dict(
                name=name,
                ops=list(programs[name]),
                timing=timing,
                fixed=fixed,
                lost=lost,
                eligible=eligible,
            )
        )
        if chosen is None and eligible:
            chosen = name
            p5.write(folder / "model.json", model)
            (folder / "candidate.py").write_text(emit(programs[name]), encoding="utf-8")
    selected = dict(
        cv=cv, chosen=chosen, control=incumbent, history=history, memory=summary
    )
    if chosen:
        selected["sha256"] = hashlib.sha256(
            (folder / "model.json").read_bytes()
        ).hexdigest()
    write_json(folder / "selection.json", selected)
    return selected, control


def verify(
    folder,
    seed,
    rows,
    selection,
    reference,
    control,
    *,
    data=DATA,
    reserved=FRESH,
    prefix="memory",
    time_control=False,
):
    predict = compile_model(p5.checked(folder / "model.json", selection["sha256"]))
    answers, timing = _measure(reference, None, rows, 3, predict)
    dev = _compare(folder, prefix + "-dev", rows, answers, 100)
    if dev["regressed"] or not dev["fixed"]:
        raise ValueError("Candidate predictions changed.")
    dev["timing"] = timing
    pairs = p5.checked(data / "fresh.json", reserved)
    seen = {key(r["prompt"]) for r in rows} | {
        key(q) for q, _ in seed + p5.g.prior.review.contrast()
    }
    test = []
    for i, (q, y) in enumerate(pairs, 1):
        if key(q) in seen:
            raise ValueError("Repeated input.")
        seen.add(key(q))
        test.append(dict(id=f"{prefix.upper()}-{i:03}", prompt=q, expected=y))
    answers, timing = _measure(reference, None, test, 10, predict)
    fresh = _compare(folder, prefix + "-fresh", test, answers, 100)
    fresh["timing"] = timing
    if time_control:
        replay, control_time = _measure(reference, None, test, 10, control)
        if replay["before"] != answers["before"]:
            raise ValueError("Reference changed between timing runs.")
        answers["refit"] = replay["after"]
        timing["refit"] = control_time["after"]
    else:
        answers["refit"] = [control(r["prompt"]) for r in test]
    fresh["refitCorrect"] = sum(
        a == r["expected"] for a, r in zip(answers["refit"], test, strict=True)
    )
    reasons = gate_reasons(dev, fresh)
    return dict(
        decision="blocked" if reasons else "review",
        reasons=reasons,
        live=dict(dev=dev, fresh=fresh),
        answers=answers,
    )


def gate_reasons(dev, fresh):
    reasons = []
    if fresh["after"] <= fresh["before"]:
        reasons.append("no_gain")
    if fresh["regressed"]:
        reasons.append("regression")
    if any(t["status"] != "passed" for t in (dev, fresh)):
        reasons.append("quality_gate")
    if any(
        max(t["timing"]["after"][k] for k in ("meanMs", "p95Ms")) > LIMIT
        for t in (dev, fresh)
    ):
        reasons.append("latency")
    return reasons


def run(folder):
    with memory.session(folder):
        seed, rows, programs, previous, ctx, summary = restore(folder)
        prior = summary["expanded"]["skipped"]
        if prior:
            # A restart cannot tune on the outcome of a previous selection.
            if (
                not (folder / "report.json").is_file()
                or not (folder / "selection.json").is_file()
            ):
                raise ValueError(
                    "Incomplete experiment. Recover its records before continuing."
                )
            report = load(folder, "report.json")
            selection = load(folder, "selection.json")
            if (
                report["reservedSha256"] != FRESH
                or report["selected"] != selection["chosen"]
                or set(prior) != {t["name"] for t in selection["history"]}
                or report["saved"] != len(prior)
            ):
                raise ValueError("Stored results disagree with the history.")
            return dict(
                decision="stopped",
                reason="This cohort was evaluated. Reserve new inputs before another selection."
                if report["selected"]
                else "No eligible strategy. The reserved set was not evaluated.",
                trained=0,
                alreadyTested=len(prior),
                imported=summary["imported"],
            )
        if any(
            (folder / f).exists()
            for f in ("selection.json", "report.json", "model.json", "candidate.py")
        ):
            raise ValueError("Use a new project for a different experiment.")
        baseline = reference(seed, rows, previous, programs)
        selection, control = select(
            folder, seed, rows, programs, previous["chosen"], baseline, summary
        )
        if selection["chosen"]:
            report = verify(folder, seed, rows, selection, baseline, control)
        else:
            report = dict(decision="keep_baseline", reasons=["no_candidate"], live={})
        saved = memory.remember(
            folder,
            ctx,
            programs,
            selection["cv"],
            selection["history"],
            selection["chosen"],
            report["live"].get("fresh"),
        )
        report.update(
            saved=saved,
            selected=selection["chosen"],
            goal=100,
            maxMs=LIMIT,
            reservedSha256=FRESH,
        )
        write_json(folder / "report.json", report)
        return {k: v for k, v in report.items() if k != "answers"}


def replay(folder):
    """Independently rebuild the archived study without running a new search."""
    seed, rows, programs, previous, _, _ = inputs()
    selection = load(DATA, "selection.json")
    report = load(DATA, "report.json")
    baseline = reference(seed, rows, previous, programs)
    pairs = [*seed, *[(r["prompt"], r["expected"]) for r in rows]]
    refit = compile_model(fit(pairs, programs[previous["chosen"]]))
    # Only execute a module freshly emitted from the supported operators.
    ops = programs[selection["chosen"]]
    with TemporaryDirectory() as tmp:
        module = Path(tmp) / "candidate.py"
        module.write_text(emit(ops), encoding="utf-8")
        generated = runpy.run_path(str(module))
        model = generated["train"](pairs)
        predict = generated["classifier"](model)
        path = Path(tmp) / "model.json"
        p5.write(path, model)
        same = hashlib.sha256(path.read_bytes()).hexdigest() == selection["sha256"]
    if any(predict(r["prompt"]) != r["expected"] for r in rows):
        raise ValueError("Different development predictions.")
    test = [dict(prompt=q) for q, _ in p5.checked(DATA / "fresh.json", FRESH)]
    answers, timing = _measure(baseline, None, test, 10, predict)
    answers["refit"] = [refit(r["prompt"]) for r in test]
    if answers != report["answers"]:
        raise ValueError("Different reserved predictions.")
    result = dict(sameWeights=same, samePredictions=True, timing=timing)
    write_json(folder / "verification.json", result)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("project", type=Path)
    parser.add_argument("--replay", action="store_true")
    args = parser.parse_args()
    print(json.dumps((replay if args.replay else run)(args.project), indent=2))
