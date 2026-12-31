"""Compare the frozen CLI Assistant, a matched refit and new architectures."""

import argparse
import hashlib
import json
from collections.abc import Callable
from dataclasses import dataclass, replace
from functools import partial
from pathlib import Path

import pair_loop as p8

from bluefold.auto_improve import key
from bluefold.engine.files import digest, write_json
from yoomi import classifier_architecture as arch
from yoomi import classifier_memory as memory
from yoomi.auto_improve import _measure
from yoomi.generalization import fold_assignment
from yoomi.intent_experts import CONTROLS as INTENT_CONTROLS
from yoomi.intent_experts import SCOPE
from yoomi.pair_experts import GAP_CONTROLS
from yoomi.research_program import (
    _packed,
    compile_model,
    discover_experts,
    discover_gaps,
    fit,
    review_capacity,
    track_reviews,
)

p6 = p8.p6
p7 = p8.p7
DATA = p8.DATA.parent / "architecture-loop"
FRESH = "f015407daafde212eb99469350307bda009805dabe79aa85eb700f264b1d9db9"
PREVIOUS = "d1bebd90e132a8885546d3cf5e14c601d2c14b64c1b236f0ae97200ca7d2b8bf"
CONTROL = "P8 refit"


def menu(ops):
    return {
        CONTROL: ops,
        "Label vectors": arch.VECTORS,
        "Latent semantics": (*ops, "lsa"),
        "Text then label vectors": (*ops, "review_vectors"),
        "Text then latent semantics": (*ops, "review_lsa"),
    }


def inputs():
    seed, old, ops, extra = p8.inputs()
    selection, audit = p8.frozen(p8.DATA)
    report = p6.p5.checked(p8.DATA / "report.json", PREVIOUS)
    if selection["chosen"] != "focused-1" or report["selected"] != selection["chosen"]:
        raise ValueError("Expected the frozen P8 choice.")
    rows = [dict(r, response=r["expected"]) for r in old]
    cohort = p6.p5.checked(p8.DATA / "fresh.json", p8.FRESH)
    rows.extend(
        dict(id=f"PAIR-{i:03}", prompt=q, expected=y, response=a)
        for i, ((q, y), a) in enumerate(
            zip(cohort, report["answers"]["after"], strict=True), 1
        )
    )
    return seed, rows, ops, extra, p8.data_for(audit, selection["chosen"])


def model_sha(model):
    return hashlib.sha256((json.dumps(model, indent=2) + "\n").encode()).hexdigest()


def older(rows):
    return [
        r
        for r in rows
        if not r["id"].startswith(
            (
                "PAIR-",
                "ARCH-",
                "EXPERT-",
                "GAP-",
                "HARD-",
                "INTENT-",
                "FOCUS-",
                "ROUTE-",
                "SWITCH-",
            )
        )
    ]


def reference(seed, rows, ops, pairs):
    model = p7.refit(seed, older(rows), (ops, pairs))
    if model_sha(model) != p8.frozen(p8.DATA)[0]["sha256"]:
        raise ValueError("P8 weights changed.")
    predict = compile_model(model)
    if any(predict(r["prompt"]) != r["response"] for r in rows):
        raise ValueError("P8 predictions changed.")
    return predict


def supplements(seed, rows, ops, extra, pairs):
    """Recreate the same P8 intervention for every architecture in a split."""
    actions = p6.p5.checked(p8.DATA / "actions.json", p8.ACTIONS)
    groups, assignment, sizes = fold_assignment(rows, lambda n: n.split("-")[0])
    batches, splits = {}, []
    for slot in range(len(sizes) + 1):
        train = [r for r, g in zip(rows, groups, strict=True) if assignment[g] != slot]
        source = older(train)
        observed, _ = p8.training_evidence(seed, source, ops)
        batch = p8.pairs.generate(
            observed, actions=actions, seed=[*seed, *extra], per_edge=1
        )
        p8.pairs.check_separation(batch, (r["prompt"] for r in rows))
        data = tuple((r["prompt"], r["expected"]) for r in train)
        generated = p8.pairs.examples(batch)
        if len(train) == len(rows) and generated != pairs:
            raise ValueError("The matched refit no longer uses the P8 training pairs.")
        batches[data] = generated
        splits.append(
            dict(
                training=len(train),
                source=len(source),
                pairs=batch["accepted"],
                digest=digest([data, batch]),
            )
        )
    return batches, splits


@dataclass(frozen=True)
class Study:
    data: Path
    fresh: str
    previous: str
    control: str
    prefix: str
    protocol: str
    inputs: Callable
    reference: Callable
    menu: Callable
    experts: bool = False
    gaps: bool = False
    discover: Callable = discover_gaps
    additional: Callable | None = None
    cache_probes: bool = False
    scope: bool = False


DEFAULT = Study(
    DATA,
    FRESH,
    PREVIOUS,
    CONTROL,
    "ARCH",
    "cli-architecture-4-v1",
    inputs,
    reference,
    menu,
)


def new_examples(plan):
    return [
        (ex["prompt"], ex["label"])
        for entry in plan
        for kind in ("examples", "scopeExamples")
        for ex in entry.get(kind, ())
    ]


def clauses(item):
    for kind, fields in (
        ("examples", ("background", "request")),
        ("scopeExamples", ("target", "protected")),
    ):
        for ex in item.get(kind, ()):
            for field in fields:
                yield ex[field], ex["label"]


def discover_plan(seed, rows, ops, extra, batch, study):
    def group(name):
        return name.split("-")[0]

    if study.gaps:
        actions = p6.p5.checked(p8.DATA / "actions.json", p8.ACTIONS)
        if study.cache_probes:
            return study.discover(
                rows,
                group,
                ops,
                actions=actions,
                seed=seed,
                exclude=extra,
                supplements=batch,
            )
        return study.discover(
            rows, group, ops, actions=actions, seed=seed, exclude=[*extra, *batch]
        )
    return discover_experts(rows, group, ops, seed=seed)


def plan_experts(seed, rows, ops, batches, splits, *, extra=(), study=DEFAULT):
    """Nest discovery inside each training split. No derived pair enters a probe."""
    index = {r["prompt"]: r for r in rows}
    plans = {}
    prompts = {key(q) for q in index}
    for data, split in zip(batches, splits, strict=True):
        subset = [index[q] for q, _ in data]
        plan = discover_plan(seed, subset, ops, extra, batches[data], study)
        if any(key(q) in prompts for q, _ in new_examples(plan)):
            raise ValueError("Generated expert training text overlaps development.")
        if study.additional:
            held = prompts.difference(key(q) for q, _ in data)
            if any(key(text) in held for item in plan for text, _ in clauses(item)):
                raise ValueError("An intent clause overlaps a held-out input.")
        plans[data] = plan
        split["experts"] = plan
    return plans


def select(folder, seed, rows, ops, extra, pairs, *, study=DEFAULT):
    models = study.menu(ops)
    baseline = study.reference(seed, rows, ops, pairs)
    batches, splits = supplements(seed, rows, ops, extra, pairs)
    plans = (
        plan_experts(seed, rows, ops, batches, splits, extra=extra, study=study)
        if study.experts
        else None
    )
    summary = dict(expanded=dict(recommended=list(models)), splits=splits)
    selection, _ = p6.select(
        folder,
        seed,
        rows,
        models,
        study.control,
        baseline,
        summary,
        supplements=lambda data, name: batches[tuple(data)],
        challenger=True,
        expert_plans=plans,
        require_examples=study.gaps,
        require_scope=study.scope,
    )
    selection["refitSha256"] = model_sha(p7.refit(seed, rows, (ops, pairs)))
    if study.gaps and selection["chosen"]:
        name, matched = unaugmented(study, selection, seed, rows, ops, pairs)
        selection["withoutExamples"] = dict(name=name, sha256=model_sha(matched))
    write_json(folder / "selection.json", selection)
    write_json(folder / "freeze.json", digest([selection, study.fresh, study.previous]))
    return selection


def frozen(folder, *, study=DEFAULT):
    selection = p6.load(folder, "selection.json")
    if p6.load(folder, "freeze.json") != digest(
        [selection, study.fresh, study.previous]
    ):
        raise ValueError("The architecture selection changed.")
    return selection


def reviews(model, questions, answers, *, prefix="ARCH"):
    events = {}
    predict = track_reviews(model, events)
    rows = [
        dict(id=f"{prefix}-{i:03}", prompt=q, expected=y)
        for i, (q, y) in enumerate(questions, 1)
    ]
    if [predict(r["prompt"]) for r in rows] != answers:
        raise ValueError("Instrumented predictions changed.")
    return arch.review_summary(events, rows)


def unaugmented(study, selection, seed, rows, ops, pairs):
    """Change only the new expert examples, retaining all routing decisions."""
    programs = study.menu(ops)
    target = programs[selection["chosen"]]
    controls = SCOPE if study.scope else GAP_CONTROLS | INTENT_CONTROLS
    recipe = (*target[:-1], controls[target[-1]])
    name = next(n for n, value in programs.items() if value == recipe)
    plan = selection["memory"]["splits"][-1]["experts"]
    training = [*seed, *pairs, *((r["prompt"], r["expected"]) for r in rows)]
    model = fit(training, recipe, expert_plan=plan)
    if study.scope:
        trained = fit(training, target, expert_plan=plan)
        if (
            model_sha(trained) != selection["sha256"]
            or not trained["scopeExtra"]
            or any(
                model[k] != trained[k]
                for k in ("primary", "selector", "experts", "extra")
            )
        ):
            raise ValueError("The action scope comparison changed the experts.")
    if model_sha(model["primary"]) != selection["refitSha256"] or (
        not study.scope and model["extra"]
    ):
        raise ValueError("The unaugmented control changed.")
    return name, model


def compare_examples(
    study, selection, seed, rows, ops, pairs, fresh, report, *, candidate=None
):
    name, control = unaugmented(study, selection, seed, rows, ops, pairs)
    if selection["withoutExamples"] != dict(name=name, sha256=model_sha(control)):
        raise ValueError("The expert control changed after selection.")
    predict = compile_model(control)
    if candidate is None:
        answers = [predict(q) for q, _ in fresh]
    else:
        measured, timing = _measure(
            predict,
            None,
            [dict(prompt=q) for q, _ in fresh],
            10,
            compile_model(candidate),
        )
        if measured["after"] != report["answers"]["after"]:
            raise ValueError("Expert answers changed during timing.")
        report["live"]["fresh"]["timing"]["unaugmented"] = timing["before"]
        answers = measured["before"]
    review = reviews(control, fresh, answers, prefix=study.prefix)
    if review["routed"] != report["review"]["routed"]:
        raise ValueError("The expert control used different routes.")
    comparison = p8.compare_control(
        selection,
        dict(answers=dict(refit=answers, after=report["answers"]["after"])),
        fresh,
        control=name,
        prefix=study.prefix,
    )
    comparison.pop("reasons")
    return dict(
        name=name,
        correct=sum(a == y for a, (_, y) in zip(answers, fresh, strict=True)),
        answers=answers,
        review=review,
        **comparison,
    )


def exclusion_examples(batches, splits, study):
    all_pairs = [q for batch in batches.values() for q in batch]
    if study.gaps:
        all_pairs.extend(q for split in splits for q in new_examples(split["experts"]))
    if study.additional:
        all_pairs.extend(
            clause
            for split in splits
            for item in split["experts"]
            for clause in clauses(item)
        )
    return all_pairs


def evaluate(folder, selection, seed, rows, ops, extra, pairs, *, study=DEFAULT):
    if not selection["chosen"]:
        return dict(decision="keep_baseline", reasons=["no_candidate"], live={})
    batches, splits = supplements(seed, rows, ops, extra, pairs)
    if study.experts:
        plan_experts(seed, rows, ops, batches, splits, extra=extra, study=study)
    if splits != selection["memory"]["splits"]:
        raise ValueError("Training folds changed.")
    previous = study.reference(seed, rows, ops, pairs)
    refit = p7.refit(seed, rows, (ops, pairs))
    if model_sha(refit) != selection["refitSha256"]:
        raise ValueError("Control weights changed.")
    if study.experts:
        candidate = p6.p5.checked(folder / "model.json", selection["sha256"])
        if model_sha(candidate["primary"]) != selection["refitSha256"]:
            raise ValueError("Expert primary differs from the text refit.")
    all_pairs = exclusion_examples(batches, splits, study)
    report = p6.verify(
        folder,
        [*seed, *extra, *all_pairs],
        rows,
        selection,
        previous,
        compile_model(refit),
        data=study.data,
        reserved=study.fresh,
        prefix=study.prefix.lower(),
        time_control=True,
    )
    fresh = p6.p5.checked(study.data / "fresh.json", study.fresh)
    comparison = p8.compare_control(
        selection, report, fresh, control=study.control, prefix=study.prefix
    )
    report["vsRefit"] = comparison
    if comparison["reasons"]:
        report["decision"] = "blocked"
        report["reasons"].extend(comparison["reasons"])
    model = p6.p5.checked(folder / "model.json", selection["sha256"])
    if study.experts or set(model["ops"]).intersection(arch.REVIEWS):
        report["review"] = reviews(
            model, fresh, report["answers"]["after"], prefix=study.prefix
        )
    if study.gaps:
        report["vsUnaugmented"] = compare_examples(
            study, selection, seed, rows, ops, pairs, fresh, report, candidate=model
        )
        if report["vsUnaugmented"]["regressed"]:
            report["decision"] = "blocked"
            report["reasons"].append("regression_vs_unaugmented")
    if study.additional:
        study.additional(
            report, selection, seed, rows, ops, pairs, previous, model, all_pairs, extra
        )
    return report


def run(folder, *, select_only=False, study=DEFAULT):
    with memory.session(folder):
        if study.cache_probes:
            study = replace(study, discover=partial(study.discover, project=folder))
        inputs_ = study.inputs()
        seed, rows, ops, _, pairs = inputs_
        programs = study.menu(ops)
        ctx = memory.context(
            rows,
            study.protocol,
            100,
            p7.LIMIT,
            validation=study.fresh,
            seed=[*seed, *pairs],
        )
        tried = memory.recall(folder, ctx, programs, len(programs))["skipped"]
        if (folder / "selection.json").exists():
            selection = frozen(folder, study=study)
        else:
            if tried or any(
                (folder / f).exists()
                for f in ("report.json", "model.json", "candidate.py", "freeze.json")
            ):
                raise ValueError("Use an empty architecture study folder.")
            selection = select(folder, *inputs_, study=study)
        chosen = selection["chosen"]
        if (folder / "report.json").exists():
            report = p6.load(folder, "report.json")
            if (
                set(tried) != set(programs)
                or report["saved"] != len(tried)
                or report["selected"] != chosen
                or report["reservedSha256"] != study.fresh
                or report["selectionDigest"] != digest(selection)
                or (
                    study.additional
                    and chosen
                    and len(
                        report.get("challenge", {}).get("answers", {}).get("after", [])
                    )
                    != 108
                )
                or (
                    study.gaps
                    and chosen
                    and len(report.get("vsUnaugmented", {}).get("answers", [])) != 120
                )
                or (
                    chosen
                    and any(
                        len(report["answers"][a]) != 120
                        for a in ("before", "after", "refit")
                    )
                )
            ):
                raise ValueError("Saved report and architecture history disagree.")
            return dict(decision="stopped", trained=0, alreadyTested=len(tried))
        if tried:
            raise ValueError("Incomplete architecture report. Restore the experiment.")
        if select_only:
            return dict(decision="frozen", selected=chosen)
        report = evaluate(folder, selection, *inputs_, study=study)
        saved = memory.remember(
            folder,
            ctx,
            programs,
            selection["cv"],
            selection["history"],
            chosen,
            report["live"].get("fresh"),
        )
        report.update(
            selected=chosen,
            saved=saved,
            reservedSha256=study.fresh,
            selectionDigest=digest(selection),
            maxMs=p7.LIMIT,
            goal=100,
        )
        write_json(folder / "report.json", report)
        return {k: v for k, v in report.items() if k != "answers"}


def expert_audit(candidate, fresh, report, prefix):
    """Explain misses and time the routed subset separately after evaluation."""
    labels = candidate["labels"]
    score = _packed(candidate["primary"], True)
    experts = candidate["experts"]
    known = {tuple(item["labels"]) for item in experts}
    decisions, routed = [], []
    for i, ((prompt, expected), original, answer) in enumerate(
        zip(fresh, report["answers"]["refit"], report["answers"]["after"], strict=True),
        1,
    ):
        name = f"{prefix}-{i:03}"
        invoked = name in report["review"]["routed"]
        if not invoked and original == expected:
            continue
        scores, bias = score(prompt)
        first, second = sorted(
            range(len(labels)), key=scores.__getitem__, reverse=True
        )[:2]
        edge = (labels[first], labels[second])
        gap = (
            (scores[first] - scores[second]) / (scores[first] - bias)
            if scores[first] > bias
            else None
        )
        if invoked:
            routed.append(dict(id=name, prompt=prompt, expected=expected))
        decisions.append(
            dict(
                id=name,
                expected=expected,
                first=edge[0],
                second=edge[1],
                gap=round(gap, 5) if gap is not None else None,
                hasExpert=tuple(sorted(edge)) in known,
                routed=invoked,
                answer=answer,
            )
        )
    timing = None
    if routed:
        _, timing = _measure(
            compile_model(candidate["primary"]),
            None,
            routed,
            10,
            compile_model(candidate),
        )
    return dict(
        experts=[
            dict(
                labels=item["labels"],
                mistakes=item["mistakes"],
                support=item["support"],
                cues=len(item["weights"]),
            )
            for item in experts
        ],
        expertBytes=len(json.dumps(experts, separators=(",", ":")).encode()),
        review=report["review"],
        samePrimary=True,
        cases=decisions,
        routedTiming=timing,
    )


def rebuild(study, selection, seed, rows, ops, extra, pairs):
    """Reject weight drift before reading any evaluation prompts."""
    chosen = selection["chosen"]
    refit = p7.refit(seed, rows, (ops, pairs))
    if study.experts:
        plan = discover_plan(seed, rows, ops, extra, pairs, study)
        if plan != selection["memory"]["splits"][-1]["experts"]:
            raise ValueError("Discovered label pairs changed.")
        training = [*seed, *pairs, *[(r["prompt"], r["expected"]) for r in rows]]
        candidate = fit(training, study.menu(ops)[chosen], expert_plan=plan)
        if model_sha(candidate["primary"]) != model_sha(refit):
            raise ValueError("Expert primary differs from the text refit.")
    else:
        candidate = p7.refit(seed, rows, (study.menu(ops)[chosen], pairs))
    if (
        model_sha(refit) != selection["refitSha256"]
        or model_sha(candidate) != selection["sha256"]
    ):
        raise ValueError("Reconstructed model weights changed.")
    return refit, candidate


def replay(folder, *, study=DEFAULT):
    source = folder if (folder / "selection.json").is_file() else study.data
    selection = frozen(source, study=study)
    report = p6.load(source, "report.json")
    chosen = selection["chosen"]
    if (
        not chosen
        or report["selected"] != chosen
        or report["selectionDigest"] != digest(selection)
        or report["reservedSha256"] != study.fresh
    ):
        raise ValueError("No matching frozen architecture.")
    seed, rows, ops, extra, pairs = study.inputs()
    prev = study.reference(seed, rows, ops, pairs)
    refit, candidate = rebuild(study, selection, seed, rows, ops, extra, pairs)
    fresh = p6.p5.checked(study.data / "fresh.json", study.fresh)
    for name, fn in (
        ("before", prev),
        ("refit", compile_model(refit)),
        ("after", compile_model(candidate)),
    ):
        if [fn(q) for q, _ in fresh] != report["answers"][name]:
            raise ValueError("Reserved predictions changed.")
    if (
        "review" in report
        and reviews(candidate, fresh, report["answers"]["after"], prefix=study.prefix)
        != report["review"]
    ):
        raise ValueError("Review routing changed.")
    if study.gaps and compare_examples(
        study, selection, seed, rows, ops, pairs, fresh, report
    ) != report.get("vsUnaugmented"):
        raise ValueError("Unaugmented expert predictions changed.")
    if study.additional:
        challenge_review = study.additional(
            report,
            selection,
            seed,
            rows,
            ops,
            pairs,
            prev,
            candidate,
            None,
            extra,
            replay=True,
        )
        write_json(folder / "challenge-review.json", challenge_review)
    if "review" in report and not study.experts:
        audit = review_capacity(
            candidate,
            [
                dict(id=f"{study.prefix}-{i:03}", prompt=q, expected=y)
                for i, (q, y) in enumerate(fresh, 1)
            ],
        )
        audit["additionalFixesFromWiderRouting"] = sorted(
            set(audit["correctable"]) - set(report["review"]["fixed"])
        )
        write_json(folder / "review.json", audit)
    if study.experts:
        write_json(
            folder / "review.json", expert_audit(candidate, fresh, report, study.prefix)
        )
    verified = dict(
        selected=chosen,
        samePredictions=True,
        sameWeights=model_sha(candidate) == selection["sha256"],
        sameRefit=model_sha(refit) == selection["refitSha256"],
        sha256=model_sha(candidate),
    )
    write_json(folder / "verification.json", verified)
    return verified


def main(study=DEFAULT):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("project", type=Path)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--select-only", action="store_true")
    mode.add_argument("--replay", action="store_true")
    args = parser.parse_args()
    result = (
        replay(args.project, study=study)
        if args.replay
        else run(args.project, select_only=args.select_only, study=study)
    )
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
