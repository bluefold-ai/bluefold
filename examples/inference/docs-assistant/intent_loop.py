"""Learn the user's current action from matched requests and evaluate frozen intent experts."""

from collections import Counter

import gap_challenge
import gap_loop as p11

from bluefold.auto_improve import key
from bluefold.engine.files import digest
from yoomi import intent_experts
from yoomi.auto_improve import _measure
from yoomi.research_program import compile_model, discover_intents

p9 = p11.p9
DATA = p11.DATA.parent / "intent-loop"
FRESH = "020e0e74123e857207ab6223e7ddecad2cce8d5f190c399b9e822fb7508e8143"
CHALLENGE = "2925217cb43b9204b7a7ab9fefaa91a86f88c91af038c9f948662f412538ec39"
PREVIOUS = "450e0d383f26332570224a29d5cab4a316cef686d853c4534e94deb70e242ac4"
PRIOR_HARD = "5858aff2bb59e07ab4153676ec7e749d4a7038bb1ded5f4ab141d946d9e15fa9"
CONTROL = p11.CONTROL
checked = p9.p6.p5.checked


def inputs():
    seed, old, ops, extra, pairs = p11.inputs()
    report = checked(p11.DATA / "report.json", PREVIOUS)
    hard = checked(p11.DATA / "challenge-results.json", PRIOR_HARD)
    prior = p9.frozen(p11.DATA, study=p11.STUDY)
    if (
        report["decision"] != "blocked"
        or report["selectionDigest"] != digest(prior)
        or hard["selectionDigest"] != digest(prior)
    ):
        raise ValueError("Check the P11 reference.")
    rows = [dict(r, response=r["expected"]) for r in old]
    fresh = checked(p11.DATA / "fresh.json", p11.FRESH)
    targeted = checked(p11.DATA / "challenge.json", gap_challenge.CHALLENGE)
    for prefix, items, results in (
        ("GAP", fresh, report),
        ("HARD", [(q["prompt"], q["expected"]) for q in targeted], hard),
    ):
        rows.extend(
            dict(id=f"{prefix}-{i:03}", prompt=q, expected=y, response=a)
            for i, ((q, y), a) in enumerate(
                zip(items, results["answers"]["refit"], strict=True), 1
            )
        )
    return seed, rows, ops, extra, pairs


def reference(seed, rows, ops, pairs):
    previous = [r for r in rows if not r["id"].startswith(("GAP-", "HARD-"))]
    model = p9.p7.refit(seed, previous, (ops, pairs))
    if p9.model_sha(model) != p9.frozen(p11.DATA, study=p11.STUDY)["refitSha256"]:
        raise ValueError("P11 text reference changed.")
    predict = compile_model(model)
    if any(predict(r["prompt"]) != r["response"] for r in rows):
        raise ValueError("P11 text predictions changed.")
    return predict


def menu(ops):
    programs = {
        CONTROL: ops,
        "Words 25%": (*ops, "expert_words"),
        "Words 50%": (*ops, "expert_words_wide"),
    }
    for name, method in zip(
        ("Intent 25%", "Cautious 25%", "Intent 50%"), intent_experts.MODES, strict=True
    ):
        programs[name] = (*ops, method)
        programs[name + " without contrasts"] = (*ops, intent_experts.CONTROLS[method])
    return programs


def _audit(model, questions, answers, prefix):
    """Replay votes off the timed path and record support for each decision."""
    records, reasons, events = [], Counter(), []
    predict = compile_model(model, audit=events.append)
    for i, ((q, _), expected) in enumerate(zip(questions, answers, strict=True), 1):
        if predict(q) != expected:
            raise ValueError("Intent audit changed a prediction.")
        if events:
            event = events.pop()
            reasons[event["reason"]] += 1
            records.append(dict(id=f"{prefix}-{i:03}", **event))
    return dict(reasons=dict(reasons), events=records)


def _challenge(
    seed, rows, all_pairs, extra, regular, *, data=DATA, challenge=CHALLENGE
):
    questions = checked(data / "challenge.json", challenge)
    known = {key(r["prompt"]) for r in rows}
    for batch in (seed, extra, all_pairs, p9.p6.p5.g.prior.review.contrast()):
        known.update(key(q) for q, _ in batch)
    general = {key(q) for q, _ in regular}
    if len(general) != len(regular) or not general.isdisjoint(known):
        raise ValueError("Repeated general evaluation question.")
    known.update(general)
    prior = p9.frozen(p11.DATA, study=p11.STUDY)
    gap_challenge.check_questions(
        questions, prior["memory"]["splits"][-1]["experts"], known
    )
    for left, right in zip(questions[::2], questions[1::2], strict=True):
        if left["pair"] != right["pair"] or left["expected"] == right["expected"]:
            raise ValueError("Every matched pair must change the action.")
    return [(q["prompt"], q["expected"]) for q in questions]


def _score(questions, answers):
    result = {}
    for arm, values in answers.items():
        hits = [a == y for a, (_, y) in zip(values, questions, strict=True)]
        result[arm] = dict(
            correct=sum(hits),
            both=sum(a and b for a, b in zip(hits[::2], hits[1::2], strict=True)),
        )
    return result


def _comparisons(questions, answers, prefix="FOCUS"):
    hits = {
        arm: {
            f"{prefix}-{i:03}"
            for i, (a, (_, y)) in enumerate(zip(values, questions, strict=True), 1)
            if a == y
        }
        for arm, values in answers.items()
    }
    return {
        arm: dict(
            fixed=sorted(hits["after"] - ids), regressed=sorted(ids - hits["after"])
        )
        for arm, ids in hits.items()
        if arm != "after"
    }


def _gate(scores, comparisons, times):
    reasons = []
    if scores["after"]["correct"] != 108:
        reasons.append("challenge_quality")
    for name, comparison in comparisons.items():
        if comparison["regressed"]:
            reasons.append("challenge_regression_vs_" + name)
        if (
            name != "unaugmented"
            and scores["after"]["correct"] <= scores[name]["correct"]
        ):
            reasons.append("challenge_no_gain_vs_" + name)
    if max(times["after"][k] for k in ("meanMs", "p95Ms")) > p9.p7.LIMIT:
        reasons.append("challenge_latency")
    return reasons


def verify_decision(
    report, selection, regular, rows, dev_answers, challenge_reasons, *, prefix="INTENT"
):
    """Recreate gate inputs from predictions. Retain the original measured times."""
    answers = report["answers"]
    for name, ids, targets, before, after in (
        (
            "dev",
            [r["id"] for r in rows],
            [r["expected"] for r in rows],
            [r["response"] for r in rows],
            dev_answers,
        ),
        (
            "fresh",
            [f"{prefix}-{i:03}" for i in range(1, len(regular) + 1)],
            [y for _, y in regular],
            answers["before"],
            answers["after"],
        ),
    ):
        score = report["live"][name]
        hits = [
            {n for n, y, a in zip(ids, targets, predictions, strict=True) if y == a}
            for predictions in (before, after)
        ]
        old, new = hits
        expected = dict(
            before=len(old),
            after=len(new),
            total=len(ids),
            status="passed" if len(new) == len(ids) else "failed",
            fixed=sorted(new - old),
            regressed=sorted(old - new),
            remaining=sorted(set(ids) - new),
        )
        if name == "fresh":
            expected["refitCorrect"] = sum(
                y == a for y, a in zip(targets, answers["refit"], strict=True)
            )
        if any(score.get(k) != v for k, v in expected.items()):
            raise ValueError("Stored intent evaluation scores changed.")
    refit = p9.p8.compare_control(
        selection, report, regular, control=CONTROL, prefix=prefix
    )
    reasons = p9.p6.gate_reasons(**report["live"]) + refit["reasons"]
    if report["vsUnaugmented"]["regressed"]:
        reasons.append("regression_vs_unaugmented")
    reasons.extend(challenge_reasons)
    if (
        report["vsRefit"] != refit
        or reasons != report["reasons"]
        or report["decision"] != ("blocked" if reasons else "review")
        or report["goal"] != 100
        or report["maxMs"] != p9.p7.LIMIT
    ):
        raise ValueError("Recorded intent acceptance decision changed.")


def additional(
    report,
    selection,
    seed,
    rows,
    ops,
    pairs,
    previous,
    model,
    all_pairs,
    extra,
    *,
    replay=False,
    study=None,
    challenge=CHALLENGE,
    hard_prefix="FOCUS",
    compare_routes=None,
):
    """A second sealed cohort tests action reversal independently of regular use."""
    study = study or STUDY
    regular = checked(study.data / "fresh.json", study.fresh)
    if (
        len(regular) != 120
        or sorted(Counter(y for _, y in regular).values()) != [5] * 24
    ):
        raise ValueError("Expected five questions per command.")
    if replay:
        # Replay does not select any model. Restore the exclusion list for both cohorts.
        batches, splits = p9.supplements(seed, rows, ops, extra, pairs)
        p9.plan_experts(seed, rows, ops, batches, splits, extra=extra, study=study)
        if splits != selection["memory"]["splits"]:
            raise ValueError("Intent training folds changed.")
        all_pairs = p9.exclusion_examples(batches, splits, study)
    questions = _challenge(
        seed, rows, all_pairs, extra, regular, data=study.data, challenge=challenge
    )
    _, control = p9.unaugmented(study, selection, seed, rows, ops, pairs)
    if p9.model_sha(control) != selection["withoutExamples"]["sha256"]:
        raise ValueError("Intent control weights changed.")
    regular_audit = _audit(model, regular, report["answers"]["after"], study.prefix)
    models = dict(
        before=previous,
        refit=compile_model(model["primary"]),
        unaugmented=compile_model(control),
        after=compile_model(model),
    )
    if replay:
        answers = {arm: [fn(q) for q, _ in questions] for arm, fn in models.items()}
        timing = report["challenge"]["timing"]
    else:
        answers, timing = {}, {}
        for a, b in (("before", "after"), ("refit", "unaugmented")):
            results, times = _measure(
                models[a], None, [dict(prompt=q) for q, _ in questions], 10, models[b]
            )
            for arm, which in ((a, "before"), (b, "after")):
                answers[arm] = results[which]
                timing[arm] = times[which]
    scores = _score(questions, answers)
    changes = _comparisons(questions, answers, hard_prefix)
    review = p9.reviews(model, questions, answers["after"], prefix=hard_prefix)
    plain = p9.reviews(control, questions, answers["unaugmented"], prefix=hard_prefix)
    if plain["routed"] != review["routed"]:
        raise ValueError("Intent control routes changed.")
    audit = _audit(model, questions, answers["after"], hard_prefix)
    reasons = _gate(scores, changes, timing)
    result = dict(
        sha256=challenge,
        answers=answers,
        scores=scores,
        review=review,
        changes=changes,
        intent=audit,
        timing=timing,
        reasons=reasons,
    )
    combined = list(reasons)
    if compare_routes:
        combined.extend(
            compare_routes(report, result, selection, model, regular, questions, replay)
        )
    if replay:
        verify_decision(
            report,
            selection,
            regular,
            rows,
            [models["after"](r["prompt"]) for r in rows],
            combined,
            prefix=study.prefix,
        )
        if regular_audit != report["intent"] or result != report["challenge"]:
            raise ValueError("Intent review or challenge predictions changed.")
        return p9.expert_audit(model, questions, result, hard_prefix)
    report.update(challenge=result, intent=regular_audit)
    if combined:
        report["decision"] = "blocked"
        report["reasons"].extend(combined)


STUDY = p9.Study(
    DATA,
    FRESH,
    digest([PREVIOUS, PRIOR_HARD, CHALLENGE]),
    CONTROL,
    "INTENT",
    "cli-intent-4-v1",
    inputs,
    reference,
    menu,
    experts=True,
    gaps=True,
    discover=discover_intents,
    additional=additional,
)

if __name__ == "__main__":
    p9.main(STUDY)
