"""Stress the frozen P11 classifiers on close intents. No selection or adoption."""

import argparse
import json
from collections import Counter
from pathlib import Path

import gap_loop as study

from bluefold.auto_improve import key
from bluefold.engine.files import digest, write_json
from yoomi import pair_experts
from yoomi.auto_improve import _measure
from yoomi.research_program import compile_model

p9 = study.p9
CHALLENGE = "b7235e96a942dd82ba6c1c7480dc32905724c84d0cc071b2ff1412b7f0cdac30"


def check_questions(questions, plan, seen):
    expected = Counter(
        {
            (tuple(entry["labels"]), label): 6
            for entry in plan
            for label in entry["labels"]
        }
    )
    counts = Counter((tuple(q["pair"]), q["expected"]) for q in questions)
    if counts != expected or len(questions) != 108:
        raise ValueError("Expected six questions for each side of every expert.")
    prompts = {key(q["prompt"]) for q in questions}
    if (
        not all(prompts)
        or len(prompts) != len(questions)
        or not prompts.isdisjoint(seen)
    ):
        raise ValueError("Repeated challenge question.")


def load_challenge(selection, inputs):
    seed, rows, ops, extra, pairs = inputs
    batches, splits = p9.supplements(*inputs)
    plans = p9.plan_experts(
        seed, rows, ops, batches, splits, extra=extra, study=study.STUDY
    )
    if splits != selection["memory"]["splits"]:
        raise ValueError("Training splits changed.")
    seen = {key(row["prompt"]) for row in rows}
    reserved = p9.p6.p5.checked(study.DATA / "fresh.json", study.FRESH)
    for data in (
        seed,
        extra,
        pairs,
        reserved,
        p9.p6.p5.g.prior.review.contrast(),
        *batches.values(),
    ):
        seen.update(key(q) for q, _ in data)
    for data, plan in plans.items():
        # A supplement used by another fold need not exist in this training split.
        generated = {key(q) for q, _ in p9.new_examples(plan)}
        if not generated.isdisjoint(key(q) for q, _ in batches[data]):
            raise ValueError("An expert repeated a primary example in its own split.")
        seen.update(generated)
    questions = p9.p6.p5.checked(study.DATA / "challenge.json", CHALLENGE)
    check_questions(questions, splits[-1]["experts"], seen)
    return questions


def explain_vote(model, case, prompt, answer):
    """Audit a routed decision after timing. Positive evidence favors the runner-up."""
    pair = [case["first"], case["second"]]
    expert = next(e for e in model["experts"] if e["labels"] == sorted(pair))
    fragments, _ = pair_experts.METHODS[model["ops"][-1]]
    sign = 1 if expert["labels"][0] == pair[1] else -1
    table = expert["weights"]
    evidence = {
        term: sign * table[term]
        for term in pair_experts._features(prompt, fragments)
        if term in table
    }
    net = sum(evidence.values())
    total = sum(abs(w) for w in evidence.values())
    predicted = pair[1] if total and 4 * net >= total else pair[0]
    if predicted != answer:
        raise ValueError("The vote audit disagrees with the frozen expert.")
    largest = sorted(evidence, key=lambda t: (-abs(evidence[t]), t))[:5]
    return dict(net=net, total=total, strongest={t: evidence[t] for t in largest})


def audit_votes(result, questions, candidate, control):
    votes = {}
    for case in result["cases"]:
        if not case["routed"]:
            continue
        index = int(case["id"].split("-")[1]) - 1
        votes[case["id"]] = {
            arm: explain_vote(
                model, case, questions[index]["prompt"], result["answers"][arm][index]
            )
            for arm, model in (("after", candidate), ("unaugmented", control))
        }
    return votes


def run():
    selection = p9.frozen(study.DATA, study=study.STUDY)
    inputs = study.inputs()
    seed, rows, ops, _, pairs = inputs
    previous = study.reference(seed, rows, ops, pairs)
    refit, candidate = p9.rebuild(study.STUDY, selection, *inputs)
    name, control = p9.unaugmented(study.STUDY, selection, seed, rows, ops, pairs)
    if selection["withoutExamples"] != dict(name=name, sha256=p9.model_sha(control)):
        raise ValueError("The frozen unaugmented expert changed.")
    questions = load_challenge(selection, inputs)
    items = [(r["prompt"], r["expected"]) for r in questions]
    answers, timing = {}, {}
    for left, right, a, b in (
        ("before", "after", previous, compile_model(candidate)),
        ("refit", "unaugmented", compile_model(refit), compile_model(control)),
    ):
        predictions, times = _measure(a, None, questions, 10, b)
        for role, arm in ((left, "before"), (right, "after")):
            answers[role] = predictions[arm]
            timing[role] = times[arm]
    review = p9.reviews(candidate, items, answers["after"], prefix="HARD")
    matched = p9.reviews(control, items, answers["unaugmented"], prefix="HARD")
    if matched["routed"] != review["routed"]:
        raise ValueError("Routing changed with additional examples.")
    report = dict(
        diagnosticOnly=True,
        selectionDigest=digest(selection),
        challengeSha256=CHALLENGE,
        answers=answers,
        timing=timing,
        review=review,
        unaugmentedReview=matched,
    )
    audit = p9.expert_audit(candidate, items, report, "HARD")
    report.update(cases=audit["cases"], routedTiming=audit["routedTiming"])
    report["votes"] = audit_votes(report, questions, candidate, control)
    hits = {
        role: {
            f"HARD-{i:03}"
            for i, (answer, (_, expected)) in enumerate(
                zip(values, items, strict=True), 1
            )
            if answer == expected
        }
        for role, values in answers.items()
    }
    report["correct"] = {role: len(ids) for role, ids in hits.items()}
    report["changes"] = {
        role: dict(
            fixed=sorted(hits["after"] - ids), regressed=sorted(ids - hits["after"])
        )
        for role, ids in hits.items()
        if role != "after"
    }
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("project", type=Path)
    folder = parser.parse_args().project
    result = run()
    folder.mkdir(parents=True, exist_ok=True)
    write_json(folder / "challenge-results.json", result)
    print(
        json.dumps({k: result[k] for k in ("correct", "review", "changes")}, indent=2)
    )
