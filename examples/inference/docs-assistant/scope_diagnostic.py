"""Replay P13 with its original routes and training data. No P14 evaluation data."""

import json

import routing_loop as p13

from bluefold.auto_improve import key
from bluefold.engine.files import digest
from yoomi import research_program as programs
from yoomi import scope_experts

REPORT = "c6cb379dcf6da29a2996ada733b64556a7364eda0423dcdf2ec461d607569925"
REVERSE = (
    "A fine-tune and a checkpoint download are competing for space. "
    "How can I cancel the training and leave the transfer alone?"
)


def _rebuild(selection):
    seed, rows, ops, extra, pairs = p13.inputs()
    data = [(r["prompt"], r["expected"]) for r in rows]
    split = selection["memory"]["splits"][-1]
    if len(data) != 1992 or split["training"] != len(data):
        raise ValueError("P13 development cohort changed.")
    training = [*seed, *pairs, *data]
    plan = split["experts"]
    original = programs.fit(training, (*ops, "route"), expert_plan=plan)
    if (
        p13.p9.model_sha(original) != selection["sha256"]
        or p13.p9.model_sha(original["primary"]) != selection["refitSha256"]
    ):
        raise ValueError("P13 weights changed.")
    plan = scope_experts.contrasts(plan, [*seed, *pairs, *extra, *data])
    scoped = programs.fit(training, (*ops, "scope"), expert_plan=plan)
    if any(scoped[k] != original[k] for k in ("primary", "experts", "selector")):
        raise ValueError("Expected identical primary, specialists and selector.")
    examples = [e for item in plan for e in item["scopeExamples"]]
    if not examples or scoped["scopeExtra"] != len(examples):
        raise ValueError("Scope training count changed.")
    return original, scoped, examples


def _compare(models, rows, archived, prefix):
    answers = {}
    for name, model in models.items():
        predict = programs.compile_model(model)
        answers[name] = [predict(q) for q, _ in rows]
    if answers["before"] != archived["answers"]["after"]:
        raise ValueError("P13 archived predictions changed.")
    scores = p13.p12._score(rows, answers)
    if prefix != "SWITCH":
        for score in scores.values():
            del score["both"]
    changes = p13.p12._comparisons(rows, answers, prefix)["before"]
    return dict(total=len(rows), scores=scores, answers=answers, **changes)


def _case(models, prompt, expected):
    result = dict(prompt=prompt, expected=expected)
    for name, model in models.items():
        events = []
        answer = programs.compile_model(model, audit=events.append)(prompt)
        if answer != programs.compile_model(model)(prompt) or (
            events and events[0]["answer"] != answer
        ):
            raise ValueError("Audit changed a prediction.")
        result[name] = events[0] if events else dict(answer=answer, reason="not_routed")
    return result


def run():
    selection = p13.p9.frozen(p13.DATA, study=p13.STUDY)
    report = p13.checked(p13.DATA / "report.json", REPORT)
    if (
        selection["chosen"] != "Adaptive"
        or digest(selection) != report["selectionDigest"]
    ):
        raise ValueError("Expected the archived P13 adaptive model.")
    original, scoped, examples = _rebuild(selection)
    models = dict(before=original, after=scoped)
    general = p13.checked(p13.DATA / "fresh.json", p13.FRESH)
    hard = p13.checked(p13.DATA / "challenge.json", p13.CHALLENGE)
    challenge = [(r["prompt"], r["expected"]) for r in hard]
    held = {key(q) for q, _ in [*general, *challenge]} | {key(REVERSE)}
    if any(
        key(e[f]) in held for e in examples for f in ("prompt", "target", "protected")
    ):
        raise ValueError("A scope example overlaps a diagnostic question.")
    cases = {f"SWITCH-{i:03}": _case(models, *challenge[i - 1]) for i in (98, 101)}
    cases["reversed"] = _case(models, REVERSE, "stop")
    return dict(
        development=1992,
        scopeExtra=len(examples),
        beforeSha256=selection["sha256"],
        afterSha256=p13.p9.model_sha(scoped),
        general=_compare(models, general, report, p13.STUDY.prefix),
        challenge=_compare(models, challenge, report["challenge"], "SWITCH"),
        cases=cases,
    )


if __name__ == "__main__":
    print(json.dumps(run(), indent=2))
