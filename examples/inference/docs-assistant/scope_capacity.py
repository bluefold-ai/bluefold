"""Post-evaluation diagnostic. Force every available review with a positive top score."""

import json

import scope_loop as study

from bluefold.engine.files import digest
from yoomi import intent_experts, scope_experts
from yoomi.research_program import _packed, compile_model, fit


def probe(model, rows, result, prefix):
    labels = model["labels"]
    predict = compile_model(model)
    score = _packed(model["primary"], True)
    specialists = {tuple(e["labels"]): e for e in model["experts"]}
    separate = scope_experts.compile_roles(model)
    threshold = intent_experts.ALL_METHODS[model["ops"][-1]][1]
    additional, fixed, lost, reachable = [], [], [], []
    for n, ((prompt, expected), answer) in enumerate(
        zip(rows, result["answers"]["after"], strict=True), 1
    ):
        if predict(prompt) != answer:
            raise ValueError("Frozen prediction changed.")
        name = f"{prefix}-{n:03}"
        if name in result["review"]["routed"]:
            continue
        values, bias = score(prompt)
        i, j = sorted(range(len(labels)), key=values.__getitem__, reverse=True)[:2]
        pair = tuple(sorted((labels[i], labels[j])))
        if values[i] <= bias or pair not in specialists:
            continue
        item = specialists[pair]
        if answer != labels[i] or 100 * (values[i] - values[j]) <= item["gapPct"] * (
            values[i] - bias
        ):
            raise ValueError("Skipped route disagrees with frozen limits.")
        event = {}
        override = intent_experts._vote(
            prompt,
            model["selector"],
            item["weights"],
            1 if labels[j] == pair[0] else -1,
            threshold,
            event,
            separate=separate,
        )
        proposed = labels[j] if override else answer
        # Expected labels enter only after the additional prediction.
        additional.append(
            dict(
                id=name,
                first=answer,
                second=labels[j],
                reason=event["reason"],
                answer=proposed,
            )
        )
        if labels[j] == expected:
            reachable.append(name)
        if proposed == expected and answer != expected:
            fixed.append(name)
        if proposed != expected and answer == expected:
            lost.append(name)
    return dict(
        additional=additional, correctRunnerUp=reachable, fixed=fixed, regressed=lost
    )


def run():
    selection = study.p9.frozen(study.DATA, study=study.STUDY)
    report = study.p9.p6.load(study.DATA, "report.json")
    seed, rows, ops, _, pairs = study.inputs()
    training = [*seed, *pairs, *((r["prompt"], r["expected"]) for r in rows)]
    model = fit(
        training,
        study.menu(ops)[selection["chosen"]],
        expert_plan=selection["memory"]["splits"][-1]["experts"],
    )
    if (
        study.p9.model_sha(model) != selection["sha256"]
        or digest(selection) != report["selectionDigest"]
    ):
        raise ValueError("Scope study changed.")
    general = study.checked(study.DATA / "fresh.json", study.FRESH)
    hard = study.checked(study.DATA / "challenge.json", study.CHALLENGE)
    return dict(
        sha256=selection["sha256"],
        general=probe(model, general, report, "SCOPE"),
        challenge=probe(
            model,
            [(r["prompt"], r["expected"]) for r in hard],
            report["challenge"],
            "OBJECT",
        ),
    )


if __name__ == "__main__":
    print(json.dumps(run(), indent=2))
