"""Discover recurring near misses and isolate the effect of expert-only examples."""

import expert_loop as p10

from yoomi.pair_experts import GAP_CONTROLS
from yoomi.research_program import compile_model

p9 = p10.p9
DATA = p10.DATA.parent / "gap-loop"
FRESH = "305ac76f213ec04130e41ad27ef21966f488eef750cc6ecc8359987a5fd35ad8"
PREVIOUS = "fabe68d9a0408f20ce3c771912176548b689978f5616e3a34938d607dbd61a60"
CONTROL = p10.CONTROL


def inputs():
    seed, old, ops, extra, pairs = p10.inputs()
    report = p9.p6.p5.checked(p10.DATA / "report.json", PREVIOUS)
    selection = p9.frozen(p10.DATA, study=p10.STUDY)
    if report["selected"] != selection["chosen"] or report["decision"] != "blocked":
        raise ValueError("Check the P10 experiment before using its text control.")
    rows = [dict(r, response=r["expected"]) for r in old]
    cohort = p9.p6.p5.checked(p10.DATA / "fresh.json", p10.FRESH)
    rows.extend(
        dict(id=f"EXPERT-{i:03}", prompt=q, expected=y, response=a)
        for i, ((q, y), a) in enumerate(
            zip(cohort, report["answers"]["refit"], strict=True), 1
        )
    )
    return seed, rows, ops, extra, pairs


def reference(seed, rows, ops, pairs):
    training = [r for r in rows if not r["id"].startswith("EXPERT-")]
    model = p9.p7.refit(seed, training, (ops, pairs))
    if p9.model_sha(model) != p9.frozen(p10.DATA, study=p10.STUDY)["refitSha256"]:
        raise ValueError("P10 text control weights changed.")
    predict = compile_model(model)
    if any(predict(r["prompt"]) != r["response"] for r in rows):
        raise ValueError("P10 text control predictions changed.")
    return predict


def menu(ops):
    programs = p10.menu(ops)
    augmented = {
        name + " + examples": (*ops, gap)
        for gap, base in GAP_CONTROLS.items()
        for name, recipe in programs.items()
        if recipe[-1] == base
    }
    return {**programs, **augmented}


STUDY = p9.Study(
    DATA,
    FRESH,
    PREVIOUS,
    CONTROL,
    "GAP",
    "cli-gap-4-v1",
    inputs,
    reference,
    menu,
    experts=True,
    gaps=True,
)

if __name__ == "__main__":
    p9.main(STUDY)
