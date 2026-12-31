"""Train small binary experts only for label pairs confused inside training folds."""

import architecture_loop as p9

from yoomi.research_program import compile_model

DATA = p9.DATA.parent / "expert-loop"
FRESH = "d23de55901eb5970341d9c59adf390a4e9052980f661ca905d0b63fd3fb4d4c7"
PREVIOUS = "ab205a123f2fe6c24c27c0caed328f0cf5b4520412a33295736cabe5f9be4904"
CONTROL = "Text refit"


def inputs():
    seed, old, ops, extra, pairs = p9.inputs()
    report = p9.p6.p5.checked(p9.DATA / "report.json", PREVIOUS)
    selection = p9.frozen(p9.DATA)
    if report["selected"] != selection["chosen"] or report["decision"] != "blocked":
        raise ValueError("Check the P9 experiment before using its text control.")
    rows = [dict(r, response=r["expected"]) for r in old]
    cohort = p9.p6.p5.checked(p9.DATA / "fresh.json", p9.FRESH)
    rows.extend(
        dict(id=f"ARCH-{i:03}", prompt=q, expected=y, response=a)
        for i, ((q, y), a) in enumerate(
            zip(cohort, report["answers"]["refit"], strict=True), 1
        )
    )
    return seed, rows, ops, extra, pairs


def reference(seed, rows, ops, pairs):
    training = [r for r in rows if not r["id"].startswith("ARCH-")]
    model = p9.p7.refit(seed, training, (ops, pairs))
    if p9.model_sha(model) != p9.frozen(p9.DATA)["refitSha256"]:
        raise ValueError("P9 text control weights changed.")
    predict = compile_model(model)
    if any(predict(r["prompt"]) != r["response"] for r in rows):
        raise ValueError("P9 text control predictions changed.")
    return predict


def menu(ops):
    return {
        CONTROL: ops,
        "Words 25%": (*ops, "expert_words"),
        "Fragments 25%": (*ops, "expert_fragments"),
        "Words 50%": (*ops, "expert_words_wide"),
        "Fragments 50%": (*ops, "expert_fragments_wide"),
    }


STUDY = p9.Study(
    DATA,
    FRESH,
    PREVIOUS,
    CONTROL,
    "EXPERT",
    "cli-expert-4-v1",
    inputs,
    reference,
    menu,
    experts=True,
)

if __name__ == "__main__":
    p9.main(STUDY)
