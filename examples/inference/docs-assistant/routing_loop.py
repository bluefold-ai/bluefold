"""Retain useful command experts and learn their review limits from earlier rounds."""

import intent_loop as p12

from bluefold.engine.files import digest
from yoomi.auto_improve import _measure
from yoomi.research_program import compile_model, discover_routes

p9 = p12.p9
DATA = p12.DATA.parent / "routing-loop"
FRESH = "23914333d31b3397ae77af22f0cefb090c455b2b51561ee6ebd72f4aa8fd1adf"
CHALLENGE = "1cc60978b08dc516d33e79f0a28569bc0fb962c8eee745834d9ca7110f110372"
PREVIOUS = "8346bb150b8441e8c693b0bbed13e669c30b64b7d3ed349ba23c5ba977d7237d"
CONTROL = p12.CONTROL
checked = p12.checked


def _previous(seed, old, ops, pairs):
    model = p9.p7.refit(seed, old, (ops, pairs))
    if p9.model_sha(model) != p9.frozen(p12.DATA, study=p12.STUDY)["refitSha256"]:
        raise ValueError("P12 text reference changed.")
    return compile_model(model)


def inputs():
    seed, old, ops, extra, pairs = p12.inputs()
    report = checked(p12.DATA / "report.json", PREVIOUS)
    prior = p9.frozen(p12.DATA, study=p12.STUDY)
    if report["decision"] != "blocked" or report["selectionDigest"] != digest(prior):
        raise ValueError("Check the P12 reference.")
    predict = _previous(seed, old, ops, pairs)
    rows = [dict(r, response=predict(r["prompt"])) for r in old]
    regular = checked(p12.DATA / "fresh.json", p12.FRESH)
    targeted = checked(p12.DATA / "challenge.json", p12.CHALLENGE)
    for prefix, items, results in (
        ("INTENT", regular, report),
        (
            "FOCUS",
            [(q["prompt"], q["expected"]) for q in targeted],
            report["challenge"],
        ),
    ):
        rows.extend(
            dict(id=f"{prefix}-{i:03}", prompt=q, expected=y, response=a)
            for i, ((q, y), a) in enumerate(
                zip(items, results["answers"]["refit"], strict=True), 1
            )
        )
    return seed, rows, ops, extra, pairs


def reference(seed, rows, ops, pairs):
    old = [r for r in rows if not r["id"].startswith(("INTENT-", "FOCUS-"))]
    predict = _previous(seed, old, ops, pairs)
    if any(predict(r["prompt"]) != r["response"] for r in rows):
        raise ValueError("P12 text predictions changed.")
    return predict


def menu(ops):
    return {
        CONTROL: ops,
        "Adaptive": (*ops, "route"),
        "Adaptive without contrasts": (*ops, "route_plain"),
        "Cautious adaptive": (*ops, "route_strict"),
        "Cautious adaptive without contrasts": (*ops, "route_strict_plain"),
    }


def _controls(model, plan):
    """Hold the learned weights constant. Only the runtime routing table changes."""
    current, fixed = [], []
    for item, spec in zip(model["experts"], plan, strict=True):
        if (item["labels"], item["gapPct"]) != (spec["labels"], spec["gapPct"]):
            raise ValueError("Frozen expert limits changed.")
        fixed.append(dict(item, gapPct=25))
        if not spec["remembered"]:
            current.append(fixed[-1])
    return dict(current=dict(model, experts=current), fixed=dict(model, experts=fixed))


def _compare_routes(report, challenge, selection, model, general, hard, replay):
    plan = selection["memory"]["splits"][-1]["experts"]
    controls = _controls(model, plan)
    checks, reasons = {}, []
    improved = False
    for name, prefix, rows, result in (
        ("general", STUDY.prefix, general, report),
        ("challenge", "SWITCH", hard, challenge),
    ):
        predict = {k: compile_model(m) for k, m in controls.items()}
        if replay:
            answers = {k: [fn(q) for q, _ in rows] for k, fn in predict.items()}
            timing = report["routing"][name]["timing"]
        else:
            measured, times = _measure(
                predict["current"],
                None,
                [dict(prompt=q) for q, _ in rows],
                10,
                predict["fixed"],
            )
            answers = dict(current=measured["before"], fixed=measured["after"])
            timing = dict(current=times["before"], fixed=times["after"])
        changes = p12._comparisons(
            rows, dict(answers, after=result["answers"]["after"]), prefix
        )
        memory = p12._comparisons(
            rows, dict(current=answers["current"], after=answers["fixed"]), prefix
        )["current"]
        scores = p12._score(rows, answers)
        if name == "general":
            for score in scores.values():
                del score["both"]
        checks[name] = dict(
            answers=answers,
            timing=timing,
            scores=scores,
            changes=changes,
            memory=memory,
            reviews={
                k: p9.reviews(m, rows, answers[k], prefix=prefix)
                for k, m in controls.items()
            },
        )
        for arm, change in changes.items():
            if change["regressed"]:
                reasons.append(f"{name}_regression_vs_{arm}")
        if len(changes["fixed"]["fixed"]) > len(changes["fixed"]["regressed"]):
            improved = True
    if not improved:
        reasons.append("no_gain_over_fixed_routing")
    if replay and report.get("routing") != checks:
        raise ValueError("Fixed-gap control predictions or routing changed.")
    report["routing"] = checks
    return reasons


def additional(*args, replay=False):
    return p12.additional(
        *args,
        replay=replay,
        study=STUDY,
        challenge=CHALLENGE,
        hard_prefix="SWITCH",
        compare_routes=_compare_routes,
    )


STUDY = p9.Study(
    DATA,
    FRESH,
    digest([PREVIOUS, CHALLENGE]),
    CONTROL,
    "ROUTE",
    "cli-routing-4-v2",
    inputs,
    reference,
    menu,
    experts=True,
    gaps=True,
    discover=discover_routes,
    additional=additional,
    cache_probes=True,
)

if __name__ == "__main__":
    p9.main(STUDY)
