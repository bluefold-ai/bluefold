"""Test whether learning which action to leave alone improves identical experts."""

import routing_loop as p13

from bluefold.engine.files import digest
from yoomi.research_program import compile_model, discover_scopes

p9 = p13.p9
DATA = p13.DATA.parent / "scope-loop"
FRESH = "079942b6b8df4d6e11154b785dcb96ed3731de9b0c7fbede48ad507aa7c3529c"
CHALLENGE = "eaf1979a0129efeb2a0516196faa62837f574a5bb7019e954ff1252ac3d1d88f"
PREVIOUS = "c6cb379dcf6da29a2996ada733b64556a7364eda0423dcdf2ec461d607569925"
CONTROL = p13.CONTROL
checked = p13.checked


def inputs():
    seed, old, ops, extra, pairs = p13.inputs()
    report = checked(p13.DATA / "report.json", PREVIOUS)
    prior = p9.frozen(p13.DATA, study=p13.STUDY)
    if report["decision"] != "blocked" or report["selectionDigest"] != digest(prior):
        raise ValueError("Check the P13 reference.")
    # Verify the perfect development fit when reconstructing the reference.
    rows = [dict(r, response=r["expected"]) for r in old]
    regular = checked(p13.DATA / "fresh.json", p13.FRESH)
    targeted = checked(p13.DATA / "challenge.json", p13.CHALLENGE)
    for prefix, items, results in (
        ("ROUTE", regular, report),
        (
            "SWITCH",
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
    old = [r for r in rows if not r["id"].startswith(("ROUTE-", "SWITCH-"))]
    model = p9.p7.refit(seed, old, (ops, pairs))
    if p9.model_sha(model) != p9.frozen(p13.DATA, study=p13.STUDY)["refitSha256"]:
        raise ValueError("P13 text reference changed.")
    predict = compile_model(model)
    if any(predict(r["prompt"]) != r["response"] for r in rows):
        raise ValueError("P13 text predictions changed.")
    return predict


def menu(ops):
    return {
        CONTROL: ops,
        "Action scope": (*ops, "scope"),
        "Adaptive": (*ops, "route"),
        "Cautious action scope": (*ops, "scope_strict"),
        "Cautious adaptive": (*ops, "route_strict"),
    }


def _gate(report, challenge, selection, model, general, hard, replay):
    comparisons = (report["vsUnaugmented"], challenge["changes"]["unaugmented"])
    if all(len(c["fixed"]) <= len(c["regressed"]) for c in comparisons):
        return ["no_gain_over_same_experts"]
    return []


def additional(*args, replay=False):
    return p13.p12.additional(
        *args,
        replay=replay,
        study=STUDY,
        challenge=CHALLENGE,
        hard_prefix="OBJECT",
        compare_routes=_gate,
    )


STUDY = p9.Study(
    DATA,
    FRESH,
    digest([PREVIOUS, CHALLENGE]),
    CONTROL,
    "SCOPE",
    "cli-scope-4-v1",
    inputs,
    reference,
    menu,
    experts=True,
    gaps=True,
    discover=discover_scopes,
    additional=additional,
    cache_probes=True,
    scope=True,
)


if __name__ == "__main__":
    p9.main(STUDY)
