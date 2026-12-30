"""Compare routing choices against the completed CLI assistant experiments."""

import json
from pathlib import Path

import assistant
import followup

from yoomi import api

HERE = Path(__file__).resolve().parent
STUDY = HERE / "comparison"
POLICIES = ("lookup", "0.25", "0.5", "1", "2", "4", "explicit")
STAGES = {
    "dev": ("base", "catalog", "retrieval", "explicit"),
    "first": ("base", "retrieval", "explicit"),
    "fresh": ("base", "explicit"),
}


def uses_model(policy, gap):
    if policy not in POLICIES:
        raise ValueError("Unknown route")
    return policy == "explicit" or (policy != "lookup" and gap < float(policy))


def observations():
    """Summarize all development records, without loading the challenge."""
    rows = []
    for name, variants in STAGES.items():
        filename, prefix, _ = followup.SETS[name]
        pairs = json.loads((HERE / filename).read_text())
        inputs = [
            dict(id=f"{prefix}-{i:02d}", prompt=q) for i, (q, _) in enumerate(pairs, 1)
        ]
        versions = {
            v: followup.measure(HERE / "runs", None, name, v, inputs)["rows"]
            for v in variants
        }
        for i, (question, expected) in enumerate(pairs):
            hit, gap = assistant.best_match(question)
            row = dict(
                id=inputs[i]["id"],
                expected=expected,
                lookup=hit.partition(":")[0],
                gap=gap,
            )
            for variant, results in versions.items():
                item = results[i]
                if any(item[m + "_capped"] for m in followup.MODES):
                    raise ValueError("The study assumes complete command names")
                row[variant] = [item[m + "_answer"] for m in followup.MODES]
            rows.append(row)
    return rows


def history(project, rows):
    """Rebuild a failure queue from the saved project. Include prior passes in every check."""
    cases = {row["id"]: row for row in rows}
    priority, versions, inputs = [], {}, []
    for name, variants in STAGES.items():
        past = [name + "-lookup"]
        past += [f"{name}-{v}-{mode}" for v in variants[1:] for mode in followup.MODES]
        memory = api.regression_memory(project, name + "-base", past)
        if memory["nextAction"] != "verify":
            raise ValueError(
                "Repair outstanding failures before trying a cheaper route"
            )
        versions.update({v["version"]: v["failed"] for v in memory["versions"]})
        priority.extend(memory["priority"])
        inputs.extend(memory["inputs"])
    if len(inputs) != len(cases) or {item["id"] for item in inputs} != cases.keys():
        raise ValueError("Incomplete development history")
    # Rank the policies by model calls. Only a complete pass can qualify.
    policies = {}
    for policy in POLICIES:
        failed = []
        calls = 0
        for name in STAGES:
            for q in inputs:
                key = q["id"]
                if not key.startswith(followup.SETS[name][1] + "-"):
                    continue
                if uses_model(policy, cases[key]["gap"]):
                    calls += 1
                    if any(
                        key in versions[f"{name}-explicit-{m}"] for m in followup.MODES
                    ):
                        failed.append(key)
                elif key in versions[name + "-lookup"]:
                    failed.append(key)
        policies[policy] = dict(model_calls=calls, failed=sorted(failed))
    risk = set(priority)
    ordered = [x for x in inputs if x["id"] in risk] + [
        x for x in inputs if x["id"] not in risk
    ]
    return dict(
        priority=sorted(priority), failures=versions, policies=policies
    ), ordered


def recommend(policies):
    eligible = [p for p in POLICIES if not policies[p]["failed"]]
    return min(
        reversed(eligible), key=lambda p: policies[p]["model_calls"], default=None
    )


def retest(project, rows):
    """Exercise the selected policy against every saved question, priority cases first."""
    memory, ordered = history(project, rows)
    choice = recommend(memory["policies"])
    if choice is None:
        raise ValueError("No policy qualified")
    by_id = {r["id"]: r for r in rows}
    # The latest completed experiment alone can favor a different route.
    last = [r for r in rows if r["id"].startswith("FRESH-")]
    last_only = {
        p: dict(
            model_calls=sum(uses_model(p, r["gap"]) for r in last),
            failed=[
                r["id"]
                for r in last
                if any(
                    a != r["expected"]
                    for a in (
                        r["explicit"] if uses_model(p, r["gap"]) else [r["lookup"]]
                    )
                )
            ],
        )
        for p in POLICIES
    }
    last_winner = recommend(last_only)
    tests = []
    for item in ordered:
        r = by_id[item["id"]]
        use_model = uses_model(choice, r["gap"])
        replies = r["explicit"] if use_model else [r["lookup"]] * 2
        if replies != [r["expected"]] * 2:
            raise ValueError("The chosen route did not pass the saved control")
        tests.append(dict(**item, route="explicit" if use_model else "lookup"))
    return dict(
        priority=memory["priority"],
        last_only=last_winner,
        policies=memory["policies"],
        selected=choice,
        retest=tests,
    )
