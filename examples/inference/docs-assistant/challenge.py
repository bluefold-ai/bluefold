"""Check the frozen routing decisions and collect failures for the next experiment."""

import argparse
import hashlib
import json
import tempfile
from pathlib import Path

import assistant
import bench
import followup
import routes

from bluefold import regression_gate
from yoomi import api


def frozen_inputs():
    raw = (routes.HERE / "challenge.json").read_text().encode()
    if (
        hashlib.sha256(raw).hexdigest()
        != "e039d356b8d9a09eaa5924649970ff037e913507a33f10d3e204843db97cef8c"
    ):
        raise ValueError("Different challenge questions")
    return [
        dict(id=f"TEST-{i:02d}", prompt=q, expected=a)
        for i, (q, a) in enumerate(json.loads(raw), 1)
    ]


def rerun_queue(project, folder, runtime, queue, policy, references):
    """Run the model on just the selected questions in the new regression order."""
    requests = []
    answers = {}
    for item in queue:
        line, gap = assistant.best_match(item["prompt"])
        if routes.uses_model(policy, gap):
            requests.append(item)
        else:
            answers[item["id"]] = line.partition(":")[0]
    if requests:
        run = followup.measure(folder, runtime, "queue", "explicit", requests)
        if followup.timing(run)["mismatches"]:
            raise ValueError("Cache disagreement during the retest")
        for row in run["rows"]:
            if row["reuse_capped"]:
                raise ValueError("Truncated response during the retest")
            answers[row["id"]] = row["reuse_answer"]
    baseline = [
        dict(
            **item,
            expected=references[item["id"]][0],
            response=references[item["id"]][1],
        )
        for item in queue
    ]
    api.import_agent_run(project, "explicit-96", baseline)
    suite = api.regression_suite(project, "explicit-96")
    replies = [dict(id=r["id"], response=answers[r["id"]]) for r in suite["inputs"]]
    api.score_traces(project, "explicit-96", "routed-96", suite["stamp"], replies)
    card = api.agent_scorecard(project, "explicit-96", "routed-96", for_regression=True)
    gate = regression_gate.evaluate(card)
    return dict(
        calls=len(requests),
        correct=gate["after"]["pass"],
        issues=gate["issues"],
        status=gate["status"],
    )


def evaluate(project, folder, runtime):
    # Only development data may influence the route.
    report = followup.experiment(project, routes.HERE / "runs", None)
    if report != json.loads((routes.HERE / "runs/report.json").read_text()):
        raise ValueError("Saved development evidence changed")
    rows = routes.observations()
    plan = routes.retest(project, rows)
    decisions = json.loads((routes.STUDY / "decisions.json").read_text())
    if len(decisions["runs"]) != 6:
        raise ValueError("Freeze all paired decisions first")
    choices = [r["answer"]["policy"] for r in decisions["runs"] if "answer" in r]

    cases = frozen_inputs()
    inputs = [dict(id=r["id"], prompt=r["prompt"]) for r in cases]
    model = {
        v: followup.measure(folder, runtime, "test", v, inputs)
        for v in ("base", "explicit")
    }
    matches = [assistant.best_match(r["prompt"]) for r in inputs]
    known = {r["expected"] for r in rows}
    results = {}
    policies = list(
        dict.fromkeys(["explicit", "base", "lookup", *choices, plan["selected"]])
    )
    for policy in policies:
        calls = [
            policy == "base" or routes.uses_model(policy, gap) for _, gap in matches
        ]
        data = model["base" if policy == "base" else "explicit"]
        names = {}
        disagreements = []
        for mode in followup.MODES:
            names[mode] = version = f"test-{policy}-{mode}"
            records = []
            for r, hit, use, out in zip(
                cases, matches, calls, data["rows"], strict=True
            ):
                if use:
                    response, capped = out[mode + "_answer"], out[mode + "_capped"]
                    if mode == "full" and out["full_ids"] != out["reuse_ids"]:
                        disagreements.append(r["id"])
                else:
                    response, capped = hit[0].partition(":")[0], False
                records.append(dict(**r, response=response, capped=capped))
            api.import_agent_run(project, version, records)
        results[policy] = dict(calls=sum(calls), mismatches=disagreements)
        for mode, version in names.items():
            # Compare like with like. The explicit control is compared with itself
            # across cache modes, never treated as a newly improved configuration.
            reference = "test-explicit-" + mode
            if policy == "explicit":
                reference = names["reuse" if mode == "full" else "full"]
            card = api.agent_scorecard(project, reference, version, for_regression=True)
            check = regression_gate.evaluate(card)
            failed = [
                r["name"] for r in card["rows"] if r["after"]["checked"] == "fail"
            ]
            if check["after"]["unverified"] or check["excluded"]:
                raise ValueError("Unverified or missing output in the routing study")
            results[policy][mode] = dict(
                correct=check["after"]["pass"],
                original_commands=sum(
                    c["expected"] in known and c["id"] not in failed for c in cases
                ),
                additional_commands=sum(
                    c["expected"] not in known and c["id"] not in failed for c in cases
                ),
                failed=failed,
                fixed=check["fixed"],
                regressed=check["regressed"],
                status=check["status"],
            )
        results[policy]["passed"] = not disagreements and all(
            results[policy][m]["status"] == "passed" for m in followup.MODES
        )
    latest = plan["selected"]
    prior = [
        p
        for p in dict.fromkeys(["base", "lookup", "explicit", *choices])
        if p != latest
    ]
    versions = [f"test-{p}-{m}" for p in [*prior, latest] for m in followup.MODES]
    memory = api.regression_memory(project, versions[0], versions[1:])
    # Current failures first, repaired cases from both stages next, then controls.
    priority = set(memory["priority"] + plan["priority"])
    combined = memory["inputs"] + plan["retest"]
    queue = [
        dict(id=r["id"], prompt=r["prompt"])
        for r in sorted(combined, key=lambda row: row["id"] not in priority)
    ]
    references = {r["id"]: (r["expected"], r["explicit"][1]) for r in rows}
    references.update(
        {
            r["id"]: (r["expected"], out["reuse_answer"])
            for r, out in zip(cases, model["explicit"]["rows"], strict=True)
        }
    )
    if any(r["reuse_capped"] for r in model["explicit"]["rows"]):
        raise ValueError("Cannot use a truncated control")
    rerun = rerun_queue(project, folder, runtime, queue, latest, references)
    if {r["id"] for r in rerun["issues"]} != set(memory["unresolved"]):
        raise ValueError("The queue did not reproduce the observed failures")
    return dict(
        development=dict(
            priority=plan["priority"],
            last_only=plan["last_only"],
            selected=latest,
            policies=plan["policies"],
        ),
        challenge=results,
        queue=rerun,
        nextAction=memory["nextAction"],
        unresolved=memory["unresolved"],
        priority_count=len(priority),
        controls=len(queue) - len(priority),
    ), queue


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group(required=True)
    modes.add_argument(
        "--check", nargs="?", const=routes.STUDY, type=Path, help="rescore on CPU"
    )
    modes.add_argument(
        "--record", type=Path, help="repeat both MLX runs in a new directory"
    )
    parser.add_argument("--model-dir", type=Path)
    parser.add_argument(
        "--project", type=Path, help="persist the replay in a new project"
    )
    args = parser.parse_args()
    folder = args.record or args.check
    if args.record:
        folder.mkdir(parents=True)
    elif args.model_dir:
        parser.error("--model-dir requires --record")
    if args.project:
        args.project.mkdir(parents=True)
    runtime = bench.load_model(args.model_dir) if args.record else None
    with tempfile.TemporaryDirectory() as tmp:
        summary, queue = evaluate(args.project or Path(tmp), folder, runtime)
    path = folder / "results.json"
    if args.record:
        path.write_text(json.dumps(summary, indent=2) + "\n")
    elif summary != json.loads(path.read_text()):
        raise ValueError("The routing evidence differs from the saved comparison")
    if args.project:
        (args.project / "next.jsonl").write_text(
            "".join(json.dumps(row) + "\n" for row in queue)
        )
    for policy, result in summary["challenge"].items():
        print(
            policy,
            result["calls"],
            "calls",
            result["full"]["correct"],
            "full",
            result["reuse"]["correct"],
            "warm",
            "PASS" if result["passed"] else "BLOCK",
        )
    print(
        summary["nextAction"],
        len(summary["unresolved"]),
        "current failures,",
        summary["priority_count"],
        "priority cases,",
        summary["controls"],
        "controls",
    )


if __name__ == "__main__":
    main()
