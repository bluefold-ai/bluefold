"""Compare one frozen command head against the incumbent on fresh requests."""

import argparse
import hashlib
import json
from pathlib import Path

import auto_repair
import bench
import command_head as head
import continue_repair
import followup
import select_model
from command_head import DATA

from yoomi import api

FRESH = "a9f501e0c899e0484729344a4aac39720a09990a3af115a24e6d506e4b8d74a1"
FROZEN = "7b524edcf2e76e24dced732b430dec00170e0b923fae4f50d2f3468d5cceeaef"


def classify(weights, model_dir, questions):
    import numpy as np

    selection = continue_repair.checked(DATA / "selection.json", FROZEN)
    if hashlib.sha256(weights.read_bytes()).hexdigest() != selection["weights_sha256"]:
        raise ValueError("Selected weights changed")
    with np.load(weights) as params:
        return head.infer(selection["spec"], params, questions, model_dir)


def measure(weights, model_dir, folder):
    pairs = continue_repair.checked(DATA / "independent.json", FRESH)
    inputs = [dict(id=f"MODEL-{i:02d}", prompt=q) for i, (q, _) in enumerate(pairs, 1)]
    picks = classify(weights, model_dir, [r["prompt"] for r in inputs])
    if picks != data_json("independent-picks.json"):
        raise ValueError("Head decisions changed")
    print("Predictions matched, abstentions:", picks.count(None), flush=True)
    data = followup.measure(
        folder, bench.load_model(model_dir), "independent", "explicit", inputs
    )
    recorded = data_json("independent-explicit.json")
    for actual, expected in zip(data["rows"], recorded["rows"], strict=True):
        if any(
            actual[m + k] != expected[m + k]
            for m in followup.MODES
            for k in ("_ids", "_answer", "_capped")
        ):
            raise ValueError("Fallback has changed")
    print(
        "Fallback cache differences:", followup.timing(data)["mismatches"], flush=True
    )


def data_json(file):
    return json.loads((DATA / file).read_text())


def replay_dev(project):
    _, rows = head.datasets()
    selected = continue_repair.checked(DATA / "selection.json", FROZEN)
    heads = []
    for trial in data_json("folds.json"):
        spec = trial["spec"]
        answers, calls = select_model.routed(rows, trial["picks"], spec["models"])
        heads.append(
            dict(
                **trial,
                name=select_model.name(spec),
                answers=answers,
                **select_model.evaluate(rows, answers, calls),
            )
        )
    winner, reports = select_model.choose(project, rows, heads)
    if (
        reports != selected["trials"]
        or winner["spec"] != selected["spec"]
        or winner["name"] != selected["selected"]
    ):
        raise ValueError("Selection has changed")
    answers, calls = select_model.routed(
        rows, selected["refit"]["picks"], winner["spec"]["models"]
    )
    report = select_model.compare(project, "incumbent-216", "refit-216", rows, answers)
    if calls != selected["refit"]["calls"] or report != selected["refit"]["report"]:
        raise ValueError("Refitted model has changed")


def fresh(project):
    selected = continue_repair.checked(DATA / "selection.json", FROZEN)
    pairs = continue_repair.checked(DATA / "independent.json", FRESH)
    inputs = [dict(id=f"MODEL-{i:02d}", prompt=q) for i, (q, _) in enumerate(pairs, 1)]
    picks = continue_repair.checked(
        DATA / "independent-picks.json",
        "87d5edade5ace31dd4869726f4502096e7116e21ff720e32fe94eb74a1322092",
    )
    if any(p is not None and p not in head.LABELS for p in picks):
        raise ValueError("Unknown command")
    continue_repair.checked(
        DATA / "independent-explicit.json",
        "43b78dd3d5c9c986d57319cd09d24aaebd13292640c5f9ad861edea365f2cb60",
    )
    data = followup.measure(DATA, None, "independent", "explicit", inputs)
    idx = auto_repair.index(continue_repair.frozen()["aliases"])
    reports = {}
    for mode in followup.MODES:
        rows = []
        for (q, expected), result in zip(pairs, data["rows"], strict=True):
            direct = auto_repair.route(q, idx)
            if result[mode + "_capped"]:
                raise ValueError("Truncated fallback")
            rows.append(
                dict(
                    id=result["id"],
                    prompt=q,
                    expected=expected,
                    after=direct or result[mode + "_answer"],
                    afterCall=direct is None,
                    model=result[mode + "_answer"],
                )
            )
        base = "fresh-router-" + mode
        select_model.baseline(project, base, rows)
        answers, calls = select_model.routed(rows, picks, selected["spec"]["models"])
        report = select_model.compare(
            project, base, "fresh-head-" + mode, rows, answers
        )
        reports[mode] = dict(
            router_calls=sum(r["afterCall"] for r in rows),
            head_calls=calls,
            deferred=picks.count(None),
            **report,
        )
    mismatch = followup.timing(data)["mismatches"]
    return dict(**reports, cache_disagreements=mismatch), rows, answers


def queue(project, test, fresh_rows, fresh_answers):
    _, rows = head.datasets()
    selected = continue_repair.checked(DATA / "selection.json", FROZEN)
    refit = selected["refit"]
    old_answers, _ = select_model.routed(
        rows, refit["picks"], selected["spec"]["models"]
    )
    all_rows = rows + fresh_rows
    answers = old_answers + fresh_answers
    baseline, version = "previous-312", "candidate-312"
    select_model.baseline(project, baseline, all_rows)
    select_model.compare(project, baseline, version, all_rows, answers)
    memory = api.regression_memory(project, baseline, [version])
    pending = set(memory["unresolved"])
    for mode in followup.MODES:
        pending.update(
            api.regression_memory(project, "fresh-head-" + mode, [])["unresolved"]
        )
    pending.update(test["cache_disagreements"])
    # The previous queue began with 26 open failures and 85 repaired cases.
    priority = set(memory["priority"]) | {r["id"] for r in rows[:111]}
    queue = sorted(
        memory["inputs"],
        key=lambda r: (r["id"] not in pending, r["id"] not in priority),
    )
    if len(queue) != 312 or len({r["id"] for r in queue}) != 312:
        raise ValueError("Queue is incomplete")
    (project / "next.jsonl").write_text("".join(json.dumps(r) + "\n" for r in queue))
    failures = [
        dict(**r, candidate=p)
        for r, p in zip(all_rows, answers, strict=True)
        if r["id"] in pending
    ]
    (project / "failures.jsonl").write_text(
        "".join(json.dumps(r) + "\n" for r in failures)
    )
    cv = next(t for t in selected["trials"] if t["name"] == selected["selected"])
    clean = (
        cv["fixes"] > 0
        and not cv["regressions"]
        and refit["report"]["status"] == "passed"
    )
    passed = (
        clean
        and not pending
        and all(test[m]["status"] == "passed" for m in followup.MODES)
    )
    return dict(
        independent=test,
        next_failures=sorted(pending),
        decision="review" if passed else "blocked",
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--project", required=True, type=Path, help="New folder for Yoomi replay"
    )
    parser.add_argument(
        "--weights",
        type=Path,
        help="Recheck frozen predictions on Metal using this .npz",
    )
    parser.add_argument(
        "--model-dir", type=Path, help="Local Qwen2.5 fallback snapshot"
    )
    args = parser.parse_args()
    if bool(args.model_dir) != bool(args.weights):
        parser.error("Supply --weights and --model-dir together")
    args.project.mkdir(parents=True)
    replay_dev(args.project)
    if args.weights:
        measure(args.weights, args.model_dir, args.project)
    summary = queue(args.project, *fresh(args.project))
    if summary != data_json("report.json"):
        raise ValueError("Independent comparison changed")
    print("Verified", summary["decision"], "Remaining:", len(summary["next_failures"]))


if __name__ == "__main__":
    main()
