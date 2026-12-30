"""Run a short, local SFT comparison using Yoomi's Python API on Apple silicon."""

import argparse
import csv
import hashlib
import json
import random
import time
from collections import Counter
from pathlib import Path

MODEL = "HuggingFaceTB/SmolLM2-135M-Instruct"
REVISION = "12fd25f77366fa6b3b4b768ec3050bf629380bac"
SHA256 = "b06e26ac675513959a63135f11b94ea7786ed02da65db93a5650d8838cbc664b"
LABELS = {"card_arrival": "DELIVERY", "change_pin": "PIN", "cancel_transfer": "CANCEL", "request_refund": "REFUND"}
SYSTEM = ("Route this banking support ticket. Reply with only one label: DELIVERY for card arrival, "
          "PIN for changing a PIN, CANCEL for cancelling a transfer, or REFUND for requesting a refund.")


def split(source, output):
    if hashlib.sha256(source.read_bytes()).hexdigest() != SHA256:
        raise ValueError("Expected the pinned Banking77 train.csv. Check the file and its line endings.")
    groups = {k: [] for k in LABELS}
    seen = set()
    with source.open(encoding="utf-8", newline="") as file:
        for row in csv.DictReader(file):
            category, text = row["category"], row["text"].strip()
            key = " ".join(text.lower().split())
            if category in groups and key not in seen:
                groups[category].append(dict(prompt=text, response=LABELS[category]))
                seen.add(key)
    rng = random.Random(42)
    train, practice = [], []
    for group in groups.values():
        if len(group) < 100:
            raise ValueError("Too few unique examples")
        rng.shuffle(group)
        train.extend(group[:80])
        practice.extend(group[80:100])
    for name, rows in (("train", train), ("practice", practice)):
        rng.shuffle(rows)
        (output / f"{name}.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")


def score(api, project, run):
    row = api.run(project, run)
    if row["state"] == "ready":
        row = api.start(project, run)
    while row["state"] in ("waiting", "running", "stalled"):
        time.sleep(1)
        row = api.run(project, run)
    if row["state"] != "finished" or row["step"] != row["settings"]["maxSteps"]:
        raise RuntimeError(row.get("reason") or "Training did not complete")
    if not row.get("answers", {}).get("practice"):
        task = api.task(api.answer(project, run, "practice")["id"], wait=180)
        if task["state"] != "done":
            raise RuntimeError(task.get("error") or "Check practice scoring in Yoomi")
    return api.training_workflow(project, run)


def verify(summary):
    """Rescore the recorded pairs without an ML environment or a training project."""
    cases = summary["cases"]
    if not summary["comparable"] or [case["id"] for case in cases] != list(range(1, 81)):
        raise ValueError("Expected 80 comparable practice cases in split order")
    if Counter(case["expected"] for case in cases) != {label: 20 for label in LABELS.values()}:
        raise ValueError("Unexpected practice label distribution")
    outcomes = []
    for case in cases:
        old = case["before"] == case["expected"]
        new = case["after"] == case["expected"]
        if old:
            outcome = "retained" if new else "regressed"
        else:
            outcome = "fixed" if new else "failing"
        if case["outcome"] != outcome:
            raise ValueError(f"Incorrect outcome for case {case['id']}")
        outcomes.append(outcome)
    counts = Counter(outcomes)
    practice = dict(total=len(cases), paired=len(cases), capped=0, unverified=0,
                    before=counts["retained"] + counts["regressed"], after=counts["retained"] + counts["fixed"])
    for outcome in ("retained", "fixed", "regressed", "failing"):
        practice[outcome] = counts[outcome]
    if practice != summary["practice"] or outcomes != summary["outcomes"]:
        raise ValueError("Comparison disagrees with practice answers")
    return practice


def recording(api, project, base, candidate):
    result = api.training_comparison(project, candidate, base)
    if not result["comparable"] or result["practice"]["paired"] != 80:
        raise RuntimeError(result["nextStep"])
    cases = []
    for i, item in enumerate(result["cases"], 1):
        row = api.training_comparison_case(project, candidate, result["stamp"], item["id"], base)
        cases.append(dict(id=i, expected=row["right"], before=row["before"].strip(),
                          after=row["after"].strip(), outcome=row["outcome"]))
    summary = {k: result[k] for k in ("practice", "loss", "comparable", "changes", "responseCounts", "recommendation")}
    summary.update(model=MODEL, revision=REVISION, trainer=api.run(project, base)["toolVersion"],
                   seed=42, batch=4, learningRate=0.001, train=320, categories=LABELS,
                   outcomes=[case["outcome"] for case in cases], cases=cases)
    verify(summary)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv", type=Path, nargs="?")
    parser.add_argument("output", type=Path, nargs="?")
    parser.add_argument("--steps", type=int, choices=range(13, 81), metavar="13..80",
                        help="Approve a second run with this many optimizer steps")
    parser.add_argument("--check", type=Path, help="Rescore a saved results.json without training")
    args = parser.parse_args()
    if args.check:
        if args.csv or args.output or args.steps:
            parser.error("Use --check on its own")
        print("Verified", verify(json.loads(args.check.read_text(encoding="utf-8"))))
        return
    if not args.csv or not args.output:
        parser.error("Supply train.csv and an output folder, or --check results.json")

    from bluefold import api

    folder = args.output.resolve()
    folder.mkdir(parents=True, exist_ok=True)
    marker = folder / "baseline.json"
    if not marker.exists():
        split(args.csv, folder)
        project = api.make_project("Banking77 routing")["folder"]
        entry = api.create_run(project, str(folder / "train.jsonl"), str(folder / "practice.jsonl"),
                               model=MODEL, revision=REVISION, system=SYSTEM, tool="mlx-lm", device="metal",
                               settings=dict(maxSteps=12, batch=4, learningRate=0.001, seed=42, evalEvery=6,
                                             timeLimitMinutes=3, answersAtOnce=1, maxNewTokens=32, keepAwake=False))
        marker.write_text(json.dumps([project, entry["run"]]))
    project, base = json.loads(marker.read_text())
    report = score(api, project, base)
    print("Baseline", report["practice"], flush=True)
    if args.steps is None:
        return
    draft = api.draft_training_trial(project, base, report["trialOptions"]["stamp"],
                                     approved=True, change={"maxSteps": args.steps})
    candidate = draft["run"]
    score(api, project, candidate)
    summary = recording(api, project, base, candidate)
    (folder / "results.json").write_text(json.dumps(summary, indent=2) + "\n")
    print("Compared", summary["practice"], flush=True)


if __name__ == "__main__":
    main()
