"""Run the public optimizer on the CLI Assistant with no case-specific edits."""

import argparse
import json
from pathlib import Path

import review_route
from continue_repair import checked, write

from yoomi import api
from yoomi.auto_improve import run

DATA = review_route.DATA.parent / "auto-improve"
FRESH = "7115394a299b9ac479797c585aa9a26d92477320342591765224d7030a831483"


def baseline():
    _, rows = review_route.dataset()
    saved = json.loads((review_route.DATA / "selection.json").read_text())
    chosen = next(t for t in saved["trials"] if t["spec"] == saved["spec"])
    records = [
        dict(id=r["id"], prompt=r["prompt"], expected=r["expected"], response=a)
        for r, a in zip(rows, chosen["answers"], strict=True)
    ]
    pairs = checked(review_route.DATA / "fresh.json", review_route.FRESH)
    answers = json.loads((review_route.DATA / "measurements.json").read_text())[
        "review"
    ]["answers"]
    records.extend(
        dict(id=f"REVIEW-{i:02d}", prompt=q, expected=y, response=a)
        for i, ((q, y), a) in enumerate(zip(pairs, answers, strict=True), 1)
    )
    return records


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("project", type=Path)
    parser.add_argument("--weights", type=Path, required=True)
    args = parser.parse_args()
    args.project.mkdir(parents=True)
    api.import_agent_run(args.project, "review-528", baseline())
    predict = review_route.load_route(args.weights)
    fresh = [
        dict(id=f"AUTO-{i:02d}", prompt=q, expected=y)
        for i, (q, y) in enumerate(checked(DATA / "fresh.json", FRESH), 1)
    ]
    report = run(args.project, "review-528", lambda q: predict(q)[0], fresh)
    write(args.project / "report.json", report)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
