"""Audit the three P16 workloads offline and show the decision at each stage."""

import argparse
import json

from . import finetune, serving, workflow


def reports():
    agent = workflow.run()
    if agent != json.loads((workflow.DATA / "report.json").read_text(encoding="utf-8")):
        raise ValueError("Order workflow no longer matches the recorded decision.")
    return {
        "Orders": agent,
        "Tickets": finetune.replay(finetune.HERE / "results.json"),
        "Tickets (short labels)": finetune.replay(
            finetune.HERE / "control.json", codes=True
        ),
        "Catalog": serving.replay(serving.HERE / "results.json"),
    }


def summary(report):
    metric = report["goal"]["metric"]

    def describe(stage, before, trial):
        after = trial["metrics"]
        if metric == "accuracy":
            change = (
                f"{before['correct']} -> {after['correct']} correct of {after['total']}"
            )
        else:
            change = f"{metric} {before[metric]:.7g} -> {after[metric]:.7g}"
        reasons = ", ".join(trial["reasons"])
        detail = f"{len(trial['fixed'])} fixed, {len(trial['regressed'])} regressed"
        if "calls" in before:
            detail += f", {before['calls']} -> {after['calls']} calls"
        if "tokens" in before:
            detail += f", {before['tokens']} -> {after['tokens']} tokens"
        if "sameTokens" in after:
            detail += (
                f", {after['sameTokens']}/{after['total']} token sequences identical"
            )
        return f"  {stage} {trial['name']}  {change}, {detail}" + (
            f"  ({reasons})" if reasons else ""
        )

    lines = [describe("development", report["baseline"], t) for t in report["history"]]
    check = report["validation"]
    lines.append(
        describe("validation", check["baseline"], check)
        if check
        else "  validation unused"
    )
    return "\n".join(lines)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--json", action="store_true", help="Print the full optimizer reports."
    )
    args = parser.parse_args()
    results = reports()
    if args.json:
        print(json.dumps(results, indent=2, allow_nan=False))
    else:
        for title, report in results.items():
            print(f"{title}  {report['decision']}")
            print(summary(report))
