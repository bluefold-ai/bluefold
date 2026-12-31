"""Re-run the queue simulation and audit the recorded model and cache comparisons."""

import argparse
import json

from . import agent, serving, training


def reports():
    relay = agent.run()
    if relay != json.loads((agent.DATA / "report.json").read_text(encoding="utf-8")):
        raise ValueError("Queue replay disagrees with the original experiment.")
    return {
        "FIFO relay": relay,
        "Intent classification": training.replay(training.HERE / "results.json"),
        "Booking extraction": serving.replay(),
    }


def describe(result):
    stage = "validation" if result["validation"] else "development"
    trial = result["validation"] or result["history"][0]
    metrics = trial["metrics"]
    fields = [f"{metrics['correct']}/{metrics['total']} passed"]
    for key, label in (
        ("maxCalls", "peak calls"),
        ("tokens", "tokens"),
        ("medianTtftMs", "median TTFT (ms)"),
        ("p95TtftMs", "p95 TTFT (ms)"),
        ("cacheBuildMs", "cache setup (ms)"),
    ):
        if key in metrics:
            fields.append(f"{label} {metrics[key]:.7g}")
    fields.extend(trial["reasons"])
    return f"{trial['name']}  {stage}  " + ", ".join(fields) + "  " + result["decision"]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--json", action="store_true", help="Print the complete paired reports."
    )
    args = parser.parse_args()
    result = reports()
    if args.json:
        print(json.dumps(result, indent=2, allow_nan=False))
    else:
        for name, report in result.items():
            print(name)
            for arm in ("cold", "transfer"):
                print(f"  {arm:<9} {describe(report[arm])}")
