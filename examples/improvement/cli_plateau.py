"""Audit P23–28 CLI recordings without rerunning a model or proposing on holdouts."""

import argparse
import json
from pathlib import Path

from bluefold.engine import Problem
from yoomi import experiment, plateau, routing
from yoomi.improvement import _finite


def _failures(rows, score):
    # Older recordings store the fast answer and report the changes by ID.
    failed = {r["id"] for r in rows if r["fast"] != r["expected"]}
    fixed, lost = set(score["fixed"]), set(score["regressed"])
    if (
        score["total"] != len(rows)
        or score["fastCorrect"] != len(rows) - len(failed)
        or len(fixed) != len(score["fixed"])
        or len(lost) != len(score["regressed"])
        or not fixed <= failed
        or not lost <= {r["id"] for r in rows} - failed
    ):
        raise Problem(
            "The reported fixes and regressions do not match the fast predictions."
        )
    failed = failed - fixed | lost
    if score["correct"] != len(rows) - len(failed) or set(score["requiredFailed"]) != {
        r["id"] for r in rows if r["required"] and r["id"] in failed
    }:
        raise Problem("Reconcile the recorded score and required cases.")
    return sorted(failed)


def _cases(rows, score, selected):
    failed = set(_failures(rows, score))
    cases = []
    for r in rows:
        expected, live = r["expected"], r["live"]
        options = dict(fixed=r, **r["variants"])
        if (
            set(options) != {"fixed", "wide", "compact", "hybrid"}
            or selected not in options
            or live["variant"] != selected
            or type(live["called"]) is not bool
            or live["cost"] != (options[selected]["cost"] if live["called"] else 0)
            or live["response"]
            not in (
                r["fast"],
                options[selected]["reranked"] if live["called"] else r["fast"],
            )
            or (live["response"] != expected) != (r["id"] in failed)
        ):
            raise Problem(
                "Reproduce the selected P28 answers and recorded dispatch costs."
            )
        arms = {k: v["reranked"] == expected for k, v in options.items()}
        cases.append(
            dict(
                id=r["id"],
                passed=live["response"] == expected,
                arms=dict(arms, fast=r["fast"] == expected),
                expected=expected,
                candidates=sorted(
                    {c for v in options.values() for c in v["candidates"]}
                ),
            )
        )
    if (
        sum(r["live"]["called"] for r in rows) != score["calls"]
        or sum(r["live"]["cost"] for r in rows) != score["cost"]
        or sum(c["arms"][selected] for c in cases) != score["rerankCorrect"]
    ):
        raise Problem("The P28 call count, cost or full rerank score changed.")
    return cases


def diagnose(root: Path):
    """Read six archived runs. Only matched development cases drive escalation.

    Each source digest covers the split's records and its archived score. The
    cost estimate is milliseconds for one pass at the last measured mean.
    """
    rounds = []
    for n in range(23, 29):
        folder = root / f"p{n}"
        report = json.loads((folder / "cli.json").read_text(encoding="utf-8"))
        records = json.loads((folder / "recordings.json").read_text(encoding="utf-8"))
        splits = routing._Splits(reliability=n >= 26, recall=n == 27, joint=n == 28)
        rows = splits.read(records["development"])
        score = report["report"]["development"]
        times = report["timing"]["development"]["routed"]
        if (
            times["calls"] != score["calls"]
            or times["pairs"] != score["cost"]
            or not all(_finite(times[k]) and times[k] >= 0 for k in ("meanMs", "p95Ms"))
        ):
            raise Problem("Use the timing and scores from the same run.")
        benchmark = sorted(
            (r["id"], r["input"], r["expected"], r["required"]) for r in rows
        )
        rounds.append(
            dict(
                name=f"P{n}",
                total=score["total"],
                correct=score["correct"],
                fingerprint=experiment._fingerprint(("command-equality", benchmark)),
                sourceSha256=experiment._fingerprint([rows, score]),
                failed=_failures(rows, score),
                calls=score["calls"],
                metrics=dict(meanMs=times["meanMs"], p95Ms=times["p95Ms"]),
            )
        )

    joint = report["report"]["joint"]
    selected = joint["selected"]
    rounds[-1]["maximums"] = dict(p95Ms=joint["maxP95Ms"])
    development = plateau.diagnose(
        rounds, _cases(rows, score, selected), trial_cost=times["meanMs"] * len(rows)
    )

    # Only now inspect the other P28 splits. Never pool these with development.
    audits = {}
    for key in ("regression", "validation"):
        rows = splits.read(records[key])
        score = report["report"][key]
        audits[key] = dict(
            source=f"P28 {key}",
            sourceSha256=experiment._fingerprint([rows, score]),
            **plateau.ceiling(_cases(rows, score, selected)),
        )
    return dict(rounds=rounds, development=development, audits=audits)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("dist"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if any(
        args.output.resolve() == (args.root / f"p{n}" / name).resolve()
        for n in range(23, 29)
        for name in ("cli.json", "recordings.json")
    ):
        parser.error("Choose an output separate from the archived runs.")
    try:
        result = diagnose(args.root)
    except (OSError, ValueError, Problem, KeyError, TypeError) as exc:
        parser.error(f"Check the archived P23–28 reports and recordings. {exc}")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    dev = result["development"]
    print(dev["action"], dev["reason"])


if __name__ == "__main__":
    main()
