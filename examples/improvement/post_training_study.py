"""Reject a frozen route on known losses before opening independent requests.

The first recorded P50 study only protected the deployed policy at selection
time. This entry point checks both references before any new submission.
It does not edit the study, choose a replacement or reopen a used panel.
"""

import argparse
from pathlib import Path

from yoomi import post_training

from . import (
    cli_check45,
    cli_check50,
    cli_demos47,
    cli_fit44,
    cli_frame45,
    cli_joint50,
    cli_training49,
    cli_trial45,
)
from .cli_discovery import _read


def preflight(folder, digest, previous):
    policy, _ = cli_joint50.verify(folder, digest)
    if policy["mode"] == "baseline":
        return dict(eligible=False, reason="No development winner.")
    cli_check45.verify(previous, cli_joint50.PREVIOUS)
    # Recover P45's predictions on the now-public P44 and P45 development
    # requests. The P50 acceptance source is never loaded by this check.
    search = _read(previous / "search.json")
    model = search["winner"]
    rules = search["arms"][model]["search"]["rules"]
    recorded = cli_trial45.classify(
        _read(previous / "history.json")["routes"]["previous"],
        _read(previous / "predictions.json")[model]["records"],
        rules,
    )
    recorded.update(_read(previous / "blind.json")["routes"]["selected"])
    expected, groups = cli_training49.panel(folder)
    history = _read(folder / "baseline.json")
    # Historical requests can veto a change but cannot justify a new one.
    historical = {
        r["id"]: r["expected"]
        for panel in cli_frame45.panels(previous).values()
        for r in panel
        if r["id"] not in groups
    }
    if history.keys() != historical.keys() | expected.keys():
        raise ValueError("Missing historical protection rows.")
    aliases = {
        r["source"].removeprefix("prior/"): r["id"]
        for r in cli_demos47.demos()
        if r["variant"] == "seed"
    }
    earlier = {k: dict(label=recorded[k], ms=0) for k in history}
    student = _read(folder / "students.json")[policy["model"]]["records"]
    active = {rule["source"] for rule in policy["rules"]}
    calls = {
        k: student[aliases.get(k, k)]
        for k, v in history.items()
        if policy["mode"] == "direct" or v["label"] in active
    }
    selected = post_training.apply(policy, history, calls)

    def dev(records):
        return {k: records[k] for k in expected}

    result = assess(expected, groups, dev(selected), dev(history), dev(earlier))
    result["historicalLosses"] = {
        key: sorted(
            k
            for k, v in historical.items()
            if ref[k]["label"] == v and selected[k]["label"] != v
        )
        for key, ref in [("baseline", history), ("previous", earlier)]
    }
    if any(result["historicalLosses"].values()):
        result.update(eligible=False, reason="regression")
    return result


def assess(expected, groups, selected, primary, earlier):
    comparisons = {
        name: post_training.compare(expected, groups, selected, ref)
        for name, ref in [("baseline", primary), ("previous", earlier)]
    }
    base = post_training.compare(expected, groups, primary, primary)
    losses = sorted(set().union(*(v["lost"] for v in comparisons.values())))
    gain = comparisons["baseline"]["complete"] - base["complete"]
    if losses:
        reason = "regression"
    elif comparisons["baseline"]["ms"] > 1.10 * base["ms"]:
        reason = "over_budget"
    elif gain <= 0:
        reason = "no_group_gain"
    else:
        reason = "eligible"
    return dict(
        eligible=reason == "eligible",
        reason=reason,
        groupGain=gain,
        losses=losses,
        comparisons=comparisons,
    )


def check(folder, digest, *, root=Path("dist"), **paths):
    decision = preflight(folder, digest, root / "p45")
    if not decision["eligible"]:
        return dict(
            decision="blocked_on_development", preflight=decision, deployed=False
        )
    return cli_check50.check(folder, digest, root=root, **paths)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--folder", type=Path, required=True)
    parser.add_argument("--digest", required=True)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("preflight").add_argument(
        "--previous", type=Path, default=Path("dist/p45")
    )
    live = commands.add_parser("check")
    cli_fit44.model_args(live)
    live.add_argument("--student-path", type=Path, required=True)
    args = vars(parser.parse_args())
    result = (preflight if args.pop("command") == "preflight" else check)(**args)
    print(result)
