"""Rescore the website's recorded CLI answers with Yoomi. No commands are executed."""

import json
import tempfile
from pathlib import Path

from bluefold import regression_gate
from yoomi import api

DATA = Path(__file__).resolve().parents[3] / "site/assets/cli-study.json"


def check(rows, *, size, calls, passes, fixed, regressed, status):
    if len(rows) != size:
        raise ValueError("Unexpected number of questions")
    for key, count in zip(("before", "after"), calls, strict=True):
        flags = [row[key + "Call"] for row in rows]
        if not all(type(flag) is bool for flag in flags) or sum(flags) != count:
            raise ValueError(f"Different model call count for {key}")
        if any(row[key + "Call"] and row[key] != row["model"] for row in rows):
            raise ValueError(f"The {key} fallback differs from the Qwen control")

    with tempfile.TemporaryDirectory() as project:
        for version in ("before", "model", "after"):
            answers = [
                dict(
                    id=r["id"],
                    prompt=r["prompt"],
                    expected=r["expected"],
                    response=r[version],
                )
                for r in rows
            ]
            api.import_agent_run(project, version, answers)
        for baseline in ("before", "model"):
            card = api.agent_scorecard(project, baseline, "after", for_regression=True)
            result = regression_gate.evaluate(card)
            if (
                result["cases"] != size
                or result["excluded"]
                or result["before"]["unverified"]
                or result["after"]["unverified"]
                or result["before"]["pass"] != passes[baseline]
                or result["after"]["pass"] != passes["after"]
                or result["fixed"] != fixed[baseline]
                or result["regressed"] != regressed
                or result["status"] != status
            ):
                raise ValueError(
                    f"Unexpected {baseline} comparison on {size} questions"
                )
            print(
                f"  vs {baseline}  {result['before']['pass']}/{size} -> {result['after']['pass']}/{size}"
                f"  {result['fixed']} fixed, {result['regressed']} regressed, {result['after']['fail']} still open"
                f"  {result['status'].upper()}"
            )
    print(f"  Qwen calls per pass  {calls[0]} -> {calls[1]}  (always Qwen {size})")


def main():
    data = json.loads(DATA.read_text(encoding="utf-8"))
    rows = data["known"] + data["fresh"]
    if len({r["prompt"].strip().casefold() for r in rows}) != len(rows):
        raise ValueError("Repeated question in the study")
    print("Known questions")
    check(
        data["known"],
        size=96,
        calls=(7, 5),
        passes=dict(before=84, model=86, after=96),
        fixed=dict(before=12, model=10),
        regressed=0,
        status="passed",
    )
    print("New questions")
    check(
        data["fresh"],
        size=48,
        calls=(9, 8),
        passes=dict(before=26, model=26, after=31),
        fixed=dict(before=7, model=7),
        regressed=2,
        status="failed",
    )
    print("Both decisions reproduced. The new questions blocked the change.")


if __name__ == "__main__":
    main()
