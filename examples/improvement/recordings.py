"""Replay two measured comparisons offline with python -m examples.improvement.recordings."""

import json
import math
import re
from importlib import import_module
from pathlib import Path
from statistics import median

from yoomi.improvement import Goal, Measurement, optimize

EXAMPLES = Path(__file__).resolve().parents[1]


def _load(folder):
    return json.loads((EXAMPLES / folder / "results.json").read_text(encoding="utf-8"))


def training():
    """Rank by practice accuracy, preserving every previously correct ticket."""
    data = _load("post-training/banking77")
    # The recording's own verifier checks the split, case IDs and saved outcome counts.
    import_module("examples.post-training.banking77.run").verify(data)
    (change,) = data["changes"]
    if change["key"] != "maxSteps" or data["comparable"] is not True:
        raise ValueError("Expected a comparable pair differing only in maxSteps.")

    def measure(arm):
        outcomes = {}
        for case in data["cases"]:
            answer = case[arm]
            if not isinstance(answer, str) or not answer.strip():
                raise ValueError("Missing ticket answer.")
            outcomes[str(case["id"])] = answer == case["expected"]
        return Measurement(
            outcomes, metrics=dict(maxSteps=change[arm], loss=data["loss"][arm])
        )

    return optimize(
        measure("before"),
        {f"maxSteps={change['after']}": lambda: measure("after")},
        goal=Goal(metric="accuracy"),
        budget=1,
    )


def _valid_ms(value):
    return type(value) in (int, float) and math.isfinite(value) and value > 0


def inference():
    """Minimize warm first-token latency with correct answers and exact token parity."""
    data = _load("inference/prefix-cache")
    rows = data["rows"]
    if not (
        len(rows) == data["cases"] == 24
        and data["rounds"] == 3
        and data["greedy"] is True
    ):
        raise ValueError("Expected 24 greedy requests with three paired rounds.")
    if not _valid_ms(data.get("prefix_build_ms")):
        raise ValueError("Missing prefix construction time.")

    def measure(arm):
        outcomes, times = {}, []
        same = 0
        for row in rows:
            match = re.fullmatch(
                r"Refund (RF-\d+) \| region=\w+ \| status=(settled|pending|unknown)\nAnswer:",
                row["question"],
            )
            if not match or match[1] in outcomes or match[2] != row["expected"]:
                raise ValueError(
                    "Expected distinct refund records with matching labels."
                )
            samples, tokens = row.get(arm + "_ms"), row.get(arm + "_ids")
            if (
                not isinstance(samples, list)
                or len(samples) != data["rounds"]
                or not all(map(_valid_ms, samples))
            ):
                raise ValueError(
                    "Expected one positive, finite first-token time per round."
                )
            if (
                not isinstance(tokens, list)
                or not tokens
                or any(type(t) is not int or t < 0 for t in tokens)
            ):
                raise ValueError("Expected a nonempty sequence of token IDs.")
            answer = row.get(arm + "_answer")
            if not isinstance(answer, str) or not answer.strip():
                raise ValueError("Missing refund answer.")
            times.extend(samples)
            same += tokens == row["full_ids"]
            outcomes[match[1]] = answer.strip() == row["expected"]
        metrics = dict(
            medianTtftMs=median(times),
            cacheBuildMs=data["prefix_build_ms"] if arm == "reuse" else 0,
            sameTokens=same,
        )
        blockers = ()
        if arm == "reuse" and any(
            row["full_answer"] != row["reuse_answer"] for row in rows
        ):
            blockers = ("Decoded answers changed",)
        return Measurement(outcomes, metrics=metrics, blockers=blockers)

    return optimize(
        measure("full"),
        {"prefix-cache": lambda: measure("reuse")},
        goal=Goal(
            metric="medianTtftMs",
            direction="minimize",
            minimums={"accuracy": 100, "sameTokens": len(rows)},
        ),
        budget=1,
    )


def main():
    tickets, cache = training(), inference()
    trial = tickets["history"][0]
    print(
        f"Banking77 practice  {tickets['baseline']['correct']} -> {trial['metrics']['correct']} "
        f"of {trial['metrics']['total']} correct, {len(trial['fixed'])} fixed, "
        f"{len(trial['regressed'])} regressions  {tickets['decision']}"
    )
    warm = cache["history"][0]["metrics"]
    print(
        f"Prefix cache  {cache['baseline']['medianTtftMs']:.3f} -> {warm['medianTtftMs']:.3f} ms "
        f"median first token, {warm['cacheBuildMs']:.3f} ms setup, "
        f"{warm['correct']}/{warm['total']} correct, "
        f"{warm['sameTokens']}/{warm['total']} identical token sequences  {cache['decision']}"
    )


if __name__ == "__main__":
    main()
