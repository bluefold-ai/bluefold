"""Replay recorded predictions and timings without Modal, a GPU or agent accounts."""

import json
import math
import statistics
import subprocess
import sys
import tempfile
from pathlib import Path


def summarize(record):
    labels = [label for _, label in record["rows"]]
    n = len(labels)
    runs = record["runs"]
    first = 1 if n == 32 else 33
    if n not in (32, 256) or [i for i, _ in record["rows"]] != list(
        range(first, first + n)
    ):
        raise ValueError("Wrong split")
    if len(runs) != (1 if n == 32 else 8):
        raise ValueError("Unpaired trials")
    candidate = 1 if n == 32 else runs[1]["batch"]
    order = [1] if n == 32 else [1, candidate, candidate, 1] * 2
    if [r["batch"] for r in runs] != order or (
        n == 256 and candidate not in (4, 8, 16)
    ):
        raise ValueError("Unpaired trials")
    arms, answers, rates = [], [], []
    for b in dict.fromkeys(order):
        group = [r for r in runs if r["batch"] == b]
        predictions = group[0]["answers"]
        samples = sorted(t for r in group for t in r["ms"])
        if (
            len(predictions) != n
            or any(len(r["ms"]) != n // b or r["answers"] != predictions for r in group)
            or any(t <= 0 or not math.isfinite(t) for t in samples)
        ):
            raise ValueError("Unstable predictions or incomplete measurements")
        speed = [1000 * n / sum(r["ms"]) for r in group]
        arms.append(
            dict(
                batch=b,
                items=n,
                distinctOutputs=len(set(predictions)),
                correct=sum(x == y for x, y in zip(predictions, labels, strict=True)),
                medianItemsPerSecond=round(statistics.median(speed), 2),
                worstRoundP95Ms=max(
                    sorted(r["ms"])[math.ceil(0.95 * len(r["ms"])) - 1] for r in group
                ),
                batchP95Ms=samples[math.ceil(0.95 * len(samples)) - 1],
            )
        )
        answers.append(predictions)
        rates.append(speed)
    info = dict(arms=arms)
    if len(arms) == 2:
        a, b = answers
        ratios = [y / x for x, y in zip(*rates, strict=True)]
        info["pairedRates"] = [
            [round(x, 2), round(y, 2), round(y / x, 2)]
            for x, y in zip(*rates, strict=True)
        ]
        info.update(
            changed=sum(x != y for x, y in zip(a, b, strict=True)),
            fixed=sum(x != z and y == z for x, y, z in zip(a, b, labels, strict=True)),
            lost=sum(x == z and y != z for x, y, z in zip(a, b, labels, strict=True)),
            minSpeedup=round(min(ratios), 4),
        )
        info["accepted"] = (
            min(ratios) >= 1.5
            and arms[1]["batchP95Ms"] < 100
            and arms[1]["worstRoundP95Ms"] < 100
            and not info["changed"]
        )
    return info


def verify(record, stats):
    with tempfile.TemporaryDirectory() as tmp:
        files = []
        for run in record["runs"][:2]:
            path = Path(tmp) / f"batch-{run['batch']}.jsonl"
            with path.open("w") as f:
                for (i, label), answer in zip(
                    record["rows"], run["answers"], strict=True
                ):
                    print(
                        json.dumps(
                            dict(
                                id=f"news-{i}",
                                prompt=f"AG News test item {i}",
                                expected=label,
                                response=answer,
                            )
                        ),
                        file=f,
                    )
            files.append(str(path))
        p = subprocess.run(
            [
                sys.executable,
                "-m",
                "yoomi",
                "regression",
                "--baseline",
                files[0],
                "--candidate",
                files[1],
                "--json",
            ],
            capture_output=True,
            text=True,
        )
        if p.returncode not in (0, 1):
            raise ValueError(p.stderr)
        result = json.loads(p.stdout)
        for key, arm in zip(("before", "after"), stats["arms"], strict=True):
            if (
                result[key]["pass"] != arm["correct"]
                or result[key]["count"] != arm["items"]
            ):
                raise ValueError("Yoomi scoring mismatch")
        if (result["fixed"], result["regressed"]) != (stats["fixed"], stats["lost"]):
            raise ValueError("Yoomi case mismatch")
        return result["status"]


if __name__ == "__main__":
    data = json.loads(Path(__file__).with_name("results.json").read_text())
    stats = summarize(data)
    print(json.dumps(stats, indent=2))
    print("Yoomi absolute quality gate:", verify(data, stats))
