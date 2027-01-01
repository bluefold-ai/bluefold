"""Collect the P28 baseline and frozen alternatives for protected route search."""

import argparse
import hashlib
import math
import shutil
from pathlib import Path

from yoomi import benchmark
from yoomi import protected_search as guard

from . import (
    cli_benchmark,
    cli_benchmark_reader,
    cli_ledger43,
    cli_reflector,
    cli_signals43,
)
from .cli_discovery import _read, _save

CONTRACT = guard.Contract(
    cli_reflector.INITIAL, "root ::= [A-Za-l]", tuple(cli_reflector._catalog())
)
MAX_RULES = 8
MAX_RATIO = 1.10


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def cases(folder):
    history = folder / "measurements.json"
    target = _read(cli_benchmark._DATA / "protocol.json")["files"][
        "p31/measurements.json"
    ]
    cli_benchmark._check(history, target)
    legacy = [
        dict(id=f"{part}-{row['id']}", input=row["input"], expected=row["expected"])
        for part, rows in _read(history).items()
        for row in rows
    ]
    panels = cli_ledger43.panels()
    public = dict(legacy=legacy, development=cli_benchmark_reader._cases(), **panels)
    data = {
        k: [dict(row, id=k + "/" + row["id"]) for row in rows]
        for k, rows in public.items()
    }
    if benchmark.separation(data)["nearPairs"]:
        raise ValueError("Overlapping protection panels.")
    return data


def requests(data):
    return [dict(id=r["id"], input=r["input"]) for rows in data.values() for r in rows]


def routing(policy, signals):
    """Account for a specialist check even when the gated route keeps P28."""
    choices, expert, reviews = {}, [], []
    for key, row in signals.items():
        answer, stage = policy.decide(
            row["primary"],
            lambda row=row: row["specialist"],
            lambda row=row: row["reviewer"],
        )
        choices[key] = answer
        if stage != "primary":
            expert.append(key)
        if stage == "reviewer":
            reviews.append(key)
    primary_ms = math.fsum(r["primaryMs"] for r in signals.values())
    specialist_ms = math.fsum(signals[k]["specialistMs"] for k in expert)
    reviewer_ms = math.fsum(signals[k]["reviewerMs"] for k in reviews)
    return choices, dict(
        primary=len(signals),
        specialist=len(expert),
        reviewer=len(reviews),
        pairs=sum(r["pairs"] for r in signals.values()),
        tokens=sum(signals[k]["tokens"] for k in reviews),
        primaryMs=primary_ms,
        specialistMs=specialist_ms,
        reviewerMs=reviewer_ms,
        totalMs=primary_ms + specialist_ms + reviewer_ms,
    )


def model_args(parser):
    for name in ("root", "encoder", "reranker", "server", "model"):
        parser.add_argument(
            "--" + name,
            required=name != "root",
            type=Path,
            default=Path("dist") if name == "root" else None,
        )


def collect(folder, *, root, **paths):
    folder.mkdir(parents=True, exist_ok=False)
    shutil.copyfile(root / "p31/measurements.json", folder / "measurements.json")
    items = requests(cases(folder))
    print("Collecting", len(items), "requests", flush=True)
    archive = cli_signals43.collect(items, root=root, **paths)
    _save(folder / "signals.json", archive)
    print("Signal digest", archive["digest"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--folder", required=True, type=Path)
    model_args(parser)
    collect(**vars(parser.parse_args()))
