"""Compare one cold and one history-guided LoRA fit on CLINC150."""

import argparse
import hashlib
import json
import random
from pathlib import Path

from examples.improvement import finetune as ft
from yoomi.improvement import Goal
from yoomi.transfer import compare_one, summarize

HERE = Path(__file__).with_suffix("")
DATA_SHA256 = "36923c3705a59e08fe9c3883d8bc2dd966ef93e22cb78ac41171782a698d56e0"
PROTOCOL = "smollm2-sft-codes-v1"
METHODS = ("12", "9")
LABELS = {
    "calendar": "A",
    "weather": "B",
    "play_music": "C",
    "restaurant_reservation": "D",
}
SYSTEM = (
    "Classify the request. Reply with one label only. A for checking the calendar, "
    "B for weather, C for playing music, D for reserving a restaurant table."
)


def split(data, part, seen):
    """Sample distinct requests, preserving the official split boundaries."""
    groups = {label: [] for label in LABELS}
    for prompt, label in data[part]:
        if label in groups:
            key = "".join(c for c in prompt.casefold() if c.isalnum())
            if key and key not in seen:
                groups[label].append(dict(prompt=prompt.strip(), response=label))
                seen.add(key)
    count = 80 if part == "train" else 20
    rng = random.Random(17)
    rows = []
    for items in groups.values():
        if len(items) < count:
            raise ValueError("Insufficient distinct requests.")
        rng.shuffle(items)
        rows.extend(items[:count])
    rng.shuffle(rows)
    if part == "train":
        return rows
    prefix = "dev" if part == "val" else "test"
    return [dict(id=f"{prefix}-{i:02}", **row) for i, row in enumerate(rows, 1)]


def search(evaluate):
    source = summarize(
        ft.replay(ft.HERE / "control.json", codes=True),
        project="banking77",
        protocol=PROTOCOL,
    )
    score = ft.scorer(evaluate, LABELS)

    def batch(split, names):
        part = "dev" if split == "development" else "test"
        return score(part, 6), {name: score(part, int(name)) for name in names}

    return compare_one(
        batch,
        METHODS,
        goal=Goal(max_increase_pct={"tokens": 0}),
        project="clinc",
        protocol=PROTOCOL,
        sources=[source],
    )


def package(adapters, evidence, report):
    plan = (HERE / "plan.md").read_text(encoding="utf-8")
    return dict(
        model=ft.MODEL,
        revision=ft.REVISION,
        settings=ft.SETTINGS,
        labels=LABELS,
        dataSha256=DATA_SHA256,
        planSha256=hashlib.sha256(plan.encode()).hexdigest(),
        promptSha256=hashlib.sha256(SYSTEM.encode()).hexdigest(),
        adapters=adapters,
        report=report,
        evidence=evidence,
    )


def run(path, project):
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != DATA_SHA256:
        raise ValueError("Expected the pinned CLINC150 data_full.json.")
    data = json.loads(raw)
    seen = set()
    train = split(data, "train", seen)
    dev = split(data, "val", seen)
    evaluate, adapters, evidence = ft.live_evaluator(
        project, train, dev, LABELS, SYSTEM, lambda: split(data, "test", seen)
    )
    report = search(evaluate)
    result = package(adapters, evidence, report)
    (project / "results.json").write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    return report


def replay(path=HERE / "results.json"):
    return ft.replay_fits(path, search, package)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--train", type=Path, nargs=2, metavar=("DATA_FULL_JSON", "NEW_PROJECT")
    )
    args = parser.parse_args()
    report = run(*args.train) if args.train else replay()
    print(json.dumps(report, indent=2, allow_nan=False))
