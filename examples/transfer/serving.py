"""Compare one cold and one catalog-guided cache trial on booking requests."""

import json
from pathlib import Path

from examples.improvement import serving as catalog
from yoomi.transfer import compare_one, summarize

HERE = Path(__file__).with_suffix("")
SOURCE = catalog.HERE / "results.json"
PROTOCOL = "smollm2-prefix-v1"
SPLITS = {
    "examples": (0, ("Sales", "Design", "Product", "Support", "Audit")),
    "warmup": (9800, ("Planning", "Training", "Recruiting")),
    "development": (3000, ("Operations", "Finance")),
    "validation": (4000, ("Research", "Engineering")),
}


def _item(split, i):
    start, teams = SPLITS[split]
    team = teams[i // 12 if split in ("development", "validation") else i % len(teams)]
    day = ("Monday", "Tuesday", "Thursday", "Friday")[i % 4]
    time = ("morning", "noon", "evening")[i % 3]
    return {
        "prompt": f"Booking {start + i:04d} | {team} | {day} at {time}\nSlot:",
        "expected": f" {day} {time}\n",
    }


def evaluate(data, collect=None):
    source = summarize(
        json.loads(SOURCE.read_text(encoding="utf-8"))["report"],
        project="catalog",
        protocol=PROTOCOL,
    )
    return compare_one(
        catalog.evaluator(data, collect, _item),
        tuple(catalog.CANDIDATES),
        goal=catalog.GOAL,
        project="bookings",
        protocol=PROTOCOL,
        sources=[source],
    )


def record(root):
    return catalog.record(
        root,
        make_item=_item,
        instruction="Write the day and time of each booking.\n",
        folder=HERE,
        score=evaluate,
    )


def replay(path=HERE / "results.json"):
    data = json.loads(path.read_text(encoding="utf-8"))
    report = evaluate(data)
    validated = any(
        report[arm]["validation"] is not None for arm in ("cold", "transfer")
    )
    if (
        data["plan_sha256"] != catalog.plan_hash(HERE)
        or data["revision"] != catalog.REVISION
        or data["weights_sha256"] != catalog.WEIGHTS
        or data["prefixTokens"] != {"cache-16": 333, "cache-32": 656}
        or ("validation" in data) != validated
        or report != data["report"]
    ):
        raise ValueError(
            "Recording does not match the booking plan or computed report."
        )
    return report


if __name__ == "__main__":
    catalog.main(description=__doc__, folder=HERE, record=record, replay=replay)
