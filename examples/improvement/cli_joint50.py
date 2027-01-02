"""Choose model, training recipe, prompt context and review calls together."""

from pathlib import Path

from yoomi import post_training

from . import cli_check45
from . import cli_student48 as student
from . import cli_training49 as training
from .cli_discovery import _read, _save

PREVIOUS = "c51e67238fd5d66f0189ce5970a39c755cf89b7755365ff137b1891c92f696ff"


def configs():
    return [f"{kind}-{name}" for kind in training.CONTEXTS for name in training.STAGES]


def optimize(folder):
    train, dev = training.data(folder)
    expected, groups = training.panel(folder)
    public = {r["id"]: r["id"] for r in dev}
    for r in train:
        if "variant" in r:
            if r["variant"] != "seed":
                continue
            key = r["source"].removeprefix("prior/")
        elif r["id"].startswith(("legacy/", "development/")):
            key = r["id"]
        else:
            continue
        public[key] = r["id"]
        expected[key] = r["expected"]
    if (
        student.checksum(folder / "baseline.json")
        != "f6c2574fd6f2dfc0b863462059be8f165a44be36b005d0a7889caa4a0ea80fdf"
    ):
        raise ValueError("The recorded primary predictions or their costs changed.")
    primary = _read(folder / "baseline.json")
    trials = _read(folder / "students.json")
    if set(trials) != set(configs()) or any(
        set(t["records"]) != {r["id"] for r in train + dev} for t in trials.values()
    ):
        raise ValueError("Require every training and development prediction.")
    candidates = {
        n: {k: d["records"][v] for k, v in public.items()} for n, d in trials.items()
    }
    return post_training.search(expected, groups, primary, candidates)


def _manifest(folder):
    here = Path(__file__).resolve().parent
    files = [
        "baseline.json",
        "measurements.json",
        "screen.json",
        "demos-gold.json",
        "demos-teacher.json",
        "teacher-train.json",
        "gold-dev.json",
        "students.json",
        "search.json",
        "previous.json",
    ]
    for c in training.CONTEXTS:
        files.extend(f"teacher-{size}-{c}.json" for size in training.TEACHERS)
        files.extend(
            f"{part}-{c}.{suffix}"
            for part in ("train", "dev")
            for suffix in ("json", "safetensors")
        )
    files.extend(
        name + ".safetensors" for name in configs() if not name.endswith("-base")
    )
    paths = [
        *here.glob("cli_*.py"),
        here / "assistant.py",
        here / "semantic_encoder.py",
        *here.glob("cli-*.json"),
        *here.glob("cli-benchmark/*.json"),
        here.parent / "inference/docs-assistant/commands.txt",
        *(
            here.parents[1] / "yoomi" / (n + ".py")
            for n in (
                "adapter_training",
                "post_training",
                "benchmark",
                "protected_search",
                "structured_intent",
                "intent_learning",
            )
        ),
    ]
    return dict(
        artifacts={f: student.checksum(folder / f) for f in files},
        source={
            str(p.relative_to(here.parents[1])): student.checksum(p)
            for p in sorted(paths)
        },
        contract=dict(
            labels=list(student.LABELS),
            model=student.FILES,
            previous=PREVIOUS,
            budgetRatio=1.10,
            development="Protect P28 on history and development. Rank by complete groups, correct steps, then lower routing time.",
            acceptance="Gain complete pairs over P28 within budget, no lost answers or workflows against P28 or P45.",
        ),
    )


def freeze(folder, previous):
    # Pin the exact previous policy, not merely its observed accuracy.
    conf, head, rules = cli_check45._load(previous, PREVIOUS)
    _save(folder / "previous.json", dict(conf=conf, head=head, rules=rules))
    if training.inspect(folder) != _read(folder / "screen.json"):
        raise ValueError("The recorded teaching or validation results changed.")
    with (folder / "search.lock").open("x") as lock:
        lock.write(PREVIOUS + "\n")
    _save(folder / "search.json", optimize(folder))
    _save(folder / "frozen.json", _manifest(folder))
    return student.checksum(folder / "frozen.json")


def verify(folder, digest):
    if (
        student.checksum(folder / "frozen.json") != digest
        or _manifest(folder) != _read(folder / "frozen.json")
        or (folder / "search.lock").read_text().strip() != PREVIOUS
        or training.inspect(folder) != _read(folder / "screen.json")
    ):
        raise ValueError("Changed model, study code, receipts or development inputs.")
    result = optimize(folder)
    if result != _read(folder / "search.json"):
        raise ValueError("Joint selection changed on replay.")
    policy = result["winner"]["policy"]
    prev = _read(folder / "previous.json")
    return policy, (prev["conf"], prev["head"], prev["rules"])
